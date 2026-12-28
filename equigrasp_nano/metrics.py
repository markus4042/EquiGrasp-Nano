"""Standard Robotic Grasping Evaluation Metrics & Risk-Adjusted Grasp Decoding.

Implements:
1. Standard Cornell / Jacquard Rectangle Grasp Metric:
   A predicted grasp (cx, cy, theta, w, h) is considered SUCCESSFUL if there exists a
   ground-truth grasp rectangle such that:
     - |angle_diff(theta_pred, theta_gt)| <= 30 deg (pi-periodic), AND
     - Rotated Rectangle IoU >= 0.25 (computed via exact Sutherland-Hodgman polygon clipping).
2. Risk-Adjusted Safe Grasp Selection:
   Selects peak of Q_safe(x, y) = Q(x, y) * exp(-lambda * sigma(x, y)) to avoid uncertain
   or noisy edges.
3. Exact C4 Equivariance Error Metric:
   Measures || f(R_k x) - rho(R_k) f(x) ||_inf across k in {0, 1, 2, 3} for Q, W, and
   signed-alternating (cos 2theta, sin 2theta).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class GraspRect:
    cx: float
    cy: float
    angle: float  # radians in [-pi/2, pi/2)
    width: float  # gripper opening (pixels)
    height: float  # jaw thickness (pixels)
    score: float = 1.0
    uncertainty: float = 0.0

    def corners(self) -> np.ndarray:
        """Return 4x2 vertices of the oriented rectangle in CCW order."""
        hw = self.width * 0.5
        hh = self.height * 0.5
        c = math.cos(self.angle)
        s = math.sin(self.angle)
        dx = np.array([-hw, hw, hw, -hw], dtype=np.float64)
        dy = np.array([-hh, -hh, hh, hh], dtype=np.float64)
        x = self.cx + c * dx - s * dy
        y = self.cy + s * dx + c * dy
        return np.stack([x, y], axis=1)


def _polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _clip_polygon(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman convex polygon clipping (exact rotated rectangle intersection)."""
    def inside(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-9

    def intersect(p1: np.ndarray, p2: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        dc = a - b
        dp = p1 - p2
        n1 = a[0] * b[1] - a[1] * b[0]
        n2 = p1[0] * p2[1] - p1[1] * p2[0]
        denom = dc[0] * dp[1] - dc[1] * dp[0]
        if abs(denom) < 1e-12:
            return p1
        return np.array([(n1 * dp[0] - n2 * dc[0]) / denom, (n1 * dp[1] - n2 * dc[1]) / denom])

    output = subject
    for i in range(len(clip)):
        if len(output) == 0:
            break
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        inp = output
        out_list = []
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    out_list.append(intersect(s, e, a, b))
                out_list.append(e)
            elif inside(s, a, b):
                out_list.append(intersect(s, e, a, b))
            s = e
        output = np.array(out_list, dtype=np.float64) if out_list else np.zeros((0, 2))
    return output


def rotated_rect_iou(g1: GraspRect, g2: GraspRect) -> float:
    """Exact rotated rectangle Intersection over Union."""
    p1 = g1.corners()
    p2 = g2.corners()
    inter_poly = _clip_polygon(p1, p2)
    inter_area = _polygon_area(inter_poly)
    if inter_area <= 0.0:
        return 0.0
    a1 = g1.width * g1.height
    a2 = g2.width * g2.height
    union = a1 + a2 - inter_area
    return float(inter_area / max(union, 1e-9))


def angle_diff_deg(a1: float, a2: float) -> float:
    """Pi-periodic angular difference in degrees in [0, 90]."""
    diff = abs(a1 - a2) % math.pi
    if diff > math.pi * 0.5:
        diff = math.pi - diff
    return math.degrees(diff)


def evaluate_grasp_success(
    pred: GraspRect,
    gt_list: List[GraspRect],
    iou_thresh: float = 0.25,
    angle_thresh_deg: float = 30.0,
) -> Tuple[bool, float, float]:
    """Check if predicted grasp matches any GT grasp under Cornell/Jacquard criterion.
    Returns (success, best_iou, best_angle_err_deg).
    """
    best_iou = 0.0
    best_ang = 90.0
    for gt in gt_list:
        ang = angle_diff_deg(pred.angle, gt.angle)
        if ang <= angle_thresh_deg:
            iou = rotated_rect_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_ang = ang
            if iou >= iou_thresh:
                return True, iou, ang
        else:
            best_ang = min(best_ang, ang)
    return False, best_iou, best_ang


def decode_top_grasp(
    q_map: np.ndarray,
    cos_map: np.ndarray,
    sin_map: np.ndarray,
    w_map: np.ndarray,
    log_var_map: np.ndarray | None = None,
    max_width_px: float = 64.0,
    jaw_height_px: float = 14.0,
    risk_lambda: float = 0.0,
) -> GraspRect:
    """Decode the top-1 planar grasp from predicted dense maps.

    When `risk_lambda > 0` and `log_var_map` is provided, uses Risk-Adjusted Safe Grasp
    Scoring: Q_safe = Q * exp(-risk_lambda * sigma).
    """
    q = q_map.squeeze()
    c = cos_map.squeeze()
    s = sin_map.squeeze()
    w = w_map.squeeze()

    if log_var_map is not None:
        sigma = np.exp(0.5 * log_var_map.squeeze())
    else:
        sigma = np.zeros_like(q)

    # Light 3x3 Gaussian-like smoothing on Q to suppress single-pixel spikes
    q_t = torch.from_numpy(q).float().unsqueeze(0).unsqueeze(0)
    q_smooth = F.avg_pool2d(F.pad(q_t, (1, 1, 1, 1), mode="replicate"), 3, stride=1).squeeze().numpy()

    score_map = q_smooth * np.exp(-risk_lambda * sigma) if risk_lambda > 0.0 else q_smooth
    idx = int(np.argmax(score_map))
    h, width_img = score_map.shape
    cy, cx = divmod(idx, width_img)

    angle = 0.5 * math.atan2(float(s[cy, cx]), float(c[cy, cx]))
    grasp_w = float(np.clip(w[cy, cx], 0.08, 1.0) * max_width_px)

    return GraspRect(
        cx=float(cx),
        cy=float(cy),
        angle=angle,
        width=grasp_w,
        height=jaw_height_px,
        score=float(q[cy, cx]),
        uncertainty=float(sigma[cy, cx]),
    )


@torch.no_grad()
def measure_c4_equivariance_error(
    model: torch.nn.Module,
    x: torch.Tensor,
) -> Dict[str, float]:
    """Measure exact C4 equivariance error across all 4 rotations k in {0, 1, 2, 3}.

    Under R_k (counter-clockwise k*90 deg rotation):
      - Q(R_k x)   should equal R_k(Q(x))
      - W(R_k x)   should equal R_k(W(x))
      - cos(R_k x) should equal (-1)^k * R_k(cos(x))
      - sin(R_k x) should equal (-1)^k * R_k(sin(x))
    """
    model.eval()
    base = model(x)
    errs_q, errs_w, errs_ang = [], [], []
    for k in (1, 2, 3):
        x_rot = torch.rot90(x, k=k, dims=(-2, -1))
        out_rot = model(x_rot)

        sign = -1.0 if (k % 2 == 1) else 1.0
        q_exp = torch.rot90(base["q"], k=k, dims=(-2, -1))
        w_exp = torch.rot90(base["width"], k=k, dims=(-2, -1))
        cos_exp = sign * torch.rot90(base["cos"], k=k, dims=(-2, -1))
        sin_exp = sign * torch.rot90(base["sin"], k=k, dims=(-2, -1))

        errs_q.append(float((out_rot["q"] - q_exp).abs().max().item()))
        errs_w.append(float((out_rot["width"] - w_exp).abs().max().item()))
        errs_ang.append(
            float(
                max(
                    (out_rot["cos"] - cos_exp).abs().max().item(),
                    (out_rot["sin"] - sin_exp).abs().max().item(),
                )
            )
        )
    return {
        "max_err_q": max(errs_q),
        "max_err_width": max(errs_w),
        "max_err_angle": max(errs_ang),
        "max_err_overall": max(max(errs_q), max(errs_w), max(errs_ang)),
    }
