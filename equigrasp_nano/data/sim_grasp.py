"""Physically-Grounded 2.5D RGB-D Robotic Grasping Simulator & Benchmark (RoboGraspSim).

Generates realistic tabletop 2.5D RGB-D scenes with analytical antipodal parallel-jaw grasp
ground truth across 5 distinct object geometries:
  1. Bar / Tool Handle       (elongated rectangular prism)
  2. Dumbbell / Spool        (two wide lobes + narrow graspable shaft)
  3. T-Wrench                (perpendicular head + handle)
  4. L-Bracket               (two orthogonal graspable arms)
  5. Cylinder / Capsule      (rounded graspable bar)

Supports controlled scientific evaluation regimes:
  - 'canonical':   orientations restricted to [-30 deg, +30 deg] (for testing zero-shot rotation generalization)
  - 'rot90':       canonical scenes rotated by {90, 180, 270} deg (tests exact C4 equivariance)
  - 'full_rot':    uniform arbitrary continuous angles in [-90 deg, +90 deg)
  - 'degraded':    severe lighting shifts, specular glare, RGB noise, and RealSense depth noise/dropouts
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from equigrasp_nano.metrics import GraspRect


def _draw_rotated_box(
    yy: np.ndarray,
    xx: np.ndarray,
    cx: float,
    cy: float,
    length: float,
    thickness: float,
    angle: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boolean mask and local coordinates (u along length, v along thickness)."""
    dx = xx - cx
    dy = yy - cy
    c = math.cos(angle)
    s = math.sin(angle)
    u = c * dx + s * dy
    v = -s * dx + c * dy
    mask = (np.abs(u) <= length * 0.5) & (np.abs(v) <= thickness * 0.5)
    return mask, u, v


def _draw_circle(
    yy: np.ndarray, xx: np.ndarray, cx: float, cy: float, radius: float
) -> Tuple[np.ndarray, np.ndarray]:
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return dist2 <= radius * radius, np.sqrt(np.maximum(dist2, 0.0))


def _wrap_angle(theta: float) -> float:
    """Wrap angle to [-pi/2, pi/2)."""
    return ((theta + math.pi * 0.5) % math.pi) - math.pi * 0.5


def generate_grasp_scene(
    rng: np.random.Generator,
    img_size: int = 128,
    angle_mode: str = "canonical",
    degraded: bool = False,
    max_width_px: float = 64.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], List[GraspRect]]:
    """Synthesize a single 4-channel RGB-D grasping scene + dense maps + GT rectangles.

    Returns:
        rgbd:    (4, H, W) float32 in [0, 1]
        targets: dict of (1, H, W) float32 maps: 'q', 'cos', 'sin', 'width'
        gt_list: list of analytical GraspRect ground-truth grasps
    """
    h = w = img_size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # 1. Realistic tabletop background (subtle linear lighting gradient + micro-grain)
    bg_color = rng.uniform(0.32, 0.68, size=(3, 1, 1)).astype(np.float32)
    grad_dir = rng.uniform(0, 2 * math.pi)
    grad_strength = rng.uniform(0.03, 0.10)
    lighting_grad = grad_strength * (
        math.cos(grad_dir) * (xx / w - 0.5) + math.sin(grad_dir) * (yy / h - 0.5)
    )
    rgb = np.clip(bg_color + lighting_grad[None, :, :], 0.05, 0.95)
    # Subtle wood/table stripe texture
    freq = rng.uniform(0.08, 0.22)
    tex_ang = rng.uniform(0, math.pi)
    stripe = 0.025 * np.sin(freq * (math.cos(tex_ang) * xx + math.sin(tex_ang) * yy))
    rgb = np.clip(rgb + stripe[None, :, :], 0.05, 0.95)

    # Base tabletop depth (normalized 0.15..0.25 with slight camera tilt)
    depth = np.full((h, w), float(rng.uniform(0.15, 0.22)), dtype=np.float32)
    depth += 0.02 * (xx / w - 0.5) * rng.uniform(-1, 1) + 0.02 * (yy / h - 0.5) * rng.uniform(-1, 1)

    # 2. Sample object pose & geometry
    cx = float(rng.uniform(img_size * 0.30, img_size * 0.70))
    cy = float(rng.uniform(img_size * 0.30, img_size * 0.70))

    if angle_mode == "canonical":
        # Restricted orientation range [-30 deg, +30 deg]
        obj_angle = float(rng.uniform(-math.pi / 6.0, math.pi / 6.0))
    elif angle_mode == "rot90":
        # Canonical base + non-zero 90 deg rotation {90, 180, 270}
        base = float(rng.uniform(-math.pi / 6.0, math.pi / 6.0))
        k_rot = int(rng.choice([1, 2, 3]))
        obj_angle = _wrap_angle(base + k_rot * (math.pi * 0.5))
    elif angle_mode == "full_rot":
        obj_angle = float(rng.uniform(-math.pi * 0.5, math.pi * 0.5))
    else:
        raise ValueError(f"Unknown angle_mode: {angle_mode}")

    geom_type = int(rng.integers(0, 5))
    obj_height = float(rng.uniform(0.38, 0.65))
    obj_color = rng.uniform(0.12, 0.88, size=(3,)).astype(np.float32)
    # Ensure reasonable contrast with background
    if np.linalg.norm(obj_color - bg_color.squeeze()) < 0.22:
        obj_color = np.clip(1.0 - bg_color.squeeze(), 0.12, 0.88)

    obj_mask = np.zeros((h, w), dtype=bool)
    obj_profile = np.zeros((h, w), dtype=np.float32)  # rounded 3D height profile in [0, 1]
    gt_list: List[GraspRect] = []

    # Grasp angle convention: gripper jaw opens perpendicular to object's long axis
    # So for a handle oriented along `obj_angle`, grasp jaw opens along `obj_angle + pi/2`
    scale = img_size / 128.0

    if geom_type == 0:
        # Bar / Tool Handle
        length = float(rng.uniform(34.0, 54.0) * scale)
        thick = float(rng.uniform(11.0, 20.0) * scale)
        mask, u, v = _draw_rotated_box(yy, xx, cx, cy, length, thick, obj_angle)
        obj_mask |= mask
        prof = np.sqrt(np.clip(1.0 - (v / (thick * 0.55)) ** 2, 0.15, 1.0))
        obj_profile[mask] = np.maximum(obj_profile[mask], prof[mask])

        g_ang = _wrap_angle(obj_angle + math.pi * 0.5)
        g_w = min(thick * 1.45, max_width_px)
        for frac in (-0.22, 0.0, 0.22):
            gx = cx + frac * length * math.cos(obj_angle)
            gy = cy + frac * length * math.sin(obj_angle)
            gt_list.append(GraspRect(gx, gy, g_ang, g_w, 12.0 * scale))

    elif geom_type == 1:
        # Dumbbell / Spool: two wide lobes + narrow graspable center shaft
        shaft_len = float(rng.uniform(28.0, 42.0) * scale)
        shaft_thick = float(rng.uniform(9.0, 15.0) * scale)
        lobe_r = float(rng.uniform(11.0, 15.0) * scale)
        mask_s, u_s, v_s = _draw_rotated_box(yy, xx, cx, cy, shaft_len, shaft_thick, obj_angle)
        obj_mask |= mask_s
        obj_profile[mask_s] = np.sqrt(np.clip(1.0 - (v_s[mask_s] / (shaft_thick * 0.6)) ** 2, 0.2, 1.0))

        for sign in (-1.0, 1.0):
            lx = cx + sign * (shaft_len * 0.52) * math.cos(obj_angle)
            ly = cy + sign * (shaft_len * 0.52) * math.sin(obj_angle)
            m_l, dist = _draw_circle(yy, xx, lx, ly, lobe_r)
            obj_mask |= m_l
            prof_l = np.sqrt(np.clip(1.0 - (dist[m_l] / (lobe_r * 1.05)) ** 2, 0.2, 1.0))
            obj_profile[m_l] = np.maximum(obj_profile[m_l], prof_l * 1.1)

        g_ang = _wrap_angle(obj_angle + math.pi * 0.5)
        g_w = min(shaft_thick * 1.5, max_width_px)
        gt_list.append(GraspRect(cx, cy, g_ang, g_w, 12.0 * scale))

    elif geom_type == 2:
        # T-Wrench: graspable stem + wider cross-head
        stem_len = float(rng.uniform(32.0, 46.0) * scale)
        stem_thick = float(rng.uniform(10.0, 16.0) * scale)
        head_len = float(rng.uniform(28.0, 40.0) * scale)
        head_thick = float(rng.uniform(11.0, 16.0) * scale)

        mask_st, _, v_st = _draw_rotated_box(yy, xx, cx, cy, stem_len, stem_thick, obj_angle)
        hx = cx + (stem_len * 0.45) * math.cos(obj_angle)
        hy = cy + (stem_len * 0.45) * math.sin(obj_angle)
        mask_hd, _, v_hd = _draw_rotated_box(yy, xx, hx, hy, head_len, head_thick, obj_angle + math.pi * 0.5)
        obj_mask |= mask_st | mask_hd
        obj_profile[mask_st] = np.sqrt(np.clip(1.0 - (v_st[mask_st] / (stem_thick * 0.6)) ** 2, 0.2, 1.0))
        obj_profile[mask_hd] = np.maximum(
            obj_profile[mask_hd],
            np.sqrt(np.clip(1.0 - (v_hd[mask_hd] / (head_thick * 0.6)) ** 2, 0.2, 1.0)),
        )

        # Valid grasp on the clear stem section
        g_ang = _wrap_angle(obj_angle + math.pi * 0.5)
        g_w = min(stem_thick * 1.45, max_width_px)
        for frac in (-0.20, -0.02):
            gx = cx + frac * stem_len * math.cos(obj_angle)
            gy = cy + frac * stem_len * math.sin(obj_angle)
            gt_list.append(GraspRect(gx, gy, g_ang, g_w, 12.0 * scale))

    elif geom_type == 3:
        # L-Bracket: two orthogonal arms, both graspable near their midpoints
        arm1_len = float(rng.uniform(32.0, 44.0) * scale)
        arm2_len = float(rng.uniform(26.0, 38.0) * scale)
        thick = float(rng.uniform(10.0, 15.0) * scale)

        # Corner offset so L-bracket is centered near (cx, cy)
        ca, sa = math.cos(obj_angle), math.sin(obj_angle)
        p_corner_x = cx - 0.25 * arm1_len * ca + 0.25 * arm2_len * sa
        p_corner_y = cy - 0.25 * arm1_len * sa - 0.25 * arm2_len * ca

        a1x = p_corner_x + 0.5 * arm1_len * ca
        a1y = p_corner_y + 0.5 * arm1_len * sa
        a2x = p_corner_x - 0.5 * arm2_len * sa
        a2y = p_corner_y + 0.5 * arm2_len * ca

        m1, _, v1 = _draw_rotated_box(yy, xx, a1x, a1y, arm1_len, thick, obj_angle)
        m2, _, v2 = _draw_rotated_box(yy, xx, a2x, a2y, arm2_len, thick, obj_angle + math.pi * 0.5)
        obj_mask |= m1 | m2
        obj_profile[m1] = np.sqrt(np.clip(1.0 - (v1[m1] / (thick * 0.6)) ** 2, 0.2, 1.0))
        obj_profile[m2] = np.maximum(
            obj_profile[m2],
            np.sqrt(np.clip(1.0 - (v2[m2] / (thick * 0.6)) ** 2, 0.2, 1.0)),
        )

        g_w = min(thick * 1.45, max_width_px)
        # Grasp on arm 1 (away from corner)
        g1x = p_corner_x + 0.65 * arm1_len * ca
        g1y = p_corner_y + 0.65 * arm1_len * sa
        gt_list.append(GraspRect(g1x, g1y, _wrap_angle(obj_angle + math.pi * 0.5), g_w, 12.0 * scale))
        # Grasp on arm 2 (away from corner)
        g2x = p_corner_x - 0.65 * arm2_len * sa
        g2y = p_corner_y + 0.65 * arm2_len * ca
        gt_list.append(GraspRect(g2x, g2y, _wrap_angle(obj_angle), g_w, 12.0 * scale))

    else:
        # Capsule / Rounded Cylinder
        length = float(rng.uniform(30.0, 48.0) * scale)
        rad = float(rng.uniform(7.0, 12.0) * scale)
        thick = rad * 2.0
        m_mid, _, v_mid = _draw_rotated_box(yy, xx, cx, cy, length, thick, obj_angle)
        obj_mask |= m_mid
        obj_profile[m_mid] = np.sqrt(np.clip(1.0 - (v_mid[m_mid] / (rad * 1.05)) ** 2, 0.15, 1.0))
        for sign in (-1.0, 1.0):
            ex = cx + sign * (length * 0.5) * math.cos(obj_angle)
            ey = cy + sign * (length * 0.5) * math.sin(obj_angle)
            m_cap, dist = _draw_circle(yy, xx, ex, ey, rad)
            obj_mask |= m_cap
            prof_c = np.sqrt(np.clip(1.0 - (dist[m_cap] / (rad * 1.05)) ** 2, 0.15, 1.0))
            obj_profile[m_cap] = np.maximum(obj_profile[m_cap], prof_c)

        g_ang = _wrap_angle(obj_angle + math.pi * 0.5)
        g_w = min(thick * 1.4, max_width_px)
        for frac in (-0.20, 0.0, 0.20):
            gx = cx + frac * length * math.cos(obj_angle)
            gy = cy + frac * length * math.sin(obj_angle)
            gt_list.append(GraspRect(gx, gy, g_ang, g_w, 12.0 * scale))

    # 3. Render 2.5D shading + depth + soft shadow
    # Soft drop shadow offset
    sh_dx, sh_dy = int(round(3 * scale)), int(round(3 * scale))
    shadow_mask = np.roll(np.roll(obj_mask, sh_dy, axis=0), sh_dx, axis=1) & (~obj_mask)
    rgb[:, shadow_mask] *= 0.72

    # Lambertian shading on object surface
    shade = 0.72 + 0.38 * obj_profile
    for ch in range(3):
        rgb[ch, obj_mask] = np.clip(obj_color[ch] * shade[obj_mask], 0.02, 0.98)
    depth[obj_mask] = np.clip(depth[obj_mask] + obj_height * (0.4 + 0.6 * obj_profile[obj_mask]), 0.0, 1.0)

    # 4. Optional harsh degradation (illumination drift, specular glare, RGB/Depth noise & holes)
    if degraded:
        # Severe global brightness & contrast shift
        alpha_c = float(rng.uniform(0.55, 1.45))
        beta_b = float(rng.uniform(-0.28, 0.28))
        rgb = np.clip(rgb * alpha_c + beta_b, 0.0, 1.0)

        # Specular glare hotspot
        glare_x = float(rng.uniform(0.15 * w, 0.85 * w))
        glare_y = float(rng.uniform(0.15 * h, 0.85 * h))
        glare_sigma = float(rng.uniform(10.0, 22.0) * scale)
        glare = float(rng.uniform(0.25, 0.55)) * np.exp(
            -((xx - glare_x) ** 2 + (yy - glare_y) ** 2) / (2.0 * glare_sigma ** 2)
        )
        rgb = np.clip(rgb + glare[None, :, :], 0.0, 1.0)

        # RGB Gaussian noise
        rgb = np.clip(rgb + rng.normal(0.0, 0.06, size=rgb.shape).astype(np.float32), 0.0, 1.0)

        # Depth sensor Gaussian noise + global depth offset + RealSense-style zero-hole dropouts
        depth = depth + float(rng.uniform(-0.08, 0.08))
        depth = depth + rng.normal(0.0, 0.035, size=depth.shape).astype(np.float32)
        hole_mask = rng.random(size=(h, w)) < 0.04
        depth[hole_mask] = 0.0
        depth = np.clip(depth, 0.0, 1.0)
    else:
        # Mild realistic sensor noise even in clean split
        rgb = np.clip(rgb + rng.normal(0.0, 0.012, size=rgb.shape).astype(np.float32), 0.0, 1.0)
        depth = np.clip(depth + rng.normal(0.0, 0.006, size=depth.shape).astype(np.float32), 0.0, 1.0)

    # 5. Render dense GT maps (q, cos 2theta, sin 2theta, width)
    q_map = np.zeros((h, w), dtype=np.float32)
    cos_map = np.zeros((h, w), dtype=np.float32)
    sin_map = np.zeros((h, w), dtype=np.float32)
    w_map = np.zeros((h, w), dtype=np.float32)

    sigma_g = 4.2 * scale
    for gt in gt_list:
        g_gauss = np.exp(-((xx - gt.cx) ** 2 + (yy - gt.cy) ** 2) / (2.0 * sigma_g ** 2)).astype(np.float32)
        better = g_gauss > q_map
        q_map[better] = g_gauss[better]
        cos_map[better] = math.cos(2.0 * gt.angle)
        sin_map[better] = math.sin(2.0 * gt.angle)
        w_map[better] = min(gt.width / max_width_px, 1.0)

    rgbd = np.concatenate([rgb, depth[None, :, :]], axis=0).astype(np.float32)
    targets = {
        "q": q_map[None, :, :],
        "cos": cos_map[None, :, :],
        "sin": sin_map[None, :, :],
        "width": w_map[None, :, :],
    }
    return rgbd, targets, gt_list


class RoboGraspSimDataset(Dataset):
    """Deterministic in-memory or on-the-fly RoboGraspSim dataset."""

    def __init__(
        self,
        num_samples: int = 800,
        img_size: int = 128,
        angle_mode: str = "canonical",
        degraded: bool = False,
        seed: int = 42,
        preload: bool = True,
    ):
        super().__init__()
        self.num_samples = num_samples
        self.img_size = img_size
        self.angle_mode = angle_mode
        self.degraded = degraded
        self.seed = seed
        self.preload = preload

        self._cache: List[Tuple[np.ndarray, Dict[str, np.ndarray], List[GraspRect]]] | None = None
        if preload:
            self._cache = []
            for idx in range(num_samples):
                rng = np.random.default_rng(self.seed + idx * 1009)
                self._cache.append(
                    generate_grasp_scene(
                        rng,
                        img_size=self.img_size,
                        angle_mode=self.angle_mode,
                        degraded=self.degraded,
                    )
                )

    def __len__(self) -> int:
        return self.num_samples

    def get_sample_with_gt(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], List[GraspRect]]:
        if self._cache is not None:
            rgbd, targets, gt_list = self._cache[idx]
        else:
            rng = np.random.default_rng(self.seed + idx * 1009)
            rgbd, targets, gt_list = generate_grasp_scene(
                rng,
                img_size=self.img_size,
                angle_mode=self.angle_mode,
                degraded=self.degraded,
            )
        x = torch.from_numpy(rgbd)
        y = {k: torch.from_numpy(v) for k, v in targets.items()}
        return x, y, gt_list

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x, y, _ = self.get_sample_with_gt(idx)
        return x, y
