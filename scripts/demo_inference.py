"""Quick Inference & Visualization Demo for EquiGrasp-Nano.

Loads the trained EquiGrasp-Nano checkpoint (switches to lossless `.deploy()` mode),
runs inference on a synthetic RGB-D tabletop scene, and visualizes:
  - Input RGB & Depth
  - Predicted Grasp Quality Q(x, y) & Orientation Angle theta(x, y)
  - Predicted Heteroscedastic Uncertainty sigma(x, y)
  - Top-1 Safe Grasp Rectangle overlay
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch

from equigrasp_nano.data.sim_grasp import generate_grasp_scene
from equigrasp_nano.metrics import GraspRect, decode_top_grasp, evaluate_grasp_success
from equigrasp_nano.models import build_model


def draw_grasp(ax, grasp: GraspRect, color: str = "#00ff88", lw: float = 2.2, label: str = "") -> None:
    pts = grasp.corners()
    # Jaw sides (edges 1-2 and 3-0) in bold, opening edges dashed
    ax.plot([pts[0, 0], pts[1, 0]], [pts[0, 1], pts[1, 1]], color=color, lw=lw * 0.8, ls="--")
    ax.plot([pts[2, 0], pts[3, 0]], [pts[2, 1], pts[3, 1]], color=color, lw=lw * 0.8, ls="--")
    ax.plot([pts[1, 0], pts[2, 0]], [pts[1, 1], pts[2, 1]], color=color, lw=lw * 1.4, label=label)
    ax.plot([pts[3, 0], pts[0, 0]], [pts[3, 1], pts[0, 1]], color=color, lw=lw * 1.4)
    ax.scatter([grasp.cx], [grasp.cy], color=color, s=28, zorder=5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(ROOT / "assets" / "checkpoints" / "equigrasp_nano.pt"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--degraded", action="store_true")
    parser.add_argument("--out", type=str, default=str(ROOT / "assets" / "demo_prediction.png"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("equigrasp_nano", in_channels=4).to(device)
    if Path(args.ckpt).exists():
        model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    model.eval().deploy()

    rng = np.random.default_rng(args.seed)
    rgbd, _, gt_list = generate_grasp_scene(rng, img_size=128, angle_mode="full_rot", degraded=args.degraded)
    x = torch.from_numpy(rgbd).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(x)

    q = out["q"][0, 0].cpu().numpy()
    c = out["cos"][0, 0].cpu().numpy()
    s = out["sin"][0, 0].cpu().numpy()
    w = out["width"][0, 0].cpu().numpy()
    lv = out["log_var"][0, 0].cpu().numpy()
    sigma = np.exp(0.5 * lv)

    pred = decode_top_grasp(q, c, s, w, lv, risk_lambda=0.6)
    ok, iou, ang = evaluate_grasp_success(pred, gt_list)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), dpi=160)
    rgb = np.transpose(rgbd[:3], (1, 2, 0))
    axes[0].imshow(rgb)
    for gt in gt_list:
        draw_grasp(axes[0], gt, color="#ffdd44", lw=1.4)
    draw_grasp(axes[0], pred, color="#00ff88" if ok else "#ff4455", lw=2.2)
    axes[0].set_title(f"RGB + Grasp ({'PASS' if ok else 'FAIL'} | IoU={iou:.2f})")

    axes[1].imshow(rgbd[3], cmap="viridis")
    axes[1].set_title("Depth Input")

    axes[2].imshow(q, cmap="inferno", vmin=0, vmax=1)
    axes[2].set_title("Predicted Quality Q(x,y)")

    axes[3].imshow(sigma, cmap="magma")
    axes[3].set_title("Uncertainty Map σ(x,y)")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved demo visualization to {args.out} | Success={ok}, IoU={iou:.3f}, AngErr={ang:.1f} deg")


if __name__ == "__main__":
    main()
