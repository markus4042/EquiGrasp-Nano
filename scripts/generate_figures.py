"""Generate Publication-Quality GitHub Showcase Figures for EquiGrasp-Nano.

Reads:
  - assets/benchmark_results.json
  - assets/speed_results.json
  - assets/mujoco_sim_results.json
  - assets/checkpoints/*.pt

Produces:
  1. assets/fig1_benchmark_comparison.png  (Pareto Frontier + 4-Regime Grouped Bar Chart)
  2. assets/fig2_ablation_and_sim.png      (Controlled Ablation + 3D MuJoCo Physics Pick-and-Lift)
  3. assets/fig3_qualitative_showcase.png  (Visual Predictions + Uncertainty Maps + EquiGrasp vs GG-CNN)
"""

from __future__ import annotations

import copy
import json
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
from equigrasp_nano.models import EquiGraspNano, build_model

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)


def draw_grasp(ax, g: GraspRect, color: str, lw: float = 2.0, label: str | None = None) -> None:
    pts = g.corners()
    ax.plot([pts[0, 0], pts[1, 0]], [pts[0, 1], pts[1, 1]], color=color, lw=lw * 0.8, ls="--")
    ax.plot([pts[2, 0], pts[3, 0]], [pts[2, 1], pts[3, 1]], color=color, lw=lw * 0.8, ls="--")
    ax.plot([pts[1, 0], pts[2, 0]], [pts[1, 1], pts[2, 1]], color=color, lw=lw * 1.4, label=label)
    ax.plot([pts[3, 0], pts[0, 0]], [pts[3, 1], pts[0, 1]], color=color, lw=lw * 1.4)
    ax.scatter([g.cx], [g.cy], color=color, s=22, zorder=6)


def make_fig1(bench: dict, out_path: Path) -> None:
    models = bench["models"]
    order = ["equigrasp_nano", "plain_nano", "ggcnn", "mobilenetv3_grasp", "grconvnet"]
    labels = {
        "equigrasp_nano": "EquiGrasp-Nano\n(Ours, 48K)",
        "plain_nano": "PlainNano\n(w/o C4, 50K)",
        "ggcnn": "GG-CNN\n(RSS'18, 70K)",
        "mobilenetv3_grasp": "MobileNetV3\n(135K)",
        "grconvnet": "GR-ConvNet\n(IROS'20, 1.9M)",
    }
    short = {
        "equigrasp_nano": "EquiGrasp-Nano (Ours)",
        "plain_nano": "PlainNano (w/o C4)",
        "ggcnn": "GG-CNN (RSS'18)",
        "mobilenetv3_grasp": "MobileNetV3-Grasp",
        "grconvnet": "GR-ConvNet (IROS'20)",
    }
    colors = {
        "equigrasp_nano": "#0f9d58",
        "plain_nano": "#7c8798",
        "ggcnn": "#e67e22",
        "mobilenetv3_grasp": "#3498db",
        "grconvnet": "#9b59b6",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Pareto Frontier (Params vs Zero-Shot Full Rotation Accuracy)
    for m in order:
        p_k = models[m]["params"] / 1000.0
        acc = models[m]["metrics"]["test_rot_any"]["acc"]
        size = 260 if m == "equigrasp_nano" else 140
        marker = "*" if m == "equigrasp_nano" else "o"
        ax1.scatter(p_k, acc, s=size, color=colors[m], marker=marker, edgecolors="#111", linewidths=1.1, zorder=5)
        offset_y = 3.2 if m != "plain_nano" else -7.5
        offset_x = 1.06 if m != "grconvnet" else 0.55
        ax1.annotate(
            labels[m],
            (p_k, acc),
            xytext=(p_k * offset_x, acc + offset_y),
            fontsize=8.5,
            fontweight="bold" if m == "equigrasp_nano" else "normal",
            color="#0b5d33" if m == "equigrasp_nano" else "#222",
        )

    ax1.set_xscale("log")
    ax1.set_xlim(25, 3800)
    ax1.set_ylim(0, 108)
    ax1.set_xlabel("Trainable Parameters (Thousands, log scale)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Zero-Shot SO(2) Rotation Grasp Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. Accuracy vs. Parameter Efficiency Frontier", fontsize=11.5, fontweight="bold", pad=10)

    # Panel B: 4-Regime Grouped Bar Chart
    regimes = [
        ("val_id", "In-Distribution\n(Canonical)"),
        ("test_rot90", "Zero-Shot C4\n(90°/180°/270°)"),
        ("test_rot_any", "Zero-Shot SO(2)\n(Any Angle)"),
        ("test_degraded", "Harsh Degraded\n(Glare + Noise)"),
    ]
    x = np.arange(len(regimes))
    width = 0.155
    for idx, m in enumerate(order):
        vals = []
        for r_key, _ in regimes:
            if m == "equigrasp_nano" and r_key == "test_degraded":
                vals.append(models[m]["metrics"]["test_degraded_uq"]["acc"])
            else:
                vals.append(models[m]["metrics"][r_key]["acc"])
        bars = ax2.bar(
            x + (idx - 2) * width,
            vals,
            width=width * 0.92,
            label=short[m],
            color=colors[m],
            edgecolor="#222" if m == "equigrasp_nano" else "none",
            linewidth=0.9,
        )
        if m == "equigrasp_nano":
            for b in bars:
                h = b.get_height()
                ax2.text(
                    b.get_x() + b.get_width() / 2,
                    h + 1.4,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#0b5d33",
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels([r[1] for r in regimes], fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 124)
    ax2.set_ylabel("Grasp Success Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Generalization Across Unseen Rotations & Sensor Degradation", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", fontsize=8.3, frameon=True, ncol=3)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig2(bench: dict, mujoco_res: dict | None, out_path: Path) -> None:
    models = bench["models"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8), dpi=180)

    # Panel A: Controlled Ablation Study
    abl_keys = [
        ("equigrasp_nano", "EquiGrasp-Nano\n(Full + UQ)", "#0f9d58"),
        ("equigrasp_no_geofreq", "w/o GeoFreqStem\n(C4 only)", "#2ecc71"),
        ("plain_nano", "w/o C4 Equiv.\n(PlainNano)", "#7c8798"),
        ("ggcnn", "GG-CNN\n(Baseline)", "#e67e22"),
    ]
    x = np.arange(len(abl_keys))
    w = 0.26
    rot90_vals = [models[k]["metrics"]["test_rot90"]["acc"] for k, _, _ in abl_keys]
    rotany_vals = [models[k]["metrics"]["test_rot_any"]["acc"] for k, _, _ in abl_keys]
    degr_vals = [
        models[k]["metrics"]["test_degraded_uq"]["acc"] if k == "equigrasp_nano" else models[k]["metrics"]["test_degraded"]["acc"]
        for k, _, _ in abl_keys
    ]

    b1 = ax1.bar(x - w, rot90_vals, width=w * 0.92, label="Zero-Shot Rot90", color="#1b9e77")
    b2 = ax1.bar(x, rotany_vals, width=w * 0.92, label="Zero-Shot SO(2)", color="#386cb0")
    b3 = ax1.bar(x + w, degr_vals, width=w * 0.92, label="Harsh Degraded", color="#d95f02")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in abl_keys], fontsize=9.2, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Grasp Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. Controlled Component Ablation Study", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=8.8)

    # Panel B: 3D MuJoCo Virtual Robot Closed-Loop Pick-and-Lift Results
    if mujoco_res and mujoco_res.get("results"):
        res_map = mujoco_res["results"]
        sim_order = ["equigrasp_nano", "plain_nano", "ggcnn", "mobilenetv3_grasp", "grconvnet"]
        sim_order = [k for k in sim_order if k in res_map]
        sim_labels = [res_map[k]["label"].replace(" (", "\n(") for k in sim_order]
        sim_vals = [res_map[k]["success_rate_pct"] for k in sim_order]
        sim_colors = ["#0f9d58" if k == "equigrasp_nano" else "#5c768d" for k in sim_order]

        y_pos = np.arange(len(sim_order))
        bars = ax2.barh(y_pos, sim_vals, height=0.58, color=sim_colors, edgecolor="#222", linewidth=0.8)
        ax2.invert_yaxis()
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(sim_labels, fontsize=9.2, fontweight="bold")
        ax2.set_xlim(0, 112)
        ax2.set_xlabel("Physical Pick-and-Lift Success Rate (%)", fontsize=10.5, fontweight="bold")
        ax2.set_title(
            f"B. Closed-Loop 3D MuJoCo Robot Validation ({mujoco_res['episodes']} Episodes)",
            fontsize=11.5,
            fontweight="bold",
            pad=10,
        )
        for b, k in zip(bars, sim_order):
            val = b.get_width()
            wins = res_map[k]["successes"]
            eps = res_map[k]["episodes"]
            ax2.text(
                val + 1.8,
                b.get_y() + b.get_height() / 2,
                f"{val:.1f}% ({wins}/{eps})",
                va="center",
                fontsize=9.0,
                fontweight="bold" if k == "equigrasp_nano" else "normal",
            )
    else:
        ax2.text(0.5, 0.5, "Run scripts/sim_robot_eval.py\nfor 3D MuJoCo results", ha="center", va="center")
        ax2.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig3(out_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "assets" / "checkpoints"

    equi = build_model("equigrasp_nano", in_channels=4).to(device)
    equi.load_state_dict(torch.load(ckpt_dir / "equigrasp_nano.pt", map_location=device, weights_only=True))
    equi.eval().deploy()

    gg = build_model("ggcnn", in_channels=4).to(device)
    gg.load_state_dict(torch.load(ckpt_dir / "ggcnn.pt", map_location=device, weights_only=True))
    gg.eval()

    cases = [
        ("Unseen 90° Rotation", "rot90", False, 9001),
        ("Arbitrary SO(2) Rotation", "full_rot", False, 9007),
        ("Harsh Glare + Depth Noise", "full_rot", True, 9015),
    ]

    fig, axes = plt.subplots(len(cases), 4, figsize=(13.5, 9.6), dpi=165)
    col_titles = [
        "Input RGB + GT (Yellow)",
        "EquiGrasp-Nano Quality Q",
        "EquiGrasp-Nano Uncertainty σ",
        "EquiGrasp (Green) vs GG-CNN (Red)",
    ]
    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].set_title(title, fontsize=10.5, fontweight="bold", pad=8)

    for r_idx, (case_name, mode, degr, seed) in enumerate(cases):
        rng = np.random.default_rng(seed)
        rgbd, _, gt_list = generate_grasp_scene(rng, img_size=128, angle_mode=mode, degraded=degr)
        x = torch.from_numpy(rgbd).unsqueeze(0).to(device)
        with torch.no_grad():
            o_eq = equi(x)
            o_gg = gg(x)

        pred_eq = decode_top_grasp(
            o_eq["q"][0, 0].cpu().numpy(),
            o_eq["cos"][0, 0].cpu().numpy(),
            o_eq["sin"][0, 0].cpu().numpy(),
            o_eq["width"][0, 0].cpu().numpy(),
            o_eq["log_var"][0, 0].cpu().numpy(),
            risk_lambda=0.6,
        )
        pred_gg = decode_top_grasp(
            o_gg["q"][0, 0].cpu().numpy(),
            o_gg["cos"][0, 0].cpu().numpy(),
            o_gg["sin"][0, 0].cpu().numpy(),
            o_gg["width"][0, 0].cpu().numpy(),
            risk_lambda=0.0,
        )
        ok_eq, iou_eq, _ = evaluate_grasp_success(pred_eq, gt_list)
        ok_gg, iou_gg, _ = evaluate_grasp_success(pred_gg, gt_list)

        rgb = np.transpose(rgbd[:3], (1, 2, 0))
        q_map = o_eq["q"][0, 0].cpu().numpy()
        sigma_map = np.exp(0.5 * o_eq["log_var"][0, 0].cpu().numpy())

        axes[r_idx, 0].imshow(rgb)
        for gt in gt_list:
            draw_grasp(axes[r_idx, 0], gt, color="#ffdd44", lw=1.4)
        axes[r_idx, 0].set_ylabel(case_name, fontsize=10.0, fontweight="bold")

        axes[r_idx, 1].imshow(q_map, cmap="inferno", vmin=0, vmax=1)
        axes[r_idx, 2].imshow(sigma_map, cmap="magma")

        axes[r_idx, 3].imshow(rgb)
        draw_grasp(axes[r_idx, 3], pred_gg, color="#ff3b30", lw=1.8)
        draw_grasp(axes[r_idx, 3], pred_eq, color="#00ff88", lw=2.2)
        axes[r_idx, 3].set_xlabel(
            f"EquiGrasp: {'PASS' if ok_eq else 'FAIL'} (IoU={iou_eq:.2f})\n"
            f"GG-CNN: {'PASS' if ok_gg else 'FAIL'} (IoU={iou_gg:.2f})",
            fontsize=8.6,
            fontweight="bold",
        )

        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    assets = ROOT / "assets"
    with open(assets / "benchmark_results.json", "r", encoding="utf-8") as f:
        bench = json.load(f)

    mujoco_path = assets / "mujoco_sim_results.json"
    mujoco_res = None
    if mujoco_path.exists():
        with open(mujoco_path, "r", encoding="utf-8") as f:
            mujoco_res = json.load(f)

    make_fig1(bench, assets / "fig1_benchmark_comparison.png")
    make_fig2(bench, mujoco_res, assets / "fig2_ablation_and_sim.png")
    make_fig3(assets / "fig3_qualitative_showcase.png")


if __name__ == "__main__":
    main()
