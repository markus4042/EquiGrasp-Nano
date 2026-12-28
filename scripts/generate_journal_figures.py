"""Generate Journal-Grade Figures for Academic Paper & GitHub Showcase:

  - assets/fig4_rotation_and_uq.png:
      Panel A: 0 deg to 90 deg (step 5 deg) Continuous Rotation Robustness Curve
               (EquiGrasp-Nano vs EquivGrasp-Std, TF-Grasp, MobileNetV3, GR-ConvNet, PlainNano)
      Panel B: Heteroscedastic Uncertainty Risk-Coverage Curve & Spearman Calibration
  - assets/fig5_clutter_and_multiseed.png:
      Panel A: 3-Seed Mean ± Std Benchmark (Zero-Shot SO(2) & Harsh Degraded) with Error Bars
      Panel B: MuJoCo 3D Cluttered Multi-Object + Sensor-Noise Physical Pick-and-Lift Rates
"""

from __future__ import annotations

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


def make_fig4(journal: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 4.9), dpi=180)

    # Panel A: 0..90 deg continuous rotation curve
    angles = journal["rotation_curve"]["angles_deg"]
    curves = journal["rotation_curve"]["curves"]
    style = {
        "equigrasp_nano": ("EquiGrasp-Nano (Ours, 48K)", "#0f9d58", "-", "o", 2.6),
        "equiv_grasp_std": ("EquivGrasp-Std (C4 Base, 184K)", "#16a085", "--", "s", 1.9),
        "tf_grasp": ("TF-Grasp (ICRA'22, 305K)", "#e74c3c", "-.", "^", 1.9),
        "mobilenetv3_grasp": ("MobileNetV3-Grasp (135K)", "#3498db", ":", "D", 1.8),
        "grconvnet": ("GR-ConvNet (IROS'20, 1.9M)", "#9b59b6", "--", "v", 1.8),
        "plain_nano": ("PlainNano (w/o C4, 50K)", "#7c8798", ":", "x", 1.7),
    }

    # Shade training canonical region [0, 30 deg]
    ax1.axvspan(0, 30, color="#0f9d58", alpha=0.07, label="Training Range (0°–30°)")
    for key, (lbl, col, ls, mk, lw) in style.items():
        if key not in curves:
            continue
        ax1.plot(
            angles,
            curves[key],
            label=lbl,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=4.5 if key == "equigrasp_nano" else 3.5,
            linewidth=lw,
        )

    ax1.set_xlim(0, 90)
    ax1.set_xticks(range(0, 95, 15))
    ax1.set_ylim(20, 106)
    ax1.set_xlabel("Object Rotation Angle θ (degrees)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Grasp Success Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. Continuous Rotation Robustness (0°–90°, Step 5°)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True, ncol=2)

    # Panel B: Uncertainty Risk-Coverage Curve (EquiGrasp-Nano on Harsh Degraded)
    uq = journal["models"]["equigrasp_nano"]["uq_calibration"]
    rc = uq["risk_coverage"]
    covs = [r["coverage"] * 100.0 for r in rc]
    accs = [r["acc_pct"] for r in rc]
    ious = [r["mean_iou"] * 100.0 for r in rc]

    l1 = ax2.plot(covs, accs, color="#0f9d58", marker="o", lw=2.4, label="Selective Grasp Accuracy (%)")
    ax2.set_xlabel("Coverage (% Retained Lowest-Uncertainty Predictions)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Grasp Accuracy (%)", fontsize=10.5, fontweight="bold", color="#0f9d58")
    ax2.tick_params(axis="y", labelcolor="#0f9d58")
    ax2.invert_xaxis()
    ax2.set_ylim(min(accs) - 3.0, 101.5)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l2 = ax2_r.plot(covs, ious, color="#2980b9", marker="s", ls="--", lw=2.2, label="Mean Rotated IoU (×100)")
    ax2_r.set_ylabel("Mean Rotated IoU (%)", fontsize=10.5, fontweight="bold", color="#2980b9")
    ax2_r.tick_params(axis="y", labelcolor="#2980b9")
    ax2_r.grid(False)

    rho = uq["spearman_sigma_vs_err"]
    pval = uq["p_value"]
    ax2.set_title(
        f"B. UQ Risk-Coverage Calibration (Spearman ρ={rho:.3f}, p={pval:.1e})",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8.8, frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig5(journal: dict, clutter: dict | None, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.0), dpi=180)

    # Panel A: 3-Seed Mean ± Std across all 7 major models
    order = [
        ("equigrasp_nano", "EquiGrasp\nNano (48K)"),
        ("equiv_grasp_std", "EquivGrasp\nStd (184K)"),
        ("tf_grasp", "TF-Grasp\n(305K)"),
        ("plain_nano", "PlainNano\n(50K)"),
        ("mobilenetv3_grasp", "MobileNetV3\n(135K)"),
        ("grconvnet", "GR-ConvNet\n(1.9M)"),
        ("ggcnn", "GG-CNN\n(70K)"),
    ]
    models = journal["models"]
    order = [(k, lbl) for k, lbl in order if k in models]

    x = np.arange(len(order))
    w = 0.36
    so2_m = [models[k]["stats"]["test_rot_any"]["mean"] for k, _ in order]
    so2_s = [models[k]["stats"]["test_rot_any"]["std"] for k, _ in order]
    deg_m = [models[k]["stats"]["test_degraded"]["mean"] for k, _ in order]
    deg_s = [models[k]["stats"]["test_degraded"]["std"] for k, _ in order]

    ax1.bar(x - w / 2, so2_m, width=w * 0.92, yerr=so2_s, capsize=3.5, label="Zero-Shot SO(2)", color="#1b9e77", edgecolor="#222", lw=0.7)
    ax1.bar(x + w / 2, deg_m, width=w * 0.92, yerr=deg_s, capsize=3.5, label="Harsh Degraded", color="#d95f02", edgecolor="#222", lw=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=8.4, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Grasp Accuracy (% | 3-Seed Mean ± Std)", fontsize=10.0, fontweight="bold")
    ax1.set_title("A. Multi-Seed Benchmark vs. Modern SOTA Baselines", fontsize=11.2, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=8.8)

    # Panel B: MuJoCo 3D Cluttered Multi-Object + Sensor-Noise Stress Test
    if clutter and clutter.get("results"):
        res = clutter["results"]
        c_order = [k for k, _ in order if k in res]
        c_labels = [res[k]["label"].replace(" (", "\n(") for k in c_order]
        c_vals = [res[k]["success_rate_pct"] for k in c_order]
        c_cols = ["#0f9d58" if k == "equigrasp_nano" else "#5c768d" for k in c_order]

        y = np.arange(len(c_order))
        bars = ax2.barh(y, c_vals, height=0.58, color=c_cols, edgecolor="#222", lw=0.8)
        ax2.invert_yaxis()
        ax2.set_yticks(y)
        ax2.set_yticklabels(c_labels, fontsize=8.8, fontweight="bold")
        ax2.set_xlim(0, 114)
        ax2.set_xlabel("Physical Pick-and-Lift Success Rate (%)", fontsize=10.0, fontweight="bold")
        ax2.set_title(
            f"B. MuJoCo 3D Cluttered + Noisy Stress Test ({clutter['episodes']} Episodes)",
            fontsize=11.2,
            fontweight="bold",
            pad=10,
        )
        for b, k in zip(bars, c_order):
            val = b.get_width()
            w_cnt = res[k]["successes"]
            eps = res[k]["episodes"]
            ax2.text(
                val + 1.5,
                b.get_y() + b.get_height() / 2,
                f"{val:.1f}% ({w_cnt}/{eps})",
                va="center",
                fontsize=8.6,
                fontweight="bold" if k == "equigrasp_nano" else "normal",
            )
    else:
        ax2.text(0.5, 0.5, "Run scripts/sim_clutter_eval.py", ha="center", va="center")
        ax2.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    assets = ROOT / "assets"
    with open(assets / "journal_experiments.json", "r", encoding="utf-8") as f:
        journal = json.load(f)
    clutter_path = assets / "mujoco_clutter_results.json"
    clutter = json.load(open(clutter_path, "r", encoding="utf-8")) if clutter_path.exists() else None

    make_fig4(journal, assets / "fig4_rotation_and_uq.png")
    make_fig5(journal, clutter, assets / "fig5_clutter_and_multiseed.png")


if __name__ == "__main__":
    main()
