"""Generate Real-World Cornell Grasping Dataset 5-Fold IW & OW Benchmark Figure."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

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


def main() -> None:
    assets = ROOT / "assets"
    with open(assets / "cornell_real_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    order = [
        ("equigrasp_nano", "EquiGrasp\nNano (48K)", "#0f9d58"),
        ("equigrasp_no_geofreq", "w/o GeoFreq\n(47K)", "#2ecc71"),
        ("equiv_grasp_std", "EquivGrasp\nStd (184K)", "#16a085"),
        ("tf_grasp", "TF-Grasp\n(305K)", "#e74c3c"),
        ("mobilenetv3_grasp", "MobileNetV3\n(135K)", "#3498db"),
        ("grconvnet", "GR-ConvNet\n(1.9M)", "#9b59b6"),
        ("ggcnn", "GG-CNN\n(70K)", "#e67e22"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.0), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: 5-Fold IW & OW Grouped Bar Chart with Error Bars
    x = np.arange(len(order))
    w = 0.36
    iw_m = [data["iw"][k]["mean_acc"] for k, _, _ in order]
    iw_s = [data["iw"][k]["std_acc"] for k, _, _ in order]
    ow_m = [data["ow"][k]["mean_acc"] for k, _, _ in order]
    ow_s = [data["ow"][k]["std_acc"] for k, _, _ in order]

    ax1.bar(x - w / 2, iw_m, width=w * 0.92, yerr=iw_s, capsize=3.5, label="5-Fold Image-Wise (IW)", color="#1b9e77", edgecolor="#222", lw=0.7)
    ax1.bar(x + w / 2, ow_m, width=w * 0.92, yerr=ow_s, capsize=3.5, label="5-Fold Object-Wise (OW)", color="#386cb0", edgecolor="#222", lw=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in order], fontsize=8.5, fontweight="bold")
    ax1.set_ylim(55, 102)
    ax1.set_ylabel("Real-World Grasp Accuracy (% | 5-Fold Mean ± Std)", fontsize=10.0, fontweight="bold")
    ax1.set_title("A. Official Cornell Grasping Dataset (885 Real RGB-D Scenes)", fontsize=11.2, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", fontsize=8.8, frameon=True)

    # Panel B: Real Cornell IW Accuracy vs. Trainable Parameters (log scale)
    for k, lbl, col in order:
        if k == "equigrasp_no_geofreq":
            continue
        p_k = data["iw"][k]["params"] / 1000.0
        acc = data["iw"][k]["mean_acc"]
        is_ours = k == "equigrasp_nano"
        ax2.scatter(
            p_k,
            acc,
            s=280 if is_ours else 140,
            marker="*" if is_ours else "o",
            color=col,
            edgecolors="#111",
            linewidths=1.1,
            zorder=5,
        )
        dx, dy = (1.08, 1.0) if k != "grconvnet" else (0.48, 1.3)
        if k == "equigrasp_nano":
            dx, dy = 0.72, 1.8
        elif k == "equiv_grasp_std":
            dy = -2.8
        ax2.annotate(
            lbl.replace("\n", " "),
            (p_k, acc),
            xytext=(p_k * dx, acc + dy),
            fontsize=8.3,
            fontweight="bold" if is_ours else "normal",
            color="#0b5d33" if is_ours else "#222",
        )

    ax2.set_xscale("log")
    ax2.set_xlim(30, 3800)
    ax2.set_ylim(70, 97)
    ax2.set_xlabel("Trainable Parameters (Thousands, log scale)", fontsize=10.0, fontweight="bold")
    ax2.set_ylabel("Cornell 5-Fold IW Accuracy (%)", fontsize=10.0, fontweight="bold")
    ax2.set_title("B. Real-World Accuracy vs. Parameter Efficiency", fontsize=11.2, fontweight="bold", pad=10)

    plt.tight_layout()
    out_path = assets / "fig7_cornell_benchmark.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
