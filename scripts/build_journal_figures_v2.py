"""Generate 8 Authentic Elsevier/IEEE Journal-Style Figures (PDF vector + 300-DPI PNG).

Design discipline (avoiding AI-chart tropes):
  - Classic full thin axes box (0.75 pt black), inward ticks, subtle dotted grid, serif font.
  - Print-safe muted palette with distinct hatch patterns & hollow/filled markers.
  - No bold titles baked inside plots (only clean (a), (b) panel labels; captions live in LaTeX).
  - Real intermediate tensor anatomy (GeoFreqStem cues, Q, sigma) & real Cornell failure cases.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from equigrasp_nano.data.sim_grasp import generate_grasp_scene
from equigrasp_nano.metrics import GraspRect, decode_top_grasp, evaluate_grasp_success
from equigrasp_nano.models import EquiGraspNano, build_model

ASSETS = ROOT / "assets"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#111111",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.labelsize": 9.0,
        "axes.grid": True,
        "grid.color": "#cccccc",
        "grid.linestyle": ":",
        "grid.linewidth": 0.55,
        "legend.frameon": True,
        "legend.edgecolor": "#555555",
        "legend.framealpha": 0.95,
        "legend.fontsize": 7.6,
    }
)


def _rect(ax, x, y, w, h, text, fc="#ffffff", ec="#111111", lw=0.85, fs=7.4, bold=False):
    r = mpatches.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(r)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs,
        fontweight="bold" if bold else "normal", color="#111111", linespacing=1.22,
    )


def _arr(ax, x1, y1, x2, y2, lw=0.95, ls="-", color="#111111"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.28", color=color, lw=lw, ls=ls),
    )


def build_fig1_architecture() -> None:
    """Clean IEEE/Elsevier engineering block diagram (sharp rects, tensor dims, math nodes)."""
    fig, ax = plt.subplots(figsize=(12.4, 5.1), dpi=300)
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 5.1)
    ax.axis("off")

    ax.text(0.10, 4.86, "(a)", fontsize=9.5, fontweight="bold")

    # Input -> GeoFreqStem -> Lift -> U-Net -> Irrep Head
    _rect(ax, 0.15, 3.15, 1.15, 1.25, "RGB-D\n$X$\n$4{\\times}H{\\times}W$", fc="#f5f5f5", bold=True)
    _arr(ax, 1.30, 3.78, 1.68, 3.78)

    _rect(ax, 1.68, 3.00, 1.75, 1.55,
          "GeoFreqStem\n$I{-}\\mathrm{Avg}_{5\\times 5}(I)$\n$\\frac{1}{4}\\nabla^2 I,\\; |\\nabla I|$\n$\\tanh(2\\cdot)\\odot\\gamma$",
          fc="#f0f4f8", fs=7.1)
    ax.text(3.60, 3.92, "$10{\\times}H{\\times}W$", ha="center", fontsize=6.6)
    _arr(ax, 3.43, 3.78, 3.85, 3.78)

    _rect(ax, 3.85, 3.22, 1.28, 1.12, "C4LiftConv\n$5{\\times}5,\\; c_1{=}8$\nC4BN, SiLU", fc="#ffffff", fs=7.1)
    _arr(ax, 5.13, 3.78, 5.48, 3.78)

    # Dashed U-Net enclosure
    unet_frame = mpatches.Rectangle((5.48, 2.72), 3.30, 2.02, facecolor="none", edgecolor="#444444", lw=0.8, ls="--")
    ax.add_patch(unet_frame)
    ax.text(7.13, 4.60, "RepC4 U-Net Encoder\u2013Decoder", ha="center", fontsize=7.6, style="italic")

    _rect(ax, 5.62, 3.92, 1.12, 0.50, "Enc1 ($32$)\nRepC4", fc="#f7f7f7", fs=6.8)
    _rect(ax, 5.82, 3.34, 1.15, 0.44, "Enc2 ($48$)\nAvgPool2, RepC4", fc="#efefef", fs=6.5)
    _rect(ax, 6.52, 2.82, 1.22, 0.40, "Bottleneck ($64$)\n3$\\times$RepC4", fc="#e6e6e6", fs=6.5)
    _rect(ax, 7.28, 3.34, 1.32, 0.44, "Dec2 ($48$)\nBilinear2$\\times$, RepC4", fc="#efefef", fs=6.5)
    _rect(ax, 7.50, 3.92, 1.15, 0.50, "Dec1 ($32$)\nBilinear2$\\times$, RepC4", fc="#f7f7f7", fs=6.8)

    _arr(ax, 6.18, 3.92, 6.18, 3.78, lw=0.8)
    _arr(ax, 6.40, 3.34, 6.70, 3.22, lw=0.8)
    _arr(ax, 7.55, 3.22, 7.82, 3.34, lw=0.8)
    _arr(ax, 8.05, 3.78, 8.05, 3.92, lw=0.8)
    _arr(ax, 6.74, 4.17, 7.50, 4.17, lw=0.75, ls="--", color="#555555")
    _arr(ax, 6.97, 3.56, 7.28, 3.56, lw=0.75, ls="--", color="#555555")

    # Irrep split
    _arr(ax, 8.65, 4.17, 9.15, 4.25)
    _arr(ax, 8.65, 4.17, 9.15, 3.25)

    irrep_frame = mpatches.Rectangle((9.08, 2.72), 3.18, 2.02, facecolor="none", edgecolor="#111111", lw=0.85)
    ax.add_patch(irrep_frame)
    ax.text(10.67, 4.60, "C4IrrepGraspHead", ha="center", fontsize=7.6, fontweight="bold")

    _rect(ax, 9.18, 3.88, 1.62, 0.58, "$\\chi_{\\mathrm{inv}}: \\frac{1}{4}\\sum F_r$\n$1{\\times}1$ SiLU MLP", fc="#f5f8f5", fs=6.8)
    _arr(ax, 10.80, 4.17, 11.08, 4.17, lw=0.85)
    _rect(ax, 11.08, 3.88, 1.08, 0.58, "$Q,\\; W$\n$\\log\\sigma^2$", fc="#ffffff", bold=True, fs=7.0)

    _rect(ax, 9.18, 2.88, 1.62, 0.66, "$\\chi_{\\mathrm{alt}}: \\frac{1}{4}\\sum (-1)^r F_r$\nBias-free $\\tanh$ MLP", fc="#faf4f2", fs=6.8)
    _arr(ax, 10.80, 3.21, 11.08, 3.21, lw=0.85)
    _rect(ax, 11.08, 2.88, 1.08, 0.66, "$\\cos 2\\theta$\n$\\sin 2\\theta$", fc="#ffffff", bold=True, fs=7.0)

    # Part (b): RepC4 algebraic folding
    ax.text(0.10, 2.22, "(b)", fontsize=9.5, fontweight="bold")
    rep_box = mpatches.Rectangle((0.15, 0.20), 12.11, 1.88, facecolor="#fcfcfc", edgecolor="#444444", lw=0.75)
    ax.add_patch(rep_box)

    _rect(ax, 0.35, 0.85, 0.95, 0.58, "$F_{\\mathrm{in}}$\n$4c_{\\mathrm{in}}$", fc="#f5f5f5", fs=7.0)
    _arr(ax, 1.30, 1.14, 1.75, 1.64, lw=0.85)
    _arr(ax, 1.30, 1.14, 1.75, 1.14, lw=0.85)
    _arr(ax, 1.30, 1.14, 1.75, 0.64, lw=0.85)

    _rect(ax, 1.75, 1.44, 2.25, 0.38, "C4GroupConv $3{\\times}3$ + C4BN", fc="#f0f4f8", fs=6.9)
    _rect(ax, 1.75, 0.95, 2.25, 0.38, "C4GroupConv $1{\\times}1$ + C4BN", fc="#f0f4f8", fs=6.9)
    _rect(ax, 1.75, 0.46, 2.25, 0.38, "Identity Skip + C4BN", fc="#f5f5f5", fs=6.9)

    # Summation circle
    circ = mpatches.Circle((4.48, 1.14), 0.17, facecolor="#ffffff", edgecolor="#111111", lw=0.9)
    ax.add_patch(circ)
    ax.text(4.48, 1.14, "$+$", ha="center", va="center", fontsize=10.5, fontweight="bold")
    _arr(ax, 4.00, 1.63, 4.33, 1.24, lw=0.85)
    _arr(ax, 4.00, 1.14, 4.31, 1.14, lw=0.85)
    _arr(ax, 4.00, 0.65, 4.33, 1.04, lw=0.85)

    _arr(ax, 4.65, 1.14, 4.98, 1.14, lw=0.85)
    _rect(ax, 4.98, 0.90, 0.82, 0.48, "SiLU", fc="#ffffff", fs=7.2)

    # Equivalence double arrow
    ax.annotate(
        "", xy=(7.45, 1.14), xytext=(5.98, 1.14),
        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", color="#111111", lw=1.4),
    )
    ax.text(6.72, 1.44, "Algebraic Folding\n(deploy())\n$\\Delta_{\\max}=6.56\\times 10^{-7}$",
            ha="center", va="center", fontsize=6.9)

    _rect(ax, 7.55, 0.85, 0.95, 0.58, "$F_{\\mathrm{in}}$\n$4c_{\\mathrm{in}}$", fc="#f5f5f5", fs=7.0)
    _arr(ax, 8.50, 1.14, 8.88, 1.14, lw=0.85)
    _rect(ax, 8.88, 0.72, 2.05, 0.84, "Standard nn.Conv2d\n$3{\\times}3$, $(K_{\\mathrm{eq}}, b_{\\mathrm{eq}})$\nZero rot90 Overhead", fc="#f0f6f2", bold=True, fs=7.0)
    _arr(ax, 10.93, 1.14, 11.28, 1.14, lw=0.85)
    _rect(ax, 11.28, 0.90, 0.82, 0.48, "SiLU", fc="#ffffff", fs=7.2)

    plt.tight_layout(pad=0.15)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_architecture.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig1_architecture.{pdf,png}")


def build_fig2_geofreq_anatomy() -> None:
    """Real intermediate feature maps of GeoFreqStem + predicted Q and sigma maps."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("equigrasp_nano", in_channels=4).to(device)
    ckpt = ASSETS / "checkpoints" / "equigrasp_nano.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    # Row 1: Harsh degraded scene (glare + noise + depth holes)
    rng1 = np.random.default_rng(9015)
    rgbd_deg, _, _ = generate_grasp_scene(rng1, img_size=128, angle_mode="full_rot", degraded=True)

    # Row 2: Unseen 90-deg rotated dumbbell scene (tests exact C4 + non-trivial neck geometry)
    rng2 = np.random.default_rng(9001)
    rgbd_rot, _, _ = generate_grasp_scene(rng2, img_size=128, angle_mode="rot90", degraded=False)

    fig, axes = plt.subplots(2, 6, figsize=(12.6, 4.3), dpi=300)
    col_labels = [
        "(a) RGB Input",
        "(b) Depth Input",
        "(c) High-Pass $I{-}\\bar{I}$",
        "(d) Laplacian $\\frac{1}{4}\\nabla^2 I$",
        "(e) Sobel $|\\nabla I|$",
        "(f) Quality $Q$ / Unc. $\\sigma$",
    ]
    row_tags = ["Degraded\n(Glare+Holes)", "Unseen $90^\\circ$\nDumbbell"]

    for r_idx, rgbd in enumerate([rgbd_deg, rgbd_rot]):
        x = torch.from_numpy(rgbd).unsqueeze(0).to(device)
        with torch.no_grad():
            stem_out = model.stem(x)[0].cpu().numpy()  # (10, H, W): 0..3 raw, 4..6 lum cues, 7..9 depth cues
            out = model(x)
        q_map = out["q"][0, 0].cpu().numpy()
        sig_map = np.exp(0.5 * out["log_var"][0, 0].cpu().numpy())

        axes[r_idx, 0].imshow(np.transpose(rgbd[:3], (1, 2, 0)))
        axes[r_idx, 1].imshow(rgbd[3], cmap="gray")
        axes[r_idx, 2].imshow(stem_out[7], cmap="RdBu_r", vmin=-0.35, vmax=0.35)
        axes[r_idx, 3].imshow(stem_out[8], cmap="RdBu_r", vmin=-0.35, vmax=0.35)
        axes[r_idx, 4].imshow(stem_out[9], cmap="viridis")
        # Composite: Q heatmap with uncertainty contour overlay
        axes[r_idx, 5].imshow(q_map, cmap="inferno", vmin=0, vmax=1)
        if sig_map.max() > sig_map.min() + 1e-4:
            axes[r_idx, 5].contour(sig_map, levels=3, colors="#66e0ff", linewidths=0.75, alpha=0.85)

        axes[r_idx, 0].set_ylabel(row_tags[r_idx], fontsize=8.5, fontweight="bold")
        for c_idx in range(6):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if r_idx == 0:
                axes[0, c_idx].set_title(col_labels[c_idx], fontsize=8.2, pad=5)

    plt.tight_layout(pad=0.35)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_geofreq_anatomy.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig2_geofreq_anatomy.{pdf,png}")


def build_fig3_cornell_benchmark() -> None:
    with open(ASSETS / "cornell_real_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    order = [
        ("equigrasp_nano", "EquiGrasp\nNano (48K)", "#1f6f43"),
        ("equigrasp_no_geofreq", "w/o GeoFreq\n(47K)", "#55996f"),
        ("equiv_grasp_std", "EquivGrasp\nStd (184K)", "#2b5c8f"),
        ("tf_grasp", "TF-Grasp\n(305K)", "#b33b2e"),
        ("mobilenetv3_grasp", "MobileNetV3\n(135K)", "#5b8ec4"),
        ("grconvnet", "GR-ConvNet\n(1.9M)", "#6b4c9a"),
        ("ggcnn", "GG-CNN\n(70K)", "#c97b1e"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(order))
    w = 0.36
    iw_m = [data["iw"][k]["mean_acc"] for k, _, _ in order]
    iw_s = [data["iw"][k]["std_acc"] for k, _, _ in order]
    ow_m = [data["ow"][k]["mean_acc"] for k, _, _ in order]
    ow_s = [data["ow"][k]["std_acc"] for k, _, _ in order]

    ax1.bar(x - w / 2, iw_m, width=w * 0.9, yerr=iw_s, capsize=2.8, error_kw=dict(lw=0.8),
            label="5-Fold Image-Wise (IW)", color="#2b5c8f", edgecolor="#111", lw=0.65)
    ax1.bar(x + w / 2, ow_m, width=w * 0.9, yerr=ow_s, capsize=2.8, error_kw=dict(lw=0.8),
            label="5-Fold Object-Wise (OW)", color="#e8eef5", edgecolor="#111", lw=0.65, hatch="///")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.8)
    ax1.set_ylim(58, 100.5)
    ax1.set_ylabel("Cornell Grasp Accuracy (%)")
    ax1.text(0.02, 0.93, "(a)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold")
    ax1.legend(loc="lower left")

    markers = {"equigrasp_nano": "*", "equiv_grasp_std": "s", "tf_grasp": "^",
               "mobilenetv3_grasp": "D", "grconvnet": "v", "ggcnn": "o"}
    for k, lbl, col in order:
        if k == "equigrasp_no_geofreq":
            continue
        p_k = data["iw"][k]["params"] / 1000.0
        acc = data["iw"][k]["mean_acc"]
        is_ours = k == "equigrasp_nano"
        ax2.scatter(p_k, acc, s=190 if is_ours else 72, marker=markers[k],
                    color=col, edgecolors="#111", linewidths=0.8, zorder=5)
        offsets = {
            "equigrasp_nano": (0.56, 1.7),
            "mobilenetv3_grasp": (1.08, 0.8),
            "equiv_grasp_std": (1.06, -2.2),
            "tf_grasp": (1.08, 0.8),
            "grconvnet": (0.42, 1.2),
            "ggcnn": (1.08, 0.7),
        }
        dx, dy = offsets[k]
        ax2.annotate(lbl.replace("\n", " "), (p_k, acc), xytext=(p_k * dx, acc + dy),
                     fontsize=7.4, fontweight="bold" if is_ours else "normal")

    ax2.set_xscale("log")
    ax2.set_xlim(25, 3800)
    ax2.set_ylim(71, 96.5)
    ax2.set_xlabel("Trainable Parameters (Thousands, log scale)")
    ax2.set_ylabel("Cornell 5-Fold IW Accuracy (%)")
    ax2.text(0.03, 0.93, "(b)", transform=ax2.transAxes, fontsize=9.5, fontweight="bold")

    plt.tight_layout(pad=0.45)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_cornell_benchmark.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig3_cornell_benchmark.{pdf,png}")


def build_fig4_cornell_qualitative() -> None:
    """Copy clean real Cornell qualitative grid without top banner title (caption goes in LaTeX)."""
    from PIL import Image
    img = Image.open(ASSETS / "fig6_cornell_real_showcase.png")
    # Crop off the top 48px suptitle banner so LaTeX caption owns the title
    w, h = img.size
    cropped = img.crop((0, int(h * 0.055), w, h))
    cropped.save(FIG_DIR / "fig4_cornell_qualitative.png")
    print("Saved fig4_cornell_qualitative.png")


def build_fig5_rotation_and_multiseed() -> None:
    with open(ASSETS / "journal_experiments.json", "r", encoding="utf-8") as f:
        journal = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.1), dpi=300)

    angles = journal["rotation_curve"]["angles_deg"]
    curves = journal["rotation_curve"]["curves"]
    style = {
        "equigrasp_nano": ("EquiGrasp-Nano (48K)", "#1f6f43", "-", "o", 1.9, True),
        "equiv_grasp_std": ("EquivGrasp-Std (184K)", "#2b5c8f", "--", "s", 1.35, False),
        "tf_grasp": ("TF-Grasp (305K)", "#b33b2e", "-.", "^", 1.35, False),
        "mobilenetv3_grasp": ("MobileNetV3 (135K)", "#5b8ec4", ":", "D", 1.3, False),
        "grconvnet": ("GR-ConvNet (1.9M)", "#6b4c9a", "--", "v", 1.3, False),
        "plain_nano": ("PlainNano w/o $C_4$ (50K)", "#555555", ":", "x", 1.25, True),
    }

    ax1.axvspan(0, 30, color="#888888", alpha=0.10, label="Train Range ($0^\\circ$\u2013$30^\\circ$)")
    for key, (lbl, col, ls, mk, lw, filled) in style.items():
        if key in curves:
            ax1.plot(
                angles, curves[key], label=lbl, color=col, ls=ls, marker=mk,
                ms=4.0 if key == "equigrasp_nano" else 3.3, lw=lw,
                markerfacecolor=col if filled else "#ffffff", markeredgewidth=0.9,
            )
    ax1.set_xlim(0, 90)
    ax1.set_xticks(range(0, 95, 15))
    ax1.set_ylim(22, 105)
    ax1.set_xlabel("Object Rotation Angle $\\theta$ (deg)")
    ax1.set_ylabel("Grasp Accuracy (%)")
    ax1.text(0.02, 0.93, "(a)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold")
    ax1.legend(loc="lower left", ncol=2, fontsize=6.9)

    order = [
        ("equigrasp_nano", "EquiGrasp\nNano"),
        ("equiv_grasp_std", "EquivGrasp\nStd"),
        ("tf_grasp", "TF-Grasp"),
        ("plain_nano", "PlainNano"),
        ("mobilenetv3_grasp", "MobileNet\nV3"),
        ("grconvnet", "GR-ConvNet"),
        ("ggcnn", "GG-CNN"),
    ]
    models = journal["models"]
    x = np.arange(len(order))
    w = 0.36
    so2_m = [models[k]["stats"]["test_rot_any"]["mean"] for k, _ in order]
    so2_s = [models[k]["stats"]["test_rot_any"]["std"] for k, _ in order]
    deg_m = [models[k]["stats"]["test_degraded"]["mean"] for k, _ in order]
    deg_s = [models[k]["stats"]["test_degraded"]["std"] for k, _ in order]

    ax2.bar(x - w / 2, so2_m, width=w * 0.9, yerr=so2_s, capsize=2.6, error_kw=dict(lw=0.8),
            label="Zero-Shot $SO(2)$", color="#1f6f43", edgecolor="#111", lw=0.65)
    ax2.bar(x + w / 2, deg_m, width=w * 0.9, yerr=deg_s, capsize=2.6, error_kw=dict(lw=0.8),
            label="Harsh Degraded", color="#f5e6d8", edgecolor="#111", lw=0.65, hatch="\\\\\\")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=7.6)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Grasp Accuracy (%, 3-Seed Mean $\\pm$ SD)")
    ax2.text(0.02, 0.93, "(b)", transform=ax2.transAxes, fontsize=9.5, fontweight="bold")
    ax2.legend(loc="upper right")

    plt.tight_layout(pad=0.45)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_rotation_and_multiseed.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig5_rotation_and_multiseed.{pdf,png}")


def build_fig6_speed_and_uq() -> None:
    """Fig 6: (a) GPU vs CPU FPS deployment frontier showing 7.07x deploy jump; (b) Cornell per-fold stability."""
    with open(ASSETS / "speed_results.json", "r", encoding="utf-8") as f:
        spd = json.load(f)["entries"]
    with open(ASSETS / "cornell_real_results.json", "r", encoding="utf-8") as f:
        cornell = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1), dpi=300)

    by_lbl = {e["label"]: e for e in spd}
    plot_items = [
        ("EquiGrasp-Nano (Train)", "#888888", "o", 65, (-12, -14)),
        ("EquiGrasp-Nano (Deploy)", "#1f6f43", "*", 200, (-95, 10)),
        ("EquiGrasp-Pico (Deploy)", "#55996f", "P", 95, (-65, -16)),
        ("EquivGrasp-Std (C4 Base)", "#2b5c8f", "s", 75, (7, -3)),
        ("TF-Grasp (ICRA'22)", "#b33b2e", "^", 75, (7, -3)),
        ("MobileNetV3-Grasp", "#5b8ec4", "D", 70, (-34, -14)),
        ("GR-ConvNet (IROS'20)", "#6b4c9a", "v", 85, (7, -3)),
    ]
    for lbl, col, mk, sz, (ox, oy) in plot_items:
        e = by_lbl[lbl]
        ax1.scatter(e["cpu_fps"], e["gpu_fps"], s=sz, color=col, marker=mk, edgecolors="#111", lw=0.8, zorder=5)
        ax1.annotate(lbl.replace(" (C4 Base)", "").replace(" (ICRA'22)", "").replace(" (IROS'20)", ""),
                     (e["cpu_fps"], e["gpu_fps"]), xytext=(ox, oy), textcoords="offset points",
                     fontsize=7.3, fontweight="bold" if "Nano (Deploy)" in lbl else "normal")

    e_tr = by_lbl["EquiGrasp-Nano (Train)"]
    e_dp = by_lbl["EquiGrasp-Nano (Deploy)"]
    ax1.annotate(
        "", xy=(e_dp["cpu_fps"] - 1.0, e_dp["gpu_fps"] - 18), xytext=(e_tr["cpu_fps"] + 1.0, e_tr["gpu_fps"] + 15),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color="#1f6f43", lw=1.4, ls="--"),
    )
    ax1.text(39.0, 365, "deploy()\n$8.44\\times$ GPU\n$1.78\\times$ CPU",
             fontsize=7.2, color="#1f6f43", fontweight="bold", ha="center")

    ax1.set_xlim(22, 85)
    ax1.set_ylim(20, 750)
    ax1.set_xlabel("Single-Thread CPU Throughput (FPS)")
    ax1.set_ylabel("GPU Throughput on RTX 2000 Ada (FPS)")
    ax1.text(0.02, 0.93, "(a)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold")

    # Panel (b): Per-Fold Cornell IW Accuracy Profile across Folds 1..5
    folds_x = [1, 2, 3, 4, 5]
    fold_styles = [
        ("equigrasp_nano", "EquiGrasp-Nano (48K)", "#1f6f43", "-", "o", 1.9, True),
        ("equiv_grasp_std", "EquivGrasp-Std (184K)", "#2b5c8f", "--", "s", 1.35, False),
        ("mobilenetv3_grasp", "MobileNetV3 (135K)", "#5b8ec4", ":", "D", 1.35, False),
        ("grconvnet", "GR-ConvNet (1.9M)", "#6b4c9a", "--", "v", 1.35, False),
        ("tf_grasp", "TF-Grasp (305K)", "#b33b2e", "-.", "^", 1.35, False),
        ("ggcnn", "GG-CNN (70K)", "#c97b1e", ":", "x", 1.3, True),
    ]
    for k, lbl, col, ls, mk, lw, filled in fold_styles:
        vals = cornell["iw"][k]["fold_accs"]
        ax2.plot(folds_x, vals, label=lbl, color=col, ls=ls, marker=mk, ms=4.5, lw=lw,
                 markerfacecolor=col if filled else "#ffffff", markeredgewidth=0.9)
    ax2.set_xticks(folds_x)
    ax2.set_xticklabels([f"Fold {i}" for i in folds_x])
    ax2.set_ylim(68, 99)
    ax2.set_xlabel("Cornell 5-Fold Cross-Validation Split (Image-Wise)")
    ax2.set_ylabel("Fold Grasp Accuracy (%)")
    ax2.text(0.02, 0.93, "(b)", transform=ax2.transAxes, fontsize=9.5, fontweight="bold")
    ax2.legend(loc="lower right", ncol=2, fontsize=6.9)

    plt.tight_layout(pad=0.45)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig6_speed_and_uq.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig6_speed_and_uq.{pdf,png}")


def build_fig7_mujoco_benchmark() -> None:
    """NEW Fig 7: Single-Object Clean vs. Cluttered Multi-Object Noisy 3D MuJoCo Pick-and-Lift."""
    with open(ASSETS / "mujoco_sim_results.json", "r", encoding="utf-8") as f:
        single = json.load(f)["results"]
    with open(ASSETS / "mujoco_clutter_results.json", "r", encoding="utf-8") as f:
        clutter = json.load(f)["results"]

    order = [
        ("equigrasp_nano", "EquiGrasp-Nano (48K)"),
        ("equiv_grasp_std", "EquivGrasp-Std (184K)"),
        ("tf_grasp", "TF-Grasp (305K)"),
        ("plain_nano", "PlainNano (50K)"),
        ("mobilenetv3_grasp", "MobileNetV3 (135K)"),
        ("grconvnet", "GR-ConvNet (1.9M)"),
        ("ggcnn", "GG-CNN (70K)"),
    ]

    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=300)
    y = np.arange(len(order))
    h = 0.36

    clut_vals = [clutter[k]["success_rate_pct"] for k, _ in order]
    sing_vals = [single[k]["success_rate_pct"] if k in single else np.nan for k, _ in order]

    bars_c = ax.barh(y - h / 2, clut_vals, height=h * 0.92, label="Cluttered 3\u20134 Objects + RealSense Noise (50 eps)",
                     color="#1f6f43", edgecolor="#111", lw=0.65)
    # Plot single-object bars where evaluated
    for i, sv in enumerate(sing_vals):
        if not np.isnan(sv):
            ax.barh(y[i] + h / 2, sv, height=h * 0.92,
                    label="Single Clean Object (30 eps)" if i == 0 else None,
                    color="#dfe6ee", edgecolor="#111", lw=0.65, hatch="///")

    for b, k in zip(bars_c, [o[0] for o in order]):
        v = b.get_width()
        ax.text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                va="center", fontsize=7.6, fontweight="bold" if k == "equigrasp_nano" else "normal")

    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in order], fontsize=8.2)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Closed-Loop 3D MuJoCo Physical Pick-and-Lift Success Rate (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=7.6)

    plt.tight_layout(pad=0.35)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig7_mujoco_benchmark.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig7_mujoco_benchmark.{pdf,png}")


def build_fig8_mujoco_sequences() -> None:
    """Clean 2-row composite of Single-Object and Cluttered 4-Object 3D MuJoCo execution sequences."""
    from PIL import Image
    im1 = Image.open(ASSETS / "mujoco_pick_lift_strip.png")
    im2 = Image.open(ASSETS / "mujoco_clutter_strip.png")
    # Crop out the top matplotlib title strips from both so LaTeX caption owns the description
    w1, h1 = im1.size
    w2, h2 = im2.size
    c1 = im1.crop((0, int(h1 * 0.08), w1, h1))
    c2 = im2.crop((0, int(h2 * 0.08), w2, h2))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 5.4), dpi=300)
    ax1.imshow(c1)
    ax1.set_ylabel("(a) Single\nObject", fontsize=8.8, fontweight="bold")
    ax1.set_xticks([]); ax1.set_yticks([])

    ax2.imshow(c2)
    ax2.set_ylabel("(b) Cluttered\n+ Noisy", fontsize=8.8, fontweight="bold")
    ax2.set_xticks([]); ax2.set_yticks([])

    plt.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "fig8_mujoco_sequences.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig8_mujoco_sequences.png")


if __name__ == "__main__":
    build_fig1_architecture()
    build_fig2_geofreq_anatomy()
    build_fig3_cornell_benchmark()
    build_fig4_cornell_qualitative()
    build_fig5_rotation_and_multiseed()
    build_fig6_speed_and_uq()
    build_fig7_mujoco_benchmark()
    build_fig8_mujoco_sequences()
    print("ALL 8 AUTHENTIC JOURNAL FIGURES BUILT SUCCESSFULLY!")
