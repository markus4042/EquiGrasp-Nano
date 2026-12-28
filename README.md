<div align="center">

# EquiGrasp-Nano

Lightweight $C_4$-equivariant planar grasp detection in pure PyTorch (48K training parameters), folding into standard `Conv2d` layers at deployment (658 FPS on RTX 2000 Ada).

[![CI](https://github.com/markus4042/EquiGrasp-Nano/actions/workflows/ci.yml/badge.svg)](https://github.com/markus4042/EquiGrasp-Nano/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[English](README.md) | [中文](README_CN.md)

<br>

<img src="assets/figures/mujoco_demo.gif" width="84%" alt="MuJoCo 3D pick-and-lift animation">

*MuJoCo 3.2.7 demo: deployed `EquiGrasp-Nano` (1.52 ms on GPU) predicts a grasp from noisy cluttered RGB-D input, followed by PD-controlled pick-and-lift (96.0% success over 50 episodes).*

</div>

---

## Overview

| Metric | Value | Details |
| --- | --- | --- |
| Parameters (Train / Deploy) | `47,985` / `171,625` | `.deploy()` unfolds the 4 rotated kernels into standard `nn.Conv2d` (`737.4 KB` TorchScript) |
| Latency (`128x128` RGB-D) | GPU `1.52 ms` (658 FPS) / CPU `16.96 ms` (59 FPS) | `8.44x` faster on GPU and `1.78x` faster on CPU than the training graph |
| $C_4$ Equivariance Error | `4.32e-7` (train) / `5.44e-7` (deploy) | Pure PyTorch (no `escnn` or `e2cnn`), measured in FP32 `eval()` mode |
| Grasp Accuracy | Cornell IW `90.62%` / Cluttered MuJoCo `96.0%` | Trained from scratch at `128x128` RGB-D |

---

## How It Works

A parallel-jaw gripper is symmetric under a $180^\circ$ rotation ($\pi$-periodic). When the input image is rotated by $90^\circ$, the grasp angle shifts from $\theta$ to $\theta + \pi/2$, which flips the sign of the double-angle encoding:

$$(\cos 2\theta, \sin 2\theta) \;\mapsto\; (-\cos 2\theta, -\sin 2\theta)$$

If a $C_4$ group-equivariant backbone ends with standard group pooling or a regular $1 \times 1$ conv head, this sign-flip property is lost. `EquiGraspNano` splits its final $C_4$ feature map $F = (F_0, F_1, F_2, F_3)$ into two parts:

- The mean across the 4 orientations, $F_{\text{inv}} = \frac{1}{4}(F_0 + F_1 + F_2 + F_3)$, is invariant to $90^\circ$ rotations and predicts grasp quality $Q$, gripper width $W$, and log-variance $\log \sigma^2$.
- The alternating sum, $F_{\text{alt}} = \frac{1}{4}(F_0 - F_1 + F_2 - F_3)$, flips sign under $90^\circ$ rotations. Passing it through a bias-free `Tanh` MLP ($f(-x) = -f(x)$) preserves exact sign-flip equivariance for $(\cos 2\theta, \sin 2\theta)$.

<div align="center">
<img src="assets/figures/architecture.png" width="94%" alt="EquiGrasp-Nano architecture">
</div>

The model also includes an optional `GeoFreqStem` front end. It applies three fixed isotropic filters (a $5\times 5$ local high-pass residual, a $1/4$-normalized Laplacian, and Sobel gradient magnitude) to luminance and depth, scales the 6 resulting maps with learnable scalar weights, and concatenates them with the raw input.

---

## Quick Start

```bash
git clone https://github.com/markus4042/EquiGrasp-Nano.git
cd EquiGrasp-Nano
pip install -e .                 # core PyTorch package
# pip install -e ".[sim,dev]"    # optional: MuJoCo 3D sim and pytest
```

Minimal inference example:

```python
import torch
from equigrasp_nano.models import build_equigrasp_nano

model = build_equigrasp_nano("nano", in_channels=4, use_geofreq=True).eval()
x = torch.randn(1, 4, 128, 128)  # 4-channel RGB-D input (H and W divisible by 4)

out_train = model(x)             # dict: q, q_logit, cos, sin, width, log_var

# Fold C4 rotations, multi-branch blocks, and BatchNorm into standard nn.Conv2d
model.deploy()
out_deploy = model(x)

print("Max train vs. deploy diff:", (out_train["cos"] - out_deploy["cos"]).abs().max().item())
```

Run the unit tests for equivariance and `.deploy()` equivalence:

```bash
python tests/test_equivariance_and_deploy.py
```

---

## Benchmarks

### Cornell Grasping Dataset (885 scenes, 5-fold CV)

All models are trained from scratch on `128x128` RGB-D for 38 epochs per fold using the standard rectangle metric (`IoU >= 0.25` and angle error `<= 30 deg`).

| Model | Train Params | Image-Wise (IW) % | Object-Wise (OW) % | GPU Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| **EquiGrasp-Nano (Deploy)** | **47,985** *(171.6K runtime)* | **90.62 +/- 4.64** | **89.08 +/- 3.64** | **1.52** (658 FPS) |
| EquiGrasp-Nano (w/o GeoFreq) | 46,779 | 89.15 +/- 2.51 | 89.72 +/- 0.63 | - |
| EquivGrasp-Std ($C_4$ + 1x1 head) | 184,301 | 91.64 +/- 3.74 | 90.66 +/- 3.34 | 4.56 (219 FPS) |
| MobileNetV3-Grasp | 135,157 | 92.43 +/- 2.28 | 92.99 +/- 1.53 | 2.34 (428 FPS) |
| GR-ConvNet | 1,898,981 | 87.57 +/- 2.29 | 89.29 +/- 4.19 | 1.76 (569 FPS) |
| TF-Grasp-Lite (window-attn U-Net) | 304,829 | 82.94 +/- 3.30 | 84.39 +/- 2.12 | 2.38 (421 FPS) |
| GG-CNN | 69,845 | 74.46 +/- 2.19 | 76.83 +/- 8.33 | 0.59 (1694 FPS) |

<div align="center">
<img src="assets/figures/cornell_qualitative.png" width="96%" alt="Cornell qualitative grasp predictions">
</div>

<details>
<summary>Cornell benchmark chart and evaluation protocol details</summary>

<br>

<div align="center">
<img src="assets/figures/cornell_benchmark.png" width="92%" alt="Cornell 5-fold benchmark">
</div>

- Each `640x480` RGB-D image is cropped to `320x320` around the mean ground-truth grasp center and resized to `128x128`, following common open-source Cornell scripts.
- The OW split groups consecutive 4-image blocks (`id // 4`) within folders as an approximate object-wise split.
- Reported fold scores use the best validation-fold epoch per fold.
- `TF-Grasp-Lite` is a lightweight window-attention U-Net trained from scratch without ImageNet-pretrained Swin weights.

</details>

### MuJoCo 3.2.7 Pick-and-Lift and Inference Speed

In MuJoCo 3.2.7, the model predicts one grasp from an overhead RGB-D image, and a PD controller executes the descent, jaw closure, and lift (success is defined as lifting an object above `0.11 m`). Latency is measured at `1 x 4 x 128 x 128` on an RTX 2000 Ada Laptop GPU (FP32) and host CPU (default PyTorch threading).

| Model | Single-Object (30 eps) | Cluttered 3-4 Obj + Noise (50 eps) | GPU (ms / FPS) | CPU (ms / FPS) |
| --- | ---: | ---: | ---: | ---: |
| **EquiGrasp-Nano (Deploy)** | 93.3% (28/30) | **96.0%** (48/50) | **1.52 / 658.2** | **16.96 / 59.0** |
| EquiGrasp-Nano (Train) | - | - | 12.82 / 78.0 | 30.25 / 33.1 |
| EquiGrasp-Pico (Deploy, 27.7K / 98.9K) | - | - | 1.64 / 608.6 | 13.58 / 73.7 |
| EquivGrasp-Std | - | 96.0% (48/50) | 4.56 / 219.2 | 34.07 / 29.4 |
| MobileNetV3-Grasp | 100.0% (30/30) | 94.0% (47/50) | 2.34 / 427.7 | 18.57 / 53.9 |
| PlainNano (w/o $C_4$) | 90.0% (27/30) | 94.0% (47/50) | - | - |
| TF-Grasp-Lite | - | 92.0% (46/50) | 2.38 / 420.8 | 15.63 / 64.0 |
| GR-ConvNet | 86.7% (26/30) | 90.0% (45/50) | 1.76 / 568.5 | 34.49 / 29.0 |
| GG-CNN | 66.7% (20/30) | 20.0% (10/50) | 0.59 / 1693.9 | 5.94 / 168.4 |

<details>
<summary>Synthetic multi-seed rotation generalization (seeds 42, 100, 2026) and speed charts</summary>

<br>

Models are trained on 800 synthetic RGB-D scenes with object angles restricted to $[-30^\circ, +30^\circ]$ (26 epochs, no rotation augmentation), then evaluated on `val_id`, discrete `rot90` ($90^\circ/180^\circ/270^\circ$; note that $180^\circ$ wraps back into $[-30^\circ, +30^\circ]$ due to $\pi$-symmetry), uniform `full_rot` ($[-\pi/2, \pi/2)$), and sensor-perturbed `degraded` scenes.

| Model | Params | `val_id` (%) | `rot90` (%) | `full_rot` (%) | `degraded` (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **EquiGrasp-Nano** | **47,985** | 94.67 +/- 2.59 | 92.17 +/- 2.01 | 93.17 +/- 2.46 | 91.67 +/- 4.09 |
| EquiGrasp-Nano (w/o GeoFreq) | 46,779 | 95.67 +/- 0.24 | 95.00 +/- 1.47 | 95.33 +/- 1.65 | 95.17 +/- 2.39 |
| PlainNano (w/o $C_4$) | 49,659 | 94.17 +/- 3.47 | 73.00 +/- 9.57 | 74.33 +/- 9.19 | 84.00 +/- 6.10 |
| EquivGrasp-Std ($C_4$ + 1x1 head) | 184,301 | 94.83 +/- 3.79 | 85.33 +/- 3.30 | 84.17 +/- 10.00 | 84.33 +/- 3.79 |
| MobileNetV3-Grasp | 135,157 | 99.67 +/- 0.24 | 92.83 +/- 3.57 | 96.33 +/- 2.01 | 91.33 +/- 3.79 |
| GR-ConvNet | 1,898,981 | 97.17 +/- 0.47 | 85.00 +/- 1.87 | 85.33 +/- 0.85 | 86.00 +/- 2.27 |
| TF-Grasp-Lite | 304,829 | 93.17 +/- 1.03 | 69.17 +/- 3.01 | 72.67 +/- 6.11 | 70.50 +/- 4.97 |
| GG-CNN | 69,845 | 26.50 +/- 14.53 | 22.50 +/- 3.74 | 24.67 +/- 1.70 | 21.50 +/- 2.48 |

<div align="center">
<img src="assets/figures/rotation_multiseed.png" width="92%" alt="Rotation curve and multi-seed benchmark">
<br><br>
<img src="assets/figures/speed_uq.png" width="92%" alt="Inference speed comparison">
</div>

</details>

---

## Limitations

- Calling `.deploy()` speeds up inference by unfolding the 4 rotated filter banks into standard `nn.Conv2d` layers. This expands the runtime parameter count from `47,985` to `171,625` (~3.58x), though the exported TorchScript file is still only `737.4 KB`.
- `GeoFreqStem` helps on real Cornell images (`+1.47%` IW), but slightly lowers accuracy on clean synthetic scenes. Set `use_geofreq=False` when training on clean synthetic data.
- `MobileNetV3-Grasp` (135K params) achieves higher raw accuracy on Cornell (92.43% IW / 92.99% OW), at the cost of 2.82x more training parameters and 1.54x higher GPU latency.
- Equivariance is exact only for $90^\circ$ rotations (the $C_4$ group). Intermediate orientations still rely on learned interpolation.
- The auxiliary `log_var` branch is trained jointly with the grasp loss, but its raw output does not correlate well with grasp error under sensor noise (Spearman $\rho = -0.058$). It needs post-hoc calibration before being used to reject uncertain grasps.
- `GG-CNN` has no BatchNorm layers and converges poorly under the shared `AdamW (lr=2.5e-3)` schedule used in the synthetic benchmark.

---

<details>
<summary>Reproducing experiments and repository layout</summary>

```bash
# 1. Equivariance and .deploy() unit tests
python tests/test_equivariance_and_deploy.py

# 2. Download Cornell dataset and run 5-fold IW/OW benchmark
python scripts/download_cornell.py --out-dir ../datasets/cornell
python scripts/run_cornell_benchmark.py --data-dir ../datasets/cornell --epochs 38

# 3. Multi-seed synthetic generalization + 0-90 deg rotation curve
python scripts/run_journal_experiments.py

# 4. CPU/GPU latency benchmark and TorchScript export
python scripts/benchmark_speed.py

# 5. MuJoCo 3D single-object and cluttered tabletop trials
python scripts/sim_robot_eval.py --episodes 30
python scripts/sim_clutter_eval.py --episodes 50
python scripts/record_mujoco_gif.py
```

```text
equigrasp_nano/
  layers/
    c4_equiv.py          # C4LiftConv2d, C4GroupConv2d, C4BatchNorm2d, RepC4Block + .deploy()
    geofreq_stem.py      # Fixed isotropic geometric filters + learnable channel scales
  models/
    equigrasp_nano.py    # EquiGraspNano & C4IrrepGraspHead
    baselines.py         # GGCNN, GRConvNet, MobileNetV3Grasp, PlainNanoGrasp, TFGrasp, EquivGraspStd
  data/
    sim_grasp.py         # Synthetic RGB-D grasp scene generator
    public_datasets.py   # Cornell / Jacquard dataset loaders
  losses.py              # Grasp loss
  metrics.py             # Rotated-rectangle IoU & angle evaluation
scripts/                 # Training, Cornell CV, speed benchmark, and MuJoCo scripts
tests/                   # Equivariance and train-vs-deploy unit tests
assets/                  # Logged JSON results and figures
```

</details>

## License

MIT License. See [LICENSE](LICENSE).
