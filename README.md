<div align="center">

# EquiGrasp-Nano

**48K-parameter $C_4$-equivariant planar grasp detection in pure PyTorch — folding to 658 FPS standard `Conv2d` at deployment.**

[![CI](https://github.com/markus4042/EquiGrasp-Nano/actions/workflows/ci.yml/badge.svg)](https://github.com/markus4042/EquiGrasp-Nano/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[English](README.md) | [中文](README_CN.md)

<br>

<img src="assets/figures/mujoco_demo.gif" width="84%" alt="MuJoCo 3D pick-and-lift animation">

*Real-time MuJoCo 3.2.7 demo: deployed `EquiGrasp-Nano` (1.52 ms GPU) predicts a single-shot grasp from noisy cluttered RGB-D input, followed by PD pick-and-lift (96.0% success across 50 episodes).*

</div>

---

## Highlights

| Metric | Value | Notes |
| --- | --- | --- |
| **Train / Deploy Params** | **47,985 / 171,625** | `.deploy()` unfolds 4 orientations into standard `nn.Conv2d` (`737.4 KB` TorchScript) |
| **Inference Speed (`128x128`)** | **1.52 ms (658 FPS) GPU** / **16.96 ms (59 FPS) CPU** | **8.44x** GPU / **1.78x** CPU speedup over the multi-branch training graph |
| **Exact $C_4$ Equivariance** | **`4.32e-7` (train)** / **`5.44e-7` (deploy)** | Zero external dependencies (`escnn` / `e2cnn` not required); verified in FP32 `eval()` |
| **Real & 3D Sim Results** | **90.62%** Cornell IW / **96.0%** Cluttered MuJoCo | Trained from scratch at `128x128` RGB-D |

---

## Core Idea: Alternating Irrep Angle Decoding

Parallel-jaw grasp rectangles are $\pi$-periodic: rotating an image by $90^\circ$ shifts $\theta \mapsto \theta + \pi/2$, which flips the sign of the double-angle representation:

$$(\cos 2\theta, \sin 2\theta) \;\mapsto\; (-\cos 2\theta, -\sin 2\theta)$$

Instead of breaking this symmetry with group pooling or a standard $1 \times 1$ head, `EquiGraspNano` decomposes its final $C_4$-regular feature map $F = (F_0, F_1, F_2, F_3)$ into two irreducible representations:

- **Trivial irrep** $F_{\text{inv}} = \frac{1}{4}(F_0 + F_1 + F_2 + F_3)$ &rarr; grasp quality $Q$, width $W$, and auxiliary log-variance $\log \sigma^2$.
- **Alternating irrep** $F_{\text{alt}} = \frac{1}{4}(F_0 - F_1 + F_2 - F_3)$ &rarr; bias-free `Tanh` MLP ($f(-x) = -f(x)$) &rarr; $(\cos 2\theta, \sin 2\theta)$.

<div align="center">
<img src="assets/figures/architecture.png" width="94%" alt="EquiGrasp-Nano architecture">
</div>

An optional `GeoFreqStem` prepends 6 fixed isotropic geometric cues (local $5\times 5$ high-pass residual, $1/4$-normalized Laplacian, and Sobel magnitude for luminance and depth) with 6 learnable scalar channel weights.

---

## 30-Second Quick Start

```bash
git clone https://github.com/markus4042/EquiGrasp-Nano.git
cd EquiGrasp-Nano
pip install -e .                 # core PyTorch package
# pip install -e ".[sim,dev]"    # optional: MuJoCo 3D sim + pytest
```

```python
import torch
from equigrasp_nano.models import build_equigrasp_nano

model = build_equigrasp_nano("nano", in_channels=4, use_geofreq=True).eval()
x = torch.randn(1, 4, 128, 128)  # RGB-D input (H, W divisible by 4)

out_train = model(x)             # dict: q, q_logit, cos, sin, width, log_var

# Fold C4 rotations, multi-branch RepC4 blocks, and BatchNorm into standard nn.Conv2d
model.deploy()
out_deploy = model(x)

print("Max train vs. deploy diff:", (out_train["cos"] - out_deploy["cos"]).abs().max().item())
```

Run the equivariance and `.deploy()` equivalence tests:

```bash
python tests/test_equivariance_and_deploy.py
```

---

## Results

### Cornell Grasping Dataset (Real RGB-D, 885 scenes, 5-fold CV)

All models trained from scratch at `128x128` RGB-D for 38 epochs per fold (`IoU >= 0.25`, `|delta_theta| <= 30 deg`).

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
<summary><strong>Cornell benchmark chart &amp; evaluation protocol notes</strong></summary>

<br>

<div align="center">
<img src="assets/figures/cornell_benchmark.png" width="92%" alt="Cornell 5-fold benchmark">
</div>

- Each `640x480` RGB-D frame is cropped to `320x320` around the mean ground-truth grasp center and resized to `128x128` (common in open-source Cornell codebases).
- The OW split groups consecutive 4-image blocks (`id // 4`) within folders as an approximate object-wise partition.
- Fold accuracy reports the best validation-fold epoch per fold.
- `TF-Grasp-Lite` is a lightweight window-attention U-Net trained from scratch (not the official ImageNet-pretrained Swin backbone).

</details>

### 3D MuJoCo Pick-and-Lift &amp; Latency

Single-shot overhead RGB-D grasp prediction followed by PD-controlled pick-and-lift in MuJoCo 3.2.7 (success: final object height `> 0.11 m`). Latency measured at `1 x 4 x 128 x 128` on an RTX 2000 Ada Laptop GPU (FP32) and host CPU (default PyTorch threading).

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
<summary><strong>Synthetic multi-seed rotation generalization (3 seeds: 42, 100, 2026) &amp; speed charts</strong></summary>

<br>

Models are trained on 800 synthetic RGB-D scenes restricted to $[-30^\circ, +30^\circ]$ (26 epochs, no rotation augmentation), then tested on `val_id`, discrete `rot90` ($90^\circ/180^\circ/270^\circ$; note $180^\circ$ wraps back into $[-30^\circ, +30^\circ]$ under $\pi$-symmetry), uniform `full_rot` ($[-\pi/2, \pi/2)$), and `degraded` sensor inputs.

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

## Trade-offs &amp; Known Limitations

- **Unfolded deployment weights:** `.deploy()` removes group-rotation overhead by materializing the 4 rotated filter banks as standard `nn.Conv2d` weights, increasing runtime parameters from `47,985` to `171,625` (~3.58x, `737.4 KB` TorchScript).
- **`GeoFreqStem` is data-dependent:** It adds +1.47% on Cornell IW but slightly reduces accuracy on clean synthetic multi-seed splits. Disable it via `use_geofreq=False` when training on clean synthetic data.
- **Accuracy vs. speed vs. size:** `MobileNetV3-Grasp` (135K) gets higher raw Cornell accuracy (92.43% IW / 92.99% OW) at 2.82x canonical parameters and 1.54x higher GPU latency.
- **Discrete $C_4$ only:** Exact equivariance holds for $90^\circ$ increments; intermediate angles rely on learned interpolation.
- **Uncalibrated `log_var` head:** Raw `log_var` outputs are not reliably correlated with grasp error on perturbed inputs (Spearman $\rho = -0.058$ on `degraded`) and need post-hoc calibration before safety-critical use.
- **`GG-CNN` baseline sensitivity:** Without BatchNorm, `GG-CNN` converges poorly under the shared `AdamW (lr=2.5e-3)` synthetic schedule.

---

<details>
<summary><strong>Reproducing Experiments &amp; Repository Layout</strong></summary>

```bash
# 1. Equivariance & .deploy() equivalence unit tests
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
```

```text
equigrasp_nano/
  layers/
    c4_equiv.py          # C4LiftConv2d, C4GroupConv2d, C4BatchNorm2d, RepC4Block + .deploy()
    geofreq_stem.py      # Fixed isotropic geometric cues + learnable channel scales
  models/
    equigrasp_nano.py    # EquiGraspNano & C4IrrepGraspHead
    baselines.py         # GGCNN, GRConvNet, MobileNetV3Grasp, PlainNanoGrasp, TFGrasp, EquivGraspStd
  data/
    sim_grasp.py         # Synthetic RGB-D grasp scene generator
    public_datasets.py   # Cornell / Jacquard dataset loaders
  losses.py              # Grasp loss
  metrics.py             # Rotated-rectangle IoU & angle evaluation
scripts/                 # Training, Cornell CV, speed benchmark, and MuJoCo evaluation scripts
tests/                   # Equivariance and train-vs-deploy unit tests
assets/                  # Logged JSON results and benchmark figures
```

</details>

## License

MIT License. See [LICENSE](LICENSE).
