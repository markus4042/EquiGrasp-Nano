# EquiGrasp-Nano

[English](README.md) | [中文](README_CN.md)

Pure-PyTorch $C_4$-equivariant planar grasp detection network with alternating irreducible representation (irrep) angle decoding and inference-time structural re-parameterization.

- **47,985** canonical trainable parameters (`base_channels=8`), folding into standard `nn.Conv2d` layers via `.deploy()` (**171,625** unfolded runtime parameters, **737.4 KB** TorchScript archive).
- **Exact $C_4$ equivariance** with zero external group-convolution dependencies (`escnn` / `e2cnn` not required): max error `4.32e-7` before `.deploy()` and `5.44e-7` after `.deploy()` (FP32, `eval()` mode).
- **1.52 ms** (658.2 FPS) on an RTX 2000 Ada Laptop GPU and **16.96 ms** (59.0 FPS) on CPU at `128x128` RGB-D after `.deploy()` (**8.44x** GPU / **1.78x** CPU speedup over the multi-branch training graph).

![Architecture overview](assets/figures/architecture.png)

## Why Alternating Irrep Decoding?

A parallel-jaw grasp rectangle is $\pi$-periodic in orientation: rotating the image by $90^\circ$ shifts $\theta \mapsto \theta + \pi/2$, which negates the double-angle encoding:

$$(\cos 2\theta, \sin 2\theta) \;\mapsto\; (-\cos 2\theta, -\sin 2\theta)$$

Standard $C_4$ group-equivariant backbones that apply group pooling or an unconstrained $1 \times 1$ head break this sign-flip property. `EquiGraspNano` splits the final $C_4$-regular feature map $F = (F_0, F_1, F_2, F_3)$ into two irreducible representations:

- **Trivial irrep** $F_{\text{inv}} = \frac{1}{4}(F_0 + F_1 + F_2 + F_3)$: invariant under $90^\circ$ rotations, decoded to grasp quality $Q$, width $W$, and log-variance $\log \sigma^2$.
- **Alternating irrep** $F_{\text{alt}} = \frac{1}{4}(F_0 - F_1 + F_2 - F_3)$: flips sign under $90^\circ$ rotations, passed through a bias-free `Tanh` MLP (strictly odd: $f(-x) = -f(x)$) to predict $(\cos 2\theta, \sin 2\theta)$.

Optional `GeoFreqStem` appends 6 fixed isotropic geometric cues (local $5\times 5$ high-pass residual, $1/4$-normalized discrete Laplacian, and Sobel gradient magnitude for luminance and depth), each scaled by a learnable scalar parameter (6 trainable scalars for 4-channel RGB-D).

## Installation

```bash
git clone https://github.com/markus4042/EquiGrasp-Nano.git
cd EquiGrasp-Nano
pip install -e .
```

Optional dependencies for 3D MuJoCo trials and unit tests:

```bash
pip install -e ".[sim,dev]"
```

## Quick Start

```python
import torch
from equigrasp_nano.models import build_equigrasp_nano

# 4-channel RGB-D input (B, 4, H, W), H and W divisible by 4
model = build_equigrasp_nano("nano", in_channels=4, use_geofreq=True)
model.eval()

x = torch.randn(1, 4, 128, 128)
out_train = model(x)  # dict: q, q_logit, cos, sin, width, log_var

# Fold multi-branch RepC4 blocks, C4 rotations, and BatchNorm into standard nn.Conv2d
model.deploy()
out_deploy = model(x)

print("Max train vs. deploy diff:", (out_train["cos"] - out_deploy["cos"]).abs().max().item())
```

Verify equivariance and lossless `.deploy()` locally:

```bash
pytest tests/test_equivariance_and_deploy.py -v
```

## Benchmarks

### 1. Cornell Grasping Dataset (Real RGB-D, 885 scenes, 5-fold CV)

All models are trained from scratch at `128x128` RGB-D for 38 epochs per fold using the same loss and rectangle metric (`IoU >= 0.25` and `|delta_theta| <= 30 deg`).

| Model | Train Params | Image-Wise (IW) Acc (%) | Object-Wise (OW) Acc (%) |
| --- | ---: | ---: | ---: |
| **EquiGrasp-Nano** | **47,985** | 90.62 +/- 4.64 | 89.08 +/- 3.64 |
| EquiGrasp-Nano (w/o GeoFreq) | 46,779 | 89.15 +/- 2.51 | 89.72 +/- 0.63 |
| EquivGrasp-Std ($C_4$ + 1x1 head) | 184,301 | 91.64 +/- 3.74 | 90.66 +/- 3.34 |
| MobileNetV3-Grasp | 135,157 | 92.43 +/- 2.28 | 92.99 +/- 1.53 |
| GR-ConvNet | 1,898,981 | 87.57 +/- 2.29 | 89.29 +/- 4.19 |
| TF-Grasp-Lite (window-attn U-Net) | 304,829 | 82.94 +/- 3.30 | 84.39 +/- 2.12 |
| GG-CNN | 69,845 | 74.46 +/- 2.19 | 76.83 +/- 8.33 |

*Protocol notes:* Following common open-source Cornell scripts, each `640x480` frame is cropped to `320x320` around the mean ground-truth grasp center before resizing to `128x128`; the OW split groups consecutive 4-image blocks (`id // 4`) within folders as an approximate object-wise partition; reported fold scores reflect the best validation-fold epoch. `TF-Grasp-Lite` is a lightweight window-attention U-Net trained from scratch (not the official ImageNet-pretrained Swin backbone).

![Cornell benchmark](assets/figures/cornell_benchmark.png)

![Cornell qualitative predictions](assets/figures/cornell_qualitative.png)

### 2. Synthetic Multi-Seed Generalization (3 seeds: 42, 100, 2026)

Models are trained on 800 synthetic RGB-D scenes restricted to $[-30^\circ, +30^\circ]$ for 26 epochs without rotation augmentation, then evaluated on in-distribution (`val_id`), discrete $90^\circ/180^\circ/270^\circ$ rotations (`rot90`), uniform $[-\pi/2, \pi/2)$ orientations (`full_rot`), and sensor-perturbed inputs (`degraded`).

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

*Note:* Under antipodal $\pi$-periodicity, the $180^\circ$ case inside `rot90` wraps back into $[-30^\circ, +30^\circ]$; the rotation curve in the figure below sweeps $0^\circ$ to $90^\circ$ in $5^\circ$ increments to separate in-range vs. out-of-range angles.

![Rotation curve and multi-seed comparison](assets/figures/rotation_multiseed.png)

### 3. Inference Latency (`1 x 4 x 128 x 128`)

Measured on an NVIDIA RTX 2000 Ada Laptop GPU (FP32) and host CPU (default PyTorch threading).

| Model | Train Params | Runtime Params | GPU Latency (ms) | GPU FPS | CPU Latency (ms) | CPU FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EquiGrasp-Nano (Train) | 47,985 | 47,985 | 12.82 | 78.0 | 30.25 | 33.1 |
| **EquiGrasp-Nano (Deploy)** | **47,985** | **171,625** | **1.52** | **658.2** | **16.96** | **59.0** |
| EquiGrasp-Pico (Deploy) | 27,687 | 98,889 | 1.64 | 608.6 | 13.58 | 73.7 |
| EquivGrasp-Std | 184,301 | 184,301 | 4.56 | 219.2 | 34.07 | 29.4 |
| MobileNetV3-Grasp | 135,157 | 135,157 | 2.34 | 427.7 | 18.57 | 53.9 |
| TF-Grasp-Lite | 304,829 | 304,829 | 2.38 | 420.8 | 15.63 | 64.0 |
| GR-ConvNet | 1,898,981 | 1,898,981 | 1.76 | 568.5 | 34.49 | 29.0 |
| GG-CNN | 69,845 | 69,845 | 0.59 | 1693.9 | 5.94 | 168.4 |

![Inference speed comparison](assets/figures/speed_uq.png)

### 4. MuJoCo 3.2.7 Pick-and-Lift Evaluation

Single-shot overhead RGB-D grasp prediction followed by PD-controlled pick-and-lift execution in MuJoCo 3.2.7. An episode succeeds if an object's final height exceeds `0.11 m`.

| Model | Single-Object (30 eps) | Cluttered 3-4 Objects + Noise (50 eps) |
| --- | ---: | ---: |
| **EquiGrasp-Nano (Deploy)** | 93.3% (28/30) | **96.0%** (48/50) |
| EquivGrasp-Std | - | 96.0% (48/50) |
| MobileNetV3-Grasp | 100.0% (30/30) | 94.0% (47/50) |
| PlainNano (w/o $C_4$) | 90.0% (27/30) | 94.0% (47/50) |
| TF-Grasp-Lite | - | 92.0% (46/50) |
| GR-ConvNet | 86.7% (26/30) | 90.0% (45/50) |
| GG-CNN | 66.7% (20/30) | 20.0% (10/50) |

![MuJoCo pick-and-lift sequences](assets/figures/mujoco_sequences.png)

## Reproducing Experiments

```bash
# 1. Equivariance and deploy equivalence unit tests
pytest tests/test_equivariance_and_deploy.py -v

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

## Known Limitations and Trade-offs

- **Unfolded parameter count at deployment:** Calling `.deploy()` removes group-rotation overhead by materializing the 4 rotated filter banks as standard `nn.Conv2d` weights, which expands the weight count from 47,985 to 171,625 (~3.58x, 737.4 KB TorchScript).
- **Task-dependent `GeoFreqStem` effect:** `GeoFreqStem` improves Cornell IW accuracy (+1.47% over `w/o GeoFreq`), but slightly reduces accuracy on the clean synthetic multi-seed benchmark. It can be disabled via `use_geofreq=False`.
- **Accuracy vs. speed vs. size:** `MobileNetV3-Grasp` (135K params) achieves higher raw Cornell accuracy (92.43% IW / 92.99% OW) than `EquiGrasp-Nano` at 2.82x canonical parameters and 1.54x higher GPU latency.
- **Discrete $C_4$ symmetry only:** Exact equivariance holds for $90^\circ$ increments; intermediate angles rely on learned interpolation.
- **Uncalibrated `log_var` head:** The auxiliary heteroscedastic variance branch is trained jointly with the loss, but its raw output is not reliably correlated with grasp error on perturbed inputs (Spearman $\rho = -0.058$ on `degraded`) and should not be used for safety-critical rejection without post-hoc calibration.
- **`GG-CNN` baseline sensitivity:** Because `GG-CNN` has no BatchNorm layers, it converges poorly under the shared `AdamW (lr=2.5e-3)` synthetic schedule compared to BatchNorm-equipped baselines.

## Repository Layout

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

## License

MIT License. See [LICENSE](LICENSE).
