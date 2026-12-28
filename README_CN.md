<div align="center">

# EquiGrasp-Nano

**纯 PyTorch 实现的 48K 参数 $C_4$ 等变平面抓取网络 —— 推理期可无损折叠为 658 FPS 标准 `Conv2d`。**

[![CI](https://github.com/markus4042/EquiGrasp-Nano/actions/workflows/ci.yml/badge.svg)](https://github.com/markus4042/EquiGrasp-Nano/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[English](README.md) | [中文](README_CN.md)

<br>

<img src="assets/figures/mujoco_sequences.png" width="96%" alt="MuJoCo 3D 抓取序列">

*MuJoCo 3.2.7 单次顶视 RGB-D 预测 + PD 关节抓举（50 回合 3-4 物体杂乱噪声桌面成功率 96.0%）。*

</div>

---

## 核心指标一览

| 指标 | 实测数值 | 说明 |
| --- | --- | --- |
| **训练 / 推理参数量** | **47,985 / 171,625** | `.deploy()` 将 4 组旋转核展开为标准 `nn.Conv2d`（TorchScript `737.4 KB`） |
| **推理延迟 (`128x128`)** | **GPU 1.52 ms (658 FPS)** / **CPU 16.96 ms (59 FPS)** | 较训练态多分支图提速 **8.44x** (GPU) / **1.78x** (CPU) |
| **严格 $C_4$ 等变误差** | **`4.32e-7` (训练态)** / **`5.44e-7` (部署态)** | 零外部群卷积库依赖（无需 `escnn` / `e2cnn`），FP32 `eval()` 实测 |
| **真实数据与 3D 仿真** | **90.62%** Cornell IW / **96.0%** 杂乱 MuJoCo | 全程 `128x128` RGB-D 从零训练 |

---

## 核心设计：交替不可约表示（Alternating Irrep）角度解码

平行夹爪的抓取矩形满足 $\pi$ 周期对称：图像旋转 $90^\circ$ 时，抓取角 $\theta \mapsto \theta + \pi/2$，对应的双倍角编码会整体取反：

$$(\cos 2\theta, \sin 2\theta) \;\mapsto\; (-\cos 2\theta, -\sin 2\theta)$$

常规 $C_4$ 群卷积网络若直接接群池化或普通 $1 \times 1$ 卷积头，会破坏该符号翻转特性。`EquiGraspNano` 将末端 $C_4$ 正则特征 $F = (F_0, F_1, F_2, F_3)$ 分解为两组不可约表示：

- **平凡不可约表示** $F_{\text{inv}} = \frac{1}{4}(F_0 + F_1 + F_2 + F_3)$ &rarr; 抓取质量 $Q$、夹爪宽度 $W$、辅助对数方差 $\log \sigma^2$。
- **交替不可约表示** $F_{\text{alt}} = \frac{1}{4}(F_0 - F_1 + F_2 - F_3)$ &rarr; 无偏置 `Tanh` MLP（严格奇函数 $f(-x) = -f(x)$）&rarr; $(\cos 2\theta, \sin 2\theta)$。

<div align="center">
<img src="assets/figures/architecture.png" width="94%" alt="EquiGrasp-Nano 网络结构">
</div>

可选前端 `GeoFreqStem` 对亮度和深度分别提取 3 路固定各向同性几何特征（$5\times 5$ 局部高通残差、$1/4$ 归一化拉普拉斯、Sobel 梯度幅值），经 6 个可学习标量通道权重缩放后与原始输入拼接。

---

## 30 秒快速上手

```bash
git clone https://github.com/markus4042/EquiGrasp-Nano.git
cd EquiGrasp-Nano
pip install -e .                 # 核心 PyTorch 包
# pip install -e ".[sim,dev]"    # 可选：MuJoCo 3D 仿真与 pytest
```

```python
import torch
from equigrasp_nano.models import build_equigrasp_nano

model = build_equigrasp_nano("nano", in_channels=4, use_geofreq=True).eval()
x = torch.randn(1, 4, 128, 128)  # RGB-D 输入（H、W 为 4 的倍数）

out_train = model(x)             # 字典: q, q_logit, cos, sin, width, log_var

# 将 C4 旋转卷积、多分支 RepC4 与 BatchNorm 无损折叠为标准 nn.Conv2d
model.deploy()
out_deploy = model(x)

print("Max train vs. deploy diff:", (out_train["cos"] - out_deploy["cos"]).abs().max().item())
```

运行等变性与 `.deploy()` 等价性单元测试：

```bash
python tests/test_equivariance_and_deploy.py
```

---

## 实验结果

### Cornell 真实 RGB-D 抓取数据集（885 场景，5 折交叉验证）

所有模型均在 `128x128` RGB-D 输入下从零训练 38 epoch（`IoU >= 0.25` 且 `|delta_theta| <= 30 deg`）。

| 模型 | 训练参数量 | Image-Wise (IW) % | Object-Wise (OW) % | GPU 延迟 (ms) |
| --- | ---: | ---: | ---: | ---: |
| **EquiGrasp-Nano (Deploy)** | **47,985** *(展开 171.6K)* | **90.62 +/- 4.64** | **89.08 +/- 3.64** | **1.52** (658 FPS) |
| EquiGrasp-Nano (w/o GeoFreq) | 46,779 | 89.15 +/- 2.51 | 89.72 +/- 0.63 | - |
| EquivGrasp-Std ($C_4$ + 1x1 头) | 184,301 | 91.64 +/- 3.74 | 90.66 +/- 3.34 | 4.56 (219 FPS) |
| MobileNetV3-Grasp | 135,157 | 92.43 +/- 2.28 | 92.99 +/- 1.53 | 2.34 (428 FPS) |
| GR-ConvNet | 1,898,981 | 87.57 +/- 2.29 | 89.29 +/- 4.19 | 1.76 (569 FPS) |
| TF-Grasp-Lite（窗口注意力 U-Net） | 304,829 | 82.94 +/- 3.30 | 84.39 +/- 2.12 | 2.38 (421 FPS) |
| GG-CNN | 69,845 | 74.46 +/- 2.19 | 76.83 +/- 8.33 | 0.59 (1694 FPS) |

<div align="center">
<img src="assets/figures/cornell_qualitative.png" width="96%" alt="Cornell 定性预测可视化">
</div>

<details>
<summary><strong>展开查看 Cornell 柱状对比图与评测协议细节</strong></summary>

<br>

<div align="center">
<img src="assets/figures/cornell_benchmark.png" width="92%" alt="Cornell 5 折对比">
</div>

- 原始 `640x480` 图像以真实抓取框均值为中心裁剪 `320x320` 后缩放到 `128x128`（沿用常见开源 Cornell 脚本设定）。
- OW 划分按文件夹内每 4 张连续编号（`id // 4`）分组，属于近似物体级划分。
- 每折汇报验证折最佳 epoch 准确率。
- `TF-Grasp-Lite` 为从零训练的轻量窗口注意力 U-Net，不含 ImageNet 预训练 Swin 权重。

</details>

### MuJoCo 3.2.7 3D 抓举与推理速度

单次顶视 RGB-D 预测 + 关节 PD 控制抓举（成功标准：回合结束时物体高度 `> 0.11 m`）。延迟在 `1 x 4 x 128 x 128` 下测得，平台为 RTX 2000 Ada Laptop GPU（FP32）与宿主机 CPU（PyTorch 默认线程）。

| 模型 | 单物体 (30 回合) | 3-4 物体杂乱+噪声 (50 回合) | GPU (ms / FPS) | CPU (ms / FPS) |
| --- | ---: | ---: | ---: | ---: |
| **EquiGrasp-Nano (Deploy)** | 93.3% (28/30) | **96.0%** (48/50) | **1.52 / 658.2** | **16.96 / 59.0** |
| EquiGrasp-Nano (Train) | - | - | 12.82 / 78.0 | 30.25 / 33.1 |
| EquiGrasp-Pico (Deploy, 27.7K / 98.9K) | - | - | 1.64 / 608.6 | 13.58 / 73.7 |
| EquivGrasp-Std | - | 96.0% (48/50) | 4.56 / 219.2 | 34.07 / 29.4 |
| MobileNetV3-Grasp | 100.0% (30/30) | 94.0% (47/50) | 2.34 / 427.7 | 18.57 / 53.9 |
| PlainNano (无 $C_4$) | 90.0% (27/30) | 94.0% (47/50) | - | - |
| TF-Grasp-Lite | - | 92.0% (46/50) | 2.38 / 420.8 | 15.63 / 64.0 |
| GR-ConvNet | 86.7% (26/30) | 90.0% (45/50) | 1.76 / 568.5 | 34.49 / 29.0 |
| GG-CNN | 66.7% (20/30) | 20.0% (10/50) | 0.59 / 1693.9 | 5.94 / 168.4 |

<details>
<summary><strong>展开查看合成数据多随机种子旋转泛化（3 种子：42, 100, 2026）与速度图表</strong></summary>

<br>

在 800 张朝向限定于 $[-30^\circ, +30^\circ]$ 的合成场景上训练 26 epoch（无旋转增强），随后测试 `val_id`、离散 `rot90`（$90^\circ/180^\circ/270^\circ$，注：$180^\circ$ 在 $\pi$ 对称下回到训练角度区间）、全角度 `full_rot`（$[-\pi/2, \pi/2)$）与传感器扰动 `degraded`。

| 模型 | 参数量 | `val_id` (%) | `rot90` (%) | `full_rot` (%) | `degraded` (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **EquiGrasp-Nano** | **47,985** | 94.67 +/- 2.59 | 92.17 +/- 2.01 | 93.17 +/- 2.46 | 91.67 +/- 4.09 |
| EquiGrasp-Nano (w/o GeoFreq) | 46,779 | 95.67 +/- 0.24 | 95.00 +/- 1.47 | 95.33 +/- 1.65 | 95.17 +/- 2.39 |
| PlainNano (无 $C_4$) | 49,659 | 94.17 +/- 3.47 | 73.00 +/- 9.57 | 74.33 +/- 9.19 | 84.00 +/- 6.10 |
| EquivGrasp-Std ($C_4$ + 1x1 头) | 184,301 | 94.83 +/- 3.79 | 85.33 +/- 3.30 | 84.17 +/- 10.00 | 84.33 +/- 3.79 |
| MobileNetV3-Grasp | 135,157 | 99.67 +/- 0.24 | 92.83 +/- 3.57 | 96.33 +/- 2.01 | 91.33 +/- 3.79 |
| GR-ConvNet | 1,898,981 | 97.17 +/- 0.47 | 85.00 +/- 1.87 | 85.33 +/- 0.85 | 86.00 +/- 2.27 |
| TF-Grasp-Lite | 304,829 | 93.17 +/- 1.03 | 69.17 +/- 3.01 | 72.67 +/- 6.11 | 70.50 +/- 4.97 |
| GG-CNN | 69,845 | 26.50 +/- 14.53 | 22.50 +/- 3.74 | 24.67 +/- 1.70 | 21.50 +/- 2.48 |

<div align="center">
<img src="assets/figures/rotation_multiseed.png" width="92%" alt="旋转曲线与多随机种子对比">
<br><br>
<img src="assets/figures/speed_uq.png" width="92%" alt="推理速度对比">
</div>

</details>

---

## 已知局限与权衡

- **部署态参数展开**：`.deploy()` 通过将 4 组旋转核展开为标准 `nn.Conv2d` 来消除群旋转开销，推理参数量会从 `47,985` 增至 `171,625`（约 3.58 倍，TorchScript `737.4 KB`）。
- **`GeoFreqStem` 具有数据依赖性**：在真实 Cornell IW 上带来 +1.47% 提升，但在干净合成多随机种子测试上略低于关闭该模块的版本；可在干净合成数据上设置 `use_geofreq=False`。
- **精度、参数与速度的权衡**：`MobileNetV3-Grasp`（135K）在 Cornell 上原始准确率更高（92.43% IW / 92.99% OW），但训练参数量高 2.82 倍、GPU 延迟高 1.54 倍。
- **仅保证离散 $C_4$ 对称**：严格等变仅适用于 $90^\circ$ 倍数旋转，中间角度仍依赖插值学习。
- **不确定性分支未校准**：辅助 `log_var` 输出在扰动测试集上与实际误差未呈有效正相关（Spearman $\rho = -0.058$），不建议未经后校准直接用于安全拒识。
- **`GG-CNN` 对学习率敏感**：因无 BatchNorm，`GG-CNN` 在统一 `AdamW (lr=2.5e-3)` 合成实验下收敛较差。

---

<details>
<summary><strong>复现命令与目录结构</strong></summary>

```bash
# 1. 等变性与 .deploy() 等价性单元测试
python tests/test_equivariance_and_deploy.py

# 2. 下载 Cornell 数据集并运行 5 折 IW/OW 基准
python scripts/download_cornell.py --out-dir ../datasets/cornell
python scripts/run_cornell_benchmark.py --data-dir ../datasets/cornell --epochs 38

# 3. 合成数据多随机种子测试 + 0-90 度旋转曲线
python scripts/run_journal_experiments.py

# 4. CPU/GPU 延迟基准与 TorchScript 导出
python scripts/benchmark_speed.py

# 5. MuJoCo 3D 单物体与多物体杂乱桌面抓举
python scripts/sim_robot_eval.py --episodes 30
python scripts/sim_clutter_eval.py --episodes 50
```

```text
equigrasp_nano/
  layers/
    c4_equiv.py          # C4LiftConv2d, C4GroupConv2d, C4BatchNorm2d, RepC4Block 与 .deploy()
    geofreq_stem.py      # 固定各向同性几何特征提取与可学习通道缩放
  models/
    equigrasp_nano.py    # EquiGraspNano 与 C4IrrepGraspHead
    baselines.py         # GGCNN, GRConvNet, MobileNetV3Grasp, PlainNanoGrasp, TFGrasp, EquivGraspStd
  data/
    sim_grasp.py         # 合成 RGB-D 抓取场景生成器
    public_datasets.py   # Cornell / Jacquard 数据集读取
  losses.py              # 抓取损失函数
  metrics.py             # 旋转矩形 IoU 与角度评测
scripts/                 # 训练、Cornell 交叉验证、测速与 MuJoCo 仿真脚本
tests/                   # 等变性与部署等价性单元测试
assets/                  # 实验日志 JSON 与图表
```

</details>

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
