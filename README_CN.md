<div align="center">

# EquiGrasp-Nano

纯 PyTorch 实现的轻量级 $C_4$ 等变平面抓取网络：训练参数 48K，部署时可折叠成标准 `Conv2d`（RTX 2000 Ada 实测 658 FPS）。

[![CI](https://github.com/markus4042/EquiGrasp-Nano/actions/workflows/ci.yml/badge.svg)](https://github.com/markus4042/EquiGrasp-Nano/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[English](README.md) | [中文](README_CN.md)

<br>

<img src="assets/figures/mujoco_demo.gif" width="84%" alt="MuJoCo 3D 抓取仿真动画">

*MuJoCo 3.2.7 真实物理仿真：部署态 `EquiGrasp-Nano`（GPU 1.52 ms）根据带噪杂乱 RGB-D 图像单次预测抓取框，随后由 PD 控制器完成抓举（50 组测试成功率 96.0%）。*

</div>

---

## 基本情况

| 项目 | 实测结果 | 备注 |
| --- | --- | --- |
| 参数量（训练 / 部署） | `47,985` / `171,625` | `.deploy()` 会把 4 个方向的卷积核展开成标准 `nn.Conv2d`，导出 TorchScript 约 `737.4 KB` |
| 推理耗时（`128x128`） | GPU `1.52 ms` (658 FPS) / CPU `16.96 ms` (59 FPS) | 相比训练态多分支结构，GPU 快 `8.44x`，CPU 快 `1.78x` |
| $C_4$ 等变误差 | 训练态 `4.32e-7` / 部署态 `5.44e-7` | 纯 PyTorch 实现（不依赖 `escnn` / `e2cnn`），FP32 `eval()` 模式下实测 |
| 抓取表现 | Cornell IW `90.62%` / 杂乱 MuJoCo `96.0%` | 均在 `128x128` RGB-D 下从头训练 |

---

## 为什么这样设计

平行夹爪转 $180^\circ$ 和没转一样（$\pi$ 周期对称）。当输入图像旋转 $90^\circ$ 时，抓取角会变成 $\theta + \pi/2$，对应的双倍角编码刚好整体取反：

$$(\cos 2\theta, \sin 2\theta) \;\mapsto\; (-\cos 2\theta, -\sin 2\theta)$$

如果像常见做法那样，在群卷积主干后面直接做群池化或接普通 $1 \times 1$ 卷积头，旋转 $90^\circ$ 后的这个取反关系就会丢失。这里把最后一层 $C_4$ 特征 $F = (F_0, F_1, F_2, F_3)$ 拆成两路来解码：

- 四方向取均值 $F_{\text{inv}} = \frac{1}{4}(F_0 + F_1 + F_2 + F_3)$，对 $90^\circ$ 旋转保持不变，用来预测抓取质量 $Q$、夹爪宽度 $W$ 和方差项 $\log \sigma^2$。
- 四方向做交替加减 $F_{\text{alt}} = \frac{1}{4}(F_0 - F_1 + F_2 - F_3)$，在图像旋转 $90^\circ$ 时精确变号，再经过两层无偏置 `Tanh` 映射（奇函数，$f(-x) = -f(x)$），直接输出 $(\cos 2\theta, \sin 2\theta)$。

<div align="center">
<img src="assets/figures/architecture.png" width="94%" alt="EquiGrasp-Nano 网络结构">
</div>

前端还带有一个可选的 `GeoFreqStem`：对亮度和深度各做三组固定滤波（$5\times 5$ 局部高通、$1/4$ 归一化拉普拉斯、Sobel 梯度幅值），乘上 6 个可学习的标量系数后拼回原输入。

---

## 安装与使用

```bash
git clone https://github.com/markus4042/EquiGrasp-Nano.git
cd EquiGrasp-Nano
pip install -e .                 # 仅安装核心包
# pip install -e ".[sim,dev]"    # 需要跑 MuJoCo 仿真或 pytest 时加这一行
```

最小调用示例：

```python
import torch
from equigrasp_nano.models import build_equigrasp_nano

model = build_equigrasp_nano("nano", in_channels=4, use_geofreq=True).eval()
x = torch.randn(1, 4, 128, 128)  # 4 通道 RGB-D，长宽需为 4 的倍数

out_train = model(x)             # 输出字典: q, q_logit, cos, sin, width, log_var

# 推理前调用 .deploy()，把群卷积、多分支和 BN 折叠为普通 nn.Conv2d
model.deploy()
out_deploy = model(x)

print("折叠前后最大输出差:", (out_train["cos"] - out_deploy["cos"]).abs().max().item())
```

验证等变误差和折叠等价性：

```bash
python tests/test_equivariance_and_deploy.py
```

---

## 实验数据

### Cornell 真实数据集（885 场景，5 折交叉验证）

所有对比模型均在 `128x128` RGB-D 下从头训练 38 个 epoch，判定标准统一为 `IoU >= 0.25` 且角度误差 `<= 30°`。

| 模型 | 训练参数量 | Image-Wise (IW) % | Object-Wise (OW) % | GPU 延迟 (ms) |
| --- | ---: | ---: | ---: | ---: |
| **EquiGrasp-Nano (Deploy)** | **47,985** *(展开 171.6K)* | **90.62 +/- 4.64** | **89.08 +/- 3.64** | **1.52** (658 FPS) |
| EquiGrasp-Nano (关闭 GeoFreq) | 46,779 | 89.15 +/- 2.51 | 89.72 +/- 0.63 | - |
| EquivGrasp-Std ($C_4$ + 1x1 头) | 184,301 | 91.64 +/- 3.74 | 90.66 +/- 3.34 | 4.56 (219 FPS) |
| MobileNetV3-Grasp | 135,157 | 92.43 +/- 2.28 | 92.99 +/- 1.53 | 2.34 (428 FPS) |
| GR-ConvNet | 1,898,981 | 87.57 +/- 2.29 | 89.29 +/- 4.19 | 1.76 (569 FPS) |
| TF-Grasp-Lite（窗口注意力 U-Net） | 304,829 | 82.94 +/- 3.30 | 84.39 +/- 2.12 | 2.38 (421 FPS) |
| GG-CNN | 69,845 | 74.46 +/- 2.19 | 76.83 +/- 8.33 | 0.59 (1694 FPS) |

<div align="center">
<img src="assets/figures/cornell_qualitative.png" width="96%" alt="Cornell 预测可视化">
</div>

<details>
<summary>查看 Cornell 对比图与评测细节</summary>

<br>

<div align="center">
<img src="assets/figures/cornell_benchmark.png" width="92%" alt="Cornell 5 折对比">
</div>

- 原始 `640x480` 图像按常见开源脚本的做法，以真值抓取框中心为基准裁剪 `320x320`，再缩放到 `128x128`。
- OW 划分按文件夹内每 4 张连续编号（`id // 4`）分组，属于近似按物体划分。
- 每折取验证集上表现最好的 epoch 计入平均。
- 表中的 `TF-Grasp-Lite` 是从头训练的轻量窗口注意力 U-Net，没有用 ImageNet 预训练的 Swin 权重。

</details>

### MuJoCo 3.2.7 抓举测试与推理速度

仿真里由顶视相机拍一帧 RGB-D 做单次抓取预测，再用 PD 控制完成下降、闭合和抬升，最终物体高度超过 `0.11 m` 算成功。测速输入为 `1 x 4 x 128 x 128`，硬件是 RTX 2000 Ada Laptop GPU（FP32）和宿主机 CPU（PyTorch 默认线程）。

| 模型 | 单物体 (30 组) | 3-4 物体杂乱+噪声 (50 组) | GPU (ms / FPS) | CPU (ms / FPS) |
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
<summary>查看合成数据多随机种子测试（种子 42 / 100 / 2026）与速度图</summary>

<br>

训练集为 800 张物体朝向限定在 $[-30^\circ, +30^\circ]$ 的合成图（训练 26 epoch，不做旋转增强），测试集包括同分布 `val_id`、离散 $90^\circ/180^\circ/270^\circ$ 旋转 `rot90`（注意 $180^\circ$ 在 $\pi$ 对称下其实回到了训练区间）、全角度 `full_rot`（$[-\pi/2, \pi/2)$）以及加噪/丢深度的 `degraded`。

| 模型 | 参数量 | `val_id` (%) | `rot90` (%) | `full_rot` (%) | `degraded` (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **EquiGrasp-Nano** | **47,985** | 94.67 +/- 2.59 | 92.17 +/- 2.01 | 93.17 +/- 2.46 | 91.67 +/- 4.09 |
| EquiGrasp-Nano (关闭 GeoFreq) | 46,779 | 95.67 +/- 0.24 | 95.00 +/- 1.47 | 95.33 +/- 1.65 | 95.17 +/- 2.39 |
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

## 局限与实测说明

- 调用 `.deploy()` 提速的代价是把 4 个方向的卷积核显式展开，运行时权重会从 `47,985` 涨到 `171,625`（约 3.58 倍），不过整体 TorchScript 文件仍然只有 `737.4 KB`。
- `GeoFreqStem` 并不是所有场景都涨点：在真实 Cornell IW 上涨了 `+1.47%`，但在干净合成图上反而不如关掉它；如果自己在干净仿真数据上训，直接设 `use_geofreq=False` 就行。
- 如果只看 Cornell 原始准确率，135K 参数的 `MobileNetV3-Grasp`（92.43% IW / 92.99% OW）比本模型更高，代价是训练参数多 2.82 倍、GPU 慢 1.54 倍。
- 网络只保证 $90^\circ$ 倍数旋转下的严格等变（$C_4$ 群），中间角度仍靠网络自己插值学习。
- 输出头里带的 `log_var` 分支虽然参与了联合训练，但在加噪测试集上和实际误差几乎没正相关（Spearman $\rho = -0.058$），目前不能直接拿来做拒识。
- `GG-CNN` 原版没有 BatchNorm，在统一 `AdamW (lr=2.5e-3)` 的合成实验配置下很难收敛，这部分对比仅供参考。

---

<details>
<summary>复现命令与目录结构</summary>

```bash
# 1. 等变性与 .deploy() 单元测试
python tests/test_equivariance_and_deploy.py

# 2. 下载 Cornell 数据集并跑 5 折交叉验证
python scripts/download_cornell.py --out-dir ../datasets/cornell
python scripts/run_cornell_benchmark.py --data-dir ../datasets/cornell --epochs 38

# 3. 合成数据多随机种子实验 + 0-90° 旋转曲线
python scripts/run_journal_experiments.py

# 4. CPU/GPU 测速与 TorchScript 导出
python scripts/benchmark_speed.py

# 5. MuJoCo 3D 单物体与杂乱桌面抓举 + 录制演示动图
python scripts/sim_robot_eval.py --episodes 30
python scripts/sim_clutter_eval.py --episodes 50
python scripts/record_mujoco_gif.py
```

```text
equigrasp_nano/
  layers/
    c4_equiv.py          # C4LiftConv2d, C4GroupConv2d, C4BatchNorm2d, RepC4Block 与 .deploy()
    geofreq_stem.py      # 固定几何滤波前端 + 可学习通道缩放
  models/
    equigrasp_nano.py    # EquiGraspNano 与 C4IrrepGraspHead
    baselines.py         # GGCNN, GRConvNet, MobileNetV3Grasp, PlainNanoGrasp, TFGrasp, EquivGraspStd
  data/
    sim_grasp.py         # 合成 RGB-D 抓取场景生成
    public_datasets.py   # Cornell / Jacquard 数据集读取
  losses.py              # 损失函数
  metrics.py             # 旋转矩形 IoU 与角度评测
scripts/                 # 训练、Cornell 交叉验证、测速与 MuJoCo 脚本
tests/                   # 单元测试
assets/                  # 实验日志 JSON 与图片
```

</details>

## License

MIT，详见 [LICENSE](LICENSE)。
