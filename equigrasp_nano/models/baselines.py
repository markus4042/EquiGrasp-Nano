"""Robotic grasping baselines and ablation counterparts.

All models return the same output dictionary:
    {'q', 'q_logit', 'cos', 'sin', 'width', 'log_var'}

Included models (for 4-channel RGB-D input):
1. GGCNN (Morrison et al., RSS 2018) - 69,845 params.
2. GRConvNet (Kumra et al., IROS 2020) - 1,898,981 params.
3. MobileNetV3Grasp - 135,157 params, inverted-residual U-Net.
4. PlainNanoGrasp - 49,659 params, non-equivariant Conv2d U-Net counterpart.
5. TFGrasp - 304,829 params, lightweight TF-Grasp-inspired window-attention U-Net.
6. EquivGraspStd - 184,301 params, C4 backbone with a standard 1x1 conv head.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from equigrasp_nano.layers.c4_equiv import C4BatchNorm2d, C4GroupConv2d, C4LiftConv2d
from equigrasp_nano.layers.geofreq_stem import GeoFreqStem
from equigrasp_nano.models.equigrasp_nano import EquiGraspNano


def _format_head_outputs(
    q_logit: torch.Tensor,
    cos_raw: torch.Tensor,
    sin_raw: torch.Tensor,
    w_logit: torch.Tensor,
    log_var_raw: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    return {
        "q": torch.sigmoid(q_logit),
        "q_logit": q_logit,
        "cos": torch.tanh(cos_raw),
        "sin": torch.tanh(sin_raw),
        "width": torch.sigmoid(w_logit),
        "log_var": torch.clamp(log_var_raw, min=-6.0, max=3.0),
    }


class GGCNN(nn.Module):
    """Faithful PyTorch implementation of GG-CNN (Morrison et al., RSS 2018).
    Original filter sizes [32, 16, 8] and kernels [9, 5, 3] (~66K parameters).
    """

    def __init__(self, in_channels: int = 4):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=9, stride=2, padding=4)
        self.conv2 = nn.Conv2d(32, 16, kernel_size=5, stride=2, padding=2)
        self.conv3 = nn.Conv2d(16, 8, kernel_size=3, stride=2, padding=1)

        self.convt1 = nn.ConvTranspose2d(8, 8, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.convt2 = nn.ConvTranspose2d(8, 16, kernel_size=5, stride=2, padding=2, output_padding=1)
        self.convt3 = nn.ConvTranspose2d(16, 32, kernel_size=9, stride=2, padding=4, output_padding=1)

        self.pos_output = nn.Conv2d(32, 1, kernel_size=1)
        self.cos_output = nn.Conv2d(32, 1, kernel_size=1)
        self.sin_output = nn.Conv2d(32, 1, kernel_size=1)
        self.width_output = nn.Conv2d(32, 1, kernel_size=1)
        self.var_output = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        h = F.relu(self.conv3(h))
        h = F.relu(self.convt1(h))
        h = F.relu(self.convt2(h))
        h = F.relu(self.convt3(h))
        return _format_head_outputs(
            self.pos_output(h),
            self.cos_output(h),
            self.sin_output(h),
            self.width_output(h),
            self.var_output(h),
        )


class _ResidualBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + x, inplace=True)


class GRConvNet(nn.Module):
    """Faithful PyTorch implementation of GR-ConvNet (Kumra et al., IROS 2020).
    Default channel_size=32 matches the official ~1.9M parameter architecture.
    """

    def __init__(self, in_channels: int = 4, channel_size: int = 32):
        super().__init__()
        c = channel_size
        self.conv1 = nn.Conv2d(in_channels, c, kernel_size=9, stride=1, padding=4, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c * 2)
        self.conv3 = nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(c * 4)

        self.res = nn.Sequential(*[_ResidualBlock(c * 4) for _ in range(5)])

        self.conv4 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(c * 2)
        self.conv5 = nn.ConvTranspose2d(c * 2, c, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn5 = nn.BatchNorm2d(c)
        self.conv6 = nn.Conv2d(c, c, kernel_size=9, stride=1, padding=4, bias=False)
        self.bn6 = nn.BatchNorm2d(c)

        self.head = nn.Conv2d(c, 5, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = F.relu(self.bn2(self.conv2(h)), inplace=True)
        h = F.relu(self.bn3(self.conv3(h)), inplace=True)
        h = self.res(h)
        h = F.relu(self.bn4(self.conv4(h)), inplace=True)
        h = F.relu(self.bn5(self.conv5(h)), inplace=True)
        h = F.relu(self.bn6(self.conv6(h)), inplace=True)
        out = self.head(h)
        return _format_head_outputs(out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4], out[:, 4:5])


class _InvResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, expand: int = 3):
        super().__init__()
        mid = in_ch * expand
        self.use_res = in_ch == out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.Hardswish(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.Hardswish(inplace=True),
            nn.Conv2d(mid, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


class MobileNetV3Grasp(nn.Module):
    """Lightweight MobileNetV3-style Inverted-Residual U-Net for robotic grasping (~330K params)."""

    def __init__(self, in_channels: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.Hardswish(inplace=True),
        )
        self.enc1 = _InvResBlock(24, 24, expand=2)
        self.enc2 = nn.Sequential(_InvResBlock(24, 40, expand=3), _InvResBlock(40, 40, expand=3))
        self.bot = nn.Sequential(
            _InvResBlock(40, 64, expand=3),
            _InvResBlock(64, 64, expand=3),
            _InvResBlock(64, 64, expand=3),
        )
        self.dec2 = _InvResBlock(64 + 40, 40, expand=2)
        self.dec1 = _InvResBlock(40 + 24, 24, expand=2)
        self.head = nn.Conv2d(24, 5, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bot(F.avg_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], dim=1))
        out = self.head(d1)
        return _format_head_outputs(out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4], out[:, 4:5])


class PlainNanoGrasp(nn.Module):
    """Parameter-matched non-equivariant ablation twin of EquiGrasp-Nano (~52K params).
    Uses standard Conv2d U-Net with the same depth and optional GeoFreqStem, but WITHOUT
    C4 weight sharing or Irrep decoding.
    """

    def __init__(self, in_channels: int = 4, use_geofreq: bool = True):
        super().__init__()
        self.stem = GeoFreqStem(in_channels=in_channels, use_geofreq=use_geofreq)
        c1, c2, c3 = 16, 24, 32
        self.lift = nn.Sequential(
            nn.Conv2d(self.stem.out_channels, c1, 5, padding=2, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )
        self.enc1 = self._block(c1, c1)
        self.enc2 = nn.Sequential(self._block(c1, c2), self._block(c2, c2))
        self.bot = nn.Sequential(self._block(c2, c3), self._block(c3, c3))
        self.dec2 = self._block(c3 + c2, c2)
        self.dec1 = self._block(c2 + c1, c1)
        self.head = nn.Sequential(
            nn.Conv2d(c1, c1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 5, 1),
        )

    @staticmethod
    def _block(in_c: int, out_c: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        e1 = self.enc1(self.lift(self.stem(x)))
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bot(F.avg_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], dim=1))
        out = self.head(d1)
        return _format_head_outputs(out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4], out[:, 4:5])


class _WindowAttentionBlock(nn.Module):
    """Lightweight local-window multi-head self-attention block (Swin / TF-Grasp style)."""

    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ws = window_size
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        ws = self.ws
        # Partition into non-overlapping ws x ws windows
        x_perm = x.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
        nh, nw = h // ws, w // ws
        xw = x_perm.view(b, nh, ws, nw, ws, c).permute(0, 1, 3, 2, 4, 5).reshape(b * nh * nw, ws * ws, c)

        # Window MSA
        h_norm = self.norm1(xw)
        qkv = self.qkv(h_norm).reshape(-1, ws * ws, 3, self.num_heads, c // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * ((c // self.num_heads) ** -0.5)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(-1, ws * ws, c)
        xw = xw + self.proj(out)
        xw = xw + self.mlp(self.norm2(xw))

        # Reverse window partition
        x_out = xw.view(b, nh, nw, ws, ws, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, c)
        return x_out.permute(0, 3, 1, 2).contiguous()


class TFGrasp(nn.Module):
    """Lightweight window-attention U-Net inspired by TF-Grasp (Wang et al., ICRA 2022).
    Uses convolutional patch embedding, local 4x4 window self-attention blocks, and a
    U-Net skip decoder (304,829 parameters; trained from scratch without ImageNet Swin weights).
    """

    def __init__(self, in_channels: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Conv2d(24, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )
        self.attn1 = _WindowAttentionBlock(48, num_heads=4, window_size=4)

        self.down2 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
        )
        self.attn2 = nn.Sequential(
            _WindowAttentionBlock(96, num_heads=4, window_size=4),
            _WindowAttentionBlock(96, num_heads=4, window_size=4),
        )

        self.dec2 = nn.Sequential(
            nn.Conv2d(96 + 48, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(48 + 24, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        self.head = nn.Conv2d(24, 5, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        e1 = self.stem(x)
        e2 = self.attn1(self.down1(e1))
        b = self.attn2(self.down2(e2))
        d2 = self.dec2(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], dim=1))
        out = self.head(d1)
        return _format_head_outputs(out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4], out[:, 4:5])


class EquivGraspStd(nn.Module):
    """Standard C4 group-equivariant backbone with a conventional 1x1 conv head (184,301 params).

    Uses C4 lifting and C4 group convolutions without alternating-irrep angle decoding,
    GeoFreqStem, or structural re-parameterization.
    """

    def __init__(self, in_channels: int = 4, base_channels: int = 12):
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 3
        self.c1 = c1
        self.lift = nn.Sequential(
            C4LiftConv2d(in_channels, c1, kernel_size=5, padding=2, bias=False),
            C4BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.enc1 = self._c4_block(c1, c1)
        self.enc2 = nn.Sequential(self._c4_block(c1, c2), self._c4_block(c2, c2))
        self.bot = nn.Sequential(self._c4_block(c2, c3), self._c4_block(c3, c3))
        self.dec2 = self._c4_block(c3 + c2, c2)
        self.dec1 = self._c4_block(c2 + c1, c1)

        # Standard equivariant-backbone head: group-pool (max over 4 orientations) -> standard 1x1 convs
        # Note: Without alternating irrep, (cos 2theta, sin 2theta) is NOT sign-flip equivariant!
        self.head = nn.Sequential(
            nn.Conv2d(c1 * 4, c1 * 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1 * 2, 5, kernel_size=1),
        )

    @staticmethod
    def _c4_block(in_c: int, out_c: int) -> nn.Sequential:
        return nn.Sequential(
            C4GroupConv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            C4BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        e1 = self.enc1(self.lift(x))
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bot(F.avg_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], dim=1))
        out = self.head(d1)
        return _format_head_outputs(out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4], out[:, 4:5])


def build_model(name: str, in_channels: int = 4) -> nn.Module:
    """Unified factory for all models and ablations."""
    name = name.lower()
    if name == "equigrasp_nano":
        return EquiGraspNano(in_channels=in_channels, base_channels=8, use_geofreq=True)
    if name == "equigrasp_pico":
        return EquiGraspNano(in_channels=in_channels, base_channels=6, use_geofreq=True)
    if name == "equigrasp_small":
        return EquiGraspNano(in_channels=in_channels, base_channels=12, use_geofreq=True)
    if name == "equigrasp_no_geofreq":
        return EquiGraspNano(in_channels=in_channels, base_channels=8, use_geofreq=False)
    if name == "plain_nano":
        return PlainNanoGrasp(in_channels=in_channels, use_geofreq=True)
    if name == "plain_nano_no_geofreq":
        return PlainNanoGrasp(in_channels=in_channels, use_geofreq=False)
    if name == "ggcnn":
        return GGCNN(in_channels=in_channels)
    if name == "grconvnet":
        return GRConvNet(in_channels=in_channels, channel_size=32)
    if name == "mobilenetv3_grasp":
        return MobileNetV3Grasp(in_channels=in_channels)
    if name == "tf_grasp":
        return TFGrasp(in_channels=in_channels)
    if name == "equiv_grasp_std":
        return EquivGraspStd(in_channels=in_channels, base_channels=12)
    raise ValueError(f"Unknown model name: {name}")
