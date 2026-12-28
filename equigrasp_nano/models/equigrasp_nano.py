"""EquiGrasp-Nano: C4-equivariant planar grasp detection network in pure PyTorch.

Architecture components:
1. C4 group-equivariant backbone:
   Canonical weight sharing over the 4 discrete 90-degree rotations, AvgPool2d
   downsampling, bilinear upsampling (align_corners=False), and shared-stats
   C4BatchNorm2d.
2. C4 irreducible representation (irrep) grasp head:
   - Trivial irrep (F0 + F1 + F2 + F3) / 4 -> grasp quality Q, width W, log_var.
   - Alternating irrep (F0 - F1 + F2 - F3) / 4 -> bias-free Tanh MLP -> (cos 2theta, sin 2theta).
   Under a 90-degree image rotation, theta -> theta + pi/2 flips the sign of
   (cos 2theta, sin 2theta), matching the alternating irrep.
3. GeoFreqStem (optional):
   Fixed isotropic high-pass, Laplacian, and Sobel magnitude cues with 6 learnable
   per-channel scales (for 4-channel RGB-D input).
4. Structural re-parameterization (`.deploy()`):
   Folds multi-branch RepC4 blocks, C4 rotations, and BatchNorm layers into
   standard single-branch `nn.Conv2d` layers for faster inference. Note that
   unfolding the 4 group orientations expands the runtime weight tensor count
   (47,985 canonical training params -> 171,625 unfolded runtime params).
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from equigrasp_nano.layers.c4_equiv import (
    C4BatchNorm2d,
    C4LiftConv2d,
    RepC4Block,
)
from equigrasp_nano.layers.geofreq_stem import GeoFreqStem


class C4IrrepGraspHead(nn.Module):
    """Exact C4 Irreducible Representation Grasp Head.

    Splits a C4-regular feature tensor F of shape (B, C * 4, H, W) into:
    - Trivial irrep F_inv = (F_0 + F_1 + F_2 + F_3) / 4  [invariant under C4]
      -> predicts quality Q, width W, and heteroscedastic uncertainty log(sigma^2).
    - Alternating irrep F_alt = (F_0 - F_1 + F_2 - F_3) / 4 [flips sign under 90 deg rotation]
      -> bias-free odd-activation (Tanh) head predicting (cos 2theta, sin 2theta).
    """

    def __init__(self, canonical_channels: int):
        super().__init__()
        c = canonical_channels
        self.c = c

        # Trivial irrep head: scalar fields (Q, W, log_var)
        self.scalar_head = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, 3, kernel_size=1, bias=True),
        )

        # Alternating irrep head: MUST be bias-free + odd activation (Tanh)
        # so that f(-x) == -f(x) holds identically!
        self.angle_fc1 = nn.Conv2d(c, c, kernel_size=1, bias=False)
        self.angle_fc2 = nn.Conv2d(c, 2, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, c4, h, w = x.shape
        c = self.c
        f = x.reshape(b, c, 4, h, w)

        # Trivial irrep: invariant to cyclic permutation of the 4 orientations
        f_inv = 0.25 * (f[:, :, 0] + f[:, :, 1] + f[:, :, 2] + f[:, :, 3])
        # Alternating irrep: flips sign under 90-degree (1-step) cyclic permutation
        f_alt = 0.25 * (f[:, :, 0] - f[:, :, 1] + f[:, :, 2] - f[:, :, 3])

        scalar_out = self.scalar_head(f_inv)
        q_logit = scalar_out[:, 0:1]
        w_logit = scalar_out[:, 1:2]
        log_var = torch.clamp(scalar_out[:, 2:3], min=-6.0, max=3.0)

        angle_feat = torch.tanh(self.angle_fc1(f_alt))
        angle_out = torch.tanh(self.angle_fc2(angle_feat))
        cos_2t = angle_out[:, 0:1]
        sin_2t = angle_out[:, 1:2]

        return {
            "q": torch.sigmoid(q_logit),
            "q_logit": q_logit,
            "cos": cos_2t,
            "sin": sin_2t,
            "width": torch.sigmoid(w_logit),
            "log_var": log_var,
        }


class EquiGraspNano(nn.Module):
    """U-Net style C4-equivariant grasp detection network.

    Default `base_channels=8` has 47,985 canonical trainable parameters (171,625
    unfolded parameters after `.deploy()`), with 32 -> 48 -> 64 orientation-resolved
    channels across the 3 U-Net stages.
    """

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 8,
        use_geofreq: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.use_geofreq = use_geofreq
        self.is_deployed = False

        c1 = base_channels
        c2 = int(round(base_channels * 1.5))
        c3 = base_channels * 2

        # 1. Geometry & Illumination-Invariant Stem (exact C4-equivariant)
        self.stem = GeoFreqStem(in_channels=in_channels, use_geofreq=use_geofreq)

        # 2. C4 Lifting Layer (Z^2 -> C4 x Z^2)
        self.lift_conv = C4LiftConv2d(self.stem.out_channels, c1, kernel_size=5, padding=2, bias=False)
        self.lift_bn = C4BatchNorm2d(c1)
        self.lift_act = nn.SiLU(inplace=True)
        self.deployed_lift: nn.Conv2d | None = None

        # 3. Encoder (AvgPool2d(2) preserves exact C4 equivariance on even H, W)
        self.enc1 = RepC4Block(c1, c1, depthwise=False)
        self.down1 = nn.AvgPool2d(kernel_size=2, stride=2)

        self.enc2_a = RepC4Block(c1, c2, depthwise=False)
        self.enc2_b = RepC4Block(c2, c2, depthwise=True)
        self.down2 = nn.AvgPool2d(kernel_size=2, stride=2)

        # 4. Bottleneck
        self.bot1 = RepC4Block(c2, c3, depthwise=False)
        self.bot2 = RepC4Block(c3, c3, depthwise=False)
        self.bot3 = RepC4Block(c3, c3, depthwise=True)

        # 5. Decoder (bilinear align_corners=False preserves exact C4 equivariance)
        self.dec2 = RepC4Block(c3 + c2, c2, depthwise=False)
        self.dec1 = RepC4Block(c2 + c1, c1, depthwise=False)

        # 6. Exact C4 Irrep Grasp Head
        self.head = C4IrrepGraspHead(c1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        s = self.stem(x)

        if self.deployed_lift is not None:
            e1 = self.lift_act(self.deployed_lift(s))
        else:
            e1 = self.lift_act(self.lift_bn(self.lift_conv(s)))

        e1 = self.enc1(e1)
        e2 = self.enc2_b(self.enc2_a(self.down1(e1)))
        b = self.bot3(self.bot2(self.bot1(self.down2(e2))))

        u2 = F.interpolate(b, scale_factor=2.0, mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = F.interpolate(d2, scale_factor=2.0, mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        return self.head(d1)

    def deploy(self) -> "EquiGraspNano":
        """Switch model to inference-optimized single-branch standard Conv2d form."""
        if self.is_deployed:
            return self
        self.eval()
        self.deployed_lift = self.lift_conv.deploy(self.lift_bn)
        del self.lift_conv, self.lift_bn

        for m in [self.enc1, self.enc2_a, self.enc2_b, self.bot1, self.bot2, self.bot3, self.dec2, self.dec1]:
            m.deploy()

        self.is_deployed = True
        return self


def build_equigrasp_nano(
    variant: str = "nano",
    in_channels: int = 4,
    use_geofreq: bool = True,
) -> EquiGraspNano:
    """Factory for EquiGrasp-Nano variants:
    - 'pico':  base_channels=6  (~28K canonical params)
    - 'nano':  base_channels=8  (~48K canonical params) [default]
    - 'small': base_channels=12 (~105K canonical params)
    """
    cfg = {"pico": 6, "nano": 8, "small": 12}
    if variant not in cfg:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list(cfg.keys())}.")
    return EquiGraspNano(
        in_channels=in_channels,
        base_channels=cfg[variant],
        use_geofreq=use_geofreq,
    )
