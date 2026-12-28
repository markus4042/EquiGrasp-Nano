"""Zero-dependency Exact C4 Discrete Rotation-Equivariant Layers with
Lossless Inference-Time Structural Re-parameterization.

Mathematical guarantee:
Let R_k denote counter-clockwise rotation by k * 90 deg (torch.rot90(x, k, (-2, -1))).
For a C4-regular feature tensor F of shape (B, C * 4, H, W), viewed as (B, C, 4, H, W),
the regular group action is:
    (rho_reg(R_k) F)[:, c, r] = R_k( F[:, c, (r - k) mod 4] )

Every layer in this module satisfies:
    Layer(rho(R_k) X) == rho(R_k) Layer(X)   up to float32 machine precision (~1e-6).

At deployment time, calling `.deploy()` algebraically folds all rotated weight banks,
multi-branch 3x3 / 1x1 / identity skip connections, and BatchNorm layers into a single
standard `nn.Conv2d` per block — achieving zero custom-op overhead and full ONNX/TensorRT
compatibility with mathematically identical outputs.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _fuse_conv_bn_weights(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    bn: nn.BatchNorm2d,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold a standard BatchNorm2d into a Conv2d (weight, bias)."""
    if bias is None:
        bias = torch.zeros(weight.shape[0], device=weight.device, dtype=weight.dtype)
    gamma = bn.weight
    beta = bn.bias
    mean = bn.running_mean
    var = bn.running_var
    eps = bn.eps
    std = torch.sqrt(var + eps)
    scale = gamma / std
    fused_weight = weight * scale.reshape(-1, 1, 1, 1)
    fused_bias = (bias - mean) * scale + beta
    return fused_weight, fused_bias


class C4BatchNorm2d(nn.Module):
    """Exact C4-equivariant BatchNorm2d sharing statistics and affine parameters
    across all 4 discrete orientation channels.
    """

    def __init__(self, num_channels: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.num_channels = num_channels
        self.bn = nn.BatchNorm2d(num_channels, eps=eps, momentum=momentum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C * 4, H, W) -> (B, C, 4 * H, W)
        b, c4, h, w = x.shape
        c = self.num_channels
        assert c4 == c * 4, f"Expected {c * 4} channels, got {c4}"
        x_reshaped = x.reshape(b, c, 4 * h, w)
        y = self.bn(x_reshaped)
        return y.reshape(b, c4, h, w)

    def get_expanded_params(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Return (gamma, beta, mean, var, eps) expanded to (C * 4,) for Conv+BN fusion."""
        gamma = self.bn.weight.repeat_interleave(4)
        beta = self.bn.bias.repeat_interleave(4)
        mean = self.bn.running_mean.repeat_interleave(4)
        var = self.bn.running_var.repeat_interleave(4)
        return gamma, beta, mean, var, self.bn.eps


class C4LiftConv2d(nn.Module):
    """Lifting Convolution from Z^2 (scalar/RGB-D input) to C4 x Z^2 regular representation.

    Learns only 1 canonical kernel bank of shape (C_out, C_in, k, k) and generates all 4
    rotated orientations dynamically via exact 90-degree rotations (4x parameter savings).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int | None = None,
        bias: bool = False,
    ):
        super().__init__()
        assert kernel_size % 2 == 1, "Odd kernel size required for exact C4 equivariance."
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2 if padding is None else padding

        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

        self.deployed_conv: nn.Conv2d | None = None

    def reset_parameters(self) -> None:
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def build_expanded_kernel(self) -> Tuple[torch.Tensor, torch.Tensor | None]:
        # Stack 4 rotated versions along orientation axis: (C_out, 4, C_in, k, k)
        rotated = [torch.rot90(self.weight, k=r, dims=(-2, -1)) for r in range(4)]
        w_exp = torch.stack(rotated, dim=1).reshape(
            self.out_channels * 4, self.in_channels, self.kernel_size, self.kernel_size
        )
        b_exp = self.bias.repeat_interleave(4) if self.bias is not None else None
        return w_exp, b_exp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed_conv is not None:
            return self.deployed_conv(x)
        w_exp, b_exp = self.build_expanded_kernel()
        return F.conv2d(x, w_exp, b_exp, stride=1, padding=self.padding)

    def deploy(self, bn: C4BatchNorm2d | None = None) -> nn.Conv2d:
        """Fold C4 rotated filter bank (and optional C4BatchNorm2d) into a single nn.Conv2d."""
        w_exp, b_exp = self.build_expanded_kernel()
        if b_exp is None:
            b_exp = torch.zeros(w_exp.shape[0], device=w_exp.device, dtype=w_exp.dtype)
        if bn is not None:
            gamma, beta, mean, var, eps = bn.get_expanded_params()
            scale = gamma / torch.sqrt(var + eps)
            w_exp = w_exp * scale.reshape(-1, 1, 1, 1)
            b_exp = (b_exp - mean) * scale + beta
        conv = nn.Conv2d(
            self.in_channels,
            self.out_channels * 4,
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.padding,
            bias=True,
        ).to(w_exp.device)
        with torch.no_grad():
            conv.weight.copy_(w_exp)
            conv.bias.copy_(b_exp)
        self.deployed_conv = conv
        return conv


class C4GroupConv2d(nn.Module):
    """Exact C4 Group Convolution on C4 x Z^2 regular feature maps.

    Supports both full group convolution (`groups=1`) and depthwise group convolution
    (`depthwise=True`, where each canonical channel convolves independently across its
    own 4 orientation channels, saving massive parameters and FLOPs).

    Input shape:  (B, C_in * 4, H, W)
    Output shape: (B, C_out * 4, H, W)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int | None = None,
        depthwise: bool = False,
        bias: bool = False,
    ):
        super().__init__()
        assert kernel_size % 2 == 1, "Odd kernel size required for exact C4 equivariance."
        if depthwise:
            assert in_channels == out_channels, "Depthwise C4GroupConv2d requires in_channels == out_channels."
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2 if padding is None else padding
        self.depthwise = depthwise

        if depthwise:
            # Canonical weight per channel: (C, 4, k, k) — orientation-coupled depthwise
            self.weight = nn.Parameter(
                torch.empty(out_channels, 1, 4, kernel_size, kernel_size)
            )
            self.conv_groups = out_channels
        else:
            # Canonical weight: (C_out, C_in, 4, k, k)
            self.weight = nn.Parameter(
                torch.empty(out_channels, in_channels, 4, kernel_size, kernel_size)
            )
            self.conv_groups = 1

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

        self.deployed_conv: nn.Conv2d | None = None

    def reset_parameters(self) -> None:
        fan_out = self.out_channels * 4 * self.kernel_size * self.kernel_size
        std = math.sqrt(2.0 / fan_out)
        with torch.no_grad():
            self.weight.normal_(0.0, std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def build_expanded_kernel(self) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """Construct the exact C4-equivariant (C_out*4, C_in_per_group*4, k, k) kernel.

        For output orientation r_out and input orientation r_in:
            K[c_out, r_out, c_in, r_in] = rot90(W[c_out, c_in, (r_in - r_out) mod 4], r_out)
        """
        c_out, c_in_g, _, k, _ = self.weight.shape
        blocks = []
        for r_out in range(4):
            # Permute orientation index: idx[r_in] = (r_in - r_out) mod 4
            perm = [(r_in - r_out) % 4 for r_in in range(4)]
            w_perm = self.weight[:, :, perm, :, :]  # (c_out, c_in_g, 4, k, k)
            w_rot = torch.rot90(w_perm, k=r_out, dims=(-2, -1))
            blocks.append(w_rot)
        # Stack along r_out: (c_out, 4, c_in_g, 4, k, k) -> (c_out*4, c_in_g*4, k, k)
        w_exp = torch.stack(blocks, dim=1).reshape(c_out * 4, c_in_g * 4, k, k)
        b_exp = self.bias.repeat_interleave(4) if self.bias is not None else None
        return w_exp, b_exp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed_conv is not None:
            return self.deployed_conv(x)
        w_exp, b_exp = self.build_expanded_kernel()
        return F.conv2d(x, w_exp, b_exp, stride=1, padding=self.padding, groups=self.conv_groups)


class RepC4Block(nn.Module):
    """Structurally Re-parameterizable Exact C4-Equivariant Block.

    Training graph (rich multi-branch gradient flow):
        y = act( BN(C4Conv_3x3(x)) + BN(C4Conv_1x1(x)) + [BN(x) if in_ch == out_ch] )

    Deployment graph (after `.deploy()`):
        y = act( SingleStandardConv2d_3x3(x) )

    Mathematically identical up to float32 rounding (~1e-5), with zero custom ops!
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depthwise: bool = False,
        act: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.depthwise = depthwise
        self.use_identity = in_channels == out_channels

        self.conv3x3 = C4GroupConv2d(
            in_channels, out_channels, kernel_size=3, padding=1, depthwise=depthwise, bias=False
        )
        self.bn3x3 = C4BatchNorm2d(out_channels)

        self.conv1x1 = C4GroupConv2d(
            in_channels, out_channels, kernel_size=1, padding=0, depthwise=depthwise, bias=False
        )
        self.bn1x1 = C4BatchNorm2d(out_channels)

        if self.use_identity:
            self.bn_id = C4BatchNorm2d(out_channels)
        else:
            self.bn_id = None

        self.act = nn.SiLU(inplace=True) if act else nn.Identity()
        self.deployed_conv: nn.Conv2d | None = None

    def _fuse_branch(
        self, w: torch.Tensor, bn: C4BatchNorm2d
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gamma, beta, mean, var, eps = bn.get_expanded_params()
        scale = gamma / torch.sqrt(var + eps)
        fused_w = w * scale.reshape(-1, 1, 1, 1)
        fused_b = -mean * scale + beta
        return fused_w, fused_b

    def get_equivalent_kernel_bias(self) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1) 3x3 branch
        w3_raw, _ = self.conv3x3.build_expanded_kernel()
        w3, b3 = self._fuse_branch(w3_raw, self.bn3x3)

        # 2) 1x1 branch (zero-padded to 3x3)
        w1_raw, _ = self.conv1x1.build_expanded_kernel()
        w1_pad = F.pad(w1_raw, [1, 1, 1, 1])
        w1, b1 = self._fuse_branch(w1_pad, self.bn1x1)

        total_w = w3 + w1
        total_b = b3 + b1

        # 3) Identity skip branch
        if self.use_identity and self.bn_id is not None:
            c_out_4, c_in_g_4, _, _ = total_w.shape
            w_id = torch.zeros_like(total_w)
            if self.depthwise:
                # Groups = out_channels; each group has 4 in and 4 out channels
                for c in range(self.out_channels):
                    for r in range(4):
                        w_id[c * 4 + r, r, 1, 1] = 1.0
            else:
                for i in range(c_out_4):
                    w_id[i, i, 1, 1] = 1.0
            wid, bid = self._fuse_branch(w_id, self.bn_id)
            total_w = total_w + wid
            total_b = total_b + bid

        return total_w, total_b

    def deploy(self) -> None:
        if self.deployed_conv is not None:
            return
        w, b = self.get_equivalent_kernel_bias()
        conv = nn.Conv2d(
            self.in_channels * 4,
            self.out_channels * 4,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=self.conv3x3.conv_groups,
            bias=True,
        ).to(w.device)
        with torch.no_grad():
            conv.weight.copy_(w)
            conv.bias.copy_(b)
        self.deployed_conv = conv
        # Free training branches
        del self.conv3x3, self.bn3x3, self.conv1x1, self.bn1x1
        if self.bn_id is not None:
            del self.bn_id
        self.bn_id = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed_conv is not None:
            return self.act(self.deployed_conv(x))
        out = self.bn3x3(self.conv3x3(x)) + self.bn1x1(self.conv1x1(x))
        if self.use_identity and self.bn_id is not None:
            out = out + self.bn_id(x)
        return self.act(out)
