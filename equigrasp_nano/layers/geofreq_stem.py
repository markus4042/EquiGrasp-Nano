"""C4-equivariant geometric feature stem (GeoFreqStem).

Extracts 3 fixed isotropic geometric cues per scalar input stream (luminance and/or depth):
1. Local high-pass residual: I - AvgPool_5x5(I)
2. Normalized discrete Laplacian (1/4-scaled 4-neighbor kernel)
3. Sobel gradient magnitude: sqrt(Gx^2 + Gy^2 + eps)

The cues are passed through tanh(2 * cues) and scaled by 6 learnable per-channel
scalars (3 for single-stream RGB or Depth input) before concatenation with the
raw input channels. Replicate padding and symmetric odd kernels preserve exact
C4 equivariance.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeoFreqStem(nn.Module):
    """Fixed isotropic geometric cue stem with learnable per-channel scaling.

    For RGB-D input (B, 4, H, W), computes luminance L from RGB and uses depth D
    directly, extracting [high_pass, laplacian, sobel_magnitude] from each stream
    (6 cue channels, 6 learnable scalar scales) and concatenating with the input.
    """

    def __init__(self, in_channels: int = 4, use_geofreq: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.use_geofreq = use_geofreq

        if not use_geofreq:
            self.out_channels = in_channels
            return

        # Number of scalar streams to extract geometric cues from:
        # RGB-D (4) -> luminance + depth (2 streams -> 6 cue channels)
        # RGB (3) or Depth (1) -> 1 stream -> 3 cue channels
        self.num_streams = 2 if in_channels == 4 else 1
        self.out_channels = in_channels + 3 * self.num_streams

        # Fixed C4-invariant isotropic Laplacian kernel (normalized by 1/4 for O(1) scale)
        lap = torch.tensor(
            [[0.0, 0.25, 0.0], [0.25, -1.0, 0.25], [0.0, 0.25, 0.0]], dtype=torch.float32
        ).view(1, 1, 3, 3)

        # Fixed Sobel X & Y kernels (magnitude sqrt(gx^2 + gy^2 + eps) is C4-equivariant!)
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 4.0
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 4.0

        self.register_buffer("lap_kernel", lap)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

        # Learnable per-channel scale (scalars are trivially C4-equivariant)
        self.cue_scale = nn.Parameter(torch.ones(1, 3 * self.num_streams, 1, 1) * 0.25)

    def _extract_cues(self, scalar_map: torch.Tensor) -> torch.Tensor:
        # scalar_map: (B, 1, H, W)
        # 1. Local illumination/depth residual (5x5 box average with replicate padding)
        local_mean = F.avg_pool2d(
            F.pad(scalar_map, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1
        )
        high_pass = scalar_map - local_mean

        # 2. Isotropic Laplacian
        padded = F.pad(scalar_map, (1, 1, 1, 1), mode="replicate")
        lap = F.conv2d(padded, self.lap_kernel)

        # 3. Isotropic Gradient Magnitude
        gx = F.conv2d(padded, self.sobel_x)
        gy = F.conv2d(padded, self.sobel_y)
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-6)

        return torch.cat([high_pass, lap, grad_mag], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_geofreq:
            return x

        if self.in_channels == 4:
            # RGB luminance + Depth
            lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            depth = x[:, 3:4]
            cues = torch.cat([self._extract_cues(lum), self._extract_cues(depth)], dim=1)
        elif self.in_channels == 3:
            lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            cues = self._extract_cues(lum)
        else:
            cues = self._extract_cues(x[:, 0:1])

        return torch.cat([x, torch.tanh(2.0 * cues) * self.cue_scale], dim=1)
