"""Pyramid Pooling Module (PPM) and UperNet-style Upsampling Decoder with 10m Skips."""

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _best_num_groups(channels: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class PyramidPoolingModule(nn.Module):
    """Multi-scale spatial context aggregation at bin sizes (1, 2, 3, 6)."""

    def __init__(
        self,
        in_dim: int = 768,
        reduction_dim: int = 256,
        bins: Sequence[int] = (1, 2, 3, 6),
    ):
        super().__init__()
        num_groups = _best_num_groups(reduction_dim)
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(b),
                    nn.Conv2d(in_dim, reduction_dim, kernel_size=1, bias=False),
                    # GroupNorm instead of BatchNorm2d: safe even when B_local=1 at 1x1 pooling
                    nn.GroupNorm(num_groups, reduction_dim),
                    nn.ReLU(inplace=True),
                )
                for b in bins
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        out = [x]
        for stage in self.stages:
            pooled = stage(x)
            out.append(
                F.interpolate(pooled, size=(h, w), mode="bilinear", align_corners=False)
            )
        return torch.cat(out, dim=1)


class UperNetDecoder(nn.Module):
    """
    PPM + progressive 8x bilinear upsampling decoder (28x28 -> 56x56 -> 112x112 -> 224x224)
    with optional multi-scale 10m skip connections to preserve sharp subfield yield patterns.
    """

    def __init__(
        self,
        in_channels: int = 768,
        out_channels: int = 1,
        ppm_reduction_dim: int = 256,
        ppm_bins: Sequence[int] = (1, 2, 3, 6),
        use_highres_skip: bool = True,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.use_highres_skip = use_highres_skip
        ppm_out_dim = in_channels + (ppm_reduction_dim * len(ppm_bins))

        self.ppm = PyramidPoolingModule(
            in_dim=in_channels,
            reduction_dim=ppm_reduction_dim,
            bins=ppm_bins,
        )

        bottleneck_layers = [
            nn.Conv2d(ppm_out_dim, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            bottleneck_layers.append(nn.Dropout2d(p=dropout))
        self.bottleneck = nn.Sequential(*bottleneck_layers)

        in_56 = 256 + (128 if use_highres_skip else 0)
        self.up_56 = nn.Sequential(
            nn.Conv2d(in_56, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        in_112 = 128 + (64 if use_highres_skip else 0)
        self.up_112 = nn.Sequential(
            nn.Conv2d(in_112, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        in_224 = 64 + (32 if use_highres_skip else 0)
        self.up_224 = nn.Sequential(
            nn.Conv2d(in_224, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=1),
        )

    def init_output_bias(self, value: float) -> None:
        """Initialize final regression head bias to training-set mean yield (t/ha)."""
        final_conv = self.up_224[-1]
        if isinstance(final_conv, nn.Conv2d) and final_conv.bias is not None:
            nn.init.constant_(final_conv.bias, float(value))

    def forward(
        self,
        x: torch.Tensor,
        skips: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        feat = self.bottleneck(self.ppm(x))

        feat = F.interpolate(feat, scale_factor=2, mode="bilinear", align_corners=False)  # 56x56
        if self.use_highres_skip and skips is not None and "skip_56" in skips:
            feat = torch.cat([feat, skips["skip_56"]], dim=1)
        feat = self.up_56(feat)

        feat = F.interpolate(feat, scale_factor=2, mode="bilinear", align_corners=False)  # 112x112
        if self.use_highres_skip and skips is not None and "skip_112" in skips:
            feat = torch.cat([feat, skips["skip_112"]], dim=1)
        feat = self.up_112(feat)

        feat = F.interpolate(feat, scale_factor=2, mode="bilinear", align_corners=False)  # 224x224
        if self.use_highres_skip and skips is not None and "skip_224" in skips:
            feat = torch.cat([feat, skips["skip_224"]], dim=1)
        return self.up_224(feat)
