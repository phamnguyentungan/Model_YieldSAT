"""Modality encoders and Plug-and-Play Zero-Init Attention & FiLM Fusion."""

from typing import Dict, Optional

import torch
import torch.nn as nn

from yieldsat.data.constants import CLAY_MEAN, CLAY_STD


class ZeroInitAttentionFusion(nn.Module):
    """
    Plug-and-Play Spatial-Channel Attention Fusion with a zero-initialized gate:
        out = base + tanh(gate) * (c_att * s_att * proj(extra))

    - Channel Attention (SE-style): reweights each feature channel based on global
      context of both `base` and `extra`.
    - Spatial Attention (CBAM-style): produces a [B, 1, H, W] spatial importance map
      so the model can trust auxiliary branches (e.g. ADM or S1) more at cloudy/difficult pixels.
    - Zero-init `gate`: contributes 0.0 at epoch 0 so pretrained Core weights are
      preserved intact when plugging in new modalities during Domain Adaptation.
      Train `gate` with higher LR (e.g. 20x) and zero weight_decay so it opens freely.
    """

    def __init__(
        self,
        in_channels: int,
        target_channels: int,
        reduction: int = 8,
        dropout: float = 0.05,
    ):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, target_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(target_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        layers.append(nn.Conv2d(target_channels, target_channels, kernel_size=1, bias=True))
        self.proj = nn.Sequential(*layers)

        hidden = max(16, target_channels // reduction)
        self.channel_att = nn.Sequential(
            nn.Linear(target_channels * 2, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, target_channels, bias=True),
            nn.Sigmoid(),
        )

        self.spatial_att = nn.Sequential(
            nn.Conv2d(4, 1, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )

        self.gate = nn.Parameter(torch.zeros(1))

    def gate_value(self) -> float:
        return float(torch.tanh(self.gate).detach().item())

    def forward(self, base: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        feat = self.proj(extra)

        # Channel attention [B, C, 1, 1]
        gap_base = base.mean(dim=(-2, -1))
        gap_feat = feat.mean(dim=(-2, -1))
        c_att = self.channel_att(torch.cat([gap_base, gap_feat], dim=1)).unsqueeze(-1).unsqueeze(-1)

        # Spatial attention [B, 1, H, W]
        s_in = torch.cat(
            [
                base.mean(dim=1, keepdim=True),
                base.amax(dim=1, keepdim=True),
                feat.mean(dim=1, keepdim=True),
                feat.amax(dim=1, keepdim=True),
            ],
            dim=1,
        )
        s_att = self.spatial_att(s_in)

        return base + torch.tanh(self.gate) * (c_att * s_att * feat)


# Backward-compatible alias
ZeroInitGatedResidual = ZeroInitAttentionFusion


class ZeroInitFiLMFusion(nn.Module):
    """
    Plug-and-Play Feature-wise Linear Modulation (FiLM) with a zero-initialized gate:
        out = base * (1 + tanh(gate) * gamma(cond)) + tanh(gate) * beta(cond)

    Ideal for 1D field-level conditioning vectors such as 3-stage seasonal Weather + Crop metadata,
    modulating each Clay spatial feature channel according to growing-season climate.
    """

    def __init__(self, cond_dim: int, target_channels: int, dropout: float = 0.1):
        super().__init__()
        self.film_net = nn.Sequential(
            nn.Linear(cond_dim, target_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(target_channels, target_channels * 2),
        )
        self.gate = nn.Parameter(torch.zeros(1))

    def gate_value(self) -> float:
        return float(torch.tanh(self.gate).detach().item())

    def forward(self, base: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if cond.ndim == 4:
            cond = cond.mean(dim=(-2, -1))
        gamma_beta = self.film_net(cond)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        g = torch.tanh(self.gate)
        return base * (1.0 + g * gamma) + g * beta


class HighResS2SkipEncoder(nn.Module):
    """
    10m multi-scale CNN encoder operating on Sentinel-2 temporal stacks PLUS physical
    vegetation/moisture indices (NDVI, NDRE, NDWI) computed per window at 10m resolution.

    No Dropout2d is applied on these high-res skip features to preserve sharp pixel regression.

    Input:  s2_windows [B, W, 10, 224, 224] -> augmented with [NDVI, NDRE, NDWI] -> [B, W*13, 224, 224]
    Output: dict of skip feature maps at 224x224 (32ch), 112x112 (64ch), 56x56 (128ch).
    """

    def __init__(self, num_windows: int = 6):
        super().__init__()
        in_channels = int(num_windows) * 13  # 10 S2 bands + NDVI + NDRE + NDWI per window

        self.register_buffer(
            "clay_mean",
            torch.tensor(CLAY_MEAN, dtype=torch.float32).view(1, 1, 10, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "clay_std",
            torch.tensor(CLAY_STD, dtype=torch.float32).view(1, 1, 10, 1, 1),
            persistent=False,
        )

        self.stage_224 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage_112 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage_56 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

    def _append_spectral_indices(self, s2_windows: torch.Tensor) -> torch.Tensor:
        """Compute NDVI, NDRE, NDWI from Clay-normalized S2 bands (B04=2, B05=3, B08=6, B11=8)."""
        mean = self.clay_mean.to(device=s2_windows.device, dtype=s2_windows.dtype)
        std = self.clay_std.to(device=s2_windows.device, dtype=s2_windows.dtype)
        raw = (s2_windows * std + mean).clamp(min=0.0)

        red = raw[:, :, 2:3]
        re1 = raw[:, :, 3:4]
        nir = raw[:, :, 6:7]
        swir16 = raw[:, :, 8:9]

        eps = 1e-4
        ndvi = (nir - red) / (nir + red + eps)
        ndre = (nir - re1) / (nir + re1 + eps)
        ndwi = (nir - swir16) / (nir + swir16 + eps)
        return torch.cat([s2_windows, ndvi, ndre, ndwi], dim=2)

    def forward(self, s2_windows: torch.Tensor) -> Dict[str, torch.Tensor]:
        enriched = self._append_spectral_indices(s2_windows)
        b, w, c, h, wd = enriched.shape
        x = enriched.reshape(b, w * c, h, wd)
        s224 = self.stage_224(x)
        s112 = self.stage_112(s224)
        s56 = self.stage_56(s112)
        return {"skip_224": s224, "skip_112": s112, "skip_56": s56}


class WeatherCropMLP(nn.Module):
    """Encodes seasonal + 3-stage weather + crop metadata into a compact embedding."""

    def __init__(
        self,
        input_dim: int = 30,
        out_channels: int = 48,
        target_size: int = 28,
        dropout: float = 0.2,
        tile_spatial: bool = False,
    ):
        super().__init__()
        self.target_size = target_size
        self.tile_spatial = tile_spatial
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(64, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.mlp(x)
        if self.tile_spatial:
            return (
                feat.unsqueeze(-1)
                .unsqueeze(-1)
                .expand(-1, -1, self.target_size, self.target_size)
            )
        return feat


class Auxiliary2DCNN(nn.Module):
    """
    Multi-scale 2D-CNN encoder for DEM (5ch) + Soil (8ch) rasters.
    Produces both 28x28 semantic features AND high-res 10m/20m/40m skip maps so
    micro-topography (dem, slope, twi) and soil properties directly sharpen pixel predictions.
    """

    def __init__(self, in_channels: int = 13, out_channels: int = 64):
        super().__init__()
        self.stage_224 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage_112 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage_56 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.stage_28 = nn.Sequential(
            nn.Conv2d(128, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        s224 = self.stage_224(x)
        s112 = self.stage_112(s224)
        s56 = self.stage_56(s112)
        s28 = self.stage_28(s56)
        return {"skip_224": s224, "skip_112": s112, "skip_56": s56, "feat_28": s28}


class ClayS1BranchEncoder(nn.Module):
    """
    Plug-and-Play Sentinel-1 (VV, VH) branch sharing the frozen Clay v1.5 backbone.
    Ready for Vietnam Rice Domain Adaptation (cloud-penetrating SAR imagery).
    """

    def __init__(
        self,
        in_concat_dim: int,
        out_channels: int = 256,
        gsd: float = 10.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.gsd = float(gsd)
        layers = [
            nn.Conv2d(in_concat_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.proj = nn.Sequential(*layers)

    def forward(
        self,
        s1_windows: torch.Tensor,
        clay_backbone,
        window_times: Optional[torch.Tensor] = None,
        latlon: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_win = s1_windows.shape[1]
        maps = []
        for w in range(num_win):
            w_time = window_times[:, w] if window_times is not None else None
            raw = clay_backbone.extract_frozen_window_layers(
                s1_windows[:, w],
                waves=clay_backbone.s1_waves,
                gsd=self.gsd,
                win_time=w_time,
                latlon=latlon,
                platform="sentinel-1-rtc",
            )
            maps.append(self.proj(raw))
        return torch.stack(maps, dim=0).mean(dim=0)


class UAVHighResEncoder(nn.Module):
    """
    Plug-and-Play High-Resolution UAV branch (RGB / Multispectral aligned to 224x224).
    Produces a 28x28 semantic feature map + optional 224x224 fine-grained residual.
    Ready for Vietnam Rice Domain Adaptation.
    """

    def __init__(self, in_channels: int = 4, out_channels: int = 64):
        super().__init__()
        self.stage_224 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, uav: torch.Tensor) -> Dict[str, torch.Tensor]:
        s224 = self.stage_224(uav)
        s28 = self.downsample(s224)
        return {"feat_28": s28, "skip_224": s224}
