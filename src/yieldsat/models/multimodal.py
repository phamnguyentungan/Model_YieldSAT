"""Plug-and-Play Multimodal Crop Yield Prediction Model (Clay-only, Full, + S1/UAV DA ready)."""

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .clay_encoder import OfficialClayS2MultiLayerAggregator
from .decoder import UperNetDecoder
from .encoders import (
    Auxiliary2DCNN,
    ClayS1BranchEncoder,
    HighResS2SkipEncoder,
    UAVHighResEncoder,
    WeatherCropMLP,
    ZeroInitAttentionFusion,
    ZeroInitFiLMFusion,
)


class MultimodalYieldModel(nn.Module):
    """
    Plug-and-Play Multimodal Crop Yield Architecture:

    Core (always active, shape-invariant across all experiments & DA transfers):
      - Clay v1.5 S2 Multi-Layer Aggregator -> [B, clay_out_dim, 28, 28]
      - Optional HighResS2SkipEncoder -> 10m/20m/40m skip maps
      - UperNetDecoder -> [B, 1, 224, 224]

    Optional Modality Branches (fused via Zero-Init Gated Residual):
      - ADM (DEM + Soil 2D-CNN)       [enabled in `full` mode]
      - Weather (ERA5 + Crop MLP)     [enabled in `full` mode]
      - Sentinel-1 (shared Clay SAR)  [ready for Vietnam Rice DA: `use_s1=True`]
      - UAV (high-res RGB/MS CNN)     [ready for Vietnam Rice DA: `use_uav=True`]
    """

    def __init__(
        self,
        ckpt_path: str = "clay-v1.5.ckpt",
        mode: str = "full",
        use_adm: bool = True,
        use_weather: bool = True,
        use_s1: bool = False,
        use_uav: bool = False,
        use_highres_skip: bool = True,
        weather_input_dim: int = 18,
        weather_out_channels: int = 48,
        adm_in_channels: int = 13,
        adm_out_channels: int = 64,
        s1_out_channels: int = 256,
        uav_in_channels: int = 4,
        uav_out_channels: int = 64,
        num_windows: int = 3,
        clay_target_layers: Sequence[int] = (6, 12, 18, 24),
        clay_embed_dim: int = 1024,
        clay_out_dim: int = 768,
        temporal_aggregation: str = "concat_conv",
        gsd: float = 10.0,
        use_time: bool = True,
        use_latlon: bool = True,
        ppm_reduction_dim: int = 256,
        ppm_bins: Sequence[int] = (1, 2, 3, 6),
        out_channels: int = 1,
        dropout: float = 0.15,
    ):
        super().__init__()
        mode = mode.lower().strip()
        if mode not in ("clay_only", "full"):
            raise ValueError(f"Unsupported mode='{mode}'. Use 'clay_only' or 'full'.")

        self.mode = mode
        if mode == "clay_only":
            use_adm = False
            use_weather = False
            use_s1 = False
            use_uav = False

        self.use_adm = use_adm
        self.use_weather = use_weather
        self.use_s1 = use_s1
        self.use_uav = use_uav
        self.use_highres_skip = use_highres_skip
        self.clay_out_dim = clay_out_dim

        # --- Core S2 Backbone + High-Res Skip + Decoder ---
        self.clay_backbone = OfficialClayS2MultiLayerAggregator(
            ckpt_path=ckpt_path,
            num_windows=num_windows,
            target_layers=clay_target_layers,
            embed_dim=clay_embed_dim,
            out_fused_dim=clay_out_dim,
            temporal_aggregation=temporal_aggregation,
            gsd=gsd,
            use_time=use_time,
            use_latlon=use_latlon,
            dropout=dropout,
        )

        self.highres_s2_skip = (
            HighResS2SkipEncoder(in_channels=num_windows * 10, dropout=dropout)
            if use_highres_skip
            else None
        )

        self.decoder = UperNetDecoder(
            in_channels=clay_out_dim,
            out_channels=out_channels,
            ppm_reduction_dim=ppm_reduction_dim,
            ppm_bins=ppm_bins,
            use_highres_skip=use_highres_skip,
            dropout=dropout,
        )

        # --- Optional Plug-and-Play Modality Branches ---
        if self.use_adm:
            self.adm_cnn = Auxiliary2DCNN(
                in_channels=adm_in_channels,
                out_channels=adm_out_channels,
                dropout=dropout,
            )
            self.adm_gate = ZeroInitAttentionFusion(
                in_channels=adm_out_channels,
                target_channels=clay_out_dim,
                dropout=dropout,
            )
        else:
            self.adm_cnn = None
            self.adm_gate = None

        if self.use_weather:
            self.weather_mlp = WeatherCropMLP(
                input_dim=weather_input_dim,
                out_channels=weather_out_channels,
                dropout=max(dropout, 0.25),
                tile_spatial=False,
            )
            self.weather_gate = ZeroInitFiLMFusion(
                cond_dim=weather_out_channels,
                target_channels=clay_out_dim,
                dropout=dropout,
            )
        else:
            self.weather_mlp = None
            self.weather_gate = None

        if self.use_s1:
            in_concat_dim = len(clay_target_layers) * clay_embed_dim
            self.s1_branch = ClayS1BranchEncoder(
                in_concat_dim=in_concat_dim,
                out_channels=s1_out_channels,
                gsd=gsd,
                dropout=dropout,
            )
            self.s1_gate = ZeroInitAttentionFusion(
                in_channels=s1_out_channels,
                target_channels=clay_out_dim,
                dropout=dropout,
            )
        else:
            self.s1_branch = None
            self.s1_gate = None

        if self.use_uav:
            self.uav_branch = UAVHighResEncoder(
                in_channels=uav_in_channels,
                out_channels=uav_out_channels,
                dropout=dropout,
            )
            self.uav_gate = ZeroInitAttentionFusion(
                in_channels=uav_out_channels,
                target_channels=clay_out_dim,
                dropout=dropout,
            )
            self.uav_skip_gate = (
                ZeroInitAttentionFusion(in_channels=32, target_channels=32, dropout=dropout)
                if use_highres_skip
                else None
            )
        else:
            self.uav_branch = None
            self.uav_gate = None
            self.uav_skip_gate = None

    def get_trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return only trainable parameters & buffers (excludes ~5 GB frozen Clay weights)."""
        frozen_prefix = "clay_backbone.clay."
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if not k.startswith(frozen_prefix)
        }

    def load_trainable_state_dict(
        self, state_dict: Dict[str, torch.Tensor], strict: bool = False
    ) -> Tuple[Sequence[str], Sequence[str]]:
        """Load trainable weights safely (supports adding new S1/UAV branches with strict=False)."""
        incompatible = self.load_state_dict(state_dict, strict=strict)
        missing = [k for k in incompatible.missing_keys if not k.startswith("clay_backbone.clay.")]
        return missing, incompatible.unexpected_keys

    def get_gate_values(self) -> Dict[str, float]:
        """Inspect learned tanh(gate) contribution of each active optional modality."""
        gates: Dict[str, float] = {}
        if self.adm_gate is not None:
            gates["adm"] = self.adm_gate.gate_value()
        if self.weather_gate is not None:
            gates["weather"] = self.weather_gate.gate_value()
        if self.s1_gate is not None:
            gates["s1"] = self.s1_gate.gate_value()
        if self.uav_gate is not None:
            gates["uav"] = self.uav_gate.gate_value()
        return gates

    def forward(
        self,
        s2_windows: torch.Tensor,
        weather: Optional[torch.Tensor] = None,
        adm: Optional[torch.Tensor] = None,
        window_times: Optional[torch.Tensor] = None,
        latlon: Optional[torch.Tensor] = None,
        s1_windows: Optional[torch.Tensor] = None,
        uav: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # 1. Core S2 representation
        f_fused = self.clay_backbone(
            s2_windows, window_times=window_times, latlon=latlon
        )
        skips = self.highres_s2_skip(s2_windows) if self.highres_s2_skip is not None else None

        # 2. Optional Plug-and-Play branches via Zero-Init Gated Residual
        if self.use_adm and self.adm_cnn is not None and adm is not None:
            f_adm = self.adm_cnn(adm)
            f_fused = self.adm_gate(f_fused, f_adm)

        if self.use_weather and self.weather_mlp is not None and weather is not None:
            f_weather = self.weather_mlp(weather)
            f_fused = self.weather_gate(f_fused, f_weather)

        if self.use_s1 and self.s1_branch is not None and s1_windows is not None:
            f_s1 = self.s1_branch(
                s1_windows,
                clay_backbone=self.clay_backbone,
                window_times=window_times,
                latlon=latlon,
            )
            f_fused = self.s1_gate(f_fused, f_s1)

        if self.use_uav and self.uav_branch is not None and uav is not None:
            uav_out = self.uav_branch(uav)
            f_fused = self.uav_gate(f_fused, uav_out["feat_28"])
            if skips is not None and self.uav_skip_gate is not None:
                skips["skip_224"] = self.uav_skip_gate(skips["skip_224"], uav_out["skip_224"])

        # 3. Decode to 224x224 pixel-level yield map
        pred = self.decoder(f_fused, skips=skips)

        if return_features:
            pooled = f_fused.mean(dim=(-2, -1))  # [B, clay_out_dim] for CORAL/MMD DA
            return pred, pooled
        return pred
