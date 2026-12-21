"""Plug-and-Play Multimodal Crop Yield Prediction Model (Clay-only, Full, + S1/UAV DA ready)."""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
      - HighResS2SkipEncoder (10m S2 + NDVI/NDRE/NDWI) -> 10m/20m/40m skip maps
      - UperNetDecoder -> [B, 1, 224, 224]

    Optional Modality Branches (fused via Zero-Init Attention / FiLM):
      - ADM (DEM + Soil multi-scale 2D-CNN) -> 28x28 + 10m/20m/40m high-res skips
      - Weather (3-stage ERA5 + Crop MLP)   -> Zero-Init FiLM modulation
      - Sentinel-1 (shared Clay SAR)        -> ready for Vietnam Rice DA (`use_s1=True`)
      - UAV (high-res RGB/MS CNN)           -> ready for Vietnam Rice DA (`use_uav=True`)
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
        weather_input_dim: int = 30,
        weather_out_channels: int = 48,
        adm_in_channels: int = 13,
        adm_out_channels: int = 64,
        s1_out_channels: int = 256,
        uav_in_channels: int = 4,
        uav_out_channels: int = 64,
        num_windows: int = 6,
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
        dropout: float = 0.05,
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

        # --- Core S2 Backbone + High-Res 10m Skip (S2 + NDVI/NDRE/NDWI) + Decoder ---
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
            HighResS2SkipEncoder(num_windows=num_windows)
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
            )
            self.adm_gate = ZeroInitAttentionFusion(
                in_channels=adm_out_channels,
                target_channels=clay_out_dim,
                dropout=dropout,
            )
            if use_highres_skip:
                self.adm_skip_56_gate = ZeroInitAttentionFusion(128, 128, dropout=0.0)
                self.adm_skip_112_gate = ZeroInitAttentionFusion(64, 64, dropout=0.0)
                self.adm_skip_224_gate = ZeroInitAttentionFusion(32, 32, dropout=0.0)
            else:
                self.adm_skip_56_gate = None
                self.adm_skip_112_gate = None
                self.adm_skip_224_gate = None
        else:
            self.adm_cnn = None
            self.adm_gate = None
            self.adm_skip_56_gate = None
            self.adm_skip_112_gate = None
            self.adm_skip_224_gate = None

        if self.use_weather:
            self.weather_mlp = WeatherCropMLP(
                input_dim=weather_input_dim,
                out_channels=weather_out_channels,
                dropout=max(dropout, 0.15),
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
            )
            self.uav_gate = ZeroInitAttentionFusion(
                in_channels=uav_out_channels,
                target_channels=clay_out_dim,
                dropout=dropout,
            )
            self.uav_skip_gate = (
                ZeroInitAttentionFusion(in_channels=32, target_channels=32, dropout=0.0)
                if use_highres_skip
                else None
            )
        else:
            self.uav_branch = None
            self.uav_gate = None
            self.uav_skip_gate = None

    def init_output_bias(self, mean_yield: float) -> None:
        """Initialize decoder output bias to training-set mean yield (t/ha)."""
        self.decoder.init_output_bias(mean_yield)

    def get_optimizer_param_groups(
        self,
        lr: float,
        weight_decay: float,
        gate_lr_mult: float = 20.0,
    ) -> List[Dict[str, Any]]:
        """
        Split trainable parameters so Zero-Init scalar `gate` parameters receive
        a higher LR (`gate_lr_mult * lr`) and zero weight decay (preventing them
        from being stuck near 0.0 while preserving zero-init safety at epoch 0).
        """
        gate_params: List[nn.Parameter] = []
        base_params: List[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith(".gate"):
                gate_params.append(param)
            else:
                base_params.append(param)

        groups: List[Dict[str, Any]] = [
            {"params": base_params, "lr": lr, "weight_decay": weight_decay}
        ]
        if gate_params:
            groups.append(
                {
                    "params": gate_params,
                    "lr": lr * float(gate_lr_mult),
                    "weight_decay": 0.0,
                }
            )
        return groups

    def get_trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return only trainable parameters & non-Clay buffers (~55 MB instead of ~1.2 GB)."""
        frozen_prefixes = ("clay_backbone.clay.", "clay_backbone.blocks.")
        frozen_param_names = {
            name for name, param in self.named_parameters() if not param.requires_grad
        }
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if (not k.startswith(frozen_prefixes)) and (k not in frozen_param_names)
        }

    def load_trainable_state_dict(
        self, state_dict: Dict[str, torch.Tensor], strict: bool = False
    ) -> Tuple[Sequence[str], Sequence[str]]:
        """Load trainable weights safely (supports adding new S1/UAV branches with strict=False)."""
        frozen_prefixes = ("clay_backbone.clay.", "clay_backbone.blocks.")
        clean_sd = {k: v for k, v in state_dict.items() if not k.startswith(frozen_prefixes)}
        incompatible = self.load_state_dict(clean_sd, strict=strict)
        missing = [k for k in incompatible.missing_keys if not k.startswith(frozen_prefixes)]
        return missing, incompatible.unexpected_keys

    def get_gate_values(self) -> Dict[str, float]:
        """Inspect learned tanh(gate) contribution of each active optional modality."""
        gates: Dict[str, float] = {}
        if self.adm_gate is not None:
            gates["adm"] = round(self.adm_gate.gate_value(), 4)
        if self.adm_skip_224_gate is not None:
            gates["adm_10m"] = round(self.adm_skip_224_gate.gate_value(), 4)
        if self.adm_skip_112_gate is not None:
            gates["adm_20m"] = round(self.adm_skip_112_gate.gate_value(), 4)
        if self.adm_skip_56_gate is not None:
            gates["adm_40m"] = round(self.adm_skip_56_gate.gate_value(), 4)
        if self.weather_gate is not None:
            gates["weather"] = round(self.weather_gate.gate_value(), 4)
        if self.s1_gate is not None:
            gates["s1"] = round(self.s1_gate.gate_value(), 4)
        if self.uav_gate is not None:
            gates["uav"] = round(self.uav_gate.gate_value(), 4)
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

        # 2. Optional Plug-and-Play branches via Zero-Init Attention & FiLM
        if self.use_adm and self.adm_cnn is not None and adm is not None:
            adm_out = self.adm_cnn(adm)
            f_fused = self.adm_gate(f_fused, adm_out["feat_28"])
            if skips is not None and self.adm_skip_224_gate is not None:
                skips["skip_56"] = self.adm_skip_56_gate(skips["skip_56"], adm_out["skip_56"])
                skips["skip_112"] = self.adm_skip_112_gate(skips["skip_112"], adm_out["skip_112"])
                skips["skip_224"] = self.adm_skip_224_gate(skips["skip_224"], adm_out["skip_224"])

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
