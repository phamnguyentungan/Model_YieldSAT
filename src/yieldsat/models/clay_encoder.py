"""Frozen Clay v1.5 multi-layer feature extractor with real time/latlon and S1 support."""

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from yieldsat.data.constants import S1_WAVELENGTHS, S2_WAVELENGTHS

try:
    from claymodel.module import ClayMAEModule
except ImportError:
    try:
        from clay.modeling.clay_v1 import ClayMAEModule
    except ImportError:
        ClayMAEModule = None


class OfficialClayS2MultiLayerAggregator(nn.Module):
    """
    Extracts intermediate spatial feature maps from specified Clay ViT Encoder layers
    using PyTorch forward hooks, projects them with a trainable 1x1 Conv, and aggregates
    features across phenology windows.

    Features:
    - Keeps 100% of Clay weights frozen (`torch.no_grad()` wraps ONLY Clay encoder).
    - Supports real cyclical `time` and `latlon` encodings (toggleable for DA ablations).
    - Supports shared-backbone Sentinel-1 (`sentinel-1-rtc`) extraction via
      `extract_modality_features()` without loading Clay twice into VRAM.
    """

    def __init__(
        self,
        ckpt_path: str = "clay-v1.5.ckpt",
        num_windows: int = 3,
        target_layers: Sequence[int] = (6, 12, 18, 24),
        embed_dim: int = 1024,
        out_fused_dim: int = 768,
        temporal_aggregation: str = "concat_conv",
        gsd: float = 10.0,
        use_time: bool = True,
        use_latlon: bool = True,
        dropout: float = 0.1,
        metadata_path: Optional[str] = None,
    ):
        super().__init__()
        if ClayMAEModule is None:
            raise ImportError(
                "ClayMAEModule not found. Install Clay Foundation Model before running."
            )
        if temporal_aggregation not in ("concat_conv", "mean"):
            raise ValueError(
                f"Unsupported temporal_aggregation='{temporal_aggregation}'. "
                "Use 'concat_conv' or 'mean'."
            )

        self.num_windows = num_windows
        self.target_layers = list(target_layers)
        self.target_indices = [layer - 1 for layer in self.target_layers]
        self.temporal_aggregation = temporal_aggregation
        self.gsd = float(gsd)
        self.use_time = use_time
        self.use_latlon = use_latlon
        self.embed_dim = embed_dim
        self.out_fused_dim = out_fused_dim

        print(
            f"[Clay] Loading Clay checkpoint from '{ckpt_path}' "
            f"(layers={self.target_layers}, embed_dim={embed_dim} -> {out_fused_dim}, "
            f"use_time={use_time}, use_latlon={use_latlon})..."
        )
        self.clay = self._load_clay(ckpt_path, metadata_path)

        # Freeze 100% of Clay pretrained weights
        for param in self.clay.parameters():
            param.requires_grad = False
        self.clay.eval()

        # Keep `blocks` local so PyTorch does NOT register a duplicate submodule copy
        # of the 24 frozen ViT blocks (~1.2 GB) under `clay_backbone.blocks.*` in state_dict.
        blocks = self._find_encoder_blocks()
        self._time_dim = self._infer_meta_dim("time_embed", default=4)
        self._latlon_dim = self._infer_meta_dim("latlon_embed", default=4)
        # Keyed by (device_str, layer_num) -> safe under nn.DataParallel multi-GPU threads
        self._hook_features: Dict[Tuple[str, int], torch.Tensor] = {}
        # Mutable 1-element list shared across DataParallel replicas (persists across batches)
        self._resolved_format: List[Optional[str]] = [None]

        transformer_mod = getattr(
            getattr(getattr(self.clay, "model", None), "encoder", None),
            "transformer",
            None,
        )
        for layer_num, block_idx in zip(self.target_layers, self.target_indices):
            if block_idx >= len(blocks):
                raise ValueError(
                    f"Target layer {layer_num} (index {block_idx}) exceeds "
                    f"available encoder blocks ({len(blocks)})."
                )
            block = blocks[block_idx]
            if isinstance(block, nn.ModuleList):
                # Clay v1.5 (vit-pytorch): each entry in `transformer.layers` is
                # `nn.ModuleList([attn, ff])`, iterated directly without calling `block(x)`.
                if block_idx + 1 < len(blocks):
                    next_attn = blocks[block_idx + 1][0]
                    next_attn.register_forward_pre_hook(self._get_pre_hook_fn(layer_num))
                elif transformer_mod is not None:
                    transformer_mod.register_forward_hook(self._get_hook_fn(layer_num))
                else:
                    block[-1].register_forward_hook(self._get_hook_fn(layer_num))
            else:
                block.register_forward_hook(self._get_hook_fn(layer_num))

        self.register_buffer(
            "s2_waves",
            torch.tensor(S2_WAVELENGTHS, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "s1_waves",
            torch.tensor(S1_WAVELENGTHS, dtype=torch.float32),
            persistent=False,
        )

        # Trainable projection from concatenated ViT layers -> out_fused_dim
        in_concat_dim = len(self.target_layers) * embed_dim
        self.feature_projection = nn.Sequential(
            nn.Conv2d(in_concat_dim, out_fused_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_fused_dim),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout),
        )

        if self.temporal_aggregation == "concat_conv":
            self.temporal_fusion = nn.Sequential(
                nn.Conv2d(
                    num_windows * out_fused_dim, out_fused_dim, kernel_size=1, bias=False
                ),
                nn.BatchNorm2d(out_fused_dim),
                nn.ReLU(inplace=True),
                nn.Dropout2d(p=dropout),
            )
        else:
            self.temporal_fusion = None

    @staticmethod
    def _load_clay(ckpt_path: str, metadata_path: Optional[str]):
        """
        Load Clay v1.5 with MAE masking DISABLED (mask_ratio=0, shuffle=False) so every
        patch token is kept in spatial order (required to reshape tokens into a 28x28 grid).
        """
        if metadata_path is None:
            default_meta = Path(__file__).resolve().parents[3] / "configs" / "metadata.yaml"
            metadata_path = str(default_meta) if default_meta.exists() else "configs/metadata.yaml"

        try:
            clay = ClayMAEModule.load_from_checkpoint(
                ckpt_path,
                strict=False,
                mask_ratio=0.0,
                shuffle=False,
                metadata_path=metadata_path,
            )
        except TypeError:
            clay = ClayMAEModule.load_from_checkpoint(ckpt_path, strict=False)

        # Force-disable masking even if checkpoint hparams override kwargs
        model = getattr(clay, "model", None)
        encoder = getattr(model, "encoder", None)
        for obj in (model, encoder):
            if obj is None:
                continue
            if hasattr(obj, "mask_ratio"):
                obj.mask_ratio = 0.0
            if hasattr(obj, "shuffle"):
                obj.shuffle = False

        # Drop unused MAE pretraining modules (DINOv2 teacher ~1.2GB & MAE decoder)
        # to save ~3 GB VRAM across 2xT4 and speed up DataParallel replication.
        if model is not None:
            for unused_attr in ("teacher", "decoder"):
                if hasattr(model, unused_attr):
                    delattr(model, unused_attr)
        return clay

    def _find_encoder_blocks(self) -> nn.ModuleList:
        """Locate Transformer blocks inside the loaded Clay checkpoint."""
        candidates = [
            getattr(self.clay.model, "encoder", None),
            getattr(self.clay, "model", None),
            self.clay,
        ]
        for base in candidates:
            if base is None:
                continue
            for attr in ("blocks", "layers", "resblocks", "transformer"):
                mod = getattr(base, attr, None)
                if isinstance(mod, nn.ModuleList) and len(mod) >= 12:
                    return mod
                if hasattr(mod, "resblocks") and isinstance(mod.resblocks, nn.ModuleList):
                    return mod.resblocks
                if hasattr(mod, "blocks") and isinstance(mod.blocks, nn.ModuleList):
                    return mod.blocks

        for name, module in self.clay.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) in (12, 24):
                print(
                    f"[Clay] Auto-detected Transformer blocks at '{name}' ({len(module)} blocks)."
                )
                return module

        raise AttributeError("Could not locate Transformer blocks in Clay Encoder.")

    def _infer_meta_dim(self, attr_name: str, default: int = 4) -> int:
        """Infer expected input dimension for Clay's time/latlon embeddings (2 or 4)."""
        encoder = getattr(getattr(self.clay, "model", None), "encoder", None)
        embed_mod = getattr(encoder, attr_name, None) if encoder is not None else None
        if isinstance(embed_mod, nn.Linear):
            return int(embed_mod.in_features)
        if embed_mod is not None:
            for sub in embed_mod.modules():
                if isinstance(sub, nn.Linear):
                    return int(sub.in_features)
        return default

    def _get_hook_fn(self, layer_num: int):
        def hook(_module, _inputs, output):
            tensor_out = output[0] if isinstance(output, (tuple, list)) else output
            self._hook_features[(str(tensor_out.device), layer_num)] = tensor_out.detach()

        return hook

    def _get_pre_hook_fn(self, layer_num: int):
        def pre_hook(_module, inputs):
            tensor_in = inputs[0] if isinstance(inputs, (tuple, list)) else inputs
            self._hook_features[(str(tensor_in.device), layer_num)] = tensor_in.detach()

        return pre_hook

    def _run_encoder(
        self,
        win_img: torch.Tensor,
        time_vec: torch.Tensor,
        latlon_vec: torch.Tensor,
        waves: torch.Tensor,
        gsd: float,
        platform: str = "sentinel-2-l2a",
    ) -> None:
        """
        Run frozen Clay encoder. Uses the official Clay v1.5 datacube format
        (scalar `gsd`, 1D `waves`) and falls back to a batched format if needed.
        """
        b = win_img.shape[0]
        device, dtype = win_img.device, win_img.dtype
        formats = {
            "official": {
                "gsd": torch.tensor(gsd, device=device, dtype=dtype),
                "waves": waves.to(device=device, dtype=dtype),
            },
            "batched": {
                "gsd": torch.tensor([gsd], device=device, dtype=dtype).expand(b, 1),
                "waves": waves.to(device=device, dtype=dtype).unsqueeze(0).expand(b, -1),
            },
        }
        resolved = self._resolved_format[0]
        order = [resolved] if resolved is not None else ["official", "batched"]

        last_err: Optional[Exception] = None
        for name in order:
            datacube = {
                "pixels": win_img,
                "time": time_vec,
                "latlon": latlon_vec,
                "platform": platform,
                **formats[name],
            }
            try:
                with torch.no_grad():
                    _ = self.clay.model.encoder(datacube)
                if self._resolved_format[0] is None:
                    self._resolved_format[0] = name
                    print(f"[Clay] Using '{name}' datacube format.", flush=True)
                return
            except Exception as err:  # noqa: BLE001
                last_err = err
        raise RuntimeError(f"Clay encoder forward failed: {last_err}") from last_err

    def train(self, mode: bool = True):
        """Keep Clay backbone frozen in eval mode while trainable heads follow `mode`."""
        super().train(mode)
        self.clay.eval()
        return self

    def _prepare_meta(
        self,
        tensor: Optional[torch.Tensor],
        enabled: bool,
        batch_size: int,
        expected_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not enabled or tensor is None:
            return torch.zeros(batch_size, expected_dim, device=device, dtype=dtype)
        t = tensor.to(device=device, dtype=dtype)
        if t.shape[-1] == expected_dim:
            return t
        if t.shape[-1] > expected_dim:
            return t[..., :expected_dim]
        pad = torch.zeros(batch_size, expected_dim - t.shape[-1], device=device, dtype=dtype)
        return torch.cat([t, pad], dim=-1)

    def extract_frozen_window_layers(
        self,
        win_img: torch.Tensor,
        waves: Optional[torch.Tensor] = None,
        gsd: Optional[float] = None,
        win_time: Optional[torch.Tensor] = None,
        latlon: Optional[torch.Tensor] = None,
        platform: str = "sentinel-2-l2a",
    ) -> torch.Tensor:
        """Run frozen Clay encoder on a single window and return [B, L*D, H_g, W_g]."""
        dev_key = str(win_img.device)
        batch_size = win_img.shape[0]
        device = win_img.device
        dtype = win_img.dtype

        use_waves = self.s2_waves if waves is None else waves
        use_gsd = self.gsd if gsd is None else float(gsd)

        time_vec = self._prepare_meta(
            win_time, self.use_time, batch_size, self._time_dim, device, dtype
        )
        latlon_vec = self._prepare_meta(
            latlon, self.use_latlon, batch_size, self._latlon_dim, device, dtype
        )

        self._run_encoder(win_img, time_vec, latlon_vec, use_waves, use_gsd, platform=platform)

        spatial_maps: List[torch.Tensor] = []
        for layer_num in self.target_layers:
            tokens = self._hook_features.pop((dev_key, layer_num))
            if tokens.ndim == 3:
                b_tok, n_tokens, c_embed = tokens.shape
                grid_size = int(math.isqrt(n_tokens))
                if grid_size * grid_size != n_tokens and (grid_size * grid_size + 1 == n_tokens):
                    tokens = tokens[:, 1:, :]
                    n_tokens -= 1
                grid_size = int(math.isqrt(n_tokens))
                feat_map = tokens.transpose(1, 2).contiguous().view(
                    b_tok, c_embed, grid_size, grid_size
                )
            else:
                feat_map = tokens
            spatial_maps.append(feat_map.float())

        return torch.cat(spatial_maps, dim=1)

    def forward(
        self,
        s2_windows: torch.Tensor,
        window_times: Optional[torch.Tensor] = None,
        latlon: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            s2_windows: [B, W, C=10, H=224, W=224]
            window_times: optional [B, W, 4] cyclical time encoding per window
            latlon: optional [B, 4] cyclical WGS84 lat/lon encoding
        Returns:
            Aggregated spatial feature map: [B, out_fused_dim, 28, 28]
        """
        num_win = s2_windows.shape[1]
        window_maps = []
        for w in range(num_win):
            w_time = window_times[:, w] if window_times is not None else None
            raw_fused = self.extract_frozen_window_layers(
                s2_windows[:, w],
                waves=self.s2_waves,
                gsd=self.gsd,
                win_time=w_time,
                latlon=latlon,
            )
            # Trainable projection runs WITH gradients enabled
            proj_map = self.feature_projection(raw_fused)
            window_maps.append(proj_map)

        if self.temporal_aggregation == "concat_conv":
            return self.temporal_fusion(torch.cat(window_maps, dim=1))
        return torch.stack(window_maps, dim=0).mean(dim=0)


# Backward-compatible alias
OfficialClayS2Aggregator = OfficialClayS2MultiLayerAggregator
