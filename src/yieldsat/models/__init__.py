"""Model architectures for YieldSAT Multimodal & Plug-and-Play Domain Adaptation."""

from .clay_encoder import OfficialClayS2Aggregator, OfficialClayS2MultiLayerAggregator
from .decoder import PyramidPoolingModule, UperNetDecoder
from .encoders import (
    Auxiliary2DCNN,
    ClayS1BranchEncoder,
    HighResS2SkipEncoder,
    UAVHighResEncoder,
    WeatherCropMLP,
    ZeroInitAttentionFusion,
    ZeroInitFiLMFusion,
    ZeroInitGatedResidual,
)
from .multimodal import MultimodalYieldModel

__all__ = [
    "Auxiliary2DCNN",
    "ClayS1BranchEncoder",
    "HighResS2SkipEncoder",
    "MultimodalYieldModel",
    "OfficialClayS2Aggregator",
    "OfficialClayS2MultiLayerAggregator",
    "PyramidPoolingModule",
    "UAVHighResEncoder",
    "WeatherCropMLP",
    "ZeroInitAttentionFusion",
    "ZeroInitFiLMFusion",
    "ZeroInitGatedResidual",
]
