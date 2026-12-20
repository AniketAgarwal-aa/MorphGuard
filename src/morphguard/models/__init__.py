"""Experimental V4 neural architectures for MorphGuard."""
from .affnet import AFFNet, AFFNetConfig
from .frequency_branch import FrequencyBranch
from .quality_fusion import QualityConditionedFusion
from .texture_branch import TextureBranch

__all__ = [
    "AFFNet",
    "AFFNetConfig",
    "FrequencyBranch",
    "TextureBranch",
    "QualityConditionedFusion",
]
