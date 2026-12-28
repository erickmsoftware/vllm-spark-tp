"""Non-power-of-two virtual head & MLP padding (TP=3/5/6/7) for vLLM."""

from .geometry import FlexTPGeometry, compute_flex_tp_geometry
from .vllm_hook import FlexTPReferenceSharder, install
from .weight_pad import (
    pad_down_proj_weight,
    pad_fp8_block_scale,
    pad_gate_up_weight,
    pad_kv_weight,
    pad_nvfp4_weight_and_scales,
    pad_o_proj_weight,
    pad_q_weight,
    pad_qkv_packed,
)

__all__ = [
    "FlexTPGeometry",
    "FlexTPReferenceSharder",
    "compute_flex_tp_geometry",
    "install",
    "pad_down_proj_weight",
    "pad_fp8_block_scale",
    "pad_gate_up_weight",
    "pad_kv_weight",
    "pad_nvfp4_weight_and_scales",
    "pad_o_proj_weight",
    "pad_q_weight",
    "pad_qkv_packed",
]
