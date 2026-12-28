"""Idempotent vLLM hooks + standalone reference sharder for Flex-TP (TP=3/5/6/7)."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F

from .geometry import FlexTPGeometry, compute_flex_tp_geometry
from .weight_pad import (
    pad_down_proj_weight,
    pad_gate_up_weight,
    pad_kv_weight,
    pad_o_proj_weight,
    pad_q_weight,
    pad_qkv_packed,
)

logger = logging.getLogger(__name__)

SUPPORTED_ARCHITECTURES = frozenset(
    {"llama", "qwen2", "qwen3", "mistral", "gemma2", "phi3", "nemotron"}
)
_INSTALLED = False
_ACTIVE_GEOMETRY: FlexTPGeometry | None = None


def get_active_geometry() -> FlexTPGeometry | None:
    """Return the active process-wide FlexTPGeometry, if any."""
    return _ACTIVE_GEOMETRY


def set_active_geometry(geom: FlexTPGeometry | None) -> None:
    """Set the active process-wide FlexTPGeometry."""
    global _ACTIVE_GEOMETRY
    _ACTIVE_GEOMETRY = geom


def apply_virtual_config(hf_config: Any, tp_size: int, quant_block_size: int = 1) -> FlexTPGeometry:
    """Attach FlexTPGeometry and update hf_config head/MLP counts in place."""
    existing = getattr(hf_config, "_spark_flex_tp_geom", None)
    if existing is not None:
        if existing.needs_padding:
            set_active_geometry(existing)
        return existing

    num_q = int(hf_config.num_attention_heads)
    num_kv = int(getattr(hf_config, "num_key_value_heads", num_q))
    hidden = int(hf_config.hidden_size)
    head_dim = int(getattr(hf_config, "head_dim", hidden // num_q))
    intermediate = int(hf_config.intermediate_size)
    moe_i = getattr(hf_config, "moe_intermediate_size", None)

    geom = compute_flex_tp_geometry(
        num_q_heads=num_q,
        num_kv_heads=num_kv,
        head_dim=head_dim,
        intermediate_size=intermediate,
        tp_size=tp_size,
        quant_block_size=quant_block_size,
        moe_intermediate_size=int(moe_i) if moe_i is not None else None,
    )
    hf_config._spark_flex_tp_geom = geom
    if geom.needs_padding:
        set_active_geometry(geom)
        hf_config.num_attention_heads = geom.padded_q_heads
        hf_config.num_key_value_heads = geom.padded_kv_heads
        hf_config.intermediate_size = geom.padded_intermediate_size
        if geom.padded_moe_intermediate_size is not None:
            hf_config.moe_intermediate_size = geom.padded_moe_intermediate_size
        logger.info(
            "flex_tp: TP=%d virtual pad q=%d->%d (+%.1f%%) kv=%d->%d (dup=%dx, +%.1f%%) "
            "mlp=%d->%d (+%.2f%%)",
            tp_size,
            geom.num_q_heads,
            geom.padded_q_heads,
            geom.q_overhead_pct,
            geom.num_kv_heads,
            geom.padded_kv_heads,
            geom.kv_dup_factor,
            geom.kv_overhead_pct,
            geom.intermediate_size,
            geom.padded_intermediate_size,
            geom.mlp_overhead_pct,
        )
    return geom


def wrap_vllm_config_cls(vllm_config_cls: type[Any]) -> bool:
    """Wrap VllmConfig idempotently to apply virtual padding for supported architectures."""
    if getattr(vllm_config_cls, "_spark_flex_tp_config_wrapped", False):
        return False

    hook_name = "__post_init__" if hasattr(vllm_config_cls, "__post_init__") else "__init__"
    orig_hook = getattr(vllm_config_cls, hook_name)

    def wrapped_hook(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = orig_hook(self, *args, **kwargs)
        parallel_cfg = getattr(self, "parallel_config", None)
        model_cfg = getattr(self, "model_config", None)
        hf_cfg = getattr(model_cfg, "hf_config", None) if model_cfg is not None else None
        tp_size = int(getattr(parallel_cfg, "tensor_parallel_size", 1))
        model_type = str(getattr(hf_cfg, "model_type", "")).lower()
        if tp_size > 1 and hf_cfg is not None and model_type in SUPPORTED_ARCHITECTURES:
            apply_virtual_config(hf_cfg, tp_size)
        return result

    setattr(vllm_config_cls, hook_name, wrapped_hook)
    vllm_config_cls._spark_flex_tp_config_wrapped = True
    return True


def wrap_linear_weight_loaders(
    qkv_cls: type[Any],
    merged_cls: type[Any],
    row_cls: type[Any],
) -> bool:
    """Wrap vLLM parallel linear weight loaders to pad unpadded checkpoint weights on load."""
    if getattr(qkv_cls, "_spark_flex_tp_wrapped", False):
        return False

    orig_qkv_loader = qkv_cls.weight_loader
    orig_merged_loader = merged_cls.weight_loader
    orig_row_loader = row_cls.weight_loader

    def _resolve_geom(layer: Any) -> FlexTPGeometry | None:
        return getattr(layer, "_spark_flex_tp_geom", None) or _ACTIVE_GEOMETRY

    def qkv_weight_loader(
        self: Any,
        param: Any,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str | None = None,
    ) -> Any:
        geom = _resolve_geom(self)
        if geom is not None:
            if loaded_shard_id == "q":
                loaded_weight = pad_q_weight(loaded_weight, geom)
            elif loaded_shard_id in ("k", "v"):
                loaded_weight = pad_kv_weight(loaded_weight, geom)
            elif (
                loaded_shard_id is None
                and loaded_weight.shape[0]
                == (geom.num_q_heads + 2 * geom.num_kv_heads) * geom.head_dim
            ):
                loaded_weight = pad_qkv_packed(loaded_weight, geom)
        return orig_qkv_loader(self, param, loaded_weight, loaded_shard_id)

    def merged_weight_loader(
        self: Any,
        param: Any,
        loaded_weight: torch.Tensor,
        loaded_shard_id: Any = None,
    ) -> Any:
        geom = _resolve_geom(self)
        if geom is not None:
            if loaded_shard_id is None and loaded_weight.shape[0] == 2 * geom.intermediate_size:
                loaded_weight = pad_gate_up_weight(loaded_weight, geom, is_merged=True)
            elif loaded_weight.shape[0] == geom.intermediate_size:
                loaded_weight = pad_gate_up_weight(loaded_weight, geom, is_merged=False)
        return orig_merged_loader(self, param, loaded_weight, loaded_shard_id)

    def row_weight_loader(
        self: Any,
        param: Any,
        loaded_weight: torch.Tensor,
    ) -> Any:
        geom = _resolve_geom(self)
        if geom is not None and loaded_weight.ndim >= 2:
            if loaded_weight.shape[1] == geom.num_q_heads * geom.head_dim:
                loaded_weight = pad_o_proj_weight(loaded_weight, geom)
            elif loaded_weight.shape[1] == geom.intermediate_size:
                loaded_weight = pad_down_proj_weight(loaded_weight, geom)
        return orig_row_loader(self, param, loaded_weight)

    qkv_cls.weight_loader = qkv_weight_loader
    merged_cls.weight_loader = merged_weight_loader
    row_cls.weight_loader = row_weight_loader
    qkv_cls._spark_flex_tp_wrapped = True
    return True


def install() -> bool:
    """Install Flex-TP hooks into vLLM if vLLM is importable."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        from vllm.model_executor.layers.linear import (
            MergedColumnParallelLinear,
            QKVParallelLinear,
            RowParallelLinear,
        )
    except ImportError:
        return False

    try:
        from vllm.config import VllmConfig

        wrap_vllm_config_cls(VllmConfig)
    except ImportError:
        pass

    wrap_linear_weight_loaders(QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear)
    _INSTALLED = True
    return True


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * weight.float()).to(orig_dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D], cos/sin: [1, 1, S, D//2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class FlexTPReferenceSharder:
    """Standalone multi-rank Transformer layer runner for exact TP=1 vs TP=N verification.

    Executes RMSNorm + QKV + optional QK-Norm + RoPE + causal GQA + O-proj +
    AllReduce + RMSNorm + SwiGLU MLP + AllReduce, optionally routing both
    AllReduces through a real `uma_rdma.LocalMeshHandle` on GB10.
    """

    def __init__(self, geom: FlexTPGeometry, *, use_qk_norm: bool = False) -> None:
        self.geom = geom
        self.use_qk_norm = use_qk_norm

    def forward_tp1(
        self,
        x: torch.Tensor,
        w: dict[str, torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        g = self.geom
        bsz, seq, _ = x.shape
        h = _rms_norm(x, w["norm1"])
        q = F.linear(h, w["q"]).view(bsz, seq, g.num_q_heads, g.head_dim).transpose(1, 2)
        k = F.linear(h, w["k"]).view(bsz, seq, g.num_kv_heads, g.head_dim).transpose(1, 2)
        v = F.linear(h, w["v"]).view(bsz, seq, g.num_kv_heads, g.head_dim).transpose(1, 2)
        if self.use_qk_norm:
            q = _rms_norm(q, w["q_norm"])
            k = _rms_norm(k, w["k_norm"])
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        rep = g.num_q_heads // g.num_kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq, g.num_q_heads * g.head_dim)
        x = x + F.linear(attn_out, w["o"])
        h2 = _rms_norm(x, w["norm2"])
        mlp_mid = F.silu(F.linear(h2, w["gate"])) * F.linear(h2, w["up"])
        return x + F.linear(mlp_mid, w["down"])

    def shard_weights(self, w: dict[str, torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        g = self.geom
        tp = g.tp_size
        q_pad = pad_q_weight(w["q"], g)
        k_pad = pad_kv_weight(w["k"], g)
        v_pad = pad_kv_weight(w["v"], g)
        o_pad = pad_o_proj_weight(w["o"], g)
        gate_pad = pad_gate_up_weight(w["gate"], g)
        up_pad = pad_gate_up_weight(w["up"], g)
        down_pad = pad_down_proj_weight(w["down"], g)

        q_shard = g.q_heads_per_rank * g.head_dim
        kv_shard = g.kv_heads_per_rank * g.head_dim
        mlp_shard = g.padded_intermediate_size // tp

        shards: list[dict[str, torch.Tensor]] = []
        for r in range(tp):
            sw: dict[str, torch.Tensor] = {
                "norm1": w["norm1"],
                "norm2": w["norm2"],
                "q": q_pad[r * q_shard : (r + 1) * q_shard].contiguous(),
                "k": k_pad[r * kv_shard : (r + 1) * kv_shard].contiguous(),
                "v": v_pad[r * kv_shard : (r + 1) * kv_shard].contiguous(),
                "o": o_pad[:, r * q_shard : (r + 1) * q_shard].contiguous(),
                "gate": gate_pad[r * mlp_shard : (r + 1) * mlp_shard].contiguous(),
                "up": up_pad[r * mlp_shard : (r + 1) * mlp_shard].contiguous(),
                "down": down_pad[:, r * mlp_shard : (r + 1) * mlp_shard].contiguous(),
            }
            if self.use_qk_norm:
                sw["q_norm"] = w["q_norm"]
                sw["k_norm"] = w["k_norm"]
            shards.append(sw)
        return shards

    def forward_flex_tp(
        self,
        x: torch.Tensor,
        w: dict[str, torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        mesh: Any | None = None,
    ) -> torch.Tensor:
        """Run all TP ranks and reduce via `uma_rdma.LocalMeshHandle` (or exact FP32 sum)."""
        g = self.geom
        tp = g.tp_size
        shards = self.shard_weights(w)
        bsz, seq, _ = x.shape

        def _all_reduce(partials: list[torch.Tensor]) -> list[torch.Tensor]:
            if mesh is not None and tp in (2, 3, 4):
                streams = [torch.cuda.Stream(device=x.device) for _ in range(tp)]
                cur = torch.cuda.current_stream(device=x.device)
                for s in streams:
                    s.wait_stream(cur)
                outs: list[torch.Tensor] = [torch.empty_like(partials[0]) for _ in range(tp)]
                for r in range(tp):
                    with torch.cuda.stream(streams[r]):
                        mesh.all_reduce_into(r, partials[r].contiguous(), outs[r])
                for s in streams:
                    cur.wait_stream(s)
                torch.cuda.synchronize(x.device)
                return outs
            acc = torch.zeros_like(partials[0], dtype=torch.float32)
            for r in range(tp):
                acc = acc + partials[r].float()
            reduced = acc.to(partials[0].dtype)
            return [reduced.clone() for _ in range(tp)]

        h = _rms_norm(x, w["norm1"])
        o_partials: list[torch.Tensor] = []
        for r in range(tp):
            sw = shards[r]
            q = F.linear(h, sw["q"]).view(bsz, seq, g.q_heads_per_rank, g.head_dim).transpose(1, 2)
            k = F.linear(h, sw["k"]).view(bsz, seq, g.kv_heads_per_rank, g.head_dim).transpose(1, 2)
            v = F.linear(h, sw["v"]).view(bsz, seq, g.kv_heads_per_rank, g.head_dim).transpose(1, 2)
            if self.use_qk_norm:
                q = _rms_norm(q, sw["q_norm"])
                k = _rms_norm(k, sw["k_norm"])
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            rep = g.gqa_group_size
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            ao = ao.transpose(1, 2).contiguous().view(bsz, seq, g.q_heads_per_rank * g.head_dim)
            o_partials.append(F.linear(ao, sw["o"]))

        o_sum = _all_reduce(o_partials)[0]
        x = x + o_sum
        h2 = _rms_norm(x, w["norm2"])

        d_partials: list[torch.Tensor] = []
        for r in range(tp):
            sw = shards[r]
            mid = F.silu(F.linear(h2, sw["gate"])) * F.linear(h2, sw["up"])
            d_partials.append(F.linear(mid, sw["down"]))
        d_sum = _all_reduce(d_partials)[0]
        return x + d_sum
