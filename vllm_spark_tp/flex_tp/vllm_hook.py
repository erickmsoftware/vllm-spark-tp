"""Idempotent vLLM hooks + standalone reference sharder for Flex-TP (TP=3/5/6/7)."""

from __future__ import annotations

import contextlib
import inspect
import logging
import math
from typing import Any

import torch
import torch.nn.functional as F

from .geometry import FlexTPGeometry, compute_flex_tp_geometry
from .weight_pad import (
    pad_block_scale_cols,
    pad_block_scale_rows,
    pad_down_proj_weight,
    pad_gate_up_weight,
    pad_kv_weight,
    pad_o_proj_weight,
    pad_packed_cols_weight,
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


def infer_quant_block_size(hf_config: Any) -> int:
    """Infer the quantization block/group alignment needed for Flex-TP MLP padding."""
    qcfg = getattr(hf_config, "quantization_config", None)
    if qcfg is None:
        return 1

    def _get(key: str) -> Any:
        if isinstance(qcfg, dict):
            return qcfg.get(key)
        return getattr(qcfg, key, None)

    wbs = _get("weight_block_size")
    if isinstance(wbs, (list, tuple)) and wbs:
        vals = [int(x) for x in wbs if int(x) > 1]
        if vals:
            return max(vals)

    gs = _get("group_size")
    if isinstance(gs, int) and gs > 1:
        return gs

    quant_method = str(_get("quant_method") or "").lower()
    quant_algo = str(_get("quant_algo") or "").lower()
    if (
        quant_method in ("nvfp4", "fp4", "modelopt_fp4")
        or (quant_method == "modelopt" and "fp4" in quant_algo)
        or "nvfp4" in quant_algo
    ):
        return 16
    if quant_method == "fp8" and (
        _get("block_size") is not None or _get("weight_block_size") is not None
    ):
        bs = _get("block_size")
        return int(bs) if isinstance(bs, int) and bs > 1 else 128
    return 1


def _maybe_apply_vllm_config(vllm_cfg: Any) -> None:
    parallel_cfg = getattr(vllm_cfg, "parallel_config", None)
    model_cfg = getattr(vllm_cfg, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None) if model_cfg is not None else None
    hf_text_cfg = getattr(model_cfg, "hf_text_config", None) if model_cfg is not None else None
    tp_size = int(getattr(parallel_cfg, "tensor_parallel_size", 1))
    model_type = str(
        getattr(hf_text_cfg, "model_type", None) or getattr(hf_cfg, "model_type", "")
    ).lower()
    if tp_size <= 1 or hf_cfg is None or model_type not in SUPPORTED_ARCHITECTURES:
        return

    qbs = infer_quant_block_size(hf_cfg)
    if qbs == 1 and hf_text_cfg is not None and hf_text_cfg is not hf_cfg:
        qbs = infer_quant_block_size(hf_text_cfg)

    geom = apply_virtual_config(hf_cfg, tp_size, quant_block_size=qbs)
    if hf_text_cfg is not None and hf_text_cfg is not hf_cfg:
        apply_virtual_config(hf_text_cfg, tp_size, quant_block_size=qbs)

    if geom.needs_padding and model_cfg is not None and hasattr(model_cfg, "get_model_arch_config"):
        with contextlib.suppress(AttributeError):
            model_cfg.model_arch_config = model_cfg.get_model_arch_config()


def wrap_vllm_config_cls(vllm_config_cls: type[Any]) -> bool:
    """Wrap VllmConfig idempotently to pad BEFORE verify_with_parallel_config runs."""
    if getattr(vllm_config_cls, "_spark_flex_tp_config_wrapped", False):
        return False

    hook_name = "__post_init__" if hasattr(vllm_config_cls, "__post_init__") else "__init__"
    orig_hook = getattr(vllm_config_cls, hook_name)

    def wrapped_hook(self: Any, *args: Any, **kwargs: Any) -> Any:
        # In vLLM 0.30+, VllmConfig.__post_init__ verifies num_heads % tp_size
        # inside orig_hook, so virtual padding must run before orig_hook.
        _maybe_apply_vllm_config(self)
        result = orig_hook(self, *args, **kwargs)
        # Fallback for mock/custom classes that populate model_config in orig_hook.
        _maybe_apply_vllm_config(self)
        return result

    setattr(vllm_config_cls, hook_name, wrapped_hook)
    vllm_config_cls._spark_flex_tp_config_wrapped = True
    return True


_SCALE_DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float8_e4m3fn)


def _is_scale_param(
    param: Any,
    layer: Any = None,
    loaded_weight: torch.Tensor | None = None,
) -> bool:
    if param is not None:
        if type(param).__name__.find("Scale") != -1:
            return True
        if getattr(param, "is_scale", False) or getattr(param, "_is_scale", False):
            return True
    if (
        layer is not None
        and getattr(layer, "weight_block_size", None) is not None
        and loaded_weight is not None
        and loaded_weight.dtype in _SCALE_DTYPES
    ):
        return False
    return False


def _layer_block_size(layer: Any) -> tuple[int, int] | None:
    wbs = getattr(layer, "weight_block_size", None)
    if isinstance(wbs, (list, tuple)) and len(wbs) == 2:
        return int(wbs[0]), int(wbs[1])
    return None


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _transform_qkv_weight(
    layer: Any,
    param: Any,
    loaded_weight: torch.Tensor,
    loaded_shard_id: str | None,
    geom: FlexTPGeometry,
) -> torch.Tensor:
    if loaded_weight.ndim == 0 or loaded_weight.numel() == 1:
        return loaded_weight

    real_q = geom.num_q_heads * geom.head_dim
    pad_q = geom.padded_q_heads * geom.head_dim
    real_kv = geom.num_kv_heads * geom.head_dim
    pad_kv = geom.padded_kv_heads * geom.head_dim
    is_scale = _is_scale_param(param, layer, loaded_weight)
    wbs = _layer_block_size(layer)

    if wbs is not None and is_scale and loaded_weight.ndim >= 2:
        br = wbs[0]
        sq = _ceil_div(real_q, br)
        skv = _ceil_div(real_kv, br)
        if loaded_shard_id == "q" and loaded_weight.shape[0] == sq:
            return pad_block_scale_rows(
                loaded_weight, real_rows=real_q, padded_rows=pad_q, block_size=br
            )
        if loaded_shard_id in ("k", "v") and loaded_weight.shape[0] == skv:
            return pad_block_scale_rows(
                loaded_weight,
                real_rows=real_kv,
                padded_rows=pad_kv,
                block_size=br,
                kv_dup_factor=geom.kv_dup_factor,
                num_kv_heads=geom.num_kv_heads,
                head_dim=geom.head_dim,
            )
        if loaded_shard_id is None and loaded_weight.shape[0] == sq + 2 * skv:
            qs = pad_block_scale_rows(
                loaded_weight[:sq], real_rows=real_q, padded_rows=pad_q, block_size=br
            )
            ks = pad_block_scale_rows(
                loaded_weight[sq : sq + skv],
                real_rows=real_kv,
                padded_rows=pad_kv,
                block_size=br,
                kv_dup_factor=geom.kv_dup_factor,
                num_kv_heads=geom.num_kv_heads,
                head_dim=geom.head_dim,
            )
            vs = pad_block_scale_rows(
                loaded_weight[sq + skv :],
                real_rows=real_kv,
                padded_rows=pad_kv,
                block_size=br,
                kv_dup_factor=geom.kv_dup_factor,
                num_kv_heads=geom.num_kv_heads,
                head_dim=geom.head_dim,
            )
            return torch.cat([qs, ks, vs], dim=0)
        return loaded_weight

    pad_val = 1.0 if is_scale else 0.0
    if loaded_shard_id == "q" and loaded_weight.shape[0] == real_q:
        return pad_q_weight(loaded_weight, geom, pad_value=pad_val)
    if loaded_shard_id in ("k", "v") and loaded_weight.shape[0] == real_kv:
        return pad_kv_weight(loaded_weight, geom, pad_value=pad_val)
    if loaded_shard_id is None and loaded_weight.shape[0] == real_q + 2 * real_kv:
        return pad_qkv_packed(loaded_weight, geom, pad_value=pad_val)
    return loaded_weight


def _transform_merged_weight(
    layer: Any,
    param: Any,
    loaded_weight: torch.Tensor,
    loaded_shard_id: Any,
    geom: FlexTPGeometry,
) -> torch.Tensor:
    if loaded_weight.ndim == 0 or loaded_weight.numel() == 1:
        return loaded_weight

    real_i = geom.intermediate_size
    pad_i = geom.padded_intermediate_size
    is_scale = _is_scale_param(param, layer, loaded_weight)
    wbs = _layer_block_size(layer)

    if wbs is not None and is_scale and loaded_weight.ndim >= 2:
        br = wbs[0]
        si = _ceil_div(real_i, br)
        if loaded_shard_id is None and loaded_weight.shape[0] == 2 * si:
            g_s = pad_block_scale_rows(
                loaded_weight[:si], real_rows=real_i, padded_rows=pad_i, block_size=br
            )
            u_s = pad_block_scale_rows(
                loaded_weight[si:], real_rows=real_i, padded_rows=pad_i, block_size=br
            )
            return torch.cat([g_s, u_s], dim=0)
        if loaded_weight.shape[0] == si:
            return pad_block_scale_rows(
                loaded_weight, real_rows=real_i, padded_rows=pad_i, block_size=br
            )
        return loaded_weight

    pad_val = 1.0 if is_scale else 0.0
    if loaded_shard_id is None and loaded_weight.shape[0] == 2 * real_i:
        return pad_gate_up_weight(loaded_weight, geom, is_merged=True, pad_value=pad_val)
    if loaded_weight.shape[0] == real_i:
        return pad_gate_up_weight(loaded_weight, geom, is_merged=False, pad_value=pad_val)
    return loaded_weight


def _transform_row_weight(
    layer: Any,
    param: Any,
    loaded_weight: torch.Tensor,
    geom: FlexTPGeometry,
) -> torch.Tensor:
    if loaded_weight.ndim < 2 or loaded_weight.numel() == 1:
        return loaded_weight

    real_q = geom.num_q_heads * geom.head_dim
    pad_q = geom.padded_q_heads * geom.head_dim
    real_i = geom.intermediate_size
    pad_i = geom.padded_intermediate_size
    is_scale = _is_scale_param(param, layer, loaded_weight)
    wbs = _layer_block_size(layer)

    if wbs is not None and is_scale:
        bc = wbs[1]
        if loaded_weight.shape[1] == _ceil_div(real_q, bc):
            return pad_block_scale_cols(
                loaded_weight, real_cols=real_q, padded_cols=pad_q, block_size=bc
            )
        if loaded_weight.shape[1] == _ceil_div(real_i, bc):
            return pad_block_scale_cols(
                loaded_weight, real_cols=real_i, padded_cols=pad_i, block_size=bc
            )
        return loaded_weight

    if loaded_weight.shape[1] == real_q:
        return pad_o_proj_weight(loaded_weight, geom, pad_value=1.0 if is_scale else 0.0)
    if loaded_weight.shape[1] == real_i:
        return pad_down_proj_weight(loaded_weight, geom, pad_value=1.0 if is_scale else 0.0)

    if loaded_weight.dtype == torch.uint8:
        if real_q % 2 == 0 and loaded_weight.shape[1] == real_q // 2:
            return pad_packed_cols_weight(
                loaded_weight, real_cols=real_q, padded_cols=pad_q, pack_factor=2, pad_value=0.0
            )
        if real_i % 2 == 0 and loaded_weight.shape[1] == real_i // 2:
            return pad_packed_cols_weight(
                loaded_weight, real_cols=real_i, padded_cols=pad_i, pack_factor=2, pad_value=0.0
            )

    if is_scale:
        if real_q % 16 == 0 and loaded_weight.shape[1] == real_q // 16:
            return pad_packed_cols_weight(
                loaded_weight, real_cols=real_q, padded_cols=pad_q, pack_factor=16, pad_value=1.0
            )
        if real_i % 16 == 0 and loaded_weight.shape[1] == real_i // 16:
            return pad_packed_cols_weight(
                loaded_weight, real_cols=real_i, padded_cols=pad_i, pack_factor=16, pad_value=1.0
            )
    return loaded_weight


def wrap_linear_weight_loaders(
    qkv_cls: type[Any],
    merged_cls: type[Any],
    row_cls: type[Any],
) -> bool:
    """Wrap vLLM parallel linear `weight_loader` and `weight_loader_v2` idempotently."""
    if getattr(qkv_cls, "_spark_flex_tp_wrapped", False):
        return False

    def _resolve_geom(layer: Any) -> FlexTPGeometry | None:
        geom = getattr(layer, "_spark_flex_tp_geom", None) or _ACTIVE_GEOMETRY
        if geom is not None:
            return geom
        # Spawned worker processes unpickle VllmConfig without re-running __post_init__,
        # so recover the attached FlexTPGeometry from vLLM's current config context.
        try:
            from vllm.config import get_current_vllm_config

            vllm_cfg = get_current_vllm_config()
            model_cfg = getattr(vllm_cfg, "model_config", None)
            for cfg in (
                getattr(model_cfg, "hf_config", None),
                getattr(model_cfg, "hf_text_config", None),
            ):
                cand = getattr(cfg, "_spark_flex_tp_geom", None)
                if cand is not None:
                    set_active_geometry(cand)
                    return cand
        except Exception:
            pass
        return None

    for attr_name in ("weight_loader", "weight_loader_v2"):
        if hasattr(qkv_cls, attr_name):
            orig_qkv = getattr(qkv_cls, attr_name)

            def _make_qkv(fn: Any):
                def _loader(
                    self: Any,
                    param: Any,
                    loaded_weight: torch.Tensor,
                    loaded_shard_id: str | None = None,
                ) -> Any:
                    geom = _resolve_geom(self)
                    if geom is not None:
                        loaded_weight = _transform_qkv_weight(
                            self, param, loaded_weight, loaded_shard_id, geom
                        )
                    return fn(self, param, loaded_weight, loaded_shard_id)

                return _loader

            setattr(qkv_cls, attr_name, _make_qkv(orig_qkv))

        if hasattr(merged_cls, attr_name):
            orig_mrg = getattr(merged_cls, attr_name)

            def _make_mrg(fn: Any):
                def _loader(
                    self: Any,
                    param: Any,
                    loaded_weight: torch.Tensor,
                    loaded_shard_id: Any = None,
                ) -> Any:
                    geom = _resolve_geom(self)
                    if geom is not None:
                        loaded_weight = _transform_merged_weight(
                            self, param, loaded_weight, loaded_shard_id, geom
                        )
                    return fn(self, param, loaded_weight, loaded_shard_id)

                return _loader

            setattr(merged_cls, attr_name, _make_mrg(orig_mrg))

        if hasattr(row_cls, attr_name):
            orig_row = getattr(row_cls, attr_name)

            def _make_row(fn: Any):
                def _loader(
                    self: Any,
                    param: Any,
                    loaded_weight: torch.Tensor,
                ) -> Any:
                    geom = _resolve_geom(self)
                    if geom is not None:
                        loaded_weight = _transform_row_weight(self, param, loaded_weight, geom)
                    return fn(self, param, loaded_weight)

                return _loader

            setattr(row_cls, attr_name, _make_row(orig_row))

    qkv_cls._spark_flex_tp_wrapped = True
    return True


def wrap_vocab_parallel_embedding_cls(
    vocab_cls: type[Any],
    tp_world_size_fn: Any | None = None,
) -> bool:
    """Wrap VocabParallelEmbedding.__init__ idempotently to align padding_size to lcm(pad, tp)."""
    if getattr(vocab_cls, "_spark_flex_tp_vocab_wrapped", False):
        return False

    orig_init = vocab_cls.__init__
    sig = inspect.signature(orig_init)

    def _resolve_tp_size(bound_args: dict[str, Any]) -> int:
        if bound_args.get("disable_tp", False):
            return 1
        pg = bound_args.get("parallel_group")
        if pg is not None:
            return int(getattr(pg, "world_size", 1))
        if tp_world_size_fn is not None:
            return int(tp_world_size_fn())
        try:
            from vllm.distributed import get_tensor_model_parallel_world_size

            return int(get_tensor_model_parallel_world_size())
        except Exception:
            return 1

    def wrapped_init(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        tp_size = _resolve_tp_size(bound.arguments)
        if tp_size > 1 and "padding_size" in bound.arguments:
            pad = int(bound.arguments["padding_size"] or 1)
            new_pad = math.lcm(pad, tp_size)
            if new_pad != pad:
                bound.arguments["padding_size"] = new_pad
                logger.info(
                    "flex_tp: TP=%d vocab padding_size %d->%d",
                    tp_size,
                    pad,
                    new_pad,
                )
        return orig_init(*bound.args, **bound.kwargs)

    vocab_cls.__init__ = wrapped_init
    vocab_cls._spark_flex_tp_vocab_wrapped = True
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

    try:
        from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

        wrap_vocab_parallel_embedding_cls(VocabParallelEmbedding)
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
