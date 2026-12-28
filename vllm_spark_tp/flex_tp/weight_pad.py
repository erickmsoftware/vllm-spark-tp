"""Weight and FP8 block-scale padding transforms for Flex-TP virtual layouts."""

from __future__ import annotations

import torch

from .geometry import FlexTPGeometry


def pad_q_weight(weight: torch.Tensor, geom: FlexTPGeometry) -> torch.Tensor:
    """Zero-pad Q projection output rows [H_q * D, ...] -> [H_q_pad * D, ...]."""
    real_rows = geom.num_q_heads * geom.head_dim
    pad_rows = geom.padded_q_heads * geom.head_dim
    if pad_rows == real_rows:
        return weight
    if weight.shape[0] != real_rows:
        raise ValueError(f"Expected Q weight dim 0 == {real_rows}, got {weight.shape[0]}")
    out = weight.new_zeros((pad_rows,) + weight.shape[1:])
    out[:real_rows].copy_(weight)
    return out


def pad_kv_weight(weight: torch.Tensor, geom: FlexTPGeometry) -> torch.Tensor:
    """Repeat each KV head by kv_dup_factor, then zero-pad to padded_kv_heads * head_dim."""
    real_rows = geom.num_kv_heads * geom.head_dim
    pad_rows = geom.padded_kv_heads * geom.head_dim
    if weight.shape[0] == pad_rows and geom.kv_dup_factor == 1:
        return weight
    if weight.shape[0] != real_rows:
        raise ValueError(f"Expected KV weight dim 0 == {real_rows}, got {weight.shape[0]}")
    if geom.kv_dup_factor > 1:
        heads = weight.view(geom.num_kv_heads, geom.head_dim, *weight.shape[1:])
        dup = heads.repeat_interleave(geom.kv_dup_factor, dim=0)
        eff = dup.reshape(geom.eff_kv_heads * geom.head_dim, *weight.shape[1:])
    else:
        eff = weight
    if eff.shape[0] == pad_rows:
        return eff
    out = weight.new_zeros((pad_rows,) + weight.shape[1:])
    out[: eff.shape[0]].copy_(eff)
    return out


def pad_qkv_packed(qkv_weight: torch.Tensor, geom: FlexTPGeometry) -> torch.Tensor:
    """Transform a packed [Q; K; V] weight tensor to the padded virtual geometry."""
    q_rows = geom.num_q_heads * geom.head_dim
    kv_rows = geom.num_kv_heads * geom.head_dim
    if qkv_weight.shape[0] != q_rows + 2 * kv_rows:
        raise ValueError(
            f"Expected packed QKV dim 0 == {q_rows + 2 * kv_rows}, got {qkv_weight.shape[0]}"
        )
    q = qkv_weight[:q_rows]
    k = qkv_weight[q_rows : q_rows + kv_rows]
    v = qkv_weight[q_rows + kv_rows :]
    return torch.cat(
        [pad_q_weight(q, geom), pad_kv_weight(k, geom), pad_kv_weight(v, geom)],
        dim=0,
    )


def pad_o_proj_weight(weight: torch.Tensor, geom: FlexTPGeometry) -> torch.Tensor:
    """Zero-pad O projection input columns [hidden, H_q * D] -> [hidden, H_q_pad * D]."""
    real_cols = geom.num_q_heads * geom.head_dim
    pad_cols = geom.padded_q_heads * geom.head_dim
    if pad_cols == real_cols:
        return weight
    if weight.shape[1] != real_cols:
        raise ValueError(f"Expected o_proj dim 1 == {real_cols}, got {weight.shape[1]}")
    out = weight.new_zeros((weight.shape[0], pad_cols))
    out[:, :real_cols].copy_(weight)
    return out


def pad_gate_up_weight(
    weight: torch.Tensor,
    geom: FlexTPGeometry,
    *,
    is_merged: bool = False,
) -> torch.Tensor:
    """Zero-pad MLP gate/up projection rows to padded_intermediate_size (per half if merged)."""
    real_i = geom.intermediate_size
    pad_i = geom.padded_intermediate_size
    if pad_i == real_i:
        return weight
    if is_merged:
        if weight.shape[0] != 2 * real_i:
            raise ValueError(
                f"Expected merged gate_up dim 0 == {2 * real_i}, got {weight.shape[0]}"
            )
        gate = pad_gate_up_weight(weight[:real_i], geom, is_merged=False)
        up = pad_gate_up_weight(weight[real_i:], geom, is_merged=False)
        return torch.cat([gate, up], dim=0)
    if weight.shape[0] != real_i:
        raise ValueError(f"Expected gate/up dim 0 == {real_i}, got {weight.shape[0]}")
    out = weight.new_zeros((pad_i,) + weight.shape[1:])
    out[:real_i].copy_(weight)
    return out


def pad_down_proj_weight(weight: torch.Tensor, geom: FlexTPGeometry) -> torch.Tensor:
    """Zero-pad MLP down_proj input columns [hidden, I] -> [hidden, I_pad]."""
    real_i = geom.intermediate_size
    pad_i = geom.padded_intermediate_size
    if pad_i == real_i:
        return weight
    if weight.shape[1] != real_i:
        raise ValueError(f"Expected down_proj dim 1 == {real_i}, got {weight.shape[1]}")
    out = weight.new_zeros((weight.shape[0], pad_i))
    out[:, :real_i].copy_(weight)
    return out


def pad_fp8_block_scale(
    scale: torch.Tensor,
    *,
    real_rows: int,
    padded_rows: int,
    real_cols: int,
    padded_cols: int,
    block_size: int = 128,
) -> torch.Tensor:
    """Pad an FP8 block-wise scale matrix with 1.0 (never 0.0/NaN).

    Zeroed FP8 weight elements remain exact 0.0 when multiplied by unit scale 1.0,
    preventing NaN propagation from 0 * Inf/NaN scales during dequantization.
    """
    s_real_r = (real_rows + block_size - 1) // block_size
    s_pad_r = (padded_rows + block_size - 1) // block_size
    s_real_c = (real_cols + block_size - 1) // block_size
    s_pad_c = (padded_cols + block_size - 1) // block_size
    if scale.shape != (s_real_r, s_real_c):
        raise ValueError(f"Expected scale shape {(s_real_r, s_real_c)}, got {tuple(scale.shape)}")
    if (s_pad_r, s_pad_c) == (s_real_r, s_real_c):
        return scale
    out = scale.new_ones((s_pad_r, s_pad_c))
    out[:s_real_r, :s_real_c].copy_(scale)
    return out


def pad_nvfp4_weight_and_scales(
    packed_weight: torch.Tensor,
    block_scales: torch.Tensor,
    *,
    real_rows: int,
    padded_rows: int,
    real_cols: int,
    padded_cols: int,
    block_size: int = 16,
    kv_dup_factor: int = 1,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad packed NVFP4 E2M1 uint8 weights (2 nibbles/byte along cols) and FP8 block scales.

    When ``kv_dup_factor > 1``, repeats each real KV head across both packed weights and
    block scales before zero-padding weights (0x00) and unit-scale padding scales (1.0).
    """
    if real_cols % block_size != 0 or padded_cols % block_size != 0:
        raise ValueError(
            f"NVFP4 cols must be multiples of block_size={block_size}, "
            f"got real_cols={real_cols}, padded_cols={padded_cols}"
        )
    if packed_weight.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 packed NVFP4 weight, got {packed_weight.dtype}")
    if packed_weight.shape != (real_rows, real_cols // 2):
        raise ValueError(
            f"Expected packed_weight shape {(real_rows, real_cols // 2)}, "
            f"got {tuple(packed_weight.shape)}"
        )
    if block_scales.shape != (real_rows, real_cols // block_size):
        raise ValueError(
            f"Expected block_scales shape {(real_rows, real_cols // block_size)}, "
            f"got {tuple(block_scales.shape)}"
        )

    eff_w = packed_weight
    eff_s = block_scales
    eff_rows = real_rows
    if kv_dup_factor > 1:
        if num_kv_heads is None or head_dim is None or real_rows != num_kv_heads * head_dim:
            raise ValueError(
                "kv_dup_factor > 1 requires num_kv_heads and head_dim with "
                "real_rows == num_kv_heads * head_dim"
            )
        eff_w = (
            packed_weight.view(num_kv_heads, head_dim, real_cols // 2)
            .repeat_interleave(kv_dup_factor, dim=0)
            .reshape(num_kv_heads * kv_dup_factor * head_dim, real_cols // 2)
        )
        eff_s = (
            block_scales.view(num_kv_heads, head_dim, real_cols // block_size)
            .repeat_interleave(kv_dup_factor, dim=0)
            .reshape(num_kv_heads * kv_dup_factor * head_dim, real_cols // block_size)
        )
        eff_rows = num_kv_heads * kv_dup_factor * head_dim

    if padded_rows < eff_rows or padded_cols < real_cols:
        raise ValueError(
            f"Padded shape {(padded_rows, padded_cols)} smaller than "
            f"effective {(eff_rows, real_cols)}"
        )

    if (padded_rows, padded_cols) == (eff_rows, real_cols):
        return eff_w, eff_s

    out_w = packed_weight.new_zeros((padded_rows, padded_cols // 2))
    out_w[:eff_rows, : real_cols // 2].copy_(eff_w)

    unit_scale = torch.tensor(1.0, dtype=block_scales.dtype, device=block_scales.device)
    out_s = torch.full(
        (padded_rows, padded_cols // block_size),
        unit_scale,
        dtype=block_scales.dtype,
        device=block_scales.device,
    )
    out_s[:eff_rows, : real_cols // block_size].copy_(eff_s)
    return out_w, out_s
