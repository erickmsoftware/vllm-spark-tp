"""Virtual padding geometry planner for non-power-of-two Tensor Parallelism."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _ceil_to_multiple(value: int, multiple: int) -> int:
    if multiple <= 1:
        return value
    return ((value + multiple - 1) // multiple) * multiple


@dataclass(frozen=True)
class FlexTPGeometry:
    """Exact padded geometry keeping uniform per-rank GQA ratios across TP ranks."""

    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    tp_size: int
    quant_block_size: int
    kv_dup_factor: int
    padded_q_heads: int
    padded_kv_heads: int
    padded_intermediate_size: int
    moe_intermediate_size: int | None = None
    padded_moe_intermediate_size: int | None = None

    @property
    def q_heads_per_rank(self) -> int:
        return self.padded_q_heads // self.tp_size

    @property
    def kv_heads_per_rank(self) -> int:
        return self.padded_kv_heads // self.tp_size

    @property
    def gqa_group_size(self) -> int:
        return self.padded_q_heads // self.padded_kv_heads

    @property
    def eff_kv_heads(self) -> int:
        return self.num_kv_heads * self.kv_dup_factor

    @property
    def needs_q_pad(self) -> bool:
        return self.padded_q_heads != self.num_q_heads

    @property
    def needs_kv_pad(self) -> bool:
        return self.padded_kv_heads != self.num_kv_heads or self.kv_dup_factor > 1

    @property
    def needs_mlp_pad(self) -> bool:
        return self.padded_intermediate_size != self.intermediate_size

    @property
    def needs_padding(self) -> bool:
        moe_pad = (
            self.padded_moe_intermediate_size is not None
            and self.padded_moe_intermediate_size != self.moe_intermediate_size
        )
        return self.needs_q_pad or self.needs_kv_pad or self.needs_mlp_pad or moe_pad

    @property
    def q_overhead_pct(self) -> float:
        return 100.0 * (self.padded_q_heads - self.num_q_heads) / self.num_q_heads

    @property
    def kv_overhead_pct(self) -> float:
        return 100.0 * (self.padded_kv_heads - self.num_kv_heads) / self.num_kv_heads

    @property
    def mlp_overhead_pct(self) -> float:
        return (
            100.0
            * (self.padded_intermediate_size - self.intermediate_size)
            / (self.intermediate_size)
        )


def compute_flex_tp_geometry(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    intermediate_size: int,
    tp_size: int,
    quant_block_size: int = 1,
    max_kv_dup: int = 2,
    moe_intermediate_size: int | None = None,
) -> FlexTPGeometry:
    """Choose the lowest-overhead virtual head & MLP padding for arbitrary TP size.

    When `num_q_heads // num_kv_heads` is divisible by a small factor `r`
    (e.g., Qwen3 `64/4`, `G=16`, `r=2`), duplicating each KV head `r` times
    before padding keeps the natural GQA head order intact while slashing
    padding overhead (for `64/4` at `TP=3`: `+12.5%` instead of `+50.0%`).
    """
    if tp_size < 1:
        raise ValueError(f"tp_size must be >= 1, got {tp_size}")
    if num_q_heads <= 0 or num_kv_heads <= 0:
        raise ValueError("num_q_heads and num_kv_heads must be positive")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )

    g = num_q_heads // num_kv_heads
    if tp_size == 1 or (num_q_heads % tp_size == 0 and num_kv_heads % tp_size == 0):
        best_r, best_kv_pad, best_q_pad = 1, num_kv_heads, num_q_heads
    else:
        candidates = [r for r in range(1, max(1, max_kv_dup) + 1) if g % r == 0]
        if not candidates:
            candidates = [1]
        best_key: tuple[int, int, int] | None = None
        best_r, best_kv_pad, best_q_pad = 1, num_kv_heads, num_q_heads
        for r in candidates:
            kv_eff = num_kv_heads * r
            kv_pad = _ceil_to_multiple(kv_eff, tp_size)
            q_pad = kv_pad * (g // r)
            key = (q_pad, kv_pad, r)
            if best_key is None or key < best_key:
                best_key = key
                best_r, best_kv_pad, best_q_pad = r, kv_pad, q_pad

    mlp_align = math.lcm(tp_size, max(1, quant_block_size))
    padded_mlp = _ceil_to_multiple(intermediate_size, mlp_align)
    padded_moe = (
        _ceil_to_multiple(moe_intermediate_size, mlp_align)
        if moe_intermediate_size is not None
        else None
    )

    return FlexTPGeometry(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        tp_size=tp_size,
        quant_block_size=max(1, quant_block_size),
        kv_dup_factor=best_r,
        padded_q_heads=best_q_pad,
        padded_kv_heads=best_kv_pad,
        padded_intermediate_size=padded_mlp,
        moe_intermediate_size=moe_intermediate_size,
        padded_moe_intermediate_size=padded_moe,
    )
