"""Unit tests for Flex-TP virtual padding geometry across mainstream models & TP sizes."""

from __future__ import annotations

import pytest

from vllm_spark_tp.flex_tp.geometry import compute_flex_tp_geometry


def test_llama3_8b_tp3() -> None:
    g = compute_flex_tp_geometry(
        num_q_heads=32, num_kv_heads=8, head_dim=128, intermediate_size=14336, tp_size=3
    )
    assert g.kv_dup_factor == 1
    assert g.padded_kv_heads == 9
    assert g.padded_q_heads == 36
    assert g.q_heads_per_rank == 12
    assert g.kv_heads_per_rank == 3
    assert g.gqa_group_size == 4
    assert g.padded_intermediate_size == 14337
    assert g.q_overhead_pct == pytest.approx(12.5)
    assert g.needs_padding is True


def test_llama3_70b_tp3_quant128() -> None:
    g = compute_flex_tp_geometry(
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=28672,
        tp_size=3,
        quant_block_size=128,
    )
    assert g.padded_kv_heads == 9
    assert g.padded_q_heads == 72
    assert g.padded_intermediate_size % 384 == 0
    assert g.padded_intermediate_size == 28800
    assert g.q_overhead_pct == pytest.approx(12.5)
    assert g.mlp_overhead_pct < 0.5


def test_qwen3_64_4_uses_kv_dup_2_to_cut_overhead() -> None:
    g = compute_flex_tp_geometry(
        num_q_heads=64,
        num_kv_heads=4,
        head_dim=128,
        intermediate_size=17408,
        tp_size=3,
        quant_block_size=128,
        max_kv_dup=2,
    )
    # Without kv_dup: kv_pad=6, q_pad=96 (+50%). With kv_dup=2: kv_pad=9, q_pad=72 (+12.5%).
    assert g.kv_dup_factor == 2
    assert g.eff_kv_heads == 8
    assert g.padded_kv_heads == 9
    assert g.padded_q_heads == 72
    assert g.gqa_group_size == 8
    assert g.q_overhead_pct == pytest.approx(12.5)


def test_qwen2_7b_tp3_prime_gqa() -> None:
    g = compute_flex_tp_geometry(
        num_q_heads=28, num_kv_heads=4, head_dim=128, intermediate_size=18944, tp_size=3
    )
    assert g.kv_dup_factor == 1
    assert g.padded_kv_heads == 6
    assert g.padded_q_heads == 42
    assert g.q_heads_per_rank == 14
    assert g.kv_heads_per_rank == 2


@pytest.mark.parametrize("tp_size", [2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize("quant_block", [1, 16, 32, 128])
def test_invariants_across_tp_sizes(tp_size: int, quant_block: int) -> None:
    for hq, hkv, inter in [(32, 8, 14336), (64, 8, 28672), (64, 4, 17408), (16, 4, 8192)]:
        g = compute_flex_tp_geometry(
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=128,
            intermediate_size=inter,
            tp_size=tp_size,
            quant_block_size=quant_block,
        )
        assert g.padded_q_heads % tp_size == 0
        assert g.padded_kv_heads % tp_size == 0
        assert g.padded_q_heads >= hq
        assert g.padded_kv_heads >= g.eff_kv_heads
        assert g.padded_q_heads // g.padded_kv_heads == (hq // hkv) // g.kv_dup_factor
        assert g.padded_intermediate_size % tp_size == 0
        assert g.padded_intermediate_size % quant_block == 0


def test_divisible_tp4_needs_no_padding() -> None:
    g = compute_flex_tp_geometry(
        num_q_heads=32, num_kv_heads=8, head_dim=128, intermediate_size=14336, tp_size=4
    )
    assert g.needs_padding is False
