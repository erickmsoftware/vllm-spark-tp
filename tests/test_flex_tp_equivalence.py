"""End-to-end GB10 Transformer layer equivalence: TP=1 vs Flex-TP TP=3/5/6."""

from __future__ import annotations

import pytest
import torch

from vllm_spark_tp.flex_tp.geometry import compute_flex_tp_geometry
from vllm_spark_tp.flex_tp.vllm_hook import FlexTPReferenceSharder
from vllm_spark_tp.flex_tp.weight_pad import pad_fp8_block_scale
from vllm_spark_tp.uma_rdma.native import load_extension


def _make_layer_weights(
    *,
    hidden: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    inter: int,
    dtype: torch.dtype,
    device: str,
    use_qk_norm: bool,
    seed: int,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    s = 0.02
    w: dict[str, torch.Tensor] = {
        "norm1": torch.ones(hidden, device=device, dtype=dtype),
        "norm2": torch.ones(hidden, device=device, dtype=dtype),
        "q": torch.randn(num_q * head_dim, hidden, generator=g, device=device, dtype=dtype) * s,
        "k": torch.randn(num_kv * head_dim, hidden, generator=g, device=device, dtype=dtype) * s,
        "v": torch.randn(num_kv * head_dim, hidden, generator=g, device=device, dtype=dtype) * s,
        "o": torch.randn(hidden, num_q * head_dim, generator=g, device=device, dtype=dtype) * s,
        "gate": torch.randn(inter, hidden, generator=g, device=device, dtype=dtype) * s,
        "up": torch.randn(inter, hidden, generator=g, device=device, dtype=dtype) * s,
        "down": torch.randn(hidden, inter, generator=g, device=device, dtype=dtype) * s,
    }
    if use_qk_norm:
        w["q_norm"] = torch.ones(head_dim, device=device, dtype=dtype)
        w["k_norm"] = torch.ones(head_dim, device=device, dtype=dtype)
    return w


def _rope_tables(seq: int, head_dim: int, dtype: torch.dtype, device: str):
    pos = torch.arange(seq, device=device, dtype=torch.float32)[:, None]
    idx = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
    inv = 1.0 / (10000.0**idx)
    ang = pos * inv[None, :]
    return ang.cos()[None, None, :, :].to(dtype), ang.sin()[None, None, :, :].to(dtype)


def _bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    # Convert IEEE BF16 sign-magnitude bits to monotonic ordered uint16.
    def _ordered(x: torch.Tensor) -> torch.Tensor:
        u = x.view(torch.uint16).to(torch.int32)
        return torch.where((u & 0x8000) != 0, 0xFFFF - u, u + 0x8000)

    return int((_ordered(a) - _ordered(b)).abs().max().item())


@pytest.mark.parametrize(
    "name,hq,hkv,d,inter,qk_norm,tp",
    [
        ("llama3_tp3_uma", 32, 8, 128, 14336, False, 3),
        ("qwen3_tp3_kvdup2_uma", 64, 4, 128, 2048, True, 3),
        ("llama3_tp5", 32, 8, 64, 1024, False, 5),
        ("qwen3_tp6_kvdup2", 64, 4, 64, 1024, True, 6),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_flex_tp_transformer_equivalence(
    name: str,
    hq: int,
    hkv: int,
    d: int,
    inter: int,
    qk_norm: bool,
    tp: int,
    dtype: torch.dtype,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA GPU")

    # Keep hidden compact for fast test runtime while preserving exact real head counts.
    hidden = 256
    bsz, seq = 2, 16
    geom = compute_flex_tp_geometry(
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=d,
        intermediate_size=inter,
        tp_size=tp,
    )
    sharder = FlexTPReferenceSharder(geom, use_qk_norm=qk_norm)
    w = _make_layer_weights(
        hidden=hidden,
        num_q=hq,
        num_kv=hkv,
        head_dim=d,
        inter=inter,
        dtype=dtype,
        device="cuda",
        use_qk_norm=qk_norm,
        seed=42,
    )
    gen = torch.Generator(device="cuda").manual_seed(99)
    x = torch.randn(bsz, seq, hidden, generator=gen, device="cuda", dtype=dtype)
    cos, sin = _rope_tables(seq, d, dtype, "cuda")

    ref = sharder.forward_tp1(x, w, cos, sin)

    mesh = None
    if tp == 3:
        ext = load_extension()
        mesh = ext.LocalMeshHandle(3, 512 * 1024)
    try:
        out = sharder.forward_flex_tp(x, w, cos, sin, mesh=mesh)
    finally:
        if mesh is not None:
            mesh.destroy()

    max_diff = float((out.float() - ref.float()).abs().max())
    if dtype == torch.float32:
        assert max_diff < 1e-5, f"{name} fp32 max_diff={max_diff}"
    else:
        mean_diff = float((out.float() - ref.float()).abs().mean())
        assert torch.allclose(out.float(), ref.float(), rtol=1e-2, atol=1.6e-2), (
            f"{name} bf16 max_diff={max_diff}"
        )
        # Check strict ULP bound on O(1) values (two sequential split-K AllReduces: <= 2 BF16 ULP).
        unit_scale = ref.abs() >= 1.0
        if bool(unit_scale.any()):
            max_ulp = _bf16_ulp_diff(out[unit_scale], ref[unit_scale])
            assert max_ulp <= 2, f"{name} bf16 |ref|>=1 max_ulp={max_ulp} max_diff={max_diff}"
        assert mean_diff < 2e-3, f"{name} bf16 mean_diff={mean_diff}"
    assert torch.equal(out.argmax(dim=-1), ref.argmax(dim=-1))


def test_fp8_block_scale_padding_uses_ones() -> None:
    scale = torch.full((2, 3), 0.25, dtype=torch.float32)
    padded = pad_fp8_block_scale(
        scale, real_rows=200, padded_rows=384, real_cols=300, padded_cols=512, block_size=128
    )
    assert padded.shape == (3, 4)
    assert torch.equal(padded[:2, :3], scale)
    assert float(padded[2, :].min()) == 1.0
    assert float(padded[:, 3].min()) == 1.0


def test_fp8_block_scale_flex_tp3_forward_equivalence() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA GPU")
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("Requires float8_e4m3fn support")

    def _dequant_block128(w_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        rows, cols = w_fp8.shape
        out = w_fp8.float()
        bs = 128
        for rb in range((rows + bs - 1) // bs):
            r0, r1 = rb * bs, min((rb + 1) * bs, rows)
            for cb in range((cols + bs - 1) // bs):
                c0, c1 = cb * bs, min((cb + 1) * bs, cols)
                out[r0:r1, c0:c1] *= scale[rb, cb]
        return out

    geom = compute_flex_tp_geometry(
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=16,
        intermediate_size=1024,
        tp_size=3,
        quant_block_size=128,
    )
    hidden = 256
    real_o_cols = geom.num_q_heads * geom.head_dim  # 512
    pad_o_cols = geom.padded_q_heads * geom.head_dim  # 576
    bs = 128
    gen = torch.Generator(device="cuda").manual_seed(2026)

    # FP8 weight + block scales for o_proj and down_proj.
    for real_cols, pad_cols in [
        (real_o_cols, pad_o_cols),
        (geom.intermediate_size, geom.padded_intermediate_size),
    ]:
        w_f32 = torch.randn(hidden, real_cols, generator=gen, device="cuda") * 0.25
        w_fp8 = w_f32.to(torch.float8_e4m3fn)
        scale = (
            torch.rand(
                (hidden + bs - 1) // bs,
                (real_cols + bs - 1) // bs,
                generator=gen,
                device="cuda",
                dtype=torch.float32,
            )
            + 0.25
        )
        # Zero-pad FP8 weights and pad scales with 1.0 (never 0.0 / NaN).
        w_pad = torch.zeros(hidden, pad_cols, device="cuda", dtype=torch.float8_e4m3fn)
        w_pad[:, :real_cols] = w_fp8
        s_pad = pad_fp8_block_scale(
            scale,
            real_rows=hidden,
            padded_rows=hidden,
            real_cols=real_cols,
            padded_cols=pad_cols,
            block_size=bs,
        )
        x = torch.randn(4, real_cols, generator=gen, device="cuda", dtype=torch.float32)
        x_pad = torch.zeros(4, pad_cols, device="cuda", dtype=torch.float32)
        x_pad[:, :real_cols] = x

        ref = torch.nn.functional.linear(x, _dequant_block128(w_fp8, scale))
        w_deq_pad = _dequant_block128(w_pad, s_pad)
        assert not bool(torch.isnan(w_deq_pad).any())

        shard_cols = pad_cols // 3
        acc = torch.zeros_like(ref)
        for r in range(3):
            c0, c1 = r * shard_cols, (r + 1) * shard_cols
            acc = acc + torch.nn.functional.linear(x_pad[:, c0:c1], w_deq_pad[:, c0:c1])
        max_diff = float((acc - ref).abs().max())
        assert max_diff < 1e-4, f"FP8 flex_tp3 max_diff={max_diff}"
