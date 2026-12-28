"""Benchmark & equivalence receipt for Flex-TP (TP=1 vs TP=3/5/6) on GB10."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import torch

from vllm_spark_tp.flex_tp.geometry import compute_flex_tp_geometry
from vllm_spark_tp.flex_tp.vllm_hook import FlexTPReferenceSharder
from vllm_spark_tp.uma_rdma.native import load_extension


def _rope(seq: int, d: int, dtype: torch.dtype, dev: str) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(seq, device=dev, dtype=torch.float32)[:, None]
    inv = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device=dev, dtype=torch.float32) / d))
    ang = pos * inv[None, :]
    return ang.cos()[None, None, :, :].to(dtype), ang.sin()[None, None, :, :].to(dtype)


def run_case(
    name: str,
    hq: int,
    hkv: int,
    d: int,
    inter: int,
    tp: int,
    quant_block: int,
    qk_norm: bool,
) -> dict:
    hidden = 512
    bsz, seq = 2, 32
    geom = compute_flex_tp_geometry(
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=d,
        intermediate_size=inter,
        tp_size=tp,
        quant_block_size=quant_block,
    )
    sharder = FlexTPReferenceSharder(geom, use_qk_norm=qk_norm)
    results = {}
    for dtype_name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        g = torch.Generator(device="cuda").manual_seed(42)
        s = 0.02
        w = {
            "norm1": torch.ones(hidden, device="cuda", dtype=dtype),
            "norm2": torch.ones(hidden, device="cuda", dtype=dtype),
            "q": torch.randn(hq * d, hidden, generator=g, device="cuda", dtype=dtype) * s,
            "k": torch.randn(hkv * d, hidden, generator=g, device="cuda", dtype=dtype) * s,
            "v": torch.randn(hkv * d, hidden, generator=g, device="cuda", dtype=dtype) * s,
            "o": torch.randn(hidden, hq * d, generator=g, device="cuda", dtype=dtype) * s,
            "gate": torch.randn(inter, hidden, generator=g, device="cuda", dtype=dtype) * s,
            "up": torch.randn(inter, hidden, generator=g, device="cuda", dtype=dtype) * s,
            "down": torch.randn(hidden, inter, generator=g, device="cuda", dtype=dtype) * s,
        }
        if qk_norm:
            w["q_norm"] = torch.ones(d, device="cuda", dtype=dtype)
            w["k_norm"] = torch.ones(d, device="cuda", dtype=dtype)
        x = torch.randn(bsz, seq, hidden, generator=g, device="cuda", dtype=dtype)
        cos, sin = _rope(seq, d, dtype, "cuda")
        ref = sharder.forward_tp1(x, w, cos, sin)
        mesh = load_extension().LocalMeshHandle(tp, 1024 * 1024) if tp == 3 else None
        try:
            out = sharder.forward_flex_tp(x, w, cos, sin, mesh=mesh)
        finally:
            if mesh is not None:
                mesh.destroy()
        diff = float((out.float() - ref.float()).abs().max())
        argmax_match = bool(torch.equal(out.argmax(dim=-1), ref.argmax(dim=-1)))
        results[dtype_name] = {
            "max_abs_diff": round(diff, 7),
            "argmax_match": argmax_match,
        }

    return {
        "model_geometry": name,
        "tp_size": tp,
        "quant_block_size": quant_block,
        "num_q_heads": hq,
        "padded_q_heads": geom.padded_q_heads,
        "q_overhead_pct": round(geom.q_overhead_pct, 2),
        "num_kv_heads": hkv,
        "kv_dup_factor": geom.kv_dup_factor,
        "padded_kv_heads": geom.padded_kv_heads,
        "kv_overhead_pct": round(geom.kv_overhead_pct, 2),
        "intermediate_size": inter,
        "padded_intermediate_size": geom.padded_intermediate_size,
        "mlp_overhead_pct": round(geom.mlp_overhead_pct, 2),
        "used_uma_rdma_mesh": tp == 3,
        "equivalence": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/gb10_flex_tp_equiv.json"))
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    cases = [
        run_case("Llama-3-8B (32/8)", 32, 8, 128, 14336, 3, 128, False),
        run_case("Llama-3-70B (64/8)", 64, 8, 128, 28672, 3, 128, False),
        run_case("Qwen3-235B-style (64/4, QK-Norm)", 64, 4, 128, 4096, 3, 128, True),
        run_case("Qwen2-7B (28/4)", 28, 4, 128, 18944, 3, 128, False),
        run_case("Llama-3-8B (32/8, TP=6)", 32, 8, 64, 2048, 6, 128, False),
    ]
    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "device": props.name,
        "cc": f"{props.major}.{props.minor}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
