#!/usr/bin/env python3
"""Benchmark & config smoke driver for real `vllm serve` with Flex-TP + UMA RDMA."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_PROMPTS = [
    "Explain why fixed rank-order FP32 AllReduce is batch-invariant on multi-node GPU clusters.",
    "Write a concise Python function implementing binary search on a sorted list.",
    "Summarize the trade-off between PCIe Gen4 and Gen5 NVMe for LLM KV-cache offloading.",
]


def _make_tiny_llama_dir(
    root: Path,
    *,
    num_q: int = 8,
    num_kv: int = 2,
    head_dim: int = 128,
    intermediate_size: int = 2816,
    quantization: str = "none",
) -> Path:
    cfg: dict[str, Any] = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": num_q * head_dim,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_q,
        "num_key_value_heads": num_kv,
        "head_dim": head_dim,
        "num_hidden_layers": 2,
        "vocab_size": 1024,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-6,
        "torch_dtype": "bfloat16",
    }
    if quantization == "fp8":
        cfg["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
    elif quantization == "modelopt":
        cfg["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
        }
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return root


def run_smoke_config_only(*, tp_size: int, quantization: str) -> dict[str, Any]:
    """Validate real vLLM `VllmConfig` + `FlexTP` pre-verification without loading 70B weights."""
    import vllm
    from vllm.config import LoadConfig, ModelConfig, ParallelConfig, VllmConfig

    from vllm_spark_tp.flex_tp.vllm_hook import infer_quant_block_size
    from vllm_spark_tp.flex_tp.vllm_hook import install as install_flex

    assert install_flex(), "failed to install flex_tp hooks"
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = _make_tiny_llama_dir(Path(tmp), quantization=quantization)
        model_cfg = ModelConfig(
            model=str(model_dir),
            tokenizer=None,
            dtype="bfloat16",
            skip_tokenizer_init=True,
            max_model_len=512,
        )
        par_cfg = ParallelConfig(
            tensor_parallel_size=tp_size,
            nnodes=tp_size,
            distributed_executor_backend="mp",
        )
        qbs = infer_quant_block_size(model_cfg.hf_config)
        vllm_cfg = VllmConfig(
            model_config=model_cfg,
            parallel_config=par_cfg,
            load_config=LoadConfig(),
        )
        hf = vllm_cfg.model_config.hf_config
        geom = getattr(hf, "_spark_flex_tp_geom", None)
        return {
            "mode": "smoke-config-only",
            "vllm_version": vllm.__version__,
            "tp_size": tp_size,
            "quantization": quantization,
            "inferred_quant_block_size": qbs,
            "padded_q_heads": int(hf.num_attention_heads),
            "padded_kv_heads": int(hf.num_key_value_heads),
            "padded_intermediate_size": int(hf.intermediate_size),
            "kv_dup_factor": geom.kv_dup_factor if geom is not None else 1,
            "arch_q_heads": int(
                vllm_cfg.model_config.get_model_arch_config().total_num_attention_heads
            ),
        }


def run_live_endpoint_bench(
    *,
    base_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
) -> dict[str, Any]:
    """Query a running OpenAI-compatible `vllm serve` endpoint and record latency/throughput."""
    rows: list[dict[str, Any]] = []
    endpoint = base_url.rstrip("/") + "/v1/completions"
    for idx, prompt in enumerate(prompts):
        payload = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        usage = data.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens", 0))
        rows.append(
            {
                "prompt_idx": idx,
                "completion_tokens": comp_toks,
                "elapsed_s": round(dt, 4),
                "tok_per_s": round(comp_toks / dt, 2) if dt > 0 else 0.0,
            }
        )
    tot_tok = sum(r["completion_tokens"] for r in rows)
    tot_s = sum(r["elapsed_s"] for r in rows)
    return {
        "mode": "live-endpoint",
        "base_url": base_url,
        "model": model,
        "max_tokens": max_tokens,
        "total_completion_tokens": tot_tok,
        "total_elapsed_s": round(tot_s, 4),
        "aggregate_tok_per_s": round(tot_tok / tot_s, 2) if tot_s > 0 else 0.0,
        "requests": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-config-only", action="store_true")
    ap.add_argument("--tp", type=int, default=3)
    ap.add_argument("--quantization", choices=("none", "fp8", "modelopt"), default="fp8")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.smoke_config_only:
        result = run_smoke_config_only(tp_size=args.tp, quantization=args.quantization)
    else:
        if not args.model:
            ap.error("--model is required unless --smoke-config-only is set")
        result = run_live_endpoint_bench(
            base_url=args.base_url,
            model=args.model,
            prompts=DEFAULT_PROMPTS,
            max_tokens=args.max_tokens,
        )

    text = json.dumps(result, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
