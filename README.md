# vllm-spark-tp

Zero-copy **N-node (`TP=2/3/4`) ConnectX-7 UMA RDMA collectives** + **non-power-of-two Flex-TP (`TP=3/5/6/7`)** composable plugins for **vLLM** (with optional **SGLang** adapter) on **NVIDIA DGX Spark / GB10 (`SM121`)** and unified-memory Blackwell clusters.

No custom vLLM fork required: both modules register through `vllm.general_plugins` and fall back cleanly when hardware requirements are not met.

---

## Why This Exists

| Problem | Stock vLLM / Existing PRs | `vllm-spark-tp` |
|---|---|---|
| Multi-node GB10 UMA small-message AllReduce | Falls back to `PyNccl` (~30–40 µs); [`vllm#72813`](https://github.com/vllm-project/vllm/pull/72813) targets `world_size == 2` only inside vLLM core | Drop-in `vllm.general_plugins` package for **`N = 2, 3, 4`** — including **1-hop simultaneous dual-port full-mesh for switchless 3-node ConnectX-7 triangles** |
| Batch-invariant collectives (`VLLM_BATCH_INVARIANT=1`) | FlashInfer and AITER disable themselves (no fixed reduction order) | **Fixed rank-order (`r = 0..N-1`) FP32 accumulation** — `0-ULP` bit-identical across all ranks and replays |
| Build-time `rdma-core` dependency | Requires `libibverbs-dev` headers on build host | Clean-room LP64 `rdma-core` ABI shim loaded via **`dlopen("libibverbs.so.1")`** (verified byte-for-byte with `static_assert` against system `<infiniband/verbs.h>`) |
| `TP=3 / 5 / 6 / 7` on 32/64-head models | Crashes on `num_heads % tp == 0`; [`vllm#47759`](https://github.com/vllm-project/vllm/pull/47759) is 63 files / +7,100 lines for Qwen3.5 only | Virtual config padding + zero-padded weight loaders (**`kv_dup=2`** cuts Qwen3 `64/4` @ `TP=3` Q overhead from `+50.0%` to **`+12.5%`**) |

---

## Architecture

```text
vllm.general_plugins ("spark_tp" -> vllm_spark_tp.plugin:register)
├── uma_rdma/                     # N=2/3/4 zero-copy UMA RDMA collectives
│   ├── csrc/ibverbs_abi.h        # Clean-room LP64 dlopen("libibverbs.so.1") shim
│   ├── csrc/uma_rdma_kernels.cuh # CUDA-Graph-native, sys-scope acquire/release, cv loads, FP32 fixed-order
│   ├── csrc/rdma_transport.h     # LocalMeshTransport (single-node) + RdmaMeshTransport (full-mesh RC)
│   ├── csrc/uma_rdma_ext.cu      # PyTorch CUDA extension bindings
│   ├── topology.py               # UMA check, P-core ranking (X925 > A725), dual-port N=3 planner
│   ├── vllm_hook.py              # Idempotent CudaCommunicator wrapper (tp, ep, dp)
│   └── sglang_hook.py            # Optional GroupCoordinator adapter
└── flex_tp/                      # Non-power-of-two virtual head & MLP padding
    ├── geometry.py               # Minimal-overhead GQA + LCM(tp, quant_block) planner
    ├── weight_pad.py             # Q/KV/O/MLP zero-pad, KV repeat_interleave, FP8 unit-scale pad
    └── vllm_hook.py              # Virtual hf_config + weight_loader wrappers + reference sharder
```

### Memory Ordering & CUDA Graph Design
- `kNumSlots = 8` ring in `cudaHostAllocMapped` unified memory with a device-side `dev_seq` counter so CUDA Graph replays advance slots with zero host intervention.
- Grace (`aarch64`) + Blackwell (`SM121`) coherence: `__threadfence_system()` + `st.release.sys.global.u64` doorbell publish, `ld.acquire.sys.global.u64` completion poll, and `ld.global.cv.*` cache-bypassing reads for peer shards (including odd non-16B byte tails in `all_gather`).
- Fixed `r = 0..N-1` FP32 accumulation ensures identical SHA-256 bit patterns on every rank.

---

## Validation Status (Measured on NVIDIA GB10, `SM121`, CUDA `13.4` / `PyTorch 2.14.1+cu130`)

> **Important scope note:** All numbers below were measured on a **standalone GB10 build node** (`roce*` ports currently `PORT_DOWN`). Real `mlx5` `ibv_reg_mr` unified-memory registration (`relaxed_ordering=true`) and single-node multi-rank CUDA-Graph `LocalMeshTransport` kernels are verified live. Multi-node **200G ConnectX-7 RoCE** throughput/latency numbers vs. `PyNccl` will be added in a scheduled maintenance window on the 3-node switchless triangle cluster.

### Test Suite & Hardware Probes
- **`pytest -q`:** **`172 passed in 14.36s`** (`ruff check .` & `ruff format --check .` clean)
- **`csrc/ibverbs_abi.h`:** 100% `static_assert` match against system `<infiniband/verbs.h>` (`aarch64` LP64)
- **Live `mlx5` UMA MR probe (`rocep1s0f0`):** `ok: true`, `lkey/rkey: 23301`, **`relaxed_ordering: true`**, `qp_created: true`, `max_inline_data: 316`
- **CUDA Graph ring-wrap test:** `32` consecutive replays (`4×` full wraps of `kNumSlots = 8`) across `N = 2, 3, 4` with changing payloads — `0-ULP` rank-identical SHA-256 on every replay

### Single-Node Local-Mesh CUDA-Graph `all_reduce` Baseline (`BF16`)

From [`results/gb10_local_mesh_baseline.json`](results/gb10_local_mesh_baseline.json) (`warmup=20`, `iters=100`, single-node CPU proxy memcpy over `cudaHostAllocMapped`):

| `world_size` | Bytes | CUDA-Event med (µs) | p95 (µs) | Sync Wall mean (µs) | Matches FP32 Ref | Rank `0-ULP` |
|---:|---:|---:|---:|---:|:---:|:---:|
| 2 | 4,096 | 12.53 | 13.66 | 18.09 | `true` | `true` |
| 2 | 20,480 | 27.87 | 29.60 | 32.85 | `true` | `true` |
| 2 | 65,536 | 68.67 | 68.99 | 73.18 | `true` | `true` |
| 2 | 163,840 | 49.79 | 51.65 | 54.03 | `true` | `true` |
| 2 | 1,048,576 | 177.57 | 185.54 | 217.92 | `true` | `true` |
| 3 | 4,096 | 16.34 | 18.14 | 21.31 | `true` | `true` |
| 3 | 20,480 | 31.70 | 32.32 | 35.72 | `true` | `true` |
| 3 | 65,536 | 70.91 | 72.96 | 76.30 | `true` | `true` |
| 3 | 163,840 | 59.42 | 62.18 | 66.78 | `true` | `true` |
| 3 | 1,048,576 | 269.94 | 283.84 | 279.93 | `true` | `true` |
| 4 | 4,096 | 22.72 | 24.54 | 23.46 | `true` | `true` |
| 4 | 20,480 | 38.19 | 40.19 | 40.26 | `true` | `true` |
| 4 | 65,536 | 79.42 | 81.15 | 81.72 | `true` | `true` |
| 4 | 163,840 | 72.53 | 75.71 | 74.97 | `true` | `true` |
| 4 | 1,048,576 | 359.70 | 411.78 | 356.58 | `true` | `true` |

*Observed tuning opportunity:* `64 KiB` (still on the `1-CTA` path) is slower than `160 KiB` (multi-CTA path) — e.g. `N=3: 70.91 µs vs. 59.42 µs` — indicating `kSingleCtaThresholdBytes` should drop below `64 KiB` during the upcoming multi-node RoCE tuning sweep.

### Flex-TP Full Transformer Layer Equivalence (`TP=1` vs `TP=3/6`)

From [`results/gb10_flex_tp_equiv.json`](results/gb10_flex_tp_equiv.json) (RMSNorm + QKV + optional QK-Norm + RoPE + causal GQA + O-proj + AllReduce + RMSNorm + SwiGLU MLP + AllReduce; `TP=3` runs both AllReduces through `uma_rdma.LocalMeshHandle(3)`):

| Geometry | `TP` | `q_pad` (+%) | `kv_dup` | `kv_pad` | `mlp_pad` (+%) | FP32 `max_abs` | BF16 `max_abs` | `argmax_match` |
|---|---:|---|---:|---:|---|---:|---:|:---:|
| Llama-3-8B (`32/8`) | 3 | 36 (`+12.5%`) | 1× | 9 | 14,592 (`+1.79%`) | `1.3e-6` | `0.03125` | `true` |
| Llama-3-70B (`64/8`) | 3 | 72 (`+12.5%`) | 1× | 9 | 28,800 (`+0.45%`) | `1.8e-6` | `0.03125` | `true` |
| Qwen3-235B-style (`64/4`, QK-Norm) | 3 | 72 (`+12.5%`) | 2× | 9 | 4,224 (`+3.12%`) | `1.4e-6` | `0.03125` | `true` |
| Qwen2-7B (`28/4`) | 3 | 42 (`+50.0%`) | 1× | 6 | 19,200 (`+1.35%`) | `1.2e-6` | `0.03125` | `true` |
| Llama-3-8B (`32/8`) | 6 | 36 (`+12.5%`) | 2× | 18 | 2,304 (`+12.5%`) | `5.0e-7` | `0.015625` | `true` |

---

## Quickstart

```bash
uv pip install -e ".[dev]"

# Run unit + live CUDA kernel + mlx5 MR probe tests
pytest -v

# Regenerate GB10 local-mesh baseline & Flex-TP equivalence receipts
uv run python benchmarks/bench_uma_rdma.py --out results/gb10_local_mesh_baseline.json
uv run python benchmarks/bench_flex_tp_equiv.py --out results/gb10_flex_tp_equiv.json
```

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `VLLM_SPARK_TP_RDMA` | `1` | Enable `uma_rdma` `CudaCommunicator` hook |
| `VLLM_SPARK_TP_FLEX` | `1` | Enable `flex_tp` `ModelConfig` & linear loader hooks |
| `VLLM_SPARK_TP_RDMA_MAX_BYTES` | `4194304` | Max tensor bytes routed through `uma_rdma` |
| `VLLM_SPARK_TP_HCA_MAP` | unset | Explicit per-rank peer HCA map (`0:hcaA,hcaB;1:hcaC,hcaD;2:hcaE,hcaF`) |
| `NCCL_IB_HCA` / `NCCL_IB_GID_INDEX` | unset / `0` | Standard allow/deny HCA filter and RoCE GID index |
| `VLLM_SPARK_TP_CUDA_ARCH` | auto | Override CUDA arch flag (defaults to detected `sm_XXa`) |

---

## Roadmap

1. Multi-node 200G ConnectX-7 RoCE benchmarks (`TP=2` dual-rail, `TP=3` switchless triangle vs. `PyNccl` & `PP=3`).
2. Tune `kSingleCtaThresholdBytes` (`16 KiB` / `32 KiB`) and multi-rail striping for `N=2` large payloads.
3. End-to-end `vllm serve` FP8 / NVFP4 checkpoint loading tests under `flex_tp`.

---

## Inquiries & License

Apache-2.0 licensed — see [`LICENSE`](LICENSE). For team sponsorships, multi-node GB10/SM121 optimization sprints, or hardware loans, open a thread in [**GitHub Discussions**](https://github.com/erickmsoftware/erickmsoftware/discussions).
