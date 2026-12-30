# vllm-spark-tp

[![CI](https://github.com/erickmsoftware/vllm-spark-tp/actions/workflows/ci.yml/badge.svg)](https://github.com/erickmsoftware/vllm-spark-tp/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/erickmsoftware/vllm-spark-tp)](https://github.com/erickmsoftware/vllm-spark-tp/releases)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Zero-copy **N-node (`TP=2/3/4`) ConnectX-7 UMA RDMA collectives** + **non-power-of-two Flex-TP (`TP=3/5/6/7`)** composable plugins for **vLLM** (with optional **SGLang** adapter) on **NVIDIA DGX Spark / GB10 (`SM121`)** and unified-memory Blackwell clusters.

No custom vLLM fork required: both modules register through `vllm.general_plugins` and fall back cleanly when hardware requirements are not met.

![Live 3-Node GB10 200G RoCEv2 & Flex-TP Benchmarks](results/roce_triangle_bench.png)

---

## Why This Exists

| Problem | Stock vLLM / Existing PRs | `vllm-spark-tp` |
|---|---|---|
| Multi-node GB10 UMA small-message AllReduce | Falls back to `PyNccl` (57.82 µs at 4 KiB on this rig); [`vllm#72813`](https://github.com/vllm-project/vllm/pull/72813) targets `world_size == 2` only inside vLLM core | Drop-in `vllm.general_plugins` package for **`N = 2, 3, 4`** — including **1-hop simultaneous dual-port full-mesh for switchless 3-node ConnectX-7 triangles** |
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

## Live Multi-Node 200G ConnectX-7 RoCEv2 Results (`NVIDIA GB10`, `SM121`, CUDA `13.5`)

Measured across 3 physical ASUS Ascent GX10 (`GB10` / `SM121`) nodes wired in a **switchless 200GbE ConnectX-7 triangle** (`MTU 9000`, RoCEv2 IPv4 GID index `3`, pinned Cortex-X925 core `19`, `PyTorch 2.16.0.dev20261116+cu135`, `warmup=30`, `iters=200`, CUDA Graph replay).

### 1. `TP=2` Point-to-Point RoCEv2 (`all_reduce`, `BF16`)

From [`results/gb10_roce_tp2_bench.json`](results/gb10_roce_tp2_bench.json) (two nodes of the triangle, `rocep1s0f0` ↔ `rocep1s0f1`, `single_cta_threshold_bytes=16384`):

| Bytes | `uma_rdma` med (p95) µs | `PyNccl` med (p95) µs | Speedup vs NCCL | FP32 Ref | Rank `0-ULP` | `AG` / `RS` |
|---:|---:|---:|---:|:---:|:---:|:---:|
| 4,096 | **13.44** (17.63) | 57.82 (59.14) | **4.30×** | `true` | `true` | `true` / `true` |
| 20,480 | **23.73** (29.70) | 57.82 (60.54) | **2.44×** | `true` | `true` | `true` / `true` |
| 65,536 | **48.34** (58.24) | 58.43 (68.83) | **1.21×** | `true` | `true` | `true` / `true` |
| 163,840 | **72.80** (79.10) | 78.98 (89.57) | **1.09×** | `true` | `true` | `true` / `true` |
| 1,048,576 | **240.82** (271.26) | 449.09 (498.08) | **1.86×** | `true` | `true` | `true` / `true` |
| 4,194,304 | 823.30 (936.13) | **438.51** (456.58) | 0.53× | `true` | `true` | `true` / `true` |

### 2. `TP=3` Switchless Triangle RoCEv2 (`all_reduce`, `BF16` — 1-Hop Dual-Port Full-Mesh)

From [`results/gb10_roce_tp3_t16k.json`](results/gb10_roce_tp3_t16k.json) (winning `single_cta_threshold_bytes=16384` from our `16K/32K/64K` sweep in [`t32k`](results/gb10_roce_tp3_t32k.json) / [`t64k`](results/gb10_roce_tp3_t64k.json)), compared against tuned `NCCL_ALGO=Ring` + `NCCL_IB_SUBNET_AWARE_ROUTING=1` + `NCCL_SWITCHLESS_BIDIRECTIONAL=1` (stock unflagged NCCL timed out on the triangle):

| Bytes | `uma_rdma` med (p95) µs | Tuned NCCL med (p95) µs | Speedup vs NCCL | FP32 Ref | Rank `0-ULP` | `AG` / `RS` |
|---:|---:|---:|---:|:---:|:---:|:---:|
| 4,096 | **15.30** (15.74) | 70.78 (72.96) | **4.63×** | `true` | `true` | `true` / `true` |
| 20,480 | **25.92** (29.66) | 64.93 (75.01) | **2.51×** | `true` | `true` | `true` / `true` |
| 65,536 | **56.51** (72.96) | 78.99 (85.47) | **1.40×** | `true` | `true` | `true` / `true` |
| 163,840 | **80.93** (83.55) | 138.45 (153.89) | **1.71×** | `true` | `true` | `true` / `true` |
| 1,048,576 | 306.18 (310.46) | **290.05** (522.75) | 0.95× | `true` | `true` | `true` / `true` |
| 4,194,304 | 1,148.51 (1,467.52) | **709.31** (753.92) | 0.62× | `true` | `true` | `true` / `true` |

*Threshold sweep summary (`TP=3`):* `16 KiB` beat `32 KiB` and `64 KiB` on `20 KiB` (`25.92 µs` vs `33.82` / `34.05 µs`) and matched/beat them on `64 KiB` (`56.51 µs` vs `56.38` / `85.22 µs`). Recommend setting `VLLM_SPARK_TP_RDMA_MAX_BYTES=1048576` (or `2097152` on `TP=2`) so multi-megabyte transfers fall through to NCCL.

### 3. Live 3-Node `Flex-TP TP=3` vs `PP=3` Transformer Decode Layer (`BF16`, `kv_len=512`)

From [`results/gb10_roce_tp3_flex_layer.json`](results/gb10_roce_tp3_flex_layer.json) (`uma_rdma` vs tuned NCCL vs serialized `PP=3` layer hop):

| Model Geometry | Batch | `Flex-TP TP=3` + `uma_rdma` (µs) | `Flex-TP TP=3` + NCCL (µs) | `PP=3` ref (µs) | Speedup vs NCCL | Speedup vs `PP=3` | `argmax_match` |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Llama-3-70B (`64/8`, `H=8192`, `I=28672`) | 1 | 2,534.26 | **2,490.42** | 6,932.05 | 0.98× | **2.74×** | `true` |
| Llama-3-70B (`64/8`, `H=8192`, `I=28672`) | 8 | **3,294.21** | 3,304.86 | 8,211.60 | 1.00× | **2.49×** | `true` |
| Qwen3-235B-style (`64/4`, `H=4096`, `I=12288`, QK-Norm, `kv_dup=2`) | 1 | **1,001.28** | 1,016.38 | 2,214.11 | **1.02×** | **2.21×** | `true` |
| Qwen3-235B-style (`64/4`, `H=4096`, `I=12288`, QK-Norm, `kv_dup=2`) | 8 | **1,086.85** | 1,115.23 | 2,549.46 | **1.03×** | **2.35×** | `true` |

*Notes:* Dense BF16 70B compute dominates single-layer latency (`~2.5 ms`); collective latency savings are largest on quantized MXFP4/NVFP4/MoE decode steps. `uma_vs_nccl_max_diff` (`0.0625–0.25` on large unnormalized BF16 projections) reflects FP32 (`uma_rdma`) vs BF16 (`NCCL`) reduction precision; `argmax_match` is `true` across all 4 cases.

---

## Single-Node Validation Status (Standalone GB10, `SM121`, CUDA `13.4` / `PyTorch 2.14.1+cu130`)

### Test Suite & Hardware Probes
- **`pytest -q` (`v0.3.0`):** `53 passed` on macOS CPU; `56 passed` on GB10 CPU (`CUDA_VISIBLE_DEVICES=""`, including `ibverbs` ABI `static_assert` + `dlopen` + new `vllm_real_integration` tests; `v0.2.0` full CUDA+UMA run was `187 passed` on standalone GB10 prior to live services occupying unified memory); real `vllm 0.30.0` `VllmConfig` `TP=3` pre-verification confirmed (fails unhooked on `8 % 3 != 0`; passes with `flex_tp` across `none`/`fp8`/`modelopt` aligning MLP to `3`/`384`/`48`).
- **`vllm-spark-tp doctor --tp 3 --check-vllm`:** Verified on GB10 (`vLLM integration: v0.30.0`, `rdma_hook=True`, `flex_hook=True`).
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

*Observed tuning opportunity:* `64 KiB` (still on the `1-CTA` path) is slower than `160 KiB` (multi-CTA path) — e.g. `N=3: 70.91 µs vs. 59.42 µs` — which motivated lowering the default `VLLM_SPARK_TP_SINGLE_CTA_BYTES` to `16384` (verified in the `16K/32K/64K` live RoCE sweep above).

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

# Inspect GB10 UMA, P-cores, ConnectX-7 HCAs, MTU, GID index, vLLM hooks, and copy-paste exports
vllm-spark-tp doctor --tp 3 --probe-mr --check-vllm

# Validate real vLLM VllmConfig + Flex-TP TP=3 pre-verification (none/fp8/modelopt)
python benchmarks/bench_vllm_serve_flex_tp.py --smoke-config-only --tp 3 --quantization fp8

# Dry-run the multi-node serving benchmark (no GPUs; CI-safe)
python benchmarks/bench_vllm_serve_e2e.py --dry-run --tp 3 --nodes node0,node1,node2

# Run unit + live CUDA kernel + quantized E2E + mlx5 MR probe tests
pytest -v

# Regenerate GB10 local-mesh baseline, Flex-TP equivalence, and benchmark chart
uv run python benchmarks/bench_uma_rdma.py --out results/gb10_local_mesh_baseline.json
uv run python benchmarks/bench_flex_tp_equiv.py --out results/gb10_flex_tp_equiv.json
uv run --no-project --with matplotlib --with numpy python scripts/generate_charts.py
```

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `VLLM_SPARK_TP_RDMA` | `1` | Enable `uma_rdma` `CudaCommunicator` hook |
| `VLLM_SPARK_TP_FLEX` | `1` | Enable `flex_tp` `ModelConfig` & linear loader hooks |
| `VLLM_SPARK_TP_RDMA_MAX_BYTES` | `2097152` (`TP=2`) / `1048576` (`TP>=3`) | Max tensor bytes routed through `uma_rdma` (matches RoCEv2 crossover) |
| `VLLM_SPARK_TP_HCA_MAP` | unset | Explicit per-rank peer HCA map (`0:hcaA,hcaB;1:hcaC,hcaD;2:hcaE,hcaF`) |
| `NCCL_IB_HCA` / `NCCL_IB_GID_INDEX` | unset / auto (`3`) | Standard allow/deny/`=`-exact HCA filter and RoCEv2 IPv4 GID index |
| `VLLM_SPARK_TP_SINGLE_CTA_BYTES` | `16384` | Single-CTA vs multi-CTA dispatch threshold for `uma_rdma` kernels |
| `VLLM_SPARK_TP_CUDA_ARCH` | auto | Override CUDA arch flag (defaults to detected `sm_XXa`) |

The plugin hooks never hand PyNCCL or the RDMA kernels a dtype those backends cannot run. Copy-only collectives (`all_gather` / `all_gatherv`) bitcast unsupported types such as `torch.uint32` onto a same-width PyNCCL type; reductions fall back to vLLM's `torch.distributed` path. `VLLM_DISABLE_PYNCCL=1` is not required for DeepSeek-V4.1-Flash or other checkpoints that all-gather `uint32` tensors during weight load.

---

## End-to-end serving benchmark (plugin vs NCCL)

This measures whether `vllm-spark-tp` speeds up live full-model `vllm serve` on the GX10 cluster compared with stock vLLM using NCCL.

The driver [`benchmarks/bench_vllm_serve_e2e.py`](benchmarks/bench_vllm_serve_e2e.py) launches the same model twice: plugin RDMA on, then plugin RDMA off, with identical TP, prompt/output lengths, and concurrency. It uses vLLM's own multi-node `mp` launcher (`--nnodes` / `--node-rank` / `--headless`) and `vllm bench serve`. Each run writes a JSON receipt plus a comparison summary under `results/`. Commit measured receipts after you run it on the hardware.

Default workload: `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic`, `TP=3`, input 512 / output 128, concurrency `1,2,4,8,16`. Low-batch decode (`1/2/4`) is included because that is where small AllReduce messages dominate. Flex-TP stays enabled on the NCCL baseline so `TP=3` can still load models whose head counts are not divisible by 3; only `VLLM_SPARK_TP_RDMA` flips. Pass `--disable-flex-on-baseline` if you want a fully stock plugin-off run on a model that already divides evenly.

### What you need

- The same vLLM + `vllm-spark-tp` install on every serving node (`TP` equals the node count: each GB10 node has one GPU).
- The model weights available at the same path (or Hugging Face id) on every node.
- Passwordless SSH from the head node to the workers, **or** a spare terminal on each worker (`--launch-mode manual`).
- The ConnectX-7 netdev name (`--iface`, often `enp1s0f0np0`) and HCA list (`--hca`, often `rocep1s0f0,rocep1s0f1`). For switchless 3-node triangles, also pass `--hca-map` if auto-discovery needs an explicit per-rank map. Confirm with `vllm-spark-tp doctor --tp 3`.

Use `--tp 2`, `--tp 3`, or `--tp 4` to match your available serving nodes.

### Step-by-step (non-expert)

Do these on **every** serving node unless a step says otherwise.

1. Install matching software:

```bash
# On node0, node1, node2 (and node3 if you will run TP=4)
uv pip install -e ".[dev]"
# vLLM must already be installed in the same environment, e.g. the NGC/vLLM build you serve with
python -c "import vllm, vllm_spark_tp; print(vllm.__version__, vllm_spark_tp.__version__)"
```

2. On the **head node only** (`node0`, rank 0), confirm hardware and copy the recommended exports:

```bash
vllm-spark-tp doctor --tp 3 --probe-mr --check-vllm
```

3. On the **head node only**, dry-run so you can read the exact `vllm serve` / `vllm bench serve` commands before touching the GPUs:

```bash
python benchmarks/bench_vllm_serve_e2e.py \
  --dry-run \
  --tp 3 \
  --nodes node0,node1,node2 \
  --master-addr node0 \
  --iface enp1s0f0np0 \
  --hca rocep1s0f0,rocep1s0f1 \
  --model RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic \
  --quantization fp8
```

Replace the hostnames, interface, and HCA names with yours. You can also copy [`benchmarks/serve_e2e.example.json`](benchmarks/serve_e2e.example.json), edit it, and pass `--config benchmarks/serve_e2e.example.json`.

4. Make sure the head can SSH to each worker without a password prompt:

```bash
ssh node1 hostname
ssh node2 hostname
```

If SSH is not set up, skip to the manual path below.

5. On the **head node only**, start the live comparison. Leave this terminal open until it finishes. The script starts workers over SSH (in isolated `setsid` process groups so pass 2 starts with clean GPU memory), starts the head API server, waits for `/health` (`2xx`), runs `vllm bench serve` at each concurrency, shuts the cluster down, then repeats with the plugin RDMA path disabled:

```bash
python benchmarks/bench_vllm_serve_e2e.py \
  --config benchmarks/serve_e2e.example.json \
  --launch-mode ssh \
  --out-dir results
```

Equivalent flags without a config file:

```bash
python benchmarks/bench_vllm_serve_e2e.py \
  --tp 3 \
  --nodes node0,node1,node2 \
  --master-addr node0 \
  --iface enp1s0f0np0 \
  --hca rocep1s0f0,rocep1s0f1 \
  --model RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic \
  --quantization fp8 \
  --input-len 512 \
  --output-len 128 \
  --concurrency 1,2,4,8,16 \
  --launch-mode ssh \
  --out-dir results
```

6. When it finishes, keep the two JSON files it prints (hostnames/node labels are sanitized to `rank-0..N` by default; pass `--keep-hostnames` only for private local runs):

- `results/serve_e2e_tp3_<timestamp>.json` — environment (vLLM version, plugin version/commit, model, TP, NCCL env) plus per-concurrency metrics
- `results/serve_e2e_tp3_<timestamp>_summary.json` — plugin vs NCCL speedup per metric per concurrency

Commit measured receipts under `results/` once verified.

### Manual launch (no SSH)

On the head node:

```bash
python benchmarks/bench_vllm_serve_e2e.py \
  --tp 3 --nodes node0,node1,node2 --master-addr node0 \
  --iface enp1s0f0np0 --hca rocep1s0f0,rocep1s0f1 \
  --launch-mode manual --out-dir results
```

The driver prints the worker commands. On **node1** and **node2**, start the matching `--role worker` command first so the head health check can succeed. Rank 1 example with the plugin on:

```bash
# node1
python benchmarks/bench_vllm_serve_e2e.py --role worker --node-rank 1 --plugin-on \
  --tp 3 --nodes node0,node1,node2 --master-addr node0 \
  --iface enp1s0f0np0 --hca rocep1s0f0,rocep1s0f1
```

Leave `--plugin-on` off for the NCCL baseline worker. After the first pass finishes, stop the worker processes and start them again for the second pass. Rank 2 uses `--node-rank 2` on `node2`.

### Useful flags

| Flag | Purpose |
|---|---|
| `--tp 2\|3\|4` | Tensor-parallel world size; must match `--nodes` length |
| `--nodes` | Rank 0 first (the API head), then workers |
| `--model` / `--quantization` | Checkpoint and vLLM quantization (`fp8`, `modelopt` for NVFP4, `none`) |
| `--input-len` / `--output-len` | `vllm bench serve` random dataset lengths |
| `--concurrency` | Sweep list; include `1,2,4` for low-batch decode |
| `--plugin both\|on\|off` | Run both configs (default) or only one side |
| `--hca-map` | Explicit `VLLM_SPARK_TP_HCA_MAP` for switchless triangles |
| `--keep-hostnames` | Write raw hostnames/nodes into receipts (default sanitizes to `rank-0..N`) |
| `--compare-only --plugin-results DIR --nccl-results DIR` | Rebuild the summary from saved `vllm bench serve` JSON |
| `--dry-run` | Plan only; safe on a CPU CI runner |

Metrics recorded from `vllm bench serve`: TTFT, TPOT / ITL, decode tokens/s per user (`1000 / mean TPOT`), output token throughput, and prefill throughput (`total_input_tokens / duration`). Latency speedup is `NCCL / plugin`; throughput speedup is `plugin / NCCL`. Values above `1` mean the plugin is better on that metric.

---

## Roadmap

1. ~~Multi-node 200G ConnectX-7 RoCE benchmarks (`TP=2`, `TP=3` switchless triangle vs. tuned NCCL & `PP=3`).~~ *(Done — see results above.)*
2. ~~`vllm-spark-tp doctor` CLI + multi-layer quantized (`BF16`, `FP8` block-128, `NVFP4` E2M1 block-16) `Flex-TP` logit-parity tests + hero benchmark chart.~~ *(Done in `v0.2.0`.)*
3. ~~Real `vllm 0.30.0` `VllmConfig` pre-verification ordering (`model_arch_config` refresh), `weight_loader_v2` FP8 block-128 / NVFP4 packed & unit-scale padding, `doctor --check-vllm`, and `benchmarks/bench_vllm_serve_flex_tp.py`.~~ *(Done in `v0.3.0`.)*
4. Multi-rail striping for `N=2` large payloads (`> 1 MiB`).
5. Live multi-node `vllm serve` checkpoint benchmark JSONs on 3× GB10. Driver: [`benchmarks/bench_vllm_serve_e2e.py`](benchmarks/bench_vllm_serve_e2e.py) (run on the cluster; commit measured receipts under `results/` when you have them).

---

## Inquiries & License

Apache-2.0 licensed — see [`LICENSE`](LICENSE). For team sponsorships, multi-node GB10/SM121 optimization sprints, or hardware loans, open a thread in [**GitHub Discussions**](https://github.com/erickmsoftware/erickmsoftware/discussions).
