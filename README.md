# vllm-spark-tp

[![CI](https://github.com/erickmsoftware/vllm-spark-tp/actions/workflows/ci.yml/badge.svg)](https://github.com/erickmsoftware/vllm-spark-tp/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/erickmsoftware/vllm-spark-tp)](https://github.com/erickmsoftware/vllm-spark-tp/releases)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Zero-copy **N-node (`TP=2/3/4`) ConnectX-7 UMA RDMA collectives** + **non-power-of-two Flex-TP (`TP=3/5/6/7`)** composable plugins for **vLLM** (with optional **SGLang** adapter) on **NVIDIA DGX Spark / GB10 (`SM121`)** and unified-memory Blackwell clusters.

No custom vLLM fork required: both modules register through `vllm.general_plugins` and fall back cleanly when hardware requirements are not met.

![Live 3-Node GB10 200G RoCEv2 & Flex-TP Benchmarks](results/roce_triangle_bench.png)

**Serving note:** in a DeepSeek-V4.1-Flash TP=3 test on December 29, 2026, the plugin tied NCCL end to end (single user: plugin 40.18 and 39.00 tok/s, NCCL 39.25 tok/s). See [DeepSeek-V4.1-Flash serving result vs NCCL](#deepseek-v41-flash-serving-result-vs-nccl-tp3).

---

## Why This Exists

| Problem | Stock vLLM / Existing PRs | `vllm-spark-tp` |
|---|---|---|
| Multi-node GB10 UMA small-message AllReduce | Falls back to tuned NCCL (52.50 µs at 4 KiB on TP=2, 80.03 µs Ring on TP=3 on this rig); [`vllm#72813`](https://github.com/vllm-project/vllm/pull/72813) targets `world_size == 2` only inside vLLM core | Drop-in `vllm.general_plugins` package for **`N = 2, 3, 4`** — including **1-hop simultaneous dual-port full-mesh for switchless 3-node ConnectX-7 triangles** |
| Batch-invariant collectives (`VLLM_BATCH_INVARIANT=1`) | FlashInfer and AITER disable themselves (no fixed reduction order) | **Fixed rank-order (`r = 0..N-1`) FP32 accumulation** — `0-ULP` bit-identical across all ranks and replays |
| Build-time `rdma-core` dependency | Requires `libibverbs-dev` headers on build host | Clean-room LP64 `rdma-core` ABI shim loaded via **`dlopen("libibverbs.so.1")`** (verified byte-for-byte with `static_assert` against system `<infiniband/verbs.h>`) |
| `TP=3 / 5 / 6 / 7` on 32/64-head models | Crashes on `num_heads % tp == 0` **and** `vocab_size % tp == 0` (`151936 % 3 != 0` on Qwen2/Qwen3); [`vllm#47759`](https://github.com/vllm-project/vllm/pull/47759) is 63 files / +7,100 lines for Qwen3.5 only | Virtual config padding, zero-padded weight loaders (**`kv_dup=2`** cuts Qwen3 `64/4` @ `TP=3` Q overhead from `+50.0%` to **`+12.5%`**), `lcm(pad, tp)` `VocabParallelEmbedding` / `ParallelLMHead` padding, and spawned-worker `VllmConfig` geometry recovery |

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

## DeepSeek-V4.1-Flash serving result vs NCCL (TP=3)

On DeepSeek-V4.1-Flash served across three GB10 nodes, the plugin **tied NCCL end to end**. The clear win in this comparison was latency for small messages in standalone collective benchmarks.

Serving test from December 29, 2026 (Pacific time): TP=3, random prompts of 512 input tokens, 128 output tokens per request, concurrency 1, 64 requests per run, no failed requests.

| Run | Output tok/s |
|---|---:|
| NCCL | 39.25 |
| Plugin, first rerun | 40.18 |
| Plugin, second rerun | 39.00 |

The two plugin runs were +2.4% and −0.7% relative to NCCL.

Earlier the same evening, a sweep with 16 requests per concurrency level gave the following output throughput (tok/s):

| Concurrency | Plugin | NCCL |
|---:|---:|---:|
| 1 | 21.47 | 38.00 |
| 2 | 67.39 | 63.00 |
| 4 | 89.80 | 94.33 |
| 8 | 132.13 | 127.61 |
| 16 | 183.74 | 178.86 |

The plugin was much slower at concurrency 1 in that first sweep; the single-user reruns above did not repeat that result. At concurrency 2–16, the plugin was slower at 4 and slightly faster at 2, 8 and 16. Each level was measured once.

Standalone BF16 `all_reduce`, CUDA graph replay, median latency, archived December 28, 2026 measurements:

| Nodes | Message size | Plugin (µs) | Tuned NCCL (µs) | NCCL / plugin |
|---|---:|---:|---:|---:|
| TP=2 | 4 KiB | 13.44 | 57.82 | 4.30× |
| TP=3 | 4 KiB | 15.30 | 70.78 | 4.63× |
| TP=2 | 4 MiB | 823.30 | 438.51 | 0.53× |
| TP=3 | 4 MiB | 1,148.51 | 709.31 | 0.62× |

At 4 KiB the plugin was 4.3–4.6× faster. At 4 MiB it was slower than NCCL on both setups. The newer v0.4.0 microbenchmarks in this README also show the plugin slower at 4 MiB on TP=3 (736.16 vs 702.06 µs).

These DeepSeek results apply to the model and plugin version tested on December 29, before the v0.4.0 release. They are separate from the Qwen3-8B-FP8 results reported for v0.4.0. Benchmark your own model before expecting a serving speedup.

---

## Live Full-Model `vllm serve` E2E Benchmarks (`v0.4.0`, `Qwen/Qwen3-8B-FP8`)

Measured on **vanilla upstream `vLLM 0.35.0rc1.dev499+gf07ca0633`** (zero vLLM fork) across 2 and 3 physical GB10 (`SM121`) nodes over 200GbE ConnectX-7 RoCEv2 (`MTU 9000`, GID index `3`, CUDA graphs ON, `512` input / `128` output tokens, `num_prompts=32`, `warmup_prompts=4`, `failed=0` across all cells). Only `VLLM_SPARK_TP_RDMA` flips between arms.

### 1. `TP=3` Switchless Triangle (`Flex-TP` + `uma_rdma` vs `Flex-TP` + Tuned NCCL)

From [`results/serve_e2e_tp3_qwen3_8b_fp8_summary.json`](results/serve_e2e_tp3_qwen3_8b_fp8_summary.json) (stock vLLM cannot launch `Qwen3-8B-FP8` at `TP=3` due to `32 % 3`, `8 % 3`, and `151936 % 3`; both arms use `Flex-TP` so the speedup isolates `uma_rdma`). Greedy sanity prompt (`temperature=0`, `max_tokens=64`, `seed=0`): **exact character-for-character match**.

| Conc | TTFT mean (ms) plugin / NCCL | TPOT mean (ms) plugin / NCCL | ITL p99 (ms) plugin / NCCL | Decode tok/s/user | Output tok/s | Decode speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 66.86 / 66.52 | **15.85** / 16.93 | **19.43** / 20.63 | **63.07** / 59.08 | **61.52** / 57.75 | **1.068×** (`+6.8%`) |
| 2 | **60.34** / 60.89 | **16.39** / 17.45 | **20.62** / 21.63 | **61.03** / 57.30 | **119.48** / 112.34 | **1.065×** (`+6.5%`) |
| 4 | 74.79 / 68.79 | **17.11** / 17.99 | **21.23** / 22.47 | **58.45** / 55.58 | **227.65** / 217.30 | **1.052×** (`+5.2%`) |
| 8 | **96.98** / 99.40 | **18.44** / 19.29 | **22.65** / 23.70 | **54.22** / 51.85 | **419.50** / 401.36 | **1.046×** (`+4.6%`) |
| 16 | 154.30 / 150.80 | **21.06** / 21.71 | **25.09** / 26.23 | **47.48** / 46.06 | **723.12** / 702.04 | **1.031×** (`+3.1%`) |

### 2. `TP=2` Point-to-Point (Pure Stock vLLM vs `uma_rdma`)

From [`results/serve_e2e_tp2_qwen3_8b_fp8_summary.json`](results/serve_e2e_tp2_qwen3_8b_fp8_summary.json) (direct link, `VLLM_SPARK_TP_FLEX=0` on baseline and no-op on plugin since `32/8` and `151936` divide by 2). Greedy sanity prompt: **exact character-for-character match**.

| Conc | TTFT mean (ms) plugin / NCCL | TPOT mean (ms) plugin / NCCL | ITL p99 (ms) plugin / NCCL | Decode tok/s/user | Output tok/s | Decode speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 70.83 / 66.47 | **23.77** / 24.52 | **28.40** / 29.27 | **42.07** / 40.78 | **41.42** / 40.24 | **1.032×** (`+3.2%`) |
| 2 | **74.44** / 77.83 | **23.41** / 24.06 | **28.14** / 28.96 | **42.72** / 41.57 | **83.97** / 81.66 | **1.028×** (`+2.8%`) |
| 4 | **87.00** / 88.50 | **24.21** / 24.73 | **29.09** / 29.62 | **41.31** / 40.43 | **161.85** / 158.45 | **1.022×** (`+2.2%`) |
| 8 | **105.34** / 110.15 | **25.54** / 25.91 | **30.80** / 31.08 | **39.16** / 38.59 | **305.56** / 300.91 | **1.015×** (`+1.5%`) |
| 16 | 170.00 / 164.57 | **27.83** / 28.44 | **32.73** / 34.18 | **35.93** / 35.17 | **552.37** / 541.82 | **1.022×** (`+2.2%`) |

---

## Live Multi-Node 200G ConnectX-7 RoCEv2 Microbenchmarks (`v0.4.0`: `vec128` + Shard-Only `RS` + Selective CQ)

`v0.4.0` adds 128-bit `ld.global.cv.v4.u32` vectorized copies/reductions, shard-only `ReduceScatter` RDMA writes (`N×` lower wire volume), and selective CQ signaling (`kSignalInterval = 16`, doorbell-first polling). Measured across 3 physical GB10 (`SM121`) nodes wired in a **switchless 200GbE ConnectX-7 triangle** (`MTU 9000`, RoCEv2 IPv4 GID index `3`, pinned Cortex-X925 core `19`, `PyTorch 2.16.0.dev20261116+cu135`, CUDA `13.5`, `warmup=30`, `iters=200`, CUDA Graph replay, 10-iter `4 KiB` NCCL pre-warmup before row 0). All rows passed `matches_fp32_ref == true`, `rank_0ulp_identical == true`, `all_gather_ok == true`, and `reduce_scatter_ok == true`.

### 1. `TP=2` Point-to-Point RoCEv2 (`all_reduce`, `BF16` — Crossover > 4 MiB)

From [`results/gb10_roce_tp2_v040.json`](results/gb10_roce_tp2_v040.json) (direct link, `single_cta_threshold_bytes=16384`):

| Bytes | `uma_rdma` med (p95) µs | Tuned NCCL med (p95) µs | Speedup vs NCCL | `RS` (µs/rank) vs NCCL | `AG` (µs/rank) vs NCCL |
|---:|---:|---:|---:|---:|---:|
| 4,096 | **9.81** (11.58) | 52.50 (66.78) | **5.35×** | **9.81** / 52.27 (**5.33×**) | **14.54** / 58.08 (**3.99×**) |
| 16,384 | **13.54** (17.73) | 75.01 (80.90) | **5.54×** | **15.41** / 67.81 (**4.40×**) | **22.78** / 67.81 (**2.98×**) |
| 20,480 | **15.55** (17.63) | 77.17 (82.85) | **4.96×** | **15.52** / 70.91 (**4.57×**) | **21.70** / 68.85 (**3.17×**) |
| 32,768 | **17.60** (23.81) | 77.46 (83.07) | **4.40×** | **17.90** / 70.91 (**3.96×**) | **25.86** / 76.66 (**2.96×**) |
| 65,536 | **23.70** (31.97) | 84.51 (89.44) | **3.57×** | **22.80** / 93.18 (**4.09×**) | **42.06** / 93.41 (**2.22×**) |
| 163,840 | **33.79** (50.34) | 195.81 (206.02) | **5.79×** | **37.36** / 89.34 (**2.39×**) | **51.39** / 89.31 (**1.74×**) |
| 262,144 | **46.06** (70.85) | 394.58 (414.91) | **8.57×** | **47.60** / 101.63 (**2.14×**) | **62.83** / 101.66 (**1.62×**) |
| 524,288 | **70.24** (79.10) | 144.93 (164.86) | **2.06×** | **72.83** / 148.88 (**2.04×**) | **111.84** / 152.80 (**1.37×**) |
| 1,048,576 | **120.06** (130.27) | 260.51 (295.14) | **2.17×** | **126.32** / 221.57 (**1.75×**) | **190.53** / 327.82 (**1.72×**) |
| 2,097,152 | **221.55** (254.75) | 531.18 (557.06) | **2.40×** | **232.48** / 343.28 (**1.48×**) | 363.71 / **347.36** (0.96×) |
| 4,194,304 | **422.85** (428.16) | 459.98 (470.37) | **1.09×** | 447.90 / **438.50** (0.98×) | 709.87 / **452.59** (0.64×) |
| 8,388,608 | 832.82 (837.70) | **772.32** (793.31) | 0.93× | — | — |

### 2. `TP=3` Switchless Triangle RoCEv2 (`all_reduce`, `BF16` — Crossover > 2 MiB)

From [`results/gb10_roce_tp3_v040.json`](results/gb10_roce_tp3_v040.json) (1-hop dual-port full-mesh, vs tuned `NCCL_ALGO=Ring` + `NCCL_IB_SUBNET_AWARE_ROUTING=1` + `NCCL_SWITCHLESS_BIDIRECTIONAL=1`; stock unflagged NCCL timed out on the triangle):

| Bytes | `uma_rdma` med (p95) µs | Tuned NCCL med (p95) µs | Speedup vs NCCL | `RS` (µs/rank) vs NCCL | `AG` (µs/rank) vs NCCL |
|---:|---:|---:|---:|---:|---:|
| 4,096 | **11.07** (11.62) | 80.03 (82.18) | **7.23×** | **11.33** / 68.26 (**6.02×**) | **15.17** / 70.08 (**4.62×**) |
| 16,384 | **15.49** (17.22) | 84.19 (86.66) | **5.44×** | **17.60** / 74.99 (**4.26×**) | **25.82** / 74.98 (**2.90×**) |
| 20,480 | **17.44** (19.17) | 91.47 (94.78) | **5.24×** | **18.67** / 85.81 (**4.60×**) | **23.81** / 86.35 (**3.63×**) |
| 32,768 | **19.81** (37.86) | 95.23 (97.57) | **4.81×** | **21.70** / 97.70 (**4.50×**) | **31.62** / 98.02 (**3.10×**) |
| 65,536 | **29.63** (30.46) | 109.79 (113.86) | **3.71×** | **30.03** / 141.31 (**4.71×**) | **50.46** / 142.93 (**2.83×**) |
| 163,840 | **54.08** (54.66) | 179.46 (185.57) | **3.32×** | **56.58** / 167.20 (**2.96×**) | **74.77** / 169.15 (**2.26×**) |
| 262,144 | **70.91** (72.96) | 318.74 (373.98) | **4.49×** | **75.04** / 236.77 (**3.16×**) | **91.39** / 236.91 (**2.59×**) |
| 524,288 | **113.89** (115.97) | 180.46 (189.25) | **1.58×** | **122.98** / 382.67 (**3.11×**) | **154.88** / 476.40 (**3.08×**) |
| 1,048,576 | **203.44** (205.70) | 290.46 (298.91) | **1.43×** | **220.32** / 310.59 (**1.41×**) | **285.89** / 316.37 (**1.11×**) |
| 2,097,152 | **380.19** (383.58) | 624.90 (720.00) | **1.64×** | — | — |
| 4,194,304 | 736.16 (843.81) | **702.06** (718.05) | 0.95× | — | — |

*`v0.3.0` → `v0.4.0` A/B improvement (back-to-back on the same cluster):* `vec128` + shard-only `RS` + selective CQ beat `main` on 100% of measured points — `TP=3 1 MiB/rank RS` improved **`2.95×`** (`651.15 → 220.42 µs`), `TP=2 2 MiB/rank RS` improved **`2.67×`** (`619.76 → 232.38 µs`), and `TP=3 4 MiB AR` improved **`1.56×`** (`1,148.85 → 734.43 µs`). `VLLM_SPARK_TP_MAX_CTAS=16` slightly regressed `RS` and `512 KiB AR`, so default `max_ctas` remains `8`. Default `VLLM_SPARK_TP_RDMA_MAX_BYTES` raised to **`4194304` (`4 MiB`) for `TP=2`**, **`2097152` (`2 MiB`) for `TP=3`**, and **`1048576` (`1 MiB`) for `TP>=4`**. (Earlier `v0.1.0–v0.3.0` baseline receipts remain archived in `results/gb10_roce_tp2_bench.json`, `results/gb10_roce_tp3_t16k.json`, and `results/gb10_roce_tp3_flex_layer.json`.)

### 3. Live 3-Node `Flex-TP TP=3` vs `PP=3` Transformer Decode Layer (`BF16`, `kv_len=512`)

From [`results/gb10_roce_tp3_flex_layer_v040.json`](results/gb10_roce_tp3_flex_layer_v040.json) (`uma_rdma v0.4.0` vs tuned NCCL vs serialized `PP=3` layer hop):

| Model Geometry | Batch | `Flex-TP TP=3` + `uma_rdma` (µs) | `Flex-TP TP=3` + NCCL (µs) | `PP=3` ref (µs) | Speedup vs NCCL | Speedup vs `PP=3` | `argmax_match` |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Llama-3-70B (`64/8`, `H=8192`, `I=28672`) | 1 | **2,609.47** | 2,789.81 | 7,349.97 | **1.07×** | **2.82×** | `true` |
| Llama-3-70B (`64/8`, `H=8192`, `I=28672`) | 8 | **3,036.85** | 3,061.33 | 8,279.25 | **1.01×** | **2.73×** | `true` |
| Qwen3-235B-style (`64/4`, `H=4096`, `I=12288`, QK-Norm, `kv_dup=2`) | 1 | **988.34** | 1,119.04 | 2,276.38 | **1.13×** | **2.30×** | `true` |
| Qwen3-235B-style (`64/4`, `H=4096`, `I=12288`, QK-Norm, `kv_dup=2`) | 8 | **1,075.73** | 1,107.12 | 2,655.33 | **1.03×** | **2.47×** | `true` |

---

## Single-Node Validation Status (Standalone GB10, `SM121`, CUDA `13.4` / `PyTorch 2.14.1+cu130`)

### Test Suite & Hardware Probes
- **`pytest -v` (`v0.4.0`):** `211 passed` on live GB10 (`SM121`, CUDA `13.5`, `vLLM 0.35.0rc1`) including `vec128`, misaligned slices, odd `reduce_scatter` chunks, CUDA Graph `32×` ring-wrap, `ibverbs` ABI `static_assert`, live `mlx5` UMA MR probe, `VocabParallelEmbedding` `lcm(pad, tp)` padding, spawned-worker geometry recovery, and real `VllmConfig` `TP=3` `none`/`fp8` checks.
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
| `VLLM_SPARK_TP_RDMA_MAX_BYTES` | `4194304` (`TP=2`) / `2097152` (`TP=3`) / `1048576` (`TP>=4`) | Max tensor bytes routed through `uma_rdma` (matches `v0.4.0` RoCEv2 crossover) |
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
5. ~~Live multi-node `vllm serve` checkpoint benchmark JSONs on 3× GB10.~~ *(Done in `v0.4.0` — see `Qwen/Qwen3-8B-FP8` `TP=3` and `TP=2` E2E tables above.)*

---

## Inquiries & License

Apache-2.0 licensed — see [`LICENSE`](LICENSE). For team sponsorships, multi-node GB10/SM121 optimization sprints, or hardware loans, open a thread in [**GitHub Discussions**](https://github.com/erickmsoftware/erickmsoftware/discussions).
