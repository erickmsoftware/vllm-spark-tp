"""Multi-node 200G ConnectX-7 RoCEv2 benchmark: uma_rdma vs NCCL & Flex-TP TP=3 vs PP=3.

Run with torchrun or explicit RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT across
2 or 3 DGX Spark / GB10 nodes over ConnectX-7 RoCEv2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import statistics
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from vllm_spark_tp.flex_tp.geometry import compute_flex_tp_geometry
from vllm_spark_tp.flex_tp.weight_pad import (
    pad_down_proj_weight,
    pad_gate_up_weight,
    pad_kv_weight,
    pad_o_proj_weight,
    pad_q_weight,
)
from vllm_spark_tp.uma_rdma.native import load_extension
from vllm_spark_tp.uma_rdma.topology import (
    detect_high_freq_cores,
    discover_hca_ipv4_networks,
    filter_hcas,
    match_peer_hcas_by_subnet,
    select_gid_index,
)


def _sha256(t: torch.Tensor) -> str:
    raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _gpu_telemetry() -> dict[str, str]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,temperature.gpu,power.draw",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
        return {"nvidia_smi": out}
    except Exception:
        return {"nvidia_smi": "unavailable"}


def _init_rdma_mesh(
    rank: int, world_size: int, max_bytes: int, cpu_group: Any
) -> tuple[Any, list[str], int, int]:
    ext = load_extension()
    if not ext.ibverbs_available():
        raise RuntimeError("libibverbs.so.1 unavailable")
    active_hcas = filter_hcas(ext.list_rdma_hcas(), require_active=True)
    if not active_hcas:
        raise RuntimeError("No active RDMA HCAs found")
    local_cidrs = discover_hca_ipv4_networks(active_hcas)
    all_cidrs: list[dict[str, str]] = [{} for _ in range(world_size)]
    dist.all_gather_object(all_cidrs, local_cidrs, group=cpu_group)
    peer_hcas = match_peer_hcas_by_subnet(rank, world_size, all_cidrs, fallback_hcas=active_hcas)
    gid_index = select_gid_index(hca_name=peer_hcas[0], default=3)
    pcores = detect_high_freq_cores()
    cpu_core = pcores[0] if pcores else -1

    handle = ext.RdmaMeshHandle(rank, world_size, max_bytes, peer_hcas, gid_index, cpu_core)
    local_meta = handle.local_metadata()
    gathered_meta: list[list[dict[str, Any]]] = [[] for _ in range(world_size)]
    dist.all_gather_object(gathered_meta, local_meta, group=cpu_group)
    flat_meta = [m for r_list in gathered_meta for m in r_list]
    handle.connect(flat_meta)
    dist.barrier(group=cpu_group)
    return handle, peer_hcas, gid_index, cpu_core


def _bench_cuda_graph_fn(
    fn: Any, warmup: int, iters: int, stream: torch.cuda.Stream
) -> tuple[float, float]:
    # Warmup eager before capture.
    with torch.cuda.stream(stream):
        for _ in range(5):
            fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    torch.cuda.synchronize()

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            graph.replay()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        with torch.cuda.stream(stream):
            starts[i].record(stream)
            graph.replay()
            ends[i].record(stream)
    torch.cuda.synchronize()
    us = sorted(s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends, strict=True))
    med = round(statistics.median(us), 2)
    p95 = round(us[int(0.95 * (len(us) - 1))], 2)
    return med, p95


def _run_collective_mode(
    rank: int,
    world_size: int,
    cpu_group: Any,
    sizes: list[int],
    warmup: int,
    iters: int,
    out_path: Path,
    *,
    include_rs_ag: bool = True,
    keep_hostname: bool = False,
) -> None:
    max_bytes = max(sizes)
    max_bytes = ((max_bytes + 63) // 64) * 64
    mesh, peer_hcas, gid_index, cpu_core = _init_rdma_mesh(rank, world_size, max_bytes, cpu_group)
    all_hcas: list[list[str]] = [[] for _ in range(world_size)]
    dist.all_gather_object(all_hcas, peer_hcas, group=cpu_group)

    stream = torch.cuda.Stream()
    rows: list[dict[str, Any]] = []
    rs_rows: list[dict[str, Any]] = []
    ag_rows: list[dict[str, Any]] = []
    try:
        # Warm up NCCL lazy channel/QP init and uma_rdma before timing row 0.
        w_numel = 2048  # 4096 B BF16
        w_in = torch.zeros(w_numel, device="cuda", dtype=torch.bfloat16)
        w_out = torch.empty_like(w_in)
        w_ag_out = torch.empty((world_size, w_numel), device="cuda", dtype=torch.bfloat16)
        w_rs_in = torch.zeros(w_numel * world_size, device="cuda", dtype=torch.bfloat16)
        w_rs_out = torch.empty_like(w_in)
        with torch.cuda.stream(stream):
            for _ in range(10):
                dist.all_reduce(w_in, op=dist.ReduceOp.SUM)
                dist.all_gather_into_tensor(w_ag_out, w_in)
                dist.reduce_scatter_tensor(w_rs_out, w_rs_in, op=dist.ReduceOp.SUM)
                mesh.all_reduce_into(w_in, w_out)
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)
        del w_in, w_out, w_ag_out, w_rs_in, w_rs_out

        for nbytes in sizes:
            numel = nbytes // 2  # BF16
            gen = torch.Generator(device="cuda").manual_seed(1234 + rank * 101 + nbytes)
            inp = torch.randn(numel, generator=gen, device="cuda", dtype=torch.bfloat16)
            uma_out = torch.empty_like(inp)
            nccl_buf = inp.clone()

            # Compute exact FP32 reference across ranks.
            ref_f32 = inp.float().clone()
            dist.all_reduce(ref_f32, op=dist.ReduceOp.SUM)
            ref_bf16 = ref_f32.to(torch.bfloat16)

            # Verify eager uma_rdma correctness & 0-ULP rank invariance.
            with torch.cuda.stream(stream):
                mesh.all_reduce_into(inp, uma_out)
            torch.cuda.synchronize()
            matches_ref = bool(torch.equal(uma_out, ref_bf16))
            local_hash = _sha256(uma_out)
            all_hashes: list[str] = [""] * world_size
            dist.all_gather_object(all_hashes, local_hash, group=cpu_group)
            rank_0ulp = len(set(all_hashes)) == 1

            # Verify all_gather & reduce_scatter once per size (<= max_bytes // world_size).
            ag_ok = True
            rs_ok = True
            ag_eligible = nbytes * world_size <= max_bytes
            if ag_eligible:
                ag_out = torch.empty((world_size, numel), device="cuda", dtype=torch.bfloat16)
                with torch.cuda.stream(stream):
                    mesh.all_gather_into(inp, ag_out)
                torch.cuda.synchronize()
                ag_ref = [torch.empty_like(inp) for _ in range(world_size)]
                dist.all_gather(ag_ref, inp)
                ag_ref_t = torch.stack(ag_ref, dim=0)
                ag_ok = bool(torch.equal(ag_out, ag_ref_t))

                rs_in = inp.repeat(world_size).contiguous()
                rs_out = torch.empty(numel, device="cuda", dtype=torch.bfloat16)
                with torch.cuda.stream(stream):
                    mesh.reduce_scatter_into(rs_in, rs_out)
                torch.cuda.synchronize()
                rs_ok = bool(torch.equal(rs_out, ref_bf16))

                if include_rs_ag:
                    nccl_ag_out = torch.empty(
                        (world_size, numel), device="cuda", dtype=torch.bfloat16
                    )
                    dist.barrier(group=cpu_group)
                    ag_uma_med, ag_uma_p95 = _bench_cuda_graph_fn(
                        lambda _i=inp, _o=ag_out: mesh.all_gather_into(_i, _o),
                        warmup,
                        iters,
                        stream,
                    )
                    dist.barrier(group=cpu_group)

                    def _nccl_ag(_i: torch.Tensor = inp, _o: torch.Tensor = nccl_ag_out) -> None:
                        dist.all_gather_into_tensor(_o, _i)

                    ag_nccl_med, ag_nccl_p95 = _bench_cuda_graph_fn(_nccl_ag, warmup, iters, stream)
                    ag_graph_ok = bool(torch.equal(ag_out, ag_ref_t))
                    ag_ok = ag_ok and ag_graph_ok
                    ag_rows.append(
                        {
                            "shard_bytes": nbytes,
                            "total_bytes": nbytes * world_size,
                            "dtype": "bfloat16",
                            "uma_rdma_med_us": ag_uma_med,
                            "uma_rdma_p95_us": ag_uma_p95,
                            "nccl_med_us": ag_nccl_med,
                            "nccl_p95_us": ag_nccl_p95,
                            "speedup_vs_nccl": round(ag_nccl_med / ag_uma_med, 3)
                            if ag_uma_med > 0
                            else 0.0,
                            "matches_ref": ag_graph_ok,
                        }
                    )

                    nccl_rs_out = torch.empty(numel, device="cuda", dtype=torch.bfloat16)
                    dist.barrier(group=cpu_group)
                    rs_uma_med, rs_uma_p95 = _bench_cuda_graph_fn(
                        lambda _i=rs_in, _o=rs_out: mesh.reduce_scatter_into(_i, _o),
                        warmup,
                        iters,
                        stream,
                    )
                    dist.barrier(group=cpu_group)

                    def _nccl_rs(_i: torch.Tensor = rs_in, _o: torch.Tensor = nccl_rs_out) -> None:
                        dist.reduce_scatter_tensor(_o, _i, op=dist.ReduceOp.SUM)

                    rs_nccl_med, rs_nccl_p95 = _bench_cuda_graph_fn(_nccl_rs, warmup, iters, stream)
                    rs_graph_ok = bool(torch.equal(rs_out, ref_bf16))
                    rs_hash = _sha256(rs_out)
                    rs_hashes: list[str] = [""] * world_size
                    dist.all_gather_object(rs_hashes, rs_hash, group=cpu_group)
                    rs_0ulp = len(set(rs_hashes)) == 1
                    rs_ok = rs_ok and rs_graph_ok
                    rs_rows.append(
                        {
                            "shard_bytes": nbytes,
                            "total_bytes": nbytes * world_size,
                            "dtype": "bfloat16",
                            "uma_rdma_med_us": rs_uma_med,
                            "uma_rdma_p95_us": rs_uma_p95,
                            "nccl_med_us": rs_nccl_med,
                            "nccl_p95_us": rs_nccl_p95,
                            "speedup_vs_nccl": round(rs_nccl_med / rs_uma_med, 3)
                            if rs_uma_med > 0
                            else 0.0,
                            "matches_fp32_ref": rs_graph_ok,
                            "rank_0ulp_identical": rs_0ulp,
                        }
                    )
                    if rank == 0:
                        print(
                            f"[TP={world_size} AG {nbytes:>7d}B/rank] "
                            f"uma={ag_uma_med:6.2f} us | nccl={ag_nccl_med:6.2f} us | "
                            f"speedup={ag_nccl_med / ag_uma_med:.2f}x | ok={ag_graph_ok}",
                            flush=True,
                        )
                        print(
                            f"[TP={world_size} RS {nbytes:>7d}B/rank] "
                            f"uma={rs_uma_med:6.2f} us | nccl={rs_nccl_med:6.2f} us | "
                            f"speedup={rs_nccl_med / rs_uma_med:.2f}x | "
                            f"ref={rs_graph_ok} 0ulp={rs_0ulp}",
                            flush=True,
                        )

            # Benchmark CUDA Graph replay: uma_rdma vs NCCL.
            dist.barrier(group=cpu_group)
            uma_med, uma_p95 = _bench_cuda_graph_fn(
                lambda _i=inp, _o=uma_out: mesh.all_reduce_into(_i, _o), warmup, iters, stream
            )
            dist.barrier(group=cpu_group)

            def _nccl_ar(_b: torch.Tensor = nccl_buf) -> None:
                dist.all_reduce(_b, op=dist.ReduceOp.SUM)

            nccl_med, nccl_p95 = _bench_cuda_graph_fn(_nccl_ar, warmup, iters, stream)
            # Re-verify CUDA-Graph output matches FP32 ref after replays.
            graph_matches_ref = bool(torch.equal(uma_out, ref_bf16))

            rows.append(
                {
                    "bytes": nbytes,
                    "dtype": "bfloat16",
                    "uma_rdma_med_us": uma_med,
                    "uma_rdma_p95_us": uma_p95,
                    "nccl_med_us": nccl_med,
                    "nccl_p95_us": nccl_p95,
                    "speedup_vs_nccl": round(nccl_med / uma_med, 3) if uma_med > 0 else 0.0,
                    "matches_fp32_ref": matches_ref and graph_matches_ref,
                    "rank_0ulp_identical": rank_0ulp,
                    "all_gather_ok": ag_ok,
                    "reduce_scatter_ok": rs_ok,
                    "sha256_prefix": local_hash[:16],
                }
            )
            if rank == 0:
                print(
                    f"[TP={world_size} AR {nbytes:>7d}B] "
                    f"uma={uma_med:6.2f} us (p95 {uma_p95:6.2f}) | "
                    f"nccl={nccl_med:6.2f} us (p95 {nccl_p95:6.2f}) | "
                    f"speedup={nccl_med / uma_med:.2f}x | "
                    f"ref={matches_ref and graph_matches_ref} 0ulp={rank_0ulp} "
                    f"ag={ag_ok} rs={rs_ok}",
                    flush=True,
                )

        if rank == 0:
            payload: dict[str, Any] = {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "mode": f"multinode_roce_tp{world_size}_collective",
                "world_size": world_size,
                "single_cta_threshold_bytes": int(
                    os.getenv("VLLM_SPARK_TP_SINGLE_CTA_BYTES", "16384")
                ),
                "max_ctas": int(os.getenv("VLLM_SPARK_TP_MAX_CTAS", "8")),
                "gid_index": gid_index,
                "cpu_core_rank0": cpu_core,
                "rank_peer_hcas": all_hcas,
                "hostname": socket.gethostname() if keep_hostname else "gb10-node",
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "warmup": warmup,
                "iters": iters,
                "telemetry": _gpu_telemetry(),
                "all_reduce_cuda_graph": rows,
            }
            if include_rs_ag:
                payload["all_gather_cuda_graph"] = ag_rows
                payload["reduce_scatter_cuda_graph"] = rs_rows
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n")
            print(f"Wrote {out_path}", flush=True)
    finally:
        mesh.destroy()


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return ((xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w.float()).to(x.dtype)


def _run_flex_layer_mode(
    rank: int,
    world_size: int,
    cpu_group: Any,
    warmup: int,
    iters: int,
    out_path: Path,
) -> None:
    if world_size != 3:
        raise ValueError("--mode flex_layer requires world_size == 3")

    max_bytes = 2 * 1024 * 1024
    mesh, peer_hcas, gid_index, cpu_core = _init_rdma_mesh(rank, world_size, max_bytes, cpu_group)
    stream = torch.cuda.Stream()

    configs = [
        ("Llama-3-70B (64/8, H=8192, I=28672)", 8192, 64, 8, 128, 28672, False),
        ("Qwen3-235B-style (64/4, H=4096, I=12288, QK-Norm)", 4096, 64, 4, 128, 12288, True),
    ]
    batch_sizes = [1, 8]
    kv_len = 512
    results: list[dict[str, Any]] = []

    try:
        for name, hidden, hq, hkv, d, inter, qk_norm in configs:
            geom = compute_flex_tp_geometry(
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim=d,
                intermediate_size=inter,
                tp_size=world_size,
                quant_block_size=128,
            )
            # Identical deterministic weights on every rank before sharding.
            gen = torch.Generator(device="cuda").manual_seed(42 + hidden)
            s = 0.02
            dtype = torch.bfloat16
            norm1 = torch.ones(hidden, device="cuda", dtype=dtype)
            norm2 = torch.ones(hidden, device="cuda", dtype=dtype)
            q_w = torch.randn(hq * d, hidden, generator=gen, device="cuda", dtype=dtype) * s
            k_w = torch.randn(hkv * d, hidden, generator=gen, device="cuda", dtype=dtype) * s
            v_w = torch.randn(hkv * d, hidden, generator=gen, device="cuda", dtype=dtype) * s
            o_w = torch.randn(hidden, hq * d, generator=gen, device="cuda", dtype=dtype) * s
            g_w = torch.randn(inter, hidden, generator=gen, device="cuda", dtype=dtype) * s
            u_w = torch.randn(inter, hidden, generator=gen, device="cuda", dtype=dtype) * s
            d_w = torch.randn(hidden, inter, generator=gen, device="cuda", dtype=dtype) * s
            q_n = torch.ones(d, device="cuda", dtype=dtype) if qk_norm else None
            k_n = torch.ones(d, device="cuda", dtype=dtype) if qk_norm else None

            q_sh = geom.q_heads_per_rank * d
            kv_sh = geom.kv_heads_per_rank * d
            m_sh = geom.padded_intermediate_size // world_size

            q_loc = pad_q_weight(q_w, geom)[rank * q_sh : (rank + 1) * q_sh].contiguous()
            k_loc = pad_kv_weight(k_w, geom)[rank * kv_sh : (rank + 1) * kv_sh].contiguous()
            v_loc = pad_kv_weight(v_w, geom)[rank * kv_sh : (rank + 1) * kv_sh].contiguous()
            o_loc = pad_o_proj_weight(o_w, geom)[:, rank * q_sh : (rank + 1) * q_sh].contiguous()
            g_loc = pad_gate_up_weight(g_w, geom)[rank * m_sh : (rank + 1) * m_sh].contiguous()
            u_loc = pad_gate_up_weight(u_w, geom)[rank * m_sh : (rank + 1) * m_sh].contiguous()
            d_loc = pad_down_proj_weight(d_w, geom)[:, rank * m_sh : (rank + 1) * m_sh].contiguous()

            for bsz in batch_sizes:
                x = torch.randn(bsz, 1, hidden, generator=gen, device="cuda", dtype=dtype)
                k_cache = (
                    torch.randn(
                        bsz,
                        geom.kv_heads_per_rank,
                        kv_len,
                        d,
                        generator=gen,
                        device="cuda",
                        dtype=dtype,
                    )
                    * 0.1
                )
                v_cache = (
                    torch.randn(
                        bsz,
                        geom.kv_heads_per_rank,
                        kv_len,
                        d,
                        generator=gen,
                        device="cuda",
                        dtype=dtype,
                    )
                    * 0.1
                )
                o_red = torch.empty((bsz, 1, hidden), device="cuda", dtype=dtype)
                d_red = torch.empty((bsz, 1, hidden), device="cuda", dtype=dtype)
                rep = geom.gqa_group_size
                k_exp = k_cache.repeat_interleave(rep, dim=1) if rep > 1 else k_cache
                v_exp = v_cache.repeat_interleave(rep, dim=1) if rep > 1 else v_cache

                def _tp_layer(
                    backend: str,
                    _x: torch.Tensor = x,
                    _k: torch.Tensor = k_exp,
                    _v: torch.Tensor = v_exp,
                    _or: torch.Tensor = o_red,
                    _dr: torch.Tensor = d_red,
                    _b: int = bsz,
                    _ql: torch.Tensor = q_loc,
                    _kl: torch.Tensor = k_loc,
                    _vl: torch.Tensor = v_loc,
                    _ol: torch.Tensor = o_loc,
                    _gl: torch.Tensor = g_loc,
                    _ul: torch.Tensor = u_loc,
                    _dl: torch.Tensor = d_loc,
                    _n1: torch.Tensor = norm1,
                    _n2: torch.Tensor = norm2,
                    _qn: torch.Tensor | None = q_n,
                    _kn: torch.Tensor | None = k_n,
                    _g: Any = geom,
                ) -> torch.Tensor:
                    h = _rms_norm(_x, _n1)
                    q = F.linear(h, _ql).view(_b, 1, _g.q_heads_per_rank, _g.head_dim)
                    q = q.transpose(1, 2)
                    if _qn is not None:
                        q = _rms_norm(q, _qn)
                    _ = F.linear(h, _kl)
                    _ = F.linear(h, _vl)
                    ao = F.scaled_dot_product_attention(q, _k, _v)
                    ao = (
                        ao.transpose(1, 2)
                        .contiguous()
                        .view(_b, 1, _g.q_heads_per_rank * _g.head_dim)
                    )
                    op = F.linear(ao, _ol).contiguous()
                    if backend == "uma":
                        mesh.all_reduce_into(op, _or)
                        x2 = _x + _or
                    else:
                        dist.all_reduce(op, op=dist.ReduceOp.SUM)
                        x2 = _x + op
                    h2 = _rms_norm(x2, _n2)
                    mid = F.silu(F.linear(h2, _gl)) * F.linear(h2, _ul)
                    dp = F.linear(mid, _dl).contiguous()
                    if backend == "uma":
                        mesh.all_reduce_into(dp, _dr)
                        return x2 + _dr
                    dist.all_reduce(dp, op=dist.ReduceOp.SUM)
                    return x2 + dp

                # Check agreement between uma_rdma TP=3 and NCCL TP=3.
                with torch.cuda.stream(stream):
                    y_uma = _tp_layer("uma")
                torch.cuda.synchronize()
                with torch.cuda.stream(stream):
                    y_nccl = _tp_layer("nccl")
                torch.cuda.synchronize()
                diff = float((y_uma.float() - y_nccl.float()).abs().max())
                argmax_ok = bool(torch.equal(y_uma.argmax(-1), y_nccl.argmax(-1)))

                dist.barrier(group=cpu_group)
                uma_med, uma_p95 = _bench_cuda_graph_fn(
                    lambda: _tp_layer("uma"), warmup, iters, stream
                )
                dist.barrier(group=cpu_group)
                nccl_med, nccl_p95 = _bench_cuda_graph_fn(
                    lambda: _tp_layer("nccl"), warmup, iters, stream
                )

                # PP=3 per-layer ref: each node runs 1 unsharded layer and sends activation.
                pp_k = (
                    torch.randn(bsz, hkv, kv_len, d, generator=gen, device="cuda", dtype=dtype)
                    * 0.1
                )
                pp_v = (
                    torch.randn(bsz, hkv, kv_len, d, generator=gen, device="cuda", dtype=dtype)
                    * 0.1
                )
                pp_rep = hq // hkv
                pp_ke = pp_k.repeat_interleave(pp_rep, dim=1)
                pp_ve = pp_v.repeat_interleave(pp_rep, dim=1)
                pp_buf = torch.empty_like(x)

                def _pp_hop(
                    _x: torch.Tensor = x,
                    _buf: torch.Tensor = pp_buf,
                    _ke: torch.Tensor = pp_ke,
                    _ve: torch.Tensor = pp_ve,
                    _b: int = bsz,
                    _hq: int = hq,
                    _d: int = d,
                    _qw: torch.Tensor = q_w,
                    _ow: torch.Tensor = o_w,
                    _gw: torch.Tensor = g_w,
                    _uw: torch.Tensor = u_w,
                    _dw: torch.Tensor = d_w,
                    _n1: torch.Tensor = norm1,
                    _n2: torch.Tensor = norm2,
                    _qn: torch.Tensor | None = q_n,
                ) -> None:
                    h = _rms_norm(_x, _n1)
                    q = F.linear(h, _qw).view(_b, 1, _hq, _d).transpose(1, 2)
                    if _qn is not None:
                        q = _rms_norm(q, _qn)
                    ao = F.scaled_dot_product_attention(q, _ke, _ve)
                    ao = ao.transpose(1, 2).contiguous().view(_b, 1, _hq * _d)
                    x2 = _x + F.linear(ao, _ow)
                    h2 = _rms_norm(x2, _n2)
                    y = x2 + F.linear(F.silu(F.linear(h2, _gw)) * F.linear(h2, _uw), _dw)
                    # Serialized 1-hop activation transfer around the 3-node triangle.
                    next_r = (rank + 1) % 3
                    prev_r = (rank + 2) % 3
                    if rank == 0:
                        dist.send(y.contiguous(), dst=next_r)
                        dist.recv(_buf, src=prev_r)
                    else:
                        dist.recv(_buf, src=prev_r)
                        dist.send(y.contiguous(), dst=next_r)

                # PP=3 is eager (NCCL send/recv p2p in loop) for honest comparison.
                for _ in range(warmup):
                    _pp_hop()
                torch.cuda.synchronize()
                starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                for i in range(iters):
                    starts[i].record()
                    _pp_hop()
                    ends[i].record()
                torch.cuda.synchronize()
                pp_us = sorted(s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends, strict=True))
                pp_med = round(statistics.median(pp_us), 2)

                row = {
                    "model_geometry": name,
                    "batch_size": bsz,
                    "kv_len": kv_len,
                    "q_overhead_pct": round(geom.q_overhead_pct, 2),
                    "kv_dup_factor": geom.kv_dup_factor,
                    "mlp_overhead_pct": round(geom.mlp_overhead_pct, 2),
                    "flex_tp3_uma_med_us": uma_med,
                    "flex_tp3_uma_p95_us": uma_p95,
                    "flex_tp3_nccl_med_us": nccl_med,
                    "flex_tp3_nccl_p95_us": nccl_p95,
                    "pp3_layer_med_us": pp_med,
                    "uma_speedup_vs_nccl": round(nccl_med / uma_med, 3),
                    "uma_speedup_vs_pp3": round(pp_med / uma_med, 3),
                    "uma_vs_nccl_max_diff": round(diff, 6),
                    "uma_vs_nccl_argmax_match": argmax_ok,
                }
                results.append(row)
                if rank == 0:
                    print(
                        f"[{name} B={bsz}] uma_tp3={uma_med:.1f} us | nccl_tp3={nccl_med:.1f} us | "
                        f"pp3={pp_med:.1f} us | vs_nccl={row['uma_speedup_vs_nccl']:.2f}x | "
                        f"vs_pp3={row['uma_speedup_vs_pp3']:.2f}x | argmax={argmax_ok}",
                        flush=True,
                    )

        if rank == 0:
            payload = {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "mode": "multinode_roce_tp3_flex_layer",
                "world_size": world_size,
                "single_cta_threshold_bytes": int(
                    os.getenv("VLLM_SPARK_TP_SINGLE_CTA_BYTES", "16384")
                ),
                "gid_index": gid_index,
                "cpu_core_rank0": cpu_core,
                "peer_hcas_rank0": peer_hcas,
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "telemetry": _gpu_telemetry(),
                "cases": results,
            }
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n")
            print(f"Wrote {out_path}", flush=True)
    finally:
        mesh.destroy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("collective", "flex_layer"), default="collective")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--sizes", default="4096,20480,65536,163840,1048576,4194304")
    parser.add_argument(
        "--include-rs-ag",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also benchmark reduce_scatter and all_gather CUDA graphs.",
    )
    parser.add_argument(
        "--keep-hostname",
        action="store_true",
        help="Write raw hostname into output JSON instead of sanitized 'gb10-node'.",
    )
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(0)
    dist.init_process_group(backend="nccl", init_method="env://", rank=rank, world_size=world_size)
    cpu_group = dist.new_group(backend="gloo")
    try:
        if args.mode == "collective":
            sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
            _run_collective_mode(
                rank,
                world_size,
                cpu_group,
                sizes,
                args.warmup,
                args.iters,
                args.out,
                include_rs_ag=args.include_rs_ag,
                keep_hostname=args.keep_hostname,
            )
        else:
            _run_flex_layer_mode(rank, world_size, cpu_group, args.warmup, args.iters, args.out)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
