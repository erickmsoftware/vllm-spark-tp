"""Benchmark uma_rdma LocalMesh CUDA Graph replay latency & 0-ULP determinism on GB10."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path

import torch

from vllm_spark_tp.uma_rdma.native import (
    ibverbs_available,
    list_rdma_hcas,
    load_extension,
    probe_uma_mr,
)


def _sha256(t: torch.Tensor) -> str:
    raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def bench_local_mesh(
    world_size: int, sizes_bytes: list[int], warmup: int, iters: int
) -> list[dict]:
    ext = load_extension()
    max_bytes = max(4 * 1024 * 1024, max(sizes_bytes))
    mesh = ext.LocalMeshHandle(world_size, max_bytes)
    rows: list[dict] = []
    try:
        for nbytes in sizes_bytes:
            numel = nbytes // 2  # BF16
            gen = torch.Generator(device="cuda").manual_seed(42 + world_size + nbytes)
            inputs = [
                torch.randn(numel, generator=gen, device="cuda", dtype=torch.bfloat16)
                for _ in range(world_size)
            ]
            outputs = [torch.empty_like(inputs[0]) for _ in range(world_size)]
            streams = [torch.cuda.Stream() for _ in range(world_size)]
            start_ev = torch.cuda.Event()
            done_evs = [torch.cuda.Event() for _ in range(world_size)]

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=streams[0]):
                start_ev.record(streams[0])
                for r in range(1, world_size):
                    streams[r].wait_event(start_ev)
                for r in range(world_size):
                    with torch.cuda.stream(streams[r]):
                        mesh.all_reduce_into(r, inputs[r], outputs[r])
                        done_evs[r].record(streams[r])
                for r in range(1, world_size):
                    streams[0].wait_event(done_evs[r])

            with torch.cuda.stream(streams[0]):
                for _ in range(warmup):
                    graph.replay()
            torch.cuda.synchronize()

            t_start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            t_end = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            # Replays execute on the stream captured into `graph` (streams[0]).
            for i in range(iters):
                with torch.cuda.stream(streams[0]):
                    t_start[i].record(streams[0])
                    graph.replay()
                    t_end[i].record(streams[0])
            torch.cuda.synchronize()

            us = [s.elapsed_time(e) * 1e3 for s, e in zip(t_start, t_end, strict=True)]
            # Cross-check with synchronized host wall time per replay.
            import time

            torch.cuda.synchronize()
            wall_t0 = time.perf_counter()
            for _ in range(iters):
                with torch.cuda.stream(streams[0]):
                    graph.replay()
                torch.cuda.synchronize()
            wall_mean_us = ((time.perf_counter() - wall_t0) / iters) * 1e6
            ref = torch.zeros(numel, device="cuda", dtype=torch.float32)
            for r in range(world_size):
                ref = ref + inputs[r].float()
            hashes = [_sha256(o) for o in outputs]
            rows.append(
                {
                    "world_size": world_size,
                    "bytes": nbytes,
                    "dtype": "bfloat16",
                    "median_us": round(statistics.median(us), 2),
                    "p95_us": round(sorted(us)[int(0.95 * (len(us) - 1))], 2),
                    "sync_wall_mean_us": round(wall_mean_us, 2),
                    "matches_fp32_ref": bool(torch.equal(outputs[0], ref.to(torch.bfloat16))),
                    "rank_0ulp_identical": len(set(hashes)) == 1,
                    "sha256_prefix": hashes[0][:16],
                }
            )
    finally:
        mesh.destroy()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/gb10_local_mesh_baseline.json"))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    sizes = [4 * 1024, 20 * 1024, 64 * 1024, 160 * 1024, 1024 * 1024]
    all_rows: list[dict] = []
    for ws in (2, 3, 4):
        all_rows.extend(bench_local_mesh(ws, sizes, args.warmup, args.iters))

    hcas = list_rdma_hcas() if ibverbs_available() else []
    mr_probe = probe_uma_mr(hcas[0]["name"]) if hcas else {"ok": False}

    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "mode": "single_node_local_mesh_cuda_graph",
        "device": props.name,
        "cc": f"{props.major}.{props.minor}",
        "is_integrated": bool(getattr(props, "is_integrated", False)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "ibverbs_available": ibverbs_available(),
        "discovered_hcas": [h["name"] for h in hcas],
        "mlx5_uma_mr_probe": mr_probe,
        "all_reduce_cuda_graph": all_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
