"""Live GB10 CUDA tests for uma_rdma N=2/3/4 kernels, ring wrap, CUDA Graph & 0-ULP."""

from __future__ import annotations

import hashlib

import pytest
import torch

from vllm_spark_tp.uma_rdma.native import load_extension


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA GPU")


def _sha256(t: torch.Tensor) -> str:
    raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _run_multi_stream(world_size: int, fn) -> None:
    streams = [torch.cuda.Stream() for _ in range(world_size)]
    cur = torch.cuda.current_stream()
    for s in streams:
        s.wait_stream(cur)
    for r in range(world_size):
        with torch.cuda.stream(streams[r]):
            fn(r)
    for s in streams:
        cur.wait_stream(s)
    torch.cuda.synchronize()


@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("nbytes", [128, 4096, 20480, 65536, 163840, 1024 * 1024])
def test_all_reduce_correctness_and_0ulp_rank_invariance(
    world_size: int, dtype: torch.dtype, nbytes: int
) -> None:
    _require_cuda()
    ext = load_extension()
    elem_size = torch.empty((), dtype=dtype).element_size()
    numel = nbytes // elem_size
    max_bytes = max(4 * 1024 * 1024, ((nbytes + 63) // 64) * 64)

    mesh = ext.LocalMeshHandle(world_size, max_bytes)
    try:
        gen = torch.Generator(device="cuda").manual_seed(100 + world_size + nbytes)
        inputs = [
            torch.randn(numel, generator=gen, device="cuda", dtype=dtype) for _ in range(world_size)
        ]
        outputs = [torch.empty_like(inputs[0]) for _ in range(world_size)]

        _run_multi_stream(world_size, lambda r: mesh.all_reduce_into(r, inputs[r], outputs[r]))

        ref = torch.zeros(numel, device="cuda", dtype=torch.float32)
        for r in range(world_size):
            ref = ref + inputs[r].float()
        ref_t = ref.to(dtype)

        hashes = [_sha256(o) for o in outputs]
        assert len(set(hashes)) == 1, f"Ranks diverged: {hashes}"
        for o in outputs:
            assert torch.equal(o, ref_t), f"max_diff={(o.float() - ref_t.float()).abs().max()}"
    finally:
        mesh.destroy()


@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("numel", [23, 40967])
def test_all_reduce_odd_sizes(world_size: int, numel: int) -> None:
    _require_cuda()
    ext = load_extension()
    mesh = ext.LocalMeshHandle(world_size, 512 * 1024)
    try:
        gen = torch.Generator(device="cuda").manual_seed(777 + numel)
        inputs = [
            torch.randn(numel, generator=gen, device="cuda", dtype=torch.bfloat16)
            for _ in range(world_size)
        ]
        outputs = [torch.empty_like(inputs[0]) for _ in range(world_size)]
        _run_multi_stream(world_size, lambda r: mesh.all_reduce_into(r, inputs[r], outputs[r]))

        ref = sum((t.float() for t in inputs), torch.zeros(numel, device="cuda")).to(torch.bfloat16)
        assert len({_sha256(o) for o in outputs}) == 1
        assert torch.equal(outputs[0], ref)
    finally:
        mesh.destroy()


@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float16, torch.float32, torch.int32, torch.int64, torch.uint8],
)
@pytest.mark.parametrize("numel", [23, 40967])
def test_all_gather_byte_generic_odd_tails(world_size: int, dtype: torch.dtype, numel: int) -> None:
    _require_cuda()
    ext = load_extension()
    max_bytes = 512 * 1024
    mesh = ext.LocalMeshHandle(world_size, max_bytes)
    try:
        inputs = []
        for r in range(world_size):
            if dtype.is_floating_point:
                t = torch.full((numel,), float(r + 1), device="cuda", dtype=dtype) + (
                    torch.arange(numel, device="cuda", dtype=torch.float32) * 0.01
                ).to(dtype)
            else:
                t = (torch.arange(numel, device="cuda", dtype=torch.int64) + r * 17) % 120
                t = t.to(dtype)
            inputs.append(t)
        outputs = [
            torch.empty((world_size, numel), device="cuda", dtype=dtype) for _ in range(world_size)
        ]
        _run_multi_stream(world_size, lambda r: mesh.all_gather_into(r, inputs[r], outputs[r]))

        ref = torch.stack(inputs, dim=0)
        for o in outputs:
            assert torch.equal(o, ref)
    finally:
        mesh.destroy()


@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("chunk", [32, 4096, 32768])
def test_reduce_scatter_correctness(world_size: int, dtype: torch.dtype, chunk: int) -> None:
    _require_cuda()
    ext = load_extension()
    total = chunk * world_size
    max_bytes = max(512 * 1024, ((total * 4 + 63) // 64) * 64)
    mesh = ext.LocalMeshHandle(world_size, max_bytes)
    try:
        gen = torch.Generator(device="cuda").manual_seed(900 + world_size + chunk)
        inputs = [
            torch.randn(total, generator=gen, device="cuda", dtype=dtype) for _ in range(world_size)
        ]
        outputs = [torch.empty(chunk, device="cuda", dtype=dtype) for _ in range(world_size)]
        _run_multi_stream(world_size, lambda r: mesh.reduce_scatter_into(r, inputs[r], outputs[r]))

        for r in range(world_size):
            ref = torch.zeros(chunk, device="cuda", dtype=torch.float32)
            for s in range(world_size):
                ref = ref + inputs[s][r * chunk : (r + 1) * chunk].float()
            assert torch.equal(outputs[r], ref.to(dtype))
    finally:
        mesh.destroy()


@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_cuda_graph_capture_and_32_ring_wrap_replays(world_size: int) -> None:
    _require_cuda()
    ext = load_extension()
    numel = 10240  # 20 KiB BF16 decode activation
    mesh = ext.LocalMeshHandle(world_size, 256 * 1024)
    try:
        static_in = [
            torch.zeros(numel, device="cuda", dtype=torch.bfloat16) for _ in range(world_size)
        ]
        static_out = [torch.empty_like(static_in[0]) for _ in range(world_size)]

        # Warmup one eager call so CUDA context & proxy threads are hot.
        _run_multi_stream(
            world_size, lambda r: mesh.all_reduce_into(r, static_in[r], static_out[r])
        )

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
                    mesh.all_reduce_into(r, static_in[r], static_out[r])
                    done_evs[r].record(streams[r])
            for r in range(1, world_size):
                streams[0].wait_event(done_evs[r])

        # Replay 32 times (4 full wraps of kNumSlots = 8) with distinct payloads.
        for step in range(32):
            gen = torch.Generator(device="cuda").manual_seed(5000 + step)
            expected = torch.zeros(numel, device="cuda", dtype=torch.float32)
            for r in range(world_size):
                val = torch.randn(numel, generator=gen, device="cuda", dtype=torch.bfloat16)
                static_in[r].copy_(val)
                expected = expected + val.float()
            torch.cuda.synchronize()
            graph.replay()
            torch.cuda.synchronize()

            ref_t = expected.to(torch.bfloat16)
            hashes = {_sha256(o) for o in static_out}
            assert len(hashes) == 1, f"step={step}: rank mismatch"
            assert torch.equal(static_out[0], ref_t), f"step={step}: value mismatch"
    finally:
        mesh.destroy()


@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_misaligned_slices_and_odd_reduce_scatter_0ulp(world_size: int) -> None:
    _require_cuda()
    ext = load_extension()
    mesh = ext.LocalMeshHandle(world_size, 512 * 1024)
    try:
        gen = torch.Generator(device="cuda").manual_seed(3141 + world_size)
        # Non-16B-aligned BF16 slices (2-byte offset from tensor base).
        numel = 4099
        in_backing = [
            torch.randn(numel + 1, generator=gen, device="cuda", dtype=torch.bfloat16)
            for _ in range(world_size)
        ]
        out_backing = [
            torch.empty(numel + 1, device="cuda", dtype=torch.bfloat16) for _ in range(world_size)
        ]
        inputs = [t[1:] for t in in_backing]
        outputs = [t[1:] for t in out_backing]
        assert all(t.data_ptr() % 16 != 0 for t in inputs)
        assert all(t.data_ptr() % 16 != 0 for t in outputs)

        _run_multi_stream(world_size, lambda r: mesh.all_reduce_into(r, inputs[r], outputs[r]))
        ref = sum((t.float() for t in inputs), torch.zeros(numel, device="cuda")).to(torch.bfloat16)
        assert len({_sha256(o) for o in outputs}) == 1
        for o in outputs:
            assert torch.equal(o, ref)

        # Odd reduce_scatter chunk sizes (including non-16B-aligned self_off).
        for chunk in (37, 4099):
            total = chunk * world_size
            rs_in_backing = [
                torch.randn(total + 1, generator=gen, device="cuda", dtype=torch.bfloat16)
                for _ in range(world_size)
            ]
            rs_out_backing = [
                torch.empty(chunk + 1, device="cuda", dtype=torch.bfloat16)
                for _ in range(world_size)
            ]
            rs_in = [t[1:] for t in rs_in_backing]
            rs_out = [t[1:] for t in rs_out_backing]
            _run_multi_stream(
                world_size,
                lambda r, _i=rs_in, _o=rs_out: mesh.reduce_scatter_into(r, _i[r], _o[r]),
            )
            for r in range(world_size):
                rs_ref = torch.zeros(chunk, device="cuda", dtype=torch.float32)
                for s in range(world_size):
                    rs_ref = rs_ref + rs_in[s][r * chunk : (r + 1) * chunk].float()
                assert torch.equal(rs_out[r], rs_ref.to(torch.bfloat16))
    finally:
        mesh.destroy()
