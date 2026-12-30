"""Dtype gates so RDMA and PyNCCL never receive unsupported tensor types."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch

# RDMA all-reduce / reduce-scatter kernels are typed for these only.
RDMA_REDUCE_DTYPES: tuple[torch.dtype, ...] = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
)


def _optional_dtype(name: str) -> torch.dtype | None:
    dtype = getattr(torch, name, None)
    return dtype if isinstance(dtype, torch.dtype) else None


def pynccl_supported_dtypes() -> frozenset[torch.dtype]:
    """Dtypes accepted by vLLM `ncclDataTypeEnum.from_torch`.

    PyNCCL maps int8/uint8/int32/int64/fp16/fp32/fp64/bf16 and the platform
    FP8 type. It does **not** map `torch.uint32` / `torch.uint64`, which is
    the live DeepSeek-V4.1-Flash startup crash.
    """
    dtypes: set[torch.dtype] = {
        torch.int8,
        torch.uint8,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.float32,
        torch.float64,
        torch.bfloat16,
    }
    for name in ("float8_e4m3fn", "float8_e4m3fnuz"):
        dtype = _optional_dtype(name)
        if dtype is not None:
            dtypes.add(dtype)
    return frozenset(dtypes)


def pynccl_supports_dtype(dtype: torch.dtype) -> bool:
    return dtype in pynccl_supported_dtypes()


def rdma_supports_reduce_dtype(dtype: torch.dtype) -> bool:
    return dtype in RDMA_REDUCE_DTYPES


def rdma_supports_all_gather_dtype(dtype: torch.dtype) -> bool:
    """All-gather kernels copy raw bytes, so any real dtype is safe."""
    try:
        torch.empty((), dtype=dtype)
    except (TypeError, RuntimeError):
        return False
    return True


def copy_view_dtype(dtype: torch.dtype) -> torch.dtype | None:
    """Return a same-width PyNCCL dtype for copy-only collectives, else None.

    `None` means either PyNCCL already supports `dtype` or no safe view exists.
    Bitcast is valid for all-gather / all-gatherv because those ops only move
    bytes. It is not valid for all-reduce / reduce-scatter sums.
    """
    if pynccl_supports_dtype(dtype):
        return None
    try:
        nbytes = torch.empty((), dtype=dtype).element_size()
    except (TypeError, RuntimeError):
        return None
    return {1: torch.uint8, 2: torch.float16, 4: torch.int32, 8: torch.int64}.get(nbytes)


def pynccl_enabled(owner: Any) -> bool:
    pynccl = getattr(owner, "pynccl_comm", None)
    return pynccl is not None and not bool(getattr(pynccl, "disabled", True))


@contextmanager
def skip_pynccl(owner: Any) -> Iterator[None]:
    """Temporarily disable PyNCCL so vLLM falls back to torch.distributed."""
    pynccl = getattr(owner, "pynccl_comm", None)
    if pynccl is None or bool(getattr(pynccl, "disabled", True)):
        yield
        return
    pynccl.disabled = True
    try:
        yield
    finally:
        pynccl.disabled = False


def _view_as(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return tensor.contiguous().view(dtype)


def fallback_all_gather(
    owner: Any,
    orig: Callable[..., torch.Tensor],
    input_: torch.Tensor,
    dim: int = -1,
) -> torch.Tensor:
    """Call the original all-gather without handing PyNCCL an unsupported dtype."""
    if pynccl_enabled(owner) and not pynccl_supports_dtype(input_.dtype):
        view_dtype = copy_view_dtype(input_.dtype)
        if view_dtype is not None:
            gathered = orig(owner, _view_as(input_, view_dtype), dim=dim)
            return gathered.view(input_.dtype)
        with skip_pynccl(owner):
            return orig(owner, input_, dim=dim)
    return orig(owner, input_, dim=dim)


def fallback_all_gatherv(
    owner: Any,
    orig: Callable[..., Any],
    input_: torch.Tensor | list[torch.Tensor],
    dim: int = 0,
    sizes: list[int] | None = None,
) -> Any:
    """Call original all-gatherv; bitcast copy-only unsupported dtypes."""
    tensors: Sequence[torch.Tensor] = input_ if isinstance(input_, list) else (input_,)
    needs_fix = pynccl_enabled(owner) and any(not pynccl_supports_dtype(t.dtype) for t in tensors)
    if not needs_fix:
        return orig(owner, input_, dim=dim, sizes=sizes)

    def _cast_one(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.dtype | None]:
        view_dtype = copy_view_dtype(tensor.dtype)
        if view_dtype is None:
            return tensor, None
        return _view_as(tensor, view_dtype), tensor.dtype

    if isinstance(input_, list):
        casted: list[torch.Tensor] = []
        restores: list[torch.dtype | None] = []
        for tensor in input_:
            viewed, orig_dtype = _cast_one(tensor)
            casted.append(viewed)
            restores.append(orig_dtype)
        unsafe = any(
            dtype is None and not pynccl_supports_dtype(t.dtype)
            for t, dtype in zip(input_, restores, strict=True)
        )
        if unsafe:
            raise TypeError("all_gatherv received a dtype PyNCCL cannot copy safely")
        gathered = orig(owner, casted, dim=dim, sizes=sizes)
        restored = []
        for out, orig_dtype in zip(gathered, restores, strict=True):
            restored.append(out.view(orig_dtype) if orig_dtype is not None else out)
        return restored

    viewed, orig_dtype = _cast_one(input_)
    if orig_dtype is None:
        raise TypeError(f"all_gatherv cannot safely copy dtype {input_.dtype}")
    gathered = orig(owner, viewed, dim=dim, sizes=sizes)
    return gathered.view(orig_dtype)


def fallback_reduction(
    owner: Any,
    orig: Callable[..., torch.Tensor],
    input_: torch.Tensor,
    *args: Any,
    **kwargs: Any,
) -> torch.Tensor:
    """Call a reduction original method without sending unsupported dtypes to PyNCCL.

    Bitcasting unsigned ints to signed ints would change SUM semantics, so
    unsupported reduction dtypes skip PyNCCL and use the original torch.distributed
    fallback (vLLM all-reduce / reduce-scatter already do this when PyNCCL is
    disabled).
    """
    if pynccl_enabled(owner) and not pynccl_supports_dtype(input_.dtype):
        with skip_pynccl(owner):
            return orig(owner, input_, *args, **kwargs)
    return orig(owner, input_, *args, **kwargs)


def fallback_reduce_scatterv(
    owner: Any,
    orig: Callable[..., torch.Tensor],
    input_: torch.Tensor,
    dim: int,
    sizes: Sequence[int] | None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce-scatter-v fallback that never feeds PyNCCL an unsupported dtype.

    vLLM `_reduce_scatterv` asserts PyNCCL is enabled, so unsupported dtypes
    cannot simply flip `pynccl_comm.disabled`. Prefer `torch.distributed` when
    a process group is live; otherwise call the original method with PyNCCL
    skipped so unit-test fakes still run.
    """
    if not (pynccl_enabled(owner) and not pynccl_supports_dtype(input_.dtype)):
        return orig(owner, input_, dim, sizes, output)

    try:
        import torch.distributed as dist
    except Exception:
        dist = None  # type: ignore[assignment]

    group = getattr(owner, "device_group", None)
    dist_ready = (
        dist is not None and dist.is_available() and dist.is_initialized() and group is not None
    )
    if dist_ready:
        world = int(getattr(owner, "world_size", dist.get_world_size(group)))
        rank = int(getattr(owner, "rank_in_group", dist.get_rank(group)))
        norm_dim = dim if dim >= 0 else dim + input_.dim()
        moved = input_.movedim(norm_dim, 0).contiguous()
        if sizes is None:
            if moved.shape[0] % world != 0:
                raise ValueError("reduce_scatterv dim size must be divisible by world size")
            chunk = moved.shape[0] // world
            reduced = torch.empty(
                (chunk,) + tuple(moved.shape[1:]), dtype=moved.dtype, device=moved.device
            )
            dist.reduce_scatter_tensor(reduced, moved, group=group)
        else:
            summed = moved.clone()
            dist.all_reduce(summed, group=group)
            start = int(sum(sizes[:rank]))
            reduced = summed[start : start + int(sizes[rank])].contiguous()
        result = reduced.movedim(0, norm_dim).contiguous()
        if output is not None:
            return output.copy_(result)
        return result

    with skip_pynccl(owner):
        return orig(owner, input_, dim, sizes, output)
