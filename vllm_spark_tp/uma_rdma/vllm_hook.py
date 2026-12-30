"""Idempotent vLLM CudaCommunicator hook for zero-copy UMA RDMA collectives."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import torch

from .communicator import UmaRdmaCommunicator
from .dtype_policy import (
    fallback_all_gather,
    fallback_all_gatherv,
    fallback_reduce_scatterv,
    fallback_reduction,
)

logger = logging.getLogger(__name__)

_INSTALLED = False
_GROUP_CORE_OFFSET: dict[str, int] = {"tp": 0, "ep": 1, "dp": 2}


def _group_prefix(unique_name: str) -> str:
    return (unique_name or "").split(":", 1)[0]


def wrap_cuda_communicator_cls(cls: type[Any]) -> bool:
    """Wrap a CudaCommunicator-compatible class idempotently."""
    if getattr(cls, "_spark_tp_uma_rdma_wrapped", False):
        return False

    orig_init = cls.__init__
    orig_all_reduce = cls.all_reduce
    orig_all_gather = cls.all_gather
    orig_reduce_scatter = cls.reduce_scatter
    orig_all_gatherv = getattr(cls, "all_gatherv", None)
    orig_destroy = getattr(cls, "destroy", None)

    def wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        self.uma_rdma_comm = None
        prefix = _group_prefix(getattr(self, "unique_name", ""))
        if prefix not in _GROUP_CORE_OFFSET:
            return
        if getattr(self, "world_size", 1) not in (2, 3, 4):
            return
        try:
            comm = UmaRdmaCommunicator.try_init_rdma(
                cpu_group=self.cpu_group,
                device=self.device,
                rank=self.rank_in_group,
                world_size=self.world_size,
                group_name=prefix,
                cpu_core_offset=_GROUP_CORE_OFFSET[prefix],
            )
            if comm is not None:
                self.uma_rdma_comm = comm
        except Exception:
            logger.exception("uma_rdma: failed to init on group %s; keeping fallback", prefix)

    def wrapped_all_reduce(self: Any, input_: torch.Tensor) -> torch.Tensor:
        comm: UmaRdmaCommunicator | None = getattr(self, "uma_rdma_comm", None)
        # Fixed rank-order FP32 accumulation is 0-ULP batch-invariant, so this
        # path remains active even when VLLM_BATCH_INVARIANT=1.
        if comm is not None and comm.supports_all_reduce(input_):
            return comm.all_reduce(input_)
        return fallback_reduction(self, orig_all_reduce, input_)

    def wrapped_all_gather(self: Any, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        comm: UmaRdmaCommunicator | None = getattr(self, "uma_rdma_comm", None)
        if (
            comm is not None
            and not getattr(self, "_all_gather_via_symm_mem", False)
            and comm.supports_all_gather(input_)
        ):
            return comm.all_gather(input_, dim=dim)
        return fallback_all_gather(self, orig_all_gather, input_, dim=dim)

    def wrapped_reduce_scatter(self: Any, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        comm: UmaRdmaCommunicator | None = getattr(self, "uma_rdma_comm", None)
        if comm is not None and comm.supports_reduce_scatter(input_, dim=dim):
            return comm.reduce_scatter(input_, dim=dim)
        return fallback_reduction(self, orig_reduce_scatter, input_, dim=dim)

    cls.__init__ = wrapped_init
    cls.all_reduce = wrapped_all_reduce
    cls.all_gather = wrapped_all_gather
    cls.reduce_scatter = wrapped_reduce_scatter

    if orig_all_gatherv is not None:

        def wrapped_all_gatherv(
            self: Any,
            input_: torch.Tensor | list[torch.Tensor],
            dim: int = 0,
            sizes: list[int] | None = None,
        ) -> Any:
            return fallback_all_gatherv(self, orig_all_gatherv, input_, dim=dim, sizes=sizes)

        cls.all_gatherv = wrapped_all_gatherv

    if hasattr(cls, "_reduce_scatterv"):
        orig_rsv = cls._reduce_scatterv

        def wrapped_reduce_scatterv(
            self: Any,
            input_: torch.Tensor,
            dim: int,
            sizes: Sequence[int] | None,
            output: torch.Tensor | None = None,
        ) -> torch.Tensor:
            comm: UmaRdmaCommunicator | None = getattr(self, "uma_rdma_comm", None)
            if comm is not None and comm.supports_reduce_scatter(input_, dim=dim, sizes=sizes):
                res = comm.reduce_scatter(input_, dim=dim)
                if output is not None:
                    return output.copy_(res)
                return res
            return fallback_reduce_scatterv(
                self, orig_rsv, input_, dim=dim, sizes=sizes, output=output
            )

        cls._reduce_scatterv = wrapped_reduce_scatterv

    if orig_destroy is not None:

        def wrapped_destroy(self: Any) -> None:
            comm: UmaRdmaCommunicator | None = getattr(self, "uma_rdma_comm", None)
            if comm is not None:
                comm.destroy()
                self.uma_rdma_comm = None
            orig_destroy(self)

        cls.destroy = wrapped_destroy

    cls._spark_tp_uma_rdma_wrapped = True
    return True


def install() -> bool:
    """Hook vLLM's CudaCommunicator if vLLM is importable."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    except ImportError:
        return False
    wrap_cuda_communicator_cls(CudaCommunicator)
    _INSTALLED = True
    return True
