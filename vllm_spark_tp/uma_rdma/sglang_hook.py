"""Optional idempotent SGLang GroupCoordinator adapter for uma_rdma."""

from __future__ import annotations

import logging
from typing import Any

import torch

from .communicator import UmaRdmaCommunicator
from .dtype_policy import fallback_all_gather, fallback_reduction

logger = logging.getLogger(__name__)

_INSTALLED = False


def wrap_sglang_coordinator_cls(cls: type[Any]) -> bool:
    """Wrap an SGLang GroupCoordinator-compatible class idempotently."""
    if getattr(cls, "_spark_tp_uma_rdma_wrapped", False):
        return False

    orig_all_reduce = cls.all_reduce
    orig_all_gather = cls.all_gather
    orig_reduce_scatter = getattr(cls, "reduce_scatter", None)

    def wrapped_all_reduce(self: Any, input_: torch.Tensor) -> torch.Tensor:
        comm: UmaRdmaCommunicator | None = getattr(self, "uma_rdma_comm", None)
        if comm is not None and comm.supports_all_reduce(input_):
            return comm.all_reduce(input_)
        return fallback_reduction(self, orig_all_reduce, input_)

    def wrapped_all_gather(self: Any, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        comm: UmaRdmaCommunicator | None = getattr(self, "uma_rdma_comm", None)
        if comm is not None and comm.supports_all_gather(input_):
            return comm.all_gather(input_, dim=dim)
        return fallback_all_gather(self, orig_all_gather, input_, dim=dim)

    cls.all_reduce = wrapped_all_reduce
    cls.all_gather = wrapped_all_gather

    if orig_reduce_scatter is not None:

        def wrapped_reduce_scatter(self: Any, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
            comm: UmaRdmaCommunicator | None = getattr(self, "uma_rdma_comm", None)
            if comm is not None and comm.supports_reduce_scatter(input_, dim=dim):
                return comm.reduce_scatter(input_, dim=dim)
            return fallback_reduction(self, orig_reduce_scatter, input_, dim=dim)

        cls.reduce_scatter = wrapped_reduce_scatter

    cls._spark_tp_uma_rdma_wrapped = True
    return True


def install() -> bool:
    """Hook SGLang's GroupCoordinator if sglang is importable."""
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        from sglang.srt.distributed.parallel_state import GroupCoordinator
    except ImportError:
        return False
    wrap_sglang_coordinator_cls(GroupCoordinator)
    _INSTALLED = True
    return True
