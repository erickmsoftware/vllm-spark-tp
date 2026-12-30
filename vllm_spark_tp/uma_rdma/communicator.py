"""High-level UMA RDMA communicator for N=2, 3, 4 (vLLM & SGLang shared core)."""

from __future__ import annotations

import logging
import os
import socket
from collections.abc import Sequence
from typing import Any

import torch

from .native import load_extension
from .topology import (
    detect_high_freq_cores,
    discover_hca_ipv4_networks,
    filter_hcas,
    is_uma_cuda_device,
    match_peer_hcas_by_subnet,
    select_gid_index,
)

logger = logging.getLogger(__name__)

_SUPPORTED_AR_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_AG_DTYPES = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
    torch.int32,
    torch.int64,
    torch.uint8,
)


def default_max_bytes_for_world_size(world_size: int) -> int:
    """Return empirically tuned RoCEv2 crossover cap by world size.

    Measured on 200G ConnectX-7 GB10 clusters (v0.4.0 vec128 + shard-only RS):
      - TP=2 point-to-point beats NCCL through >=4 MiB (4 MiB cap).
      - TP=3 switchless triangle beats tuned NCCL through 2 MiB (2 MiB cap).
      - TP>=4 defaults conservatively to 1 MiB.
    """
    if world_size == 2:
        return 4 * 1024 * 1024
    if world_size == 3:
        return 2 * 1024 * 1024
    return 1 * 1024 * 1024


def _max_bytes_from_env(world_size: int = 3) -> int:
    raw = os.getenv("VLLM_SPARK_TP_RDMA_MAX_BYTES")
    if not raw:
        return default_max_bytes_for_world_size(world_size)
    val = int(raw)
    # Round up to 64-byte alignment.
    return ((val + 63) // 64) * 64


class UmaRdmaCommunicator:
    """Zero-copy UMA RDMA collective backend with deterministic rank-order reduction.

    Because every reduction accumulates ranks in fixed order `r = 0..N-1` in FP32,
    this backend remains 0-ULP batch-invariant (safe under `VLLM_BATCH_INVARIANT=1`).
    """

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device,
        max_bytes: int | None = None,
        handle: Any | None = None,
        cpu_core: int = -1,
    ) -> None:
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.max_bytes = max_bytes if max_bytes is not None else _max_bytes_from_env(world_size)
        self.cpu_core = cpu_core
        self._handle = handle
        self.disabled = handle is None

    @classmethod
    def try_init_rdma(
        cls,
        *,
        cpu_group: Any,
        device: torch.device,
        rank: int,
        world_size: int,
        group_name: str = "tp",
        max_bytes: int | None = None,
        cpu_core_offset: int = 0,
    ) -> UmaRdmaCommunicator | None:
        """Attempt to initialize an active multi-node libibverbs UMA mesh.

        Returns None cleanly when hardware requirements are not met (non-UMA GPU,
        single node, unsupported world size, no active HCAs, or missing libibverbs).
        """
        if world_size not in (2, 3, 4):
            return None
        dev_idx = device.index if device.index is not None else 0
        if not is_uma_cuda_device(dev_idx):
            return None

        import torch.distributed as dist

        hostnames: list[str] = [socket.gethostname()]
        gathered_hosts: list[list[str]] = [[] for _ in range(world_size)]
        dist.all_gather_object(gathered_hosts, hostnames, group=cpu_group)
        unique_hosts = {h[0] for h in gathered_hosts if h}
        if len(unique_hosts) < world_size:
            logger.debug(
                "uma_rdma[%s]: skipping (hosts=%s < world_size=%d)",
                group_name,
                len(unique_hosts),
                world_size,
            )
            return None

        ext = load_extension()
        if not ext.ibverbs_available():
            logger.debug("uma_rdma[%s]: libibverbs.so.1 unavailable", group_name)
            return None

        active_hcas = filter_hcas(ext.list_rdma_hcas(), require_active=True)
        local_ok = len(active_hcas) > 0
        all_ok: list[bool] = [False] * world_size
        dist.all_gather_object(all_ok, local_ok, group=cpu_group)
        if not all(all_ok):
            logger.debug("uma_rdma[%s]: not all ranks have active RDMA HCAs", group_name)
            return None

        local_hca_cidrs = discover_hca_ipv4_networks(active_hcas)
        all_hca_cidrs: list[dict[str, str]] = [{} for _ in range(world_size)]
        dist.all_gather_object(all_hca_cidrs, local_hca_cidrs, group=cpu_group)
        peer_hcas = match_peer_hcas_by_subnet(
            rank, world_size, all_hca_cidrs, fallback_hcas=active_hcas
        )
        pcores = detect_high_freq_cores()
        cpu_core = pcores[cpu_core_offset] if cpu_core_offset < len(pcores) else -1
        gid_index = select_gid_index(hca_name=peer_hcas[0], default=3)
        slot_bytes = max_bytes if max_bytes is not None else _max_bytes_from_env(world_size)

        handle = ext.RdmaMeshHandle(rank, world_size, slot_bytes, peer_hcas, gid_index, cpu_core)
        local_meta = handle.local_metadata()
        gathered_meta: list[list[dict[str, Any]]] = [[] for _ in range(world_size)]
        dist.all_gather_object(gathered_meta, local_meta, group=cpu_group)
        flat_meta = [m for rank_metas in gathered_meta for m in rank_metas]
        handle.connect(flat_meta)

        logger.info(
            "uma_rdma[%s]: active (rank=%d/%d, hcas=%s, core=%d, slot_bytes=%d)",
            group_name,
            rank,
            world_size,
            peer_hcas,
            cpu_core,
            slot_bytes,
        )
        return cls(
            rank=rank,
            world_size=world_size,
            device=device,
            max_bytes=slot_bytes,
            handle=handle,
            cpu_core=cpu_core,
        )

    def supports_all_reduce(self, tensor: torch.Tensor) -> bool:
        if self.disabled or not tensor.is_cuda or tensor.numel() == 0:
            return False
        if tensor.dtype not in _SUPPORTED_AR_DTYPES:
            return False
        if not tensor.is_contiguous():
            return False
        return tensor.numel() * tensor.element_size() <= self.max_bytes

    def supports_all_gather(self, tensor: torch.Tensor) -> bool:
        if self.disabled or not tensor.is_cuda or tensor.numel() == 0:
            return False
        if tensor.dtype not in _SUPPORTED_AG_DTYPES:
            return False
        if not tensor.is_contiguous():
            return False
        return tensor.numel() * tensor.element_size() <= self.max_bytes

    def supports_reduce_scatter(
        self,
        tensor: torch.Tensor,
        dim: int = -1,
        sizes: Sequence[int] | None = None,
    ) -> bool:
        if self.disabled or not tensor.is_cuda or tensor.numel() == 0:
            return False
        if tensor.dtype not in _SUPPORTED_AR_DTYPES:
            return False
        if sizes is not None and not all(s == sizes[0] for s in sizes):
            return False
        norm_dim = dim if dim >= 0 else dim + tensor.dim()
        if norm_dim < 0 or norm_dim >= tensor.dim():
            return False
        if tensor.size(norm_dim) % self.world_size != 0:
            return False
        return tensor.numel() * tensor.element_size() <= self.max_bytes

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        return self._handle.all_reduce(tensor)

    def all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        norm_dim = dim if dim >= 0 else dim + tensor.dim()
        gathered = self._handle.all_gather(tensor.contiguous())
        if norm_dim == 0:
            return gathered.reshape((tensor.size(0) * self.world_size,) + tensor.shape[1:])
        gathered = gathered.movedim(0, norm_dim)
        return gathered.reshape(
            tensor.shape[:norm_dim]
            + (tensor.size(norm_dim) * self.world_size,)
            + tensor.shape[norm_dim + 1 :]
        )

    def reduce_scatter(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        norm_dim = dim if dim >= 0 else dim + tensor.dim()
        moved = tensor.movedim(norm_dim, 0).contiguous() if norm_dim != 0 else tensor.contiguous()
        out = self._handle.reduce_scatter(moved)
        return out.movedim(0, norm_dim).contiguous() if norm_dim != 0 else out

    def destroy(self) -> None:
        if self._handle is not None and not self.disabled:
            self._handle.destroy()
            self.disabled = True
