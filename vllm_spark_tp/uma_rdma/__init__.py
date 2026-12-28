"""Zero-copy N-node (TP=2/3/4) UMA RDMA collectives for vLLM and SGLang."""

from .communicator import UmaRdmaCommunicator
from .native import ibverbs_available, list_rdma_hcas, load_extension, probe_uma_mr
from .topology import (
    detect_high_freq_cores,
    is_uma_cuda_device,
    plan_peer_hcas,
    select_gid_index,
)

__all__ = [
    "UmaRdmaCommunicator",
    "detect_high_freq_cores",
    "ibverbs_available",
    "is_uma_cuda_device",
    "list_rdma_hcas",
    "load_extension",
    "plan_peer_hcas",
    "probe_uma_mr",
    "select_gid_index",
]
