"""JIT loader for the vllm_spark_tp._uma_rdma CUDA/C++17 extension."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load as load_cpp_ext

_EXT: Any = None


def _repo_csrc_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "csrc"


def _detect_arch_flag() -> str:
    env_arch = os.getenv("VLLM_SPARK_TP_CUDA_ARCH")
    if env_arch:
        return f"-arch={env_arch}"
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        # Blackwell SM12x uses architecture-specific PTX/SASS features cleanly with `a`.
        suffix = "a" if major >= 9 else ""
        return f"-gencode=arch=compute_{major}{minor}{suffix},code=sm_{major}{minor}{suffix}"
    return "-arch=sm_121a"


def load_extension(verbose: bool = False) -> Any:
    """Compile (once, cached) and return the _uma_rdma native extension."""
    global _EXT
    if _EXT is not None:
        return _EXT

    csrc = _repo_csrc_dir()
    src = str(csrc / "uma_rdma_ext.cu")
    if not os.path.exists(src):
        raise FileNotFoundError(f"CUDA extension source not found: {src}")

    if "CUDA_HOME" not in os.environ and os.path.isdir("/opt/cuda"):
        os.environ["CUDA_HOME"] = "/opt/cuda"
        cuda_bin = "/opt/cuda/bin"
        if cuda_bin not in os.environ.get("PATH", "").split(":"):
            os.environ["PATH"] = f"{cuda_bin}:{os.environ.get('PATH', '')}"

    arch_flag = _detect_arch_flag()
    extra_cuda_cflags = ["-O3", "-std=c++20", arch_flag, f"-I{csrc}"]
    extra_cflags = ["-O3", "-std=c++20", f"-I{csrc}"]
    extra_ldflags = ["-ldl", "-lpthread"]

    _EXT = load_cpp_ext(
        name="vllm_spark_tp_uma_rdma",
        sources=[src],
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        extra_ldflags=extra_ldflags,
        verbose=verbose,
    )
    return _EXT


def ibverbs_available() -> bool:
    return bool(load_extension().ibverbs_available())


def list_rdma_hcas() -> list[dict[str, Any]]:
    return list(load_extension().list_rdma_hcas())


def probe_uma_mr(hca_name: str) -> dict[str, Any]:
    return dict(load_extension().probe_uma_mr(hca_name))
