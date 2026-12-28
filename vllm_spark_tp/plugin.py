"""Composable vLLM general plugin entry point for vllm-spark-tp."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_REGISTERED = False


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def register() -> None:
    """Register vllm-spark-tp hooks idempotently inside vLLM processes."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    if _env_enabled("VLLM_SPARK_TP_RDMA", default=True):
        try:
            from vllm_spark_tp.uma_rdma.vllm_hook import install as install_rdma

            if install_rdma():
                logger.info("vllm-spark-tp: installed uma_rdma CudaCommunicator hook.")
        except Exception:
            logger.exception("vllm-spark-tp: failed to install uma_rdma hook.")

    if _env_enabled("VLLM_SPARK_TP_FLEX", default=True):
        try:
            from vllm_spark_tp.flex_tp.vllm_hook import install as install_flex

            if install_flex():
                logger.info("vllm-spark-tp: installed flex_tp ModelConfig/linear hooks.")
        except Exception:
            logger.exception("vllm-spark-tp: failed to install flex_tp hook.")
