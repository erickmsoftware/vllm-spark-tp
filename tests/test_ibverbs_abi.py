"""Tests for clean-room dlopen libibverbs ABI, mlx5 MR probe, and topology planning."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

from vllm_spark_tp.uma_rdma.native import ibverbs_available, list_rdma_hcas, probe_uma_mr
from vllm_spark_tp.uma_rdma.topology import (
    detect_high_freq_cores,
    filter_hcas,
    is_uma_cuda_device,
    plan_peer_hcas,
)


def test_ibverbs_dlopen_and_hca_discovery() -> None:
    if not ibverbs_available():
        pytest.skip("libibverbs.so.1 not available on this host")
    hcas = list_rdma_hcas()
    assert len(hcas) >= 1
    names = [h["name"] for h in hcas]
    assert all(isinstance(n, str) and len(n) > 0 for n in names)


def test_probe_uma_mr_on_real_hca() -> None:
    import torch

    if not torch.cuda.is_available() or not is_uma_cuda_device(0):
        pytest.skip("Requires CUDA UMA device (e.g. GB10)")
    if not ibverbs_available():
        pytest.skip("libibverbs.so.1 not available")
    hcas = list_rdma_hcas()
    if not hcas:
        pytest.skip("No RDMA HCAs present")
    res = probe_uma_mr(hcas[0]["name"])
    assert res["ok"] is True, f"probe_uma_mr failed: {res}"
    assert res["lkey"] != 0
    assert res["rkey"] != 0
    assert res["qp_created"] is True
    assert res["qp_num"] > 0


def test_abi_header_matches_system_verbs_if_installed() -> None:
    verbs_h = Path("/usr/include/infiniband/verbs.h")
    if not verbs_h.exists():
        pytest.skip("rdma-core headers not installed on this host")

    code = r"""
#include <stddef.h>
#include <infiniband/verbs.h>
#include "ibverbs_abi.h"

static_assert(sizeof(spark_tp::ibv::SparkIbvMr) == sizeof(struct ibv_mr), "mr size");
static_assert(sizeof(spark_tp::ibv::SparkIbvDeviceAttr) == sizeof(struct ibv_device_attr), "dev");
static_assert(sizeof(spark_tp::ibv::SparkIbvPortAttr) == sizeof(struct ibv_port_attr), "port");
static_assert(sizeof(spark_tp::ibv::SparkIbvQpCap) == sizeof(struct ibv_qp_cap), "cap");
static_assert(sizeof(spark_tp::ibv::SparkIbvQpInitAttr) == sizeof(struct ibv_qp_init_attr), "qi");
static_assert(sizeof(spark_tp::ibv::SparkIbvGlobalRoute) == sizeof(struct ibv_global_route), "gr");
static_assert(sizeof(spark_tp::ibv::SparkIbvAhAttr) == sizeof(struct ibv_ah_attr), "ah");
static_assert(sizeof(spark_tp::ibv::SparkIbvQpAttr) == sizeof(struct ibv_qp_attr), "qa");
static_assert(sizeof(spark_tp::ibv::SparkIbvSge) == sizeof(struct ibv_sge), "sge");
static_assert(sizeof(spark_tp::ibv::SparkIbvSendWr) == sizeof(struct ibv_send_wr), "swr");
static_assert(sizeof(spark_tp::ibv::SparkIbvRecvWr) == sizeof(struct ibv_recv_wr), "rwr");
static_assert(sizeof(spark_tp::ibv::SparkIbvWc) == sizeof(struct ibv_wc), "wc");
static_assert(offsetof(spark_tp::ibv::SparkIbvContext, ops) == offsetof(struct ibv_context, ops));
static_assert(offsetof(spark_tp::ibv::SparkIbvContextOps, poll_cq) ==
              offsetof(struct ibv_context_ops, poll_cq));
static_assert(offsetof(spark_tp::ibv::SparkIbvContextOps, post_send) ==
              offsetof(struct ibv_context_ops, post_send));
static_assert(offsetof(spark_tp::ibv::SparkIbvContextOps, post_recv) ==
              offsetof(struct ibv_context_ops, post_recv));
static_assert(offsetof(spark_tp::ibv::SparkIbvQp, qp_num) == offsetof(struct ibv_qp, qp_num));
static_assert(offsetof(spark_tp::ibv::SparkIbvSendWr, rdma) ==
              offsetof(struct ibv_send_wr, wr.rdma));
static_assert(spark_tp::ibv::kWrRdmaWriteWithImm == IBV_WR_RDMA_WRITE_WITH_IMM);
static_assert(spark_tp::ibv::kSendSignaled == IBV_SEND_SIGNALED);
static_assert(spark_tp::ibv::kSendInline == IBV_SEND_INLINE);
static_assert(spark_tp::ibv::kAccessRelaxedOrdering == IBV_ACCESS_RELAXED_ORDERING);
int main() { return 0; }
"""
    csrc = Path(__file__).resolve().parents[1] / "csrc"
    with tempfile.NamedTemporaryFile(suffix=".cpp", mode="w") as f:
        f.write(code)
        f.flush()
        out_bin = f.name + ".out"
        proc = subprocess.run(
            ["g++", "-std=c++20", f"-I{csrc}", f.name, "-o", out_bin],
            capture_output=True,
            text=True,
        )
        Path(out_bin).unlink(missing_ok=True)
        assert proc.returncode == 0, f"ABI check failed:\n{proc.stderr}"


def test_pcore_detection_and_topology_planners() -> None:
    cores = detect_high_freq_cores()
    if Path("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq").exists():
        assert len(cores) > 0
        # Ensure first core has max frequency >= last core.
        f0_path = Path(f"/sys/devices/system/cpu/cpu{cores[0]}/cpufreq/cpuinfo_max_freq")
        f0 = int(f0_path.read_text())
        fl = int(
            Path(f"/sys/devices/system/cpu/cpu{cores[-1]}/cpufreq/cpuinfo_max_freq").read_text()
        )
        assert f0 >= fl

    # N=2 dual-rail / primary HCA
    assert plan_peer_hcas(0, 2, ["rocep1s0f0", "rocep1s0f1"], use_override=False) == ["rocep1s0f0"]
    # N=3 switchless triangle assigns 2 distinct direct HCAs for simultaneous 1-hop writes
    tri = plan_peer_hcas(0, 3, ["rocep1s0f0", "rocep1s0f1"], use_override=False)
    assert tri == ["rocep1s0f0", "rocep1s0f1"]
    # N=4 round-robins across active HCAs for all 3 peers
    quad = plan_peer_hcas(0, 4, ["rocep1s0f0", "rocep1s0f1"], use_override=False)
    assert quad == ["rocep1s0f0", "rocep1s0f1", "rocep1s0f0"]

    sample = [
        {"name": "rocep1s0f0", "active_ports": 1},
        {"name": "rocep1s0f1", "active_ports": 1},
        {"name": "roceP2p1s0f0", "active_ports": 0},
    ]
    assert filter_hcas(sample, require_active=True, nccl_ib_hca="") == ["rocep1s0f0", "rocep1s0f1"]
    assert filter_hcas(sample, require_active=True, nccl_ib_hca="^rocep1s0f1") == ["rocep1s0f0"]
    assert filter_hcas(sample, require_active=False, nccl_ib_hca="roceP2p1s0f0") == ["roceP2p1s0f0"]
