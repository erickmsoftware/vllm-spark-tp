"""Unit tests for vLLM / SGLang plugin registration and idempotent wrappers."""

from __future__ import annotations

import torch

from vllm_spark_tp import plugin
from vllm_spark_tp.flex_tp.geometry import compute_flex_tp_geometry
from vllm_spark_tp.flex_tp.vllm_hook import (
    apply_virtual_config,
    get_active_geometry,
    set_active_geometry,
    wrap_linear_weight_loaders,
    wrap_vllm_config_cls,
)
from vllm_spark_tp.uma_rdma.communicator import UmaRdmaCommunicator
from vllm_spark_tp.uma_rdma.sglang_hook import wrap_sglang_coordinator_cls
from vllm_spark_tp.uma_rdma.vllm_hook import wrap_cuda_communicator_cls


class _DummyHandle:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
        self.calls.append("ar")
        return t * 2

    def all_gather(self, t: torch.Tensor) -> torch.Tensor:
        self.calls.append("ag")
        return torch.stack([t, t, t], dim=0)

    def reduce_scatter(self, t: torch.Tensor) -> torch.Tensor:
        self.calls.append("rs")
        return t[: t.shape[0] // 3]

    def destroy(self) -> None:
        self.calls.append("destroy")


def test_plugin_register_is_idempotent() -> None:
    plugin.register()
    plugin.register()


def test_vllm_cuda_communicator_wrapper_and_fallback() -> None:
    class FakeCudaComm:
        def __init__(self) -> None:
            self.world_size = 3
            self.rank_in_group = 0
            self.unique_name = "tp:0"
            self.device = torch.device("cpu")
            self.cpu_group = None
            self.fallback_calls: list[str] = []

        def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
            self.fallback_calls.append("ar")
            return input_ + 1

        def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
            self.fallback_calls.append("ag")
            return input_

        def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
            self.fallback_calls.append("rs")
            return input_

        def destroy(self) -> None:
            self.fallback_calls.append("destroy")

    assert wrap_cuda_communicator_cls(FakeCudaComm) is True
    assert wrap_cuda_communicator_cls(FakeCudaComm) is False  # idempotent

    comm = FakeCudaComm()
    # CPU tensor is ineligible -> falls back cleanly
    assert torch.equal(comm.all_reduce(torch.zeros(4)), torch.ones(4))
    assert comm.fallback_calls == ["ar"]

    if torch.cuda.is_available():
        handle = _DummyHandle()
        comm.uma_rdma_comm = UmaRdmaCommunicator(
            rank=0, world_size=3, device=torch.device("cuda"), max_bytes=4096, handle=handle
        )
        t = torch.ones(4, device="cuda", dtype=torch.bfloat16)
        assert torch.equal(comm.all_reduce(t), t * 2)
        assert comm.all_gather(t, dim=0).shape == (12,)
        rs_in = torch.ones(6, device="cuda", dtype=torch.bfloat16)
        assert comm.reduce_scatter(rs_in, dim=0).shape == (2,)
        assert handle.calls == ["ar", "ag", "rs"]
        comm.destroy()
        assert "destroy" in handle.calls


def test_sglang_coordinator_wrapper_idempotent() -> None:
    class FakeSglangCoord:
        def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
            return x

        def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
            return x

        def reduce_scatter(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
            return x

    assert wrap_sglang_coordinator_cls(FakeSglangCoord) is True
    assert wrap_sglang_coordinator_cls(FakeSglangCoord) is False


def test_flex_tp_virtual_config_and_loader_wrappers() -> None:
    class FakeConfig:
        num_attention_heads = 64
        num_key_value_heads = 4
        hidden_size = 8192
        head_dim = 128
        intermediate_size = 17408

    cfg = FakeConfig()
    geom = apply_virtual_config(cfg, tp_size=3, quant_block_size=128)
    assert geom.kv_dup_factor == 2
    assert cfg.num_attention_heads == 72
    assert cfg.num_key_value_heads == 9
    assert cfg.intermediate_size % 384 == 0
    # Second call returns cached geometry unchanged.
    assert apply_virtual_config(cfg, tp_size=3, quant_block_size=128) is geom

    seen: dict[str, tuple[int, ...]] = {}

    class FakeQKV:
        _spark_flex_tp_geom = compute_flex_tp_geometry(
            num_q_heads=32, num_kv_heads=8, head_dim=16, intermediate_size=64, tp_size=3
        )

        def weight_loader(self, param, w, shard_id=None):
            seen[f"qkv_{shard_id}"] = tuple(w.shape)

    class FakeMerged:
        _spark_flex_tp_geom = FakeQKV._spark_flex_tp_geom

        def weight_loader(self, param, w, shard_id=None):
            seen["merged"] = tuple(w.shape)

    class FakeRow:
        _spark_flex_tp_geom = FakeQKV._spark_flex_tp_geom

        def weight_loader(self, param, w):
            seen[f"row_{w.shape[1]}"] = tuple(w.shape)

    assert wrap_linear_weight_loaders(FakeQKV, FakeMerged, FakeRow) is True
    assert wrap_linear_weight_loaders(FakeQKV, FakeMerged, FakeRow) is False

    qkv, mrg, row = FakeQKV(), FakeMerged(), FakeRow()
    qkv.weight_loader(None, torch.zeros(32 * 16, 64), "q")
    qkv.weight_loader(None, torch.zeros(8 * 16, 64), "k")
    mrg.weight_loader(None, torch.zeros(64, 64), 0)
    row.weight_loader(None, torch.zeros(64, 32 * 16))
    row.weight_loader(None, torch.zeros(64, 64))

    assert seen["qkv_q"] == (36 * 16, 64)
    assert seen["qkv_k"] == (9 * 16, 64)
    assert seen["merged"] == (66, 64)
    assert seen["row_576"] == (64, 36 * 16)
    assert seen["row_66"] == (64, 66)

    # Test VllmConfig hook, _ACTIVE_GEOMETRY fallback, packed QKV, and packed gate_up.
    class FakeParallelCfg:
        tensor_parallel_size = 3

    class FakeHfCfg:
        model_type = "llama"
        num_attention_heads = 32
        num_key_value_heads = 8
        hidden_size = 512
        head_dim = 16
        intermediate_size = 64

    class FakeModelCfg:
        def __init__(self) -> None:
            self.hf_config = FakeHfCfg()

    class FakeVllmCfg:
        def __init__(self) -> None:
            self.parallel_config = FakeParallelCfg()
            self.model_config = FakeModelCfg()

        def __post_init__(self) -> None:
            pass

    set_active_geometry(None)
    assert wrap_vllm_config_cls(FakeVllmCfg) is True
    assert wrap_vllm_config_cls(FakeVllmCfg) is False
    vcfg = FakeVllmCfg()
    vcfg.__post_init__()
    active = get_active_geometry()
    assert active is not None
    assert vcfg.model_config.hf_config.num_attention_heads == 36
    assert vcfg.model_config.hf_config.num_key_value_heads == 9

    try:
        # Instances without _spark_flex_tp_geom fall back to _ACTIVE_GEOMETRY.
        qkv_fb = FakeQKV()
        qkv_fb._spark_flex_tp_geom = None
        mrg_fb = FakeMerged()
        mrg_fb._spark_flex_tp_geom = None
        packed_qkv = torch.zeros((32 + 2 * 8) * 16, 64)
        qkv_fb.weight_loader(None, packed_qkv, None)
        assert seen["qkv_None"] == ((36 + 2 * 9) * 16, 64)
        packed_gu = torch.zeros(2 * 64, 64)
        mrg_fb.weight_loader(None, packed_gu, None)
        assert seen["merged"] == (2 * 66, 64)
    finally:
        set_active_geometry(None)
