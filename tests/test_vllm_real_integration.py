"""Tests for vLLM 0.30+ VllmConfig pre-verification, weight_loader_v2, and quantized padding."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from vllm_spark_tp.cli import format_doctor_report, run_doctor
from vllm_spark_tp.flex_tp.geometry import compute_flex_tp_geometry
from vllm_spark_tp.flex_tp.vllm_hook import (
    get_active_geometry,
    infer_quant_block_size,
    set_active_geometry,
    wrap_linear_weight_loaders,
    wrap_vllm_config_cls,
    wrap_vocab_parallel_embedding_cls,
)
from vllm_spark_tp.flex_tp.weight_pad import (
    pad_block_scale_cols,
    pad_block_scale_rows,
    pad_packed_cols_weight,
)

HAS_VLLM = importlib.util.find_spec("vllm") is not None


class _FakeScaleParam:
    """Minimal stand-in whose class name contains 'Scale' like vLLM scale parameters."""


def test_infer_quant_block_size() -> None:
    class Cfg:
        def __init__(self, qcfg):
            self.quantization_config = qcfg

    assert infer_quant_block_size(Cfg(None)) == 1
    fp8_q = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    assert infer_quant_block_size(Cfg(fp8_q)) == 128
    assert infer_quant_block_size(Cfg({"quant_method": "modelopt", "quant_algo": "NVFP4"})) == 16
    assert infer_quant_block_size(Cfg({"quant_method": "awq", "group_size": 64})) == 64

    class ObjQCfg:
        quant_method = "fp8"
        weight_block_size = None
        group_size = None
        quant_algo = None
        block_size = 128

    assert infer_quant_block_size(Cfg(ObjQCfg())) == 128


def test_pad_packed_and_block_scale_helpers() -> None:
    packed = torch.full((4, 16), 0x33, dtype=torch.uint8)
    out_p = pad_packed_cols_weight(
        packed, real_cols=32, padded_cols=48, pack_factor=2, pad_value=0.0
    )
    assert out_p.shape == (4, 24)
    assert torch.equal(out_p[:, :16], packed)
    assert int(out_p[:, 16:].sum().item()) == 0

    scales = torch.full((4, 2), 2.5, dtype=torch.float32)
    out_s = pad_packed_cols_weight(
        scales, real_cols=32, padded_cols=48, pack_factor=16, pad_value=1.0
    )
    assert out_s.shape == (4, 3)
    assert torch.equal(out_s[:, :2], scales)
    assert torch.all(out_s[:, 2:] == 1.0)

    # FP8 block-scale rows with kv_dup_factor=2 (head_dim=128, block_size=128)
    kv_scales = torch.tensor([[2.0, 3.0], [4.0, 5.0]], dtype=torch.float32)
    with pytest.raises(ValueError, match="Padded block-scale rows"):
        pad_block_scale_rows(
            kv_scales,
            real_rows=256,
            padded_rows=384,
            block_size=128,
            kv_dup_factor=2,
            num_kv_heads=2,
            head_dim=128,
        )
    kv4 = torch.arange(1, 9, dtype=torch.float32).view(4, 2)
    dup_ok = pad_block_scale_rows(
        kv4,
        real_rows=512,
        padded_rows=1152,
        block_size=128,
        kv_dup_factor=2,
        num_kv_heads=4,
        head_dim=128,
    )
    assert dup_ok.shape == (9, 2)
    assert torch.equal(dup_ok[0], dup_ok[1])
    assert torch.equal(dup_ok[6], dup_ok[7])
    assert torch.all(dup_ok[8:] == 1.0)

    with pytest.raises(ValueError, match="not divisible by block_size"):
        pad_block_scale_rows(
            kv_scales[:1],
            real_rows=128,
            padded_rows=192,
            block_size=128,
            kv_dup_factor=2,
            num_kv_heads=2,
            head_dim=64,
        )

    col_s = pad_block_scale_cols(kv_scales, real_cols=256, padded_cols=384, block_size=128)
    assert col_s.shape == (2, 3)
    assert torch.all(col_s[:, 2] == 1.0)


def test_vllm_config_hook_pads_before_verify_and_refreshes_arch_config() -> None:
    class FakeArchCfg:
        def __init__(self, heads: int) -> None:
            self.total_num_attention_heads = heads

    class FakeHfCfg:
        model_type = "llama"
        num_attention_heads = 32
        num_key_value_heads = 8
        hidden_size = 4096
        head_dim = 128
        intermediate_size = 14336
        quantization_config = {"quant_method": "fp8", "weight_block_size": [128, 128]}

    class FakeModelCfg:
        def __init__(self) -> None:
            self.hf_config = FakeHfCfg()
            self.hf_text_config = self.hf_config
            self.model_arch_config = self.get_model_arch_config()

        def get_model_arch_config(self) -> FakeArchCfg:
            return FakeArchCfg(self.hf_config.num_attention_heads)

    class FakeParallelCfg:
        tensor_parallel_size = 3

    class StrictVllmCfg:
        def __init__(self) -> None:
            self.parallel_config = FakeParallelCfg()
            self.model_config = FakeModelCfg()

        def __post_init__(self) -> None:
            h = self.model_config.model_arch_config.total_num_attention_heads
            if h % self.parallel_config.tensor_parallel_size != 0:
                raise ValueError(f"heads ({h}) not divisible by tp")

    set_active_geometry(None)
    try:
        # Without hook, strict verify fails just like vLLM 0.30.0.
        raw = StrictVllmCfg()
        with pytest.raises(ValueError, match="not divisible"):
            raw.__post_init__()

        assert wrap_vllm_config_cls(StrictVllmCfg) is True
        wrapped = StrictVllmCfg()
        wrapped.__post_init__()
        assert wrapped.model_config.hf_config.num_attention_heads == 36
        assert wrapped.model_config.hf_config.num_key_value_heads == 9
        assert wrapped.model_config.hf_config.intermediate_size % 384 == 0
        assert wrapped.model_config.model_arch_config.total_num_attention_heads == 36
        assert get_active_geometry() is not None
    finally:
        set_active_geometry(None)


def test_weight_loader_and_v2_handle_bf16_bias_fp8_and_nvfp4() -> None:
    # Qwen3-style 64/4 @ TP=3 -> kv_dup=2, q_pad=72, kv_pad=9, mlp 256 -> 384 (lcm(3, 128))
    geom = compute_flex_tp_geometry(
        num_q_heads=64,
        num_kv_heads=4,
        head_dim=128,
        intermediate_size=256,
        tp_size=3,
        quant_block_size=128,
    )
    assert geom.kv_dup_factor == 2

    seen: dict[str, torch.Tensor] = {}

    class FakeQKV:
        _spark_flex_tp_geom = geom
        weight_block_size = (128, 128)

        def weight_loader(self, param, w, shard_id=None):
            seen[f"qkv_v1_{shard_id}_{tuple(w.shape)}_{w.dtype}"] = w

        def weight_loader_v2(self, param, w, shard_id=None):
            seen[f"qkv_v2_{shard_id}_{tuple(w.shape)}_{w.dtype}"] = w

    class FakeMerged:
        _spark_flex_tp_geom = geom
        weight_block_size = (128, 128)

        def weight_loader(self, param, w, shard_id=None):
            seen[f"mrg_v1_{shard_id}_{tuple(w.shape)}"] = w

        def weight_loader_v2(self, param, w, shard_id=None):
            seen[f"mrg_v2_{shard_id}_{tuple(w.shape)}"] = w

    class FakeRow:
        _spark_flex_tp_geom = geom
        weight_block_size = (128, 128)

        def weight_loader(self, param, w):
            seen[f"row_v1_{tuple(w.shape)}_{w.dtype}"] = w

        def weight_loader_v2(self, param, w):
            seen[f"row_v2_{tuple(w.shape)}_{w.dtype}"] = w

    assert wrap_linear_weight_loaders(FakeQKV, FakeMerged, FakeRow) is True
    qkv, mrg, row = FakeQKV(), FakeMerged(), FakeRow()
    scale_p = _FakeScaleParam()

    # 1D bias on QKV
    qkv.weight_loader_v2(None, torch.ones(64 * 128), "q")
    assert f"qkv_v2_q_{(72 * 128,)}_{torch.float32}" in seen

    # FP8 block-128 weight_scale_inv on K (kv_dup=2 -> 4 -> 8 -> pad to 9 with 1.0)
    k_sc = torch.arange(1, 9, dtype=torch.float32).view(4, 2)
    qkv.weight_loader_v2(scale_p, k_sc, "k")
    out_k_sc = seen[f"qkv_v2_k_{(9, 2)}_{torch.float32}"]
    assert torch.equal(out_k_sc[0], out_k_sc[1])
    assert torch.all(out_k_sc[8] == 1.0)

    # Scalar per-tensor scale passthrough
    qkv.weight_loader_v2(scale_p, torch.tensor(0.5), "q")
    assert f"qkv_v2_q_{()}_{torch.float32}" in seen

    # Merged FP8 block-128 gate_up scale (fused)
    gu_sc = torch.full((4, 2), 3.0, dtype=torch.float32)
    mrg.weight_loader_v2(scale_p, gu_sc, None)
    out_gu_sc = seen["mrg_v2_None_(6, 2)"]
    assert torch.all(out_gu_sc[2] == 1.0) and torch.all(out_gu_sc[5] == 1.0)

    # Row FP8 block-128 weight_scale_inv cols (o_proj & down_proj)
    row.weight_loader_v2(scale_p, torch.full((2, 64), 2.0, dtype=torch.float32))
    assert torch.all(seen[f"row_v2_{(2, 72)}_{torch.float32}"][:, 64:] == 1.0)
    row.weight_loader(scale_p, torch.full((2, 2), 2.0, dtype=torch.float32))
    assert torch.all(seen[f"row_v1_{(2, 3)}_{torch.float32}"][:, 2:] == 1.0)

    # Row NVFP4 packed uint8 & block-16 scales (without block-128 weight_block_size)
    row.weight_block_size = None
    row.weight_loader_v2(None, torch.full((4, 256 // 2), 0x22, dtype=torch.uint8))
    out_nv = seen[f"row_v2_{(4, 384 // 2)}_{torch.uint8}"]
    assert int(out_nv[:, 128:].sum().item()) == 0
    row.weight_loader_v2(scale_p, torch.full((4, 256 // 16), 2.0, dtype=torch.float32))
    out_nvs = seen[f"row_v2_{(4, 384 // 16)}_{torch.float32}"]
    assert torch.all(out_nvs[:, 16:] == 1.0)


def test_doctor_check_vllm_output() -> None:
    report = run_doctor(tp_size=3, check_vllm=True)
    assert "vllm" in report
    text = format_doctor_report(report)
    assert "vLLM integration:" in text


@pytest.mark.skipif(not HAS_VLLM, reason="vllm not installed")
@pytest.mark.parametrize("quantization", ["none", "fp8"])
def test_real_vllm_config_tp3_fails_without_hook_and_passes_with_hook(
    tmp_path: Path, quantization: str
) -> None:
    cfg: dict[str, object] = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 1024,
        "intermediate_size": 2816,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "num_hidden_layers": 2,
        "vocab_size": 1024,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-6,
        "torch_dtype": "bfloat16",
    }
    if quantization == "fp8":
        cfg["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # 1. Without plugin hook, stock vLLM must fail on num_heads (8) % tp (3) != 0.
    fail_code = (
        "from vllm.config import LoadConfig, ModelConfig, ParallelConfig, VllmConfig; "
        f"mc = ModelConfig(model={str(tmp_path)!r}, tokenizer=None, dtype='bfloat16', "
        "skip_tokenizer_init=True, max_model_len=512); "
        "VllmConfig(model_config=mc, parallel_config=ParallelConfig("
        "tensor_parallel_size=3, nnodes=3, distributed_executor_backend='mp'), "
        "load_config=LoadConfig())"
    )
    proc_fail = subprocess.run(
        [sys.executable, "-c", fail_code], capture_output=True, text=True, check=False
    )
    assert proc_fail.returncode != 0
    assert "must be divisible by tensor parallel size" in (proc_fail.stderr + proc_fail.stdout)

    # 2. With flex_tp hook installed, real VllmConfig succeeds and aligns MLP for FP8.
    pass_code = (
        "from vllm_spark_tp.flex_tp.vllm_hook import install; "
        "assert install(); assert install(); "
        "from vllm.config import LoadConfig, ModelConfig, ParallelConfig, VllmConfig; "
        f"mc = ModelConfig(model={str(tmp_path)!r}, tokenizer=None, dtype='bfloat16', "
        "skip_tokenizer_init=True, max_model_len=512); "
        "vc = VllmConfig(model_config=mc, parallel_config=ParallelConfig("
        "tensor_parallel_size=3, nnodes=3, distributed_executor_backend='mp'), "
        "load_config=LoadConfig()); "
        "hf = vc.model_config.hf_config; "
        "assert hf.num_attention_heads == 12, hf.num_attention_heads; "
        "assert hf.num_key_value_heads == 3, hf.num_key_value_heads; "
        f"align = 384 if {quantization!r} == 'fp8' else 3; "
        "assert hf.intermediate_size % align == 0, hf.intermediate_size; "
        "print('OK', hf.num_attention_heads, hf.num_key_value_heads, hf.intermediate_size)"
    )
    proc_pass = subprocess.run(
        [sys.executable, "-c", pass_code], capture_output=True, text=True, check=False
    )
    assert proc_pass.returncode == 0, proc_pass.stderr + proc_pass.stdout
    assert "OK 12 3 " in proc_pass.stdout


def test_vocab_parallel_embedding_lcm_padding_hook() -> None:
    seen: list[int] = []
    current_tp = [3]

    class FakeVocab:
        def __init__(
            self,
            num_embeddings: int,
            embedding_dim: int,
            params_dtype=None,
            org_num_embeddings=None,
            padding_size: int = 64,
            *,
            disable_tp: bool = False,
            parallel_group=None,
        ) -> None:
            seen.append(padding_size)

    assert wrap_vocab_parallel_embedding_cls(FakeVocab, tp_world_size_fn=lambda: current_tp[0])
    assert not wrap_vocab_parallel_embedding_cls(FakeVocab, tp_world_size_fn=lambda: current_tp[0])

    # Default keyword padding_size=64 @ TP=3 -> lcm(64, 3) = 192
    FakeVocab(151936, 4096)
    # Positional padding_size=64 (ParallelLMHead style) @ TP=3 -> 192
    FakeVocab(151936, 4096, None, None, 64)
    # disable_tp=True -> no bump
    FakeVocab(151936, 4096, disable_tp=True)
    # TP=2 -> lcm(64, 2) = 64
    current_tp[0] = 2
    FakeVocab(151936, 4096)

    assert seen == [192, 192, 64, 64]


def test_weight_loader_recovers_geom_from_current_vllm_config(monkeypatch) -> None:
    import sys
    import types

    geom = compute_flex_tp_geometry(
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=12288,
        tp_size=3,
        quant_block_size=128,
    )
    hf_cfg = types.SimpleNamespace(_spark_flex_tp_geom=geom)
    vllm_cfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(hf_config=hf_cfg, hf_text_config=hf_cfg)
    )
    fake_vllm_config = types.ModuleType("vllm.config")
    fake_vllm_config.get_current_vllm_config = lambda: vllm_cfg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.config", fake_vllm_config)

    got_shapes: list[tuple[int, ...]] = []

    class SpawnedQKV:
        def weight_loader_v2(self, param, w, shard_id=None):
            got_shapes.append(tuple(w.shape))

    class DummyMrg:
        pass

    class DummyRow:
        pass

    set_active_geometry(None)
    try:
        assert wrap_linear_weight_loaders(SpawnedQKV, DummyMrg, DummyRow)
        SpawnedQKV().weight_loader_v2(None, torch.zeros(1024, 16), "k")
        assert got_shapes == [(1152, 16)]
        assert get_active_geometry() is geom
    finally:
        set_active_geometry(None)
