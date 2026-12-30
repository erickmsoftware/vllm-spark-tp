"""CPU tests for the multi-node vLLM serving benchmark driver."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "bench_vllm_serve_e2e.py"


def _load_mod() -> Any:
    spec = importlib.util.spec_from_file_location("bench_vllm_serve_e2e", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _vllm_bench_fixture(
    *,
    mean_ttft_ms: float,
    mean_tpot_ms: float,
    mean_itl_ms: float,
    output_throughput: float,
    duration: float = 10.0,
    total_input_tokens: int = 2048,
    total_output_tokens: int = 512,
) -> dict[str, Any]:
    """Minimal `vllm bench serve --save-result` payload used only in unit tests."""
    return {
        "duration": duration,
        "completed": 8,
        "failed": 0,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "request_throughput": 0.8,
        "output_throughput": output_throughput,
        "total_token_throughput": (total_input_tokens + total_output_tokens) / duration,
        "mean_ttft_ms": mean_ttft_ms,
        "median_ttft_ms": mean_ttft_ms,
        "p99_ttft_ms": mean_ttft_ms * 1.2,
        "mean_tpot_ms": mean_tpot_ms,
        "median_tpot_ms": mean_tpot_ms,
        "p99_tpot_ms": mean_tpot_ms * 1.1,
        "mean_itl_ms": mean_itl_ms,
        "median_itl_ms": mean_itl_ms,
        "p99_itl_ms": mean_itl_ms * 1.1,
        "mean_e2el_ms": mean_ttft_ms + mean_tpot_ms * 127,
        "median_e2el_ms": mean_ttft_ms + mean_tpot_ms * 127,
        "p99_e2el_ms": (mean_ttft_ms + mean_tpot_ms * 127) * 1.1,
    }


def test_default_config_targets_quantized_multinode_serve() -> None:
    mod = _load_mod()
    cfg = mod.default_config()
    assert cfg["tp"] == 3
    assert cfg["quantization"] in {"fp8", "modelopt"}
    assert "70B" in cfg["model"] or "70b" in cfg["model"].lower() or "FP8" in cfg["model"]
    assert cfg["concurrency"][:3] == [1, 2, 4]
    assert any(c >= 8 for c in cfg["concurrency"])
    assert cfg["input_len"] > 0
    assert cfg["output_len"] > 0
    assert cfg["keep_flex_on_baseline"] is True


def test_load_config_file_and_cli_override(tmp_path: Path) -> None:
    mod = _load_mod()
    cfg_path = tmp_path / "serve.json"
    cfg_path.write_text(
        json.dumps(
            {
                "model": "local/tiny-fp8",
                "tp": 2,
                "nodes": ["n0", "n1"],
                "iface": "enp1s0f0np0",
                "input_len": 256,
                "output_len": 64,
                "concurrency": [1, 2, 4],
            }
        ),
        encoding="utf-8",
    )
    cfg = mod.resolve_config(
        [
            "--config",
            str(cfg_path),
            "--tp",
            "2",
            "--output-len",
            "32",
            "--concurrency",
            "1,2,4,8",
        ]
    )
    assert cfg["model"] == "local/tiny-fp8"
    assert cfg["nodes"] == ["n0", "n1"]
    assert cfg["iface"] == "enp1s0f0np0"
    assert cfg["input_len"] == 256
    assert cfg["output_len"] == 32
    assert cfg["concurrency"] == [1, 2, 4, 8]


def test_plugin_on_off_env_isolates_rdma_and_keeps_tuned_nccl() -> None:
    mod = _load_mod()
    cfg = mod.default_config()
    cfg["tp"] = 3
    cfg["iface"] = "enp1s0f0np0"
    cfg["hca"] = "rocep1s0f0,rocep1s0f1"
    on_env = mod.build_run_env(cfg, plugin_on=True)
    off_env = mod.build_run_env(cfg, plugin_on=False)

    assert on_env["VLLM_SPARK_TP_RDMA"] == "1"
    assert on_env["VLLM_SPARK_TP_FLEX"] == "1"
    assert off_env["VLLM_SPARK_TP_RDMA"] == "0"
    assert off_env["VLLM_SPARK_TP_FLEX"] == "1"
    for env in (on_env, off_env):
        assert env["NCCL_IB_HCA"] == "rocep1s0f0,rocep1s0f1"
        assert env["NCCL_SOCKET_IFNAME"] == "enp1s0f0np0"
        assert env["GLOO_SOCKET_IFNAME"] == "enp1s0f0np0"
        assert env["NCCL_IB_GID_INDEX"] == "3"
        assert env["NCCL_IB_SUBNET_AWARE_ROUTING"] == "1"
        assert env["NCCL_SWITCHLESS_BIDIRECTIONAL"] == "1"
        assert env["VLLM_SPARK_TP_RDMA_MAX_BYTES"] == "2097152"


def test_baseline_can_disable_flex_when_requested() -> None:
    mod = _load_mod()
    cfg = mod.default_config()
    cfg["keep_flex_on_baseline"] = False
    off_env = mod.build_run_env(cfg, plugin_on=False)
    assert off_env["VLLM_SPARK_TP_RDMA"] == "0"
    assert off_env["VLLM_SPARK_TP_FLEX"] == "0"


def test_serve_commands_use_vllm_mp_multinode_flags() -> None:
    mod = _load_mod()
    cfg = mod.default_config()
    cfg.update(
        {
            "model": "org/fp8-model",
            "tp": 3,
            "nodes": ["10.0.0.1", "10.0.0.2", "10.0.0.3"],
            "master_addr": "10.0.0.1",
            "port": 8000,
            "master_port": 29501,
            "quantization": "fp8",
        }
    )
    head = mod.build_serve_cmd(cfg, node_rank=0)
    worker = mod.build_serve_cmd(cfg, node_rank=2)
    assert head[:2] == ["vllm", "serve"]
    assert "org/fp8-model" in head
    assert "--tensor-parallel-size" in head and "3" in head
    assert "--nnodes" in head and "--node-rank" in head
    assert head[head.index("--node-rank") + 1] == "0"
    assert "--headless" not in head
    assert worker[worker.index("--node-rank") + 1] == "2"
    assert "--headless" in worker
    assert "--master-addr" in head and "10.0.0.1" in head
    assert "--quantization" in head and "fp8" in head
    assert "--distributed-executor-backend" in head
    assert head[head.index("--distributed-executor-backend") + 1] == "mp"


def test_bench_command_uses_vllm_bench_serve() -> None:
    mod = _load_mod()
    cfg = mod.default_config()
    cfg["model"] = "org/fp8-model"
    cfg["input_len"] = 512
    cfg["output_len"] = 128
    cfg["num_prompts"] = 16
    cmd = mod.build_bench_cmd(
        cfg,
        concurrency=4,
        result_dir=Path("/tmp/out"),
        result_filename="c4.json",
        base_url="http://127.0.0.1:8000",
    )
    assert cmd[:3] == ["vllm", "bench", "serve"]
    assert "--max-concurrency" in cmd and cmd[cmd.index("--max-concurrency") + 1] == "4"
    assert "--random-input-len" in cmd and "512" in cmd
    assert "--random-output-len" in cmd and "128" in cmd
    assert "--save-result" in cmd
    assert "--dataset-name" in cmd and "random" in cmd
    assert "--request-rate" in cmd and "inf" in cmd
    joined = " ".join(cmd)
    assert "ttft" in joined and "tpot" in joined and "itl" in joined


def test_extract_metrics_from_vllm_bench_json() -> None:
    mod = _load_mod()
    raw = _vllm_bench_fixture(
        mean_ttft_ms=100.0,
        mean_tpot_ms=20.0,
        mean_itl_ms=20.0,
        output_throughput=50.0,
        duration=8.0,
        total_input_tokens=4096,
        total_output_tokens=1024,
    )
    metrics = mod.extract_metrics(raw, concurrency=2)
    assert metrics["concurrency"] == 2
    assert metrics["ttft_ms_mean"] == 100.0
    assert metrics["tpot_ms_mean"] == 20.0
    assert metrics["itl_ms_mean"] == 20.0
    assert metrics["decode_tok_per_s_per_user"] == 50.0  # 1000 / 20 ms
    assert metrics["output_throughput_tok_per_s"] == 50.0
    assert metrics["prefill_throughput_tok_per_s"] == 4096 / 8.0
    assert metrics["completed"] == 8
    assert metrics["failed"] == 0


def test_compare_plugin_vs_nccl_speedups() -> None:
    mod = _load_mod()
    plugin = [
        mod.extract_metrics(
            _vllm_bench_fixture(
                mean_ttft_ms=80.0,
                mean_tpot_ms=10.0,
                mean_itl_ms=10.0,
                output_throughput=80.0,
            ),
            concurrency=1,
        )
    ]
    nccl = [
        mod.extract_metrics(
            _vllm_bench_fixture(
                mean_ttft_ms=100.0,
                mean_tpot_ms=20.0,
                mean_itl_ms=20.0,
                output_throughput=40.0,
            ),
            concurrency=1,
        )
    ]
    rows = mod.compare_runs(plugin, nccl)
    assert len(rows) == 1
    row = rows[0]
    assert row["concurrency"] == 1
    # Latency: NCCL / plugin. Throughput: plugin / NCCL.
    assert row["ttft_ms_mean"]["speedup"] == 1.25
    assert row["tpot_ms_mean"]["speedup"] == 2.0
    assert row["decode_tok_per_s_per_user"]["speedup"] == 2.0
    assert row["output_throughput_tok_per_s"]["speedup"] == 2.0
    assert row["itl_ms_mean"]["plugin"] == 10.0
    assert row["itl_ms_mean"]["nccl"] == 20.0


def test_dry_run_writes_plan_without_invented_serving_numbers(tmp_path: Path) -> None:
    out_dir = tmp_path / "dry"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dry-run",
            "--tp",
            "3",
            "--nodes",
            "node0,node1,node2",
            "--model",
            "org/fp8-model",
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    receipts = list(out_dir.glob("*.json"))
    assert receipts, proc.stdout
    payload = json.loads(receipts[0].read_text(encoding="utf-8"))
    assert payload["dry_run"] is True
    assert payload["mode"] == "vllm_serve_e2e_dry_run"
    assert "plugin_on" in payload["planned"]
    assert "plugin_off" in payload["planned"]
    blob = json.dumps(payload)
    assert "mean_ttft_ms" not in blob
    assert "output_throughput" not in blob
    assert payload["environment"]["model"] == "org/fp8-model"
    assert payload["environment"]["tp"] == 3
    # Dry-run must not claim measured speedups.
    assert "comparison" not in payload or payload.get("comparison") in (None, [], {})


def test_compare_only_from_saved_vllm_json(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugin"
    nccl_dir = tmp_path / "nccl"
    plugin_dir.mkdir()
    nccl_dir.mkdir()
    (plugin_dir / "c1.json").write_text(
        json.dumps(
            _vllm_bench_fixture(
                mean_ttft_ms=50.0,
                mean_tpot_ms=10.0,
                mean_itl_ms=10.0,
                output_throughput=90.0,
            )
        ),
        encoding="utf-8",
    )
    (nccl_dir / "c1.json").write_text(
        json.dumps(
            _vllm_bench_fixture(
                mean_ttft_ms=75.0,
                mean_tpot_ms=15.0,
                mean_itl_ms=15.0,
                output_throughput=60.0,
            )
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "cmp"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--compare-only",
            "--plugin-results",
            str(plugin_dir),
            "--nccl-results",
            str(nccl_dir),
            "--concurrency",
            "1",
            "--out-dir",
            str(out_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    summaries = list(out_dir.glob("*summary*.json"))
    assert summaries
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    assert summary["comparison"][0]["concurrency"] == 1
    assert summary["comparison"][0]["ttft_ms_mean"]["speedup"] == 1.5


def test_rejects_tp_node_mismatch() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dry-run",
            "--tp",
            "3",
            "--nodes",
            "only-one",
            "--out-dir",
            "/tmp/unused-serve-e2e",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )
    assert proc.returncode != 0
    assert "nodes" in (proc.stderr + proc.stdout).lower()


def test_http_ok_accepts_only_2xx(monkeypatch: Any) -> None:
    mod = _load_mod()

    class _Resp:
        def __init__(self, status: int) -> None:
            self.status = status

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *a, **kw: _Resp(200))
    assert mod._http_ok("http://127.0.0.1:8000/health") is True
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *a, **kw: _Resp(204))
    assert mod._http_ok("http://127.0.0.1:8000/health") is True
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *a, **kw: _Resp(404))
    assert mod._http_ok("http://127.0.0.1:8000/health") is False
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *a, **kw: _Resp(503))
    assert mod._http_ok("http://127.0.0.1:8000/health") is False


def test_hca_map_and_sanitized_receipts() -> None:
    mod = _load_mod()
    hca_map = "0:rocep1s0f0,rocep1s0f1;1:rocep1s0f1,rocep1s0f0;2:rocep1s0f0,rocep1s0f1"
    cfg = mod.resolve_config(
        [
            "--tp",
            "3",
            "--nodes",
            "secret-a,secret-b,secret-c",
            "--hca-map",
            hca_map,
        ]
    )
    env_on = mod.build_run_env(cfg, plugin_on=True)
    assert env_on["VLLM_SPARK_TP_HCA_MAP"] == hca_map

    sanitized = mod.collect_environment(cfg, env_on)
    assert sanitized["hostname"] == "rank-0"
    assert sanitized["nodes"] == ["rank-0", "rank-1", "rank-2"]
    assert "secret-a" not in json.dumps(sanitized)

    cfg_raw = mod.resolve_config(
        [
            "--tp",
            "3",
            "--nodes",
            "secret-a,secret-b,secret-c",
            "--keep-hostnames",
        ]
    )
    unsanitized = mod.collect_environment(cfg_raw, env_on)
    assert unsanitized["nodes"] == ["secret-a", "secret-b", "secret-c"]


def test_start_remote_uses_workdir_pythonpath_and_setsid(monkeypatch: Any, tmp_path: Path) -> None:
    mod = _load_mod()
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: object) -> None:
        calls.append(cmd)

    monkeypatch.setattr(mod.subprocess, "run", _fake_run)
    cfg = mod.default_config()
    cfg.update(
        {
            "tp": 2,
            "nodes": ["node0", "node1"],
            "master_addr": "node0",
            "workdir": "/remote/custom/vllm-spark-tp",
        }
    )
    env = mod.build_run_env(cfg, plugin_on=True)
    cluster = mod.ServeCluster(cfg, env, tmp_path / "logs")
    cluster._start_remote(node="node1", node_rank=1)
    assert len(calls) == 1
    remote_script = calls[0][-1]
    assert "setsid sh -c" in remote_script
    assert "PYTHONPATH=/remote/custom/vllm-spark-tp" in remote_script
    assert str(mod.ROOT) not in remote_script

    cluster.stop()
    assert len(calls) == 2
    stop_script = calls[1][-1]
    assert "kill -TERM --" in stop_script
    assert "kill -KILL --" in stop_script
