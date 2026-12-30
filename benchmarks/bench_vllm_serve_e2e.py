#!/usr/bin/env python3
"""End-to-end multi-node vLLM serving benchmark: spark-tp plugin vs stock NCCL.

Launches `vllm serve` across GB10 nodes with the UMA RDMA plugin enabled and
disabled, drives `vllm bench serve` at a concurrency sweep, and writes JSON
receipts plus a plugin-vs-NCCL comparison summary.

This script does not invent measurements. `--dry-run` only validates config and
prints the planned commands so CI can exercise the driver without GPUs.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vllm_spark_tp import __version__ as PLUGIN_VERSION  # noqa: E402
from vllm_spark_tp.uma_rdma.topology import build_recommended_env  # noqa: E402

DEFAULT_MODEL = "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic"
LATENCY_METRICS = (
    "ttft_ms_mean",
    "ttft_ms_median",
    "ttft_ms_p99",
    "tpot_ms_mean",
    "tpot_ms_median",
    "tpot_ms_p99",
    "itl_ms_mean",
    "itl_ms_median",
    "itl_ms_p99",
)
THROUGHPUT_METRICS = (
    "decode_tok_per_s_per_user",
    "output_throughput_tok_per_s",
    "prefill_throughput_tok_per_s",
    "total_token_throughput_tok_per_s",
    "request_throughput",
)
NCCL_ENV_KEYS = (
    "NCCL_IB_HCA",
    "NCCL_IB_GID_INDEX",
    "NCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
    "NCCL_IB_SUBNET_AWARE_ROUTING",
    "NCCL_SWITCHLESS_BIDIRECTIONAL",
    "NCCL_NET",
    "NCCL_DEBUG",
    "NCCL_ALGO",
)


def default_config() -> dict[str, Any]:
    """Return cluster-oriented defaults for a quantized multi-node serve run."""
    return {
        "model": DEFAULT_MODEL,
        "quantization": "fp8",
        "tp": 3,
        "nodes": [],
        "master_addr": "",
        "iface": "",
        "hca": "",
        "hca_map": "",
        "gid_index": 3,
        "sanitize_receipts": True,
        "port": 8000,
        "master_port": 29501,
        "host": "0.0.0.0",
        "input_len": 512,
        "output_len": 128,
        "concurrency": [1, 2, 4, 8, 16],
        "num_prompts": 32,
        "warmup_prompts": 4,
        "dtype": "auto",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.90,
        "trust_remote_code": True,
        "enforce_eager": False,
        "keep_flex_on_baseline": True,
        "ssh": True,
        "ssh_user": "",
        "ssh_opts": "-o BatchMode=yes -o StrictHostKeyChecking=accept-new",
        "workdir": str(ROOT),
        "vllm_bin": "vllm",
        "ready_timeout_s": 1800,
        "serve_extra_args": [],
        "max_num_seqs": 0,
        "seed": 0,
        "plugin_modes": ["off", "on"],
    }


def _parse_int_list(raw: str) -> list[int]:
    values = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a comma-separated list of integers")
    return values


def _parse_str_list(raw: str) -> list[str]:
    values = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a comma-separated list")
    return values


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _optional_version(module_name: str) -> str:
    try:
        mod = __import__(module_name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return "unavailable"


def _cuda_version() -> str:
    try:
        import torch

        return str(torch.version.cuda or "unavailable")
    except Exception:
        return "unavailable"


def collect_environment(cfg: Mapping[str, Any], run_env: Mapping[str, str]) -> dict[str, Any]:
    """Collect software, plugin, model, and NCCL metadata for a result receipt."""
    nccl_env = {key: run_env[key] for key in NCCL_ENV_KEYS if key in run_env}
    for key, value in os.environ.items():
        if key.startswith("NCCL_") and key not in nccl_env:
            nccl_env[key] = value
    plugin_env = {
        key: run_env[key]
        for key in (
            "VLLM_SPARK_TP_RDMA",
            "VLLM_SPARK_TP_FLEX",
            "VLLM_SPARK_TP_RDMA_MAX_BYTES",
            "VLLM_SPARK_TP_SINGLE_CTA_BYTES",
            "VLLM_SPARK_TP_HCA_MAP",
        )
        if key in run_env
    }
    sanitize = bool(cfg.get("sanitize_receipts", True))
    raw_nodes = list(cfg["nodes"])
    nodes = [f"rank-{i}" for i in range(len(raw_nodes))] if sanitize else raw_nodes
    hostname = "rank-0" if sanitize else socket.gethostname()
    return {
        "hostname": hostname,
        "plugin_version": PLUGIN_VERSION,
        "plugin_commit": _git_commit(),
        "vllm_version": _optional_version("vllm"),
        "torch_version": _optional_version("torch"),
        "cuda_version": _cuda_version(),
        "python": sys.version.split()[0],
        "model": cfg["model"],
        "quantization": cfg["quantization"],
        "tp": cfg["tp"],
        "nodes": nodes,
        "iface": cfg["iface"],
        "hca": cfg["hca"],
        "nccl_env": nccl_env,
        "plugin_env": plugin_env,
    }


def build_run_env(cfg: Mapping[str, Any], *, plugin_on: bool) -> dict[str, str]:
    """Build process env for plugin-on (UMA RDMA) or plugin-off (NCCL baseline)."""
    tp = int(cfg["tp"])
    hca_infos: list[dict[str, Any]] = []
    if cfg.get("hca"):
        for name in str(cfg["hca"]).lstrip("=^").split(","):
            hca = name.strip().split(":", 1)[0].strip()
            if hca:
                hca_infos.append(
                    {"name": hca, "active": True, "gid_index": int(cfg.get("gid_index") or 3)}
                )
    env = build_recommended_env(tp_size=tp, hca_infos=hca_infos)
    env["VLLM_SPARK_TP_RDMA"] = "1" if plugin_on else "0"
    if plugin_on or cfg.get("keep_flex_on_baseline", True):
        env["VLLM_SPARK_TP_FLEX"] = "1"
    else:
        env["VLLM_SPARK_TP_FLEX"] = "0"
    env["NCCL_IB_GID_INDEX"] = str(cfg.get("gid_index") or env.get("NCCL_IB_GID_INDEX") or 3)
    if cfg.get("hca"):
        env["NCCL_IB_HCA"] = str(cfg["hca"])
    if cfg.get("hca_map"):
        env["VLLM_SPARK_TP_HCA_MAP"] = str(cfg["hca_map"])
    if cfg.get("iface"):
        env["NCCL_SOCKET_IFNAME"] = str(cfg["iface"])
        env["GLOO_SOCKET_IFNAME"] = str(cfg["iface"])
        env["TP_SOCKET_IFNAME"] = str(cfg["iface"])
    env["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    return env


def _master_addr(cfg: Mapping[str, Any]) -> str:
    if cfg.get("master_addr"):
        return str(cfg["master_addr"])
    nodes = list(cfg.get("nodes") or [])
    if nodes:
        return str(nodes[0])
    return "127.0.0.1"


def build_serve_cmd(cfg: Mapping[str, Any], *, node_rank: int) -> list[str]:
    """Return the `vllm serve` argv for one node in an mp multi-node TP group."""
    tp = int(cfg["tp"])
    cmd = [
        str(cfg.get("vllm_bin") or "vllm"),
        "serve",
        str(cfg["model"]),
        "--tensor-parallel-size",
        str(tp),
        "--pipeline-parallel-size",
        "1",
        "--distributed-executor-backend",
        "mp",
        "--nnodes",
        str(tp),
        "--node-rank",
        str(node_rank),
        "--master-addr",
        _master_addr(cfg),
        "--master-port",
        str(cfg["master_port"]),
        "--max-model-len",
        str(cfg["max_model_len"]),
        "--gpu-memory-utilization",
        str(cfg["gpu_memory_utilization"]),
    ]
    if node_rank == 0:
        cmd.extend(["--host", str(cfg["host"]), "--port", str(cfg["port"])])
    else:
        cmd.append("--headless")
    quant = str(cfg.get("quantization") or "").strip().lower()
    if quant and quant not in {"none", "auto"}:
        cmd.extend(["--quantization", quant])
    dtype = str(cfg.get("dtype") or "auto")
    if dtype and dtype != "auto":
        cmd.extend(["--dtype", dtype])
    if cfg.get("trust_remote_code"):
        cmd.append("--trust-remote-code")
    if cfg.get("enforce_eager"):
        cmd.append("--enforce-eager")
    max_num_seqs = int(cfg.get("max_num_seqs") or 0)
    if max_num_seqs > 0:
        cmd.extend(["--max-num-seqs", str(max_num_seqs)])
    extra = cfg.get("serve_extra_args") or []
    cmd.extend(str(x) for x in extra)
    return cmd


def build_bench_cmd(
    cfg: Mapping[str, Any],
    *,
    concurrency: int,
    result_dir: Path,
    result_filename: str,
    base_url: str,
    num_prompts: int | None = None,
) -> list[str]:
    """Return the `vllm bench serve` argv for one concurrency level."""
    prompts = int(num_prompts if num_prompts is not None else cfg["num_prompts"])
    prompts = max(prompts, concurrency)
    return [
        str(cfg.get("vllm_bin") or "vllm"),
        "bench",
        "serve",
        "--backend",
        "openai",
        "--base-url",
        base_url,
        "--endpoint",
        "/v1/completions",
        "--model",
        str(cfg["model"]),
        "--dataset-name",
        "random",
        "--random-input-len",
        str(cfg["input_len"]),
        "--random-output-len",
        str(cfg["output_len"]),
        "--num-prompts",
        str(prompts),
        "--max-concurrency",
        str(concurrency),
        "--request-rate",
        "inf",
        "--ignore-eos",
        "--seed",
        str(cfg.get("seed") or 0),
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,99",
        "--save-result",
        "--result-dir",
        str(result_dir),
        "--result-filename",
        result_filename,
    ]


def _as_float(raw: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        if key in raw and raw[key] is not None:
            return float(raw[key])
    return default


def _as_int(raw: Mapping[str, Any], *keys: str, default: int = 0) -> int:
    for key in keys:
        if key in raw and raw[key] is not None:
            return int(raw[key])
    return default


def extract_metrics(raw: Mapping[str, Any], *, concurrency: int) -> dict[str, Any]:
    """Normalize a `vllm bench serve --save-result` JSON object."""
    payload: Mapping[str, Any] = raw
    nested = raw.get("metrics")
    if isinstance(nested, dict):
        payload = {**raw, **nested}

    duration = _as_float(payload, "duration")
    total_input = _as_int(payload, "total_input_tokens", "total_input")
    total_output = _as_int(payload, "total_output_tokens", "total_output")
    tpot_mean = _as_float(payload, "mean_tpot_ms")
    decode_per_user = round(1000.0 / tpot_mean, 4) if tpot_mean > 0 else 0.0
    prefill = round(total_input / duration, 4) if duration > 0 else 0.0
    completed = _as_int(payload, "completed")
    ttft_mean = _as_float(payload, "mean_ttft_ms")
    prefill_from_ttft = 0.0
    if completed > 0 and ttft_mean > 0:
        prefill_from_ttft = round((total_input / completed) / (ttft_mean / 1000.0), 4)

    return {
        "concurrency": concurrency,
        "completed": completed,
        "failed": _as_int(payload, "failed"),
        "duration_s": duration,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "ttft_ms_mean": ttft_mean,
        "ttft_ms_median": _as_float(payload, "median_ttft_ms"),
        "ttft_ms_p99": _as_float(payload, "p99_ttft_ms"),
        "tpot_ms_mean": tpot_mean,
        "tpot_ms_median": _as_float(payload, "median_tpot_ms"),
        "tpot_ms_p99": _as_float(payload, "p99_tpot_ms"),
        "itl_ms_mean": _as_float(payload, "mean_itl_ms"),
        "itl_ms_median": _as_float(payload, "median_itl_ms"),
        "itl_ms_p99": _as_float(payload, "p99_itl_ms"),
        "e2el_ms_mean": _as_float(payload, "mean_e2el_ms"),
        "decode_tok_per_s_per_user": decode_per_user,
        "output_throughput_tok_per_s": _as_float(payload, "output_throughput"),
        "prefill_throughput_tok_per_s": prefill,
        "prefill_throughput_from_ttft_tok_per_s": prefill_from_ttft,
        "total_token_throughput_tok_per_s": _as_float(payload, "total_token_throughput"),
        "request_throughput": _as_float(payload, "request_throughput"),
    }


def _speedup(*, plugin: float, nccl: float, latency: bool) -> float:
    if latency:
        if plugin <= 0:
            return 0.0
        return round(nccl / plugin, 3)
    if nccl <= 0:
        return 0.0
    return round(plugin / nccl, 3)


def compare_runs(
    plugin_runs: Sequence[Mapping[str, Any]],
    nccl_runs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Compare plugin vs NCCL metrics at matching concurrency levels.

    Latency speedup is NCCL/plugin (higher is better for the plugin).
    Throughput speedup is plugin/NCCL.
    """
    nccl_by_c = {int(row["concurrency"]): row for row in nccl_runs}
    rows: list[dict[str, Any]] = []
    metric_names = list(LATENCY_METRICS) + list(THROUGHPUT_METRICS)
    for plugin in plugin_runs:
        conc = int(plugin["concurrency"])
        nccl = nccl_by_c.get(conc)
        if nccl is None:
            continue
        row: dict[str, Any] = {"concurrency": conc}
        for name in metric_names:
            p_val = float(plugin.get(name) or 0.0)
            n_val = float(nccl.get(name) or 0.0)
            row[name] = {
                "plugin": p_val,
                "nccl": n_val,
                "speedup": _speedup(plugin=p_val, nccl=n_val, latency=name in LATENCY_METRICS),
            }
        rows.append(row)
    return rows


def format_comparison_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render a compact plugin-vs-NCCL table for the terminal."""
    headers = (
        f"{'conc':>4}  {'TTFT spd':>8}  {'TPOT spd':>8}  {'ITL spd':>8}  "
        f"{'dec/user':>8}  {'out tok/s':>9}  {'prefill':>8}"
    )
    lines = [
        "plugin vs NCCL speedup (>1 means plugin is better)",
        headers,
        "-" * len(headers),
    ]
    for row in rows:
        lines.append(
            f"{int(row['concurrency']):4d}  "
            f"{row['ttft_ms_mean']['speedup']:8.3f}  "
            f"{row['tpot_ms_mean']['speedup']:8.3f}  "
            f"{row['itl_ms_mean']['speedup']:8.3f}  "
            f"{row['decode_tok_per_s_per_user']['speedup']:8.3f}  "
            f"{row['output_throughput_tok_per_s']['speedup']:9.3f}  "
            f"{row['prefill_throughput_tok_per_s']['speedup']:8.3f}"
        )
    return "\n".join(lines)


def _shell_join(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def _export_lines(env: Mapping[str, str]) -> str:
    return "\n".join(f"export {key}={shlex.quote(value)}" for key, value in sorted(env.items()))


def planned_commands(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Build the per-mode launch and bench command plan without executing it."""
    plan: dict[str, Any] = {}
    for mode, plugin_on in (("plugin_off", False), ("plugin_on", True)):
        env = build_run_env(cfg, plugin_on=plugin_on)
        serves = []
        for rank, node in enumerate(cfg["nodes"]):
            serves.append(
                {
                    "node": node,
                    "node_rank": rank,
                    "headless": rank != 0,
                    "command": build_serve_cmd(cfg, node_rank=rank),
                }
            )
        benches = []
        base_url = f"http://127.0.0.1:{cfg['port']}"
        for conc in cfg["concurrency"]:
            benches.append(
                {
                    "concurrency": conc,
                    "command": build_bench_cmd(
                        cfg,
                        concurrency=int(conc),
                        result_dir=Path("results"),
                        result_filename=f"{mode}_c{conc}.json",
                        base_url=base_url,
                    ),
                }
            )
        plan[mode] = {"env": env, "serve": serves, "bench": benches}
    return plan


def _placeholder_nodes(tp: int) -> list[str]:
    return [f"node{i}" for i in range(tp)]


def validate_config(cfg: Mapping[str, Any], *, dry_run: bool) -> None:
    tp = int(cfg["tp"])
    if tp not in (2, 3, 4):
        raise ValueError(f"tp must be 2, 3, or 4 (plugin RDMA world sizes), got {tp}")
    nodes = list(cfg.get("nodes") or [])
    if nodes and len(nodes) != tp:
        raise ValueError(f"need exactly {tp} nodes for TP={tp}, got {len(nodes)}: {nodes}")
    if not dry_run and not nodes:
        raise ValueError("live runs require --nodes with one hostname/IP per TP rank")
    conc = list(cfg.get("concurrency") or [])
    if not conc or any(int(c) < 1 for c in conc):
        raise ValueError("concurrency must be a non-empty list of integers >= 1")
    if int(cfg["input_len"]) < 1 or int(cfg["output_len"]) < 1:
        raise ValueError("input_len and output_len must be >= 1")


def load_config_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"config file {path} must contain a JSON object")
    return data


def merge_config(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if value is None:
            continue
        merged[key] = value
    return merged


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python benchmarks/bench_vllm_serve_e2e.py --dry-run --tp 3 "
            "--nodes node0,node1,node2\n"
            "  python benchmarks/bench_vllm_serve_e2e.py --config "
            "benchmarks/serve_e2e.example.json --launch-mode ssh\n"
        ),
    )
    parser.add_argument("--config", type=Path, default=None, help="JSON config file.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--quantization", default=None, help="fp8, modelopt, none, or empty.")
    parser.add_argument("--tp", type=int, default=None, help="Tensor parallel size (2, 3, or 4).")
    parser.add_argument(
        "--nodes", default=None, help="Comma-separated hostnames/IPs, rank 0 first."
    )
    parser.add_argument("--master-addr", default=None)
    parser.add_argument("--iface", default=None, help="Socket netdev, e.g. enp1s0f0np0.")
    parser.add_argument("--hca", default=None, help="NCCL_IB_HCA list, e.g. rocep1s0f0,rocep1s0f1.")
    parser.add_argument(
        "--hca-map",
        default=None,
        help=(
            "Explicit VLLM_SPARK_TP_HCA_MAP for switchless triangles "
            "(e.g. '0:hcaA,hcaB;1:hcaC,hcaD;2:hcaE,hcaF')."
        ),
    )
    parser.add_argument("--gid-index", type=int, default=None)
    parser.add_argument(
        "--keep-hostnames",
        action="store_true",
        help="Write raw hostnames/nodes into receipts instead of sanitized rank-0..N labels.",
    )
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--master-port", type=int, default=None)
    parser.add_argument("--input-len", type=int, default=None)
    parser.add_argument("--output-len", type=int, default=None)
    parser.add_argument("--concurrency", default=None, help="Comma-separated, e.g. 1,2,4,8,16.")
    parser.add_argument("--num-prompts", type=int, default=None)
    parser.add_argument("--warmup-prompts", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--disable-flex-on-baseline", action="store_true")
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--vllm-bin", default=None)
    parser.add_argument("--ssh-user", default=None)
    parser.add_argument("--ssh-opts", default=None)
    parser.add_argument("--ready-timeout-s", type=int, default=None)
    parser.add_argument(
        "--launch-mode",
        choices=("ssh", "manual"),
        default="ssh",
        help="ssh: start workers over SSH. manual: print worker commands and wait for /health.",
    )
    parser.add_argument(
        "--plugin",
        choices=("both", "on", "off"),
        default="both",
        help="Which serving configs to run (default: both).",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and write a plan JSON. Does not launch vLLM or record timings.",
    )
    parser.add_argument(
        "--print-plan", action="store_true", help="Print planned commands and exit."
    )
    parser.add_argument(
        "--role",
        choices=("driver", "worker", "head"),
        default="driver",
        help="driver: orchestrate the full comparison. worker/head: start one serve process.",
    )
    parser.add_argument("--node-rank", type=int, default=None)
    parser.add_argument(
        "--plugin-on",
        action="store_true",
        help="With --role worker/head, enable the RDMA plugin (default for those roles: off).",
    )
    parser.add_argument("--bench-only", action="store_true", help="Skip launch; bench a live URL.")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--plugin-results", type=Path, default=None)
    parser.add_argument("--nccl-results", type=Path, default=None)
    parser.add_argument(
        "--serve-extra-args",
        default=None,
        help="Extra args appended to vllm serve, shell-split.",
    )
    return parser


def resolve_config(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Parse CLI flags and optional JSON config into a complete run config."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = default_config()
    if args.config is not None:
        cfg = merge_config(cfg, load_config_file(args.config))

    overlay: dict[str, Any] = {
        "model": args.model,
        "quantization": args.quantization,
        "tp": args.tp,
        "master_addr": args.master_addr,
        "iface": args.iface,
        "hca": args.hca,
        "hca_map": args.hca_map,
        "gid_index": args.gid_index,
        "port": args.port,
        "master_port": args.master_port,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "num_prompts": args.num_prompts,
        "warmup_prompts": args.warmup_prompts,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "dtype": args.dtype,
        "workdir": args.workdir,
        "vllm_bin": args.vllm_bin,
        "ssh_user": args.ssh_user,
        "ssh_opts": args.ssh_opts,
        "ready_timeout_s": args.ready_timeout_s,
    }
    if args.nodes is not None:
        overlay["nodes"] = _parse_str_list(args.nodes)
    if args.concurrency is not None:
        overlay["concurrency"] = _parse_int_list(args.concurrency)
    if args.enforce_eager:
        overlay["enforce_eager"] = True
    if args.disable_flex_on_baseline:
        overlay["keep_flex_on_baseline"] = False
    if args.keep_hostnames:
        overlay["sanitize_receipts"] = False
    if args.serve_extra_args:
        overlay["serve_extra_args"] = shlex.split(args.serve_extra_args)
    if args.plugin == "on":
        overlay["plugin_modes"] = ["on"]
    elif args.plugin == "off":
        overlay["plugin_modes"] = ["off"]
    cfg = merge_config(cfg, overlay)
    cfg["_args"] = args
    return cfg


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def run_dry_run(cfg: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    plan = planned_commands(cfg)
    env_preview = build_run_env(cfg, plugin_on=True)
    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "mode": "vllm_serve_e2e_dry_run",
        "dry_run": True,
        "note": (
            "No serving measurements were taken. This receipt only records the "
            "planned plugin-on / NCCL-baseline commands and environment."
        ),
        "environment": collect_environment(cfg, env_preview),
        "workload": {
            "input_len": cfg["input_len"],
            "output_len": cfg["output_len"],
            "concurrency": list(cfg["concurrency"]),
            "num_prompts": cfg["num_prompts"],
            "warmup_prompts": cfg["warmup_prompts"],
        },
        "planned": plan,
    }
    out_path = out_dir / f"serve_e2e_tp{cfg['tp']}_dry_run.json"
    _write_json(out_path, payload)
    print(f"Wrote dry-run plan to {out_path}")
    _print_plan(cfg, plan)
    return payload


def _print_plan(cfg: Mapping[str, Any], plan: Mapping[str, Any]) -> None:
    print("")
    print(f"Model: {cfg['model']}  TP={cfg['tp']}  nodes={cfg['nodes']}")
    print(
        f"Workload: input={cfg['input_len']} output={cfg['output_len']} conc={cfg['concurrency']}"
    )
    for mode in ("plugin_off", "plugin_on"):
        block = plan[mode]
        print("")
        print(f"=== {mode} ===")
        print(_export_lines(block["env"]))
        for serve in block["serve"]:
            role = "head" if serve["node_rank"] == 0 else "worker"
            print(f"# {role} rank {serve['node_rank']} on {serve['node']}")
            print(_shell_join(serve["command"]))
        print("# load test on the head node, after /health is ready:")
        for bench in block["bench"]:
            print(_shell_join(bench["command"]))


def _local_identities() -> set[str]:
    ids = {"127.0.0.1", "localhost", socket.gethostname(), socket.getfqdn()}
    with contextlib.suppress(OSError):
        ids.add(socket.gethostbyname(socket.gethostname()))
    with contextlib.suppress(OSError):
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None):
            ids.add(info[4][0])
    return {item for item in ids if item}


def _is_local_node(node: str) -> bool:
    return node in _local_identities()


def _ssh_target(cfg: Mapping[str, Any], node: str) -> str:
    user = str(cfg.get("ssh_user") or "").strip()
    return f"{user}@{node}" if user else node


def _merged_env(run_env: Mapping[str, str]) -> dict[str, str]:
    merged = dict(os.environ)
    merged.update(run_env)
    pythonpath = merged.get("PYTHONPATH", "")
    root = str(ROOT)
    merged["PYTHONPATH"] = root if not pythonpath else f"{root}:{pythonpath}"
    return merged


def _http_ok(url: str, timeout_s: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, TimeoutError, ValueError):
        return False


def wait_for_health(base_url: str, timeout_s: int) -> None:
    deadline = time.time() + timeout_s
    health = base_url.rstrip("/") + "/health"
    models = base_url.rstrip("/") + "/v1/models"
    while time.time() < deadline:
        if _http_ok(health) or _http_ok(models):
            return
        time.sleep(2)
    raise TimeoutError(f"vLLM did not become ready at {base_url} within {timeout_s}s")


class ServeCluster:
    """Start and stop one multi-node vLLM serve group."""

    def __init__(self, cfg: Mapping[str, Any], run_env: Mapping[str, str], log_dir: Path) -> None:
        self.cfg = cfg
        self.run_env = dict(run_env)
        self.log_dir = log_dir
        self.procs: list[subprocess.Popen[str]] = []
        self.remote_pidfiles: list[tuple[str, str]] = []

    def start(self, *, launch_mode: str) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        nodes = list(self.cfg["nodes"])
        if launch_mode == "manual":
            print("Start these worker commands on each worker node, then continue.")
            env_txt = _export_lines(self.run_env)
            plugin_on = self.run_env.get("VLLM_SPARK_TP_RDMA") == "1"
            for rank, node in enumerate(nodes):
                if rank == 0:
                    continue
                print(f"\n# On {node} (rank {rank}):")
                print(env_txt)
                print(_shell_join(build_serve_cmd(self.cfg, node_rank=rank)))
                helper = [
                    sys.executable,
                    str(ROOT / "benchmarks" / "bench_vllm_serve_e2e.py"),
                    "--role",
                    "worker",
                    "--node-rank",
                    str(rank),
                    "--tp",
                    str(self.cfg["tp"]),
                    "--nodes",
                    ",".join(str(n) for n in nodes),
                    "--master-addr",
                    _master_addr(self.cfg),
                    "--master-port",
                    str(self.cfg["master_port"]),
                    "--model",
                    str(self.cfg["model"]),
                    "--quantization",
                    str(self.cfg.get("quantization") or "none"),
                    "--max-model-len",
                    str(self.cfg["max_model_len"]),
                    "--gpu-memory-utilization",
                    str(self.cfg["gpu_memory_utilization"]),
                ]
                if plugin_on:
                    helper.append("--plugin-on")
                if self.cfg.get("iface"):
                    helper.extend(["--iface", str(self.cfg["iface"])])
                if self.cfg.get("hca"):
                    helper.extend(["--hca", str(self.cfg["hca"])])
                if self.cfg.get("hca_map"):
                    helper.extend(["--hca-map", str(self.cfg["hca_map"])])
                if self.cfg.get("enforce_eager"):
                    helper.append("--enforce-eager")
                print("# or:")
                print(_shell_join(helper))
            if sys.stdin.isatty():
                input("Press Enter after every worker is starting... ")
            self._start_local(node_rank=0)
            return

        # Start workers first so the head can rendezvous.
        for rank, node in enumerate(nodes):
            if rank == 0:
                continue
            if _is_local_node(node):
                self._start_local(node_rank=rank)
            else:
                self._start_remote(node=node, node_rank=rank)
        self._start_local(node_rank=0)

    def _start_local(self, *, node_rank: int) -> None:
        cmd = build_serve_cmd(self.cfg, node_rank=node_rank)
        log_path = self.log_dir / f"serve_rank{node_rank}.log"
        log_f = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.cfg.get("workdir") or ROOT),
            env=_merged_env(self.run_env),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        proc._spark_log = log_f  # type: ignore[attr-defined]
        self.procs.append(proc)
        print(f"Started local rank {node_rank}: pid={proc.pid} log={log_path}")

    def _start_remote(self, *, node: str, node_rank: int) -> None:
        cmd = build_serve_cmd(self.cfg, node_rank=node_rank)
        workdir = str(self.cfg.get("workdir") or ROOT)
        pidfile = f"/tmp/vllm-spark-tp-e2e-rank{node_rank}.pid"
        logfile = f"/tmp/vllm-spark-tp-e2e-rank{node_rank}.log"
        exports = " ".join(
            f"{key}={shlex.quote(value)}" for key, value in sorted(self.run_env.items())
        )
        inner = (
            f"cd {shlex.quote(workdir)} && "
            f"export {exports} && "
            f"export PYTHONPATH={shlex.quote(workdir)}${{PYTHONPATH:+:$PYTHONPATH}} && "
            f"exec {_shell_join(cmd)}"
        )
        remote = (
            f"setsid sh -c {shlex.quote(inner)} > {shlex.quote(logfile)} 2>&1 < /dev/null & "
            f"echo $! > {shlex.quote(pidfile)}"
        )
        ssh_opts = shlex.split(str(self.cfg.get("ssh_opts") or ""))
        ssh_cmd = ["ssh", *ssh_opts, _ssh_target(self.cfg, node), remote]
        print(f"Starting remote rank {node_rank} on {node}")
        subprocess.run(ssh_cmd, check=True)
        self.remote_pidfiles.append((node, pidfile))

    def stop(self) -> None:
        for proc in self.procs:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    proc.terminate()
        deadline = time.time() + 30
        for proc in self.procs:
            remaining = max(0.1, deadline - time.time())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    proc.kill()
            log_f = getattr(proc, "_spark_log", None)
            if log_f is not None:
                log_f.close()
        self.procs.clear()

        ssh_opts = shlex.split(str(self.cfg.get("ssh_opts") or ""))
        for node, pidfile in self.remote_pidfiles:
            remote = (
                f"if [ -f {shlex.quote(pidfile)} ]; then "
                f"pgid=$(cat {shlex.quote(pidfile)}); "
                f'kill -TERM -- "-$pgid" 2>/dev/null || kill -TERM "$pgid" 2>/dev/null || true; '
                f"sleep 2; "
                f'kill -KILL -- "-$pgid" 2>/dev/null || kill -KILL "$pgid" 2>/dev/null || true; '
                f"rm -f {shlex.quote(pidfile)}; fi"
            )
            subprocess.run(
                ["ssh", *ssh_opts, _ssh_target(self.cfg, node), remote],
                check=False,
            )
        self.remote_pidfiles.clear()
        # Give the API port a moment to close before the next config starts.
        time.sleep(2)


def _load_result_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    return data


def _find_bench_json(result_dir: Path, filename: str) -> Path:
    direct = result_dir / filename
    if direct.exists():
        return direct
    matches = sorted(result_dir.glob("*.json"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"benchmark result {filename} not found in {result_dir}")


def run_bench_sweep(
    cfg: Mapping[str, Any],
    *,
    base_url: str,
    result_dir: Path,
    label: str,
) -> list[dict[str, Any]]:
    result_dir.mkdir(parents=True, exist_ok=True)
    warmup = int(cfg.get("warmup_prompts") or 0)
    if warmup > 0:
        warm_name = f"{label}_warmup.json"
        warm_cmd = build_bench_cmd(
            cfg,
            concurrency=1,
            result_dir=result_dir,
            result_filename=warm_name,
            base_url=base_url,
            num_prompts=warmup,
        )
        print("Warmup:", _shell_join(warm_cmd))
        subprocess.run(warm_cmd, check=True, env=_merged_env({}))

    rows: list[dict[str, Any]] = []
    for conc in cfg["concurrency"]:
        filename = f"{label}_c{int(conc)}.json"
        cmd = build_bench_cmd(
            cfg,
            concurrency=int(conc),
            result_dir=result_dir,
            result_filename=filename,
            base_url=base_url,
        )
        print(f"Benchmark concurrency={conc}:", _shell_join(cmd))
        subprocess.run(cmd, check=True, env=_merged_env({}))
        raw = _load_result_json(_find_bench_json(result_dir, filename))
        metrics = extract_metrics(raw, concurrency=int(conc))
        metrics["raw_result_file"] = filename
        rows.append(metrics)
        print(
            f"  conc={conc} ttft_ms={metrics['ttft_ms_mean']:.2f} "
            f"tpot_ms={metrics['tpot_ms_mean']:.2f} "
            f"out_tok/s={metrics['output_throughput_tok_per_s']:.2f}"
        )
    return rows


def _concurrency_from_name(path: Path) -> int | None:
    stem = path.stem
    if "_c" in stem:
        tail = stem.rsplit("_c", 1)[-1]
        if tail.isdigit():
            return int(tail)
    if stem.startswith("c") and stem[1:].isdigit():
        return int(stem[1:])
    return None


def load_metrics_dir(path: Path, concurrency: Sequence[int] | None = None) -> list[dict[str, Any]]:
    if path.is_file():
        raw = _load_result_json(path)
        conc = int(concurrency[0]) if concurrency else 1
        return [extract_metrics(raw, concurrency=conc)]
    rows: list[dict[str, Any]] = []
    files = sorted(path.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no JSON results in {path}")
    wanted = set(int(c) for c in concurrency) if concurrency else None
    for file in files:
        conc = _concurrency_from_name(file)
        raw = _load_result_json(file)
        if conc is None:
            conc = _as_int(raw, "max_concurrency", "concurrency", default=0)
        if conc <= 0:
            continue
        if wanted is not None and conc not in wanted:
            continue
        rows.append(extract_metrics(raw, concurrency=conc))
    rows.sort(key=lambda row: int(row["concurrency"]))
    if not rows:
        raise ValueError(f"could not parse concurrency results from {path}")
    return rows


def write_run_receipts(
    *,
    out_dir: Path,
    cfg: Mapping[str, Any],
    plugin_runs: list[dict[str, Any]] | None,
    nccl_runs: list[dict[str, Any]] | None,
    env_on: Mapping[str, str],
    env_off: Mapping[str, str],
    dry_run: bool = False,
) -> tuple[Path, Path]:
    comparison = compare_runs(plugin_runs or [], nccl_runs or [])
    stamp = _stamp()
    tp = cfg["tp"]
    full = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "mode": "vllm_serve_e2e",
        "dry_run": dry_run,
        "environment": collect_environment(cfg, env_on if plugin_runs else env_off),
        "environment_plugin_on": collect_environment(cfg, env_on),
        "environment_plugin_off": collect_environment(cfg, env_off),
        "workload": {
            "input_len": cfg["input_len"],
            "output_len": cfg["output_len"],
            "concurrency": list(cfg["concurrency"]),
            "num_prompts": cfg["num_prompts"],
            "warmup_prompts": cfg["warmup_prompts"],
            "dataset": "random",
            "request_rate": "inf",
        },
        "plugin_on": {"label": "plugin", "rdma": True, "runs": plugin_runs or []},
        "plugin_off": {"label": "nccl", "rdma": False, "runs": nccl_runs or []},
        "comparison": comparison,
        "speedup_definition": {
            "latency": "nccl / plugin (TTFT, TPOT, ITL); >1 means plugin is faster",
            "throughput": "plugin / nccl; >1 means plugin is faster",
        },
    }
    summary = {
        "timestamp_utc": full["timestamp_utc"],
        "mode": "vllm_serve_e2e_summary",
        "model": cfg["model"],
        "tp": tp,
        "nodes": full["environment"]["nodes"],
        "plugin_version": PLUGIN_VERSION,
        "plugin_commit": _git_commit(),
        "vllm_version": full["environment"]["vllm_version"],
        "comparison": comparison,
        "speedup_definition": full["speedup_definition"],
    }
    full_path = out_dir / f"serve_e2e_tp{tp}_{stamp}.json"
    summary_path = out_dir / f"serve_e2e_tp{tp}_{stamp}_summary.json"
    _write_json(full_path, full)
    _write_json(summary_path, summary)
    print(f"Wrote {full_path}")
    print(f"Wrote {summary_path}")
    if comparison:
        print("")
        print(format_comparison_table(comparison))
    return full_path, summary_path


def run_compare_only(cfg: Mapping[str, Any], args: argparse.Namespace, out_dir: Path) -> int:
    if args.plugin_results is None or args.nccl_results is None:
        raise ValueError("--compare-only requires --plugin-results and --nccl-results")
    plugin_runs = load_metrics_dir(args.plugin_results, cfg.get("concurrency"))
    nccl_runs = load_metrics_dir(args.nccl_results, cfg.get("concurrency"))
    env_on = build_run_env(cfg, plugin_on=True)
    env_off = build_run_env(cfg, plugin_on=False)
    write_run_receipts(
        out_dir=out_dir,
        cfg=cfg,
        plugin_runs=plugin_runs,
        nccl_runs=nccl_runs,
        env_on=env_on,
        env_off=env_off,
    )
    return 0


def run_role_serve(cfg: Mapping[str, Any], args: argparse.Namespace) -> int:
    if args.node_rank is None:
        raise ValueError("--role worker/head requires --node-rank")
    plugin_on = bool(args.plugin_on)
    env = build_run_env(cfg, plugin_on=plugin_on)
    cmd = build_serve_cmd(cfg, node_rank=int(args.node_rank))
    print(_export_lines(env))
    print(_shell_join(cmd))
    os.execvpe(cmd[0], cmd, _merged_env(env))
    return 0


def run_live(cfg: Mapping[str, Any], args: argparse.Namespace, out_dir: Path) -> int:
    try:
        import vllm  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "vLLM is not importable in this environment. Install vLLM on every node first."
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    log_root = out_dir / "logs"
    base_url = args.base_url or f"http://127.0.0.1:{cfg['port']}"
    plugin_runs: list[dict[str, Any]] | None = None
    nccl_runs: list[dict[str, Any]] | None = None
    env_on = build_run_env(cfg, plugin_on=True)
    env_off = build_run_env(cfg, plugin_on=False)

    modes = list(cfg.get("plugin_modes") or ["off", "on"])
    for mode in modes:
        plugin_on = mode == "on"
        label = "plugin_on" if plugin_on else "plugin_off"
        run_env = env_on if plugin_on else env_off
        print("")
        print(f"===== starting {label} =====")
        cluster: ServeCluster | None = None
        try:
            if not args.bench_only:
                cluster = ServeCluster(cfg, run_env, log_root / label)
                cluster.start(launch_mode=args.launch_mode)
                wait_for_health(base_url, int(cfg["ready_timeout_s"]))
            rows = run_bench_sweep(
                cfg,
                base_url=base_url,
                result_dir=out_dir / "raw" / label,
                label=label,
            )
            if plugin_on:
                plugin_runs = rows
            else:
                nccl_runs = rows
        finally:
            if cluster is not None:
                cluster.stop()

    write_run_receipts(
        out_dir=out_dir,
        cfg=cfg,
        plugin_runs=plugin_runs,
        nccl_runs=nccl_runs,
        env_on=env_on,
        env_off=env_off,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    cfg = resolve_config(argv)
    args: argparse.Namespace = cfg.pop("_args")
    dry_run = bool(args.dry_run or args.print_plan)
    if dry_run and not cfg["nodes"]:
        cfg["nodes"] = _placeholder_nodes(int(cfg["tp"]))
        if not cfg.get("master_addr"):
            cfg["master_addr"] = cfg["nodes"][0]
    try:
        validate_config(cfg, dry_run=dry_run or args.compare_only or args.role != "driver")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.out_dir is not None:
        out_dir = args.out_dir
    elif dry_run:
        out_dir = Path("/tmp/vllm-spark-tp-serve-e2e-dry-run")
    else:
        out_dir = ROOT / "results"

    try:
        if args.role in {"worker", "head"}:
            if args.role == "head" and args.node_rank is None:
                args.node_rank = 0
            return run_role_serve(cfg, args)
        if args.compare_only:
            return run_compare_only(cfg, args, out_dir)
        if dry_run:
            run_dry_run(cfg, out_dir)
            return 0
        return run_live(cfg, args, out_dir)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
