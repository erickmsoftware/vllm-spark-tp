"""Command-line diagnostics for vllm-spark-tp (`vllm-spark-tp doctor`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from vllm_spark_tp import __version__
from vllm_spark_tp.uma_rdma.topology import (
    build_recommended_env,
    detect_high_freq_cores,
    read_hca_sysfs_info,
)


def _collect_cuda_info() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"available": False, "error": str(exc)}

    if not torch.cuda.is_available():
        return {"available": False, "torch_version": torch.__version__}

    props = torch.cuda.get_device_properties(0)
    cc = f"{props.major}.{props.minor}"
    return {
        "available": True,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": props.name,
        "compute_capability": cc,
        "is_uma": bool(getattr(props, "is_integrated", False)),
        "total_memory_gib": round(props.total_memory / (1024**3), 2),
    }


def _collect_vllm_info() -> dict[str, Any]:
    import importlib.metadata

    try:
        eps = importlib.metadata.entry_points(group="vllm.general_plugins")
        ep_names = sorted(ep.name for ep in eps)
    except Exception:
        ep_names = []

    info: dict[str, Any] = {
        "installed": False,
        "plugin_entry_point": "spark_tp" in ep_names,
        "rdma_hook_ok": False,
        "flex_hook_ok": False,
    }
    try:
        import vllm

        info["installed"] = True
        info["version"] = getattr(vllm, "__version__", "unknown")
    except Exception as exc:
        info["error"] = str(exc)
        return info

    try:
        from vllm_spark_tp.uma_rdma.vllm_hook import install as install_rdma

        info["rdma_hook_ok"] = bool(install_rdma())
    except Exception as exc:
        info["rdma_hook_error"] = str(exc)

    try:
        from vllm_spark_tp.flex_tp.vllm_hook import install as install_flex

        info["flex_hook_ok"] = bool(install_flex())
    except Exception as exc:
        info["flex_hook_error"] = str(exc)
    return info


def run_doctor(
    *,
    tp_size: int = 3,
    probe_mr: bool = False,
    check_vllm: bool = False,
    sysfs_ib_root: str = "/sys/class/infiniband",
    sysfs_net_root: str = "/sys/class/net",
    sysfs_cpu_root: str = "/sys/devices/system/cpu",
) -> dict[str, Any]:
    """Collect host GPU, CPU P-core, RDMA HCA, and recommended env diagnostics."""
    cuda = _collect_cuda_info()
    p_cores = detect_high_freq_cores(sysfs_cpu_root)
    hcas = read_hca_sysfs_info(sysfs_ib_root=sysfs_ib_root, sysfs_net_root=sysfs_net_root)
    active_hcas = [h for h in hcas if h["active"]]

    warnings: list[str] = []
    if not cuda.get("available"):
        warnings.append("CUDA is not available; GPU collectives require a CUDA-capable device.")
    elif not cuda.get("is_uma"):
        warnings.append(
            "GPU reports is_integrated=False (non-UMA); uma_rdma targets Grace-Blackwell GB10 UMA."
        )

    if not hcas:
        warnings.append(f"No RDMA HCAs found under {sysfs_ib_root}.")
    elif not active_hcas:
        warnings.append(
            "No active RDMA ports detected (PORT_DOWN). "
            "Connect ConnectX-7 cables before multi-node runs."
        )
    else:
        for h in active_hcas:
            mtu = h.get("mtu")
            if mtu is not None and mtu < 9000:
                warnings.append(
                    f"Active HCA {h['name']} ({h.get('netdev')}) has MTU {mtu} (< 9000); "
                    "recommended MTU for RoCEv2 is 9000."
                )

    mr_probe: dict[str, Any] | None = None
    if probe_mr:
        if not cuda.get("available"):
            mr_probe = {"ok": False, "error": "CUDA unavailable"}
        elif not hcas:
            mr_probe = {"ok": False, "error": "No RDMA HCAs discovered"}
        else:
            target_hca = active_hcas[0]["name"] if active_hcas else hcas[0]["name"]
            try:
                from vllm_spark_tp.uma_rdma.native import probe_uma_mr

                mr_probe = probe_uma_mr(target_hca)
            except Exception as exc:
                mr_probe = {"hca_name": target_hca, "ok": False, "error": str(exc)}

    vllm_info = _collect_vllm_info() if check_vllm else None
    if vllm_info is not None and not vllm_info.get("installed"):
        warnings.append("vLLM is not importable in this environment.")

    recommended_env = build_recommended_env(tp_size=tp_size, hca_infos=hcas)
    report: dict[str, Any] = {
        "version": __version__,
        "tp_size": tp_size,
        "cuda": cuda,
        "top_cpu_cores": p_cores[:4],
        "hcas": hcas,
        "mr_probe": mr_probe,
        "warnings": warnings,
        "recommended_env": recommended_env,
    }
    if vllm_info is not None:
        report["vllm"] = vllm_info
    return report


def format_doctor_report(report: dict[str, Any]) -> str:
    """Render a concise human-readable diagnostic report with copy-paste exports."""
    lines: list[str] = [f"vllm-spark-tp doctor (v{report['version']}, tp={report['tp_size']})"]
    lines.append("")

    cuda = report["cuda"]
    if cuda.get("available"):
        lines.append(
            f"GPU: {cuda['device_name']} (SM {cuda['compute_capability']}, "
            f"UMA={cuda['is_uma']}, {cuda['total_memory_gib']} GiB, "
            f"torch {cuda['torch_version']}, CUDA {cuda.get('cuda_version')})"
        )
    else:
        lines.append(f"GPU: unavailable ({cuda.get('error', 'no CUDA device')})")

    top_cores = report["top_cpu_cores"]
    if top_cores:
        lines.append(f"Proxy CPU cores (highest clock first): {top_cores}")

    lines.append("")
    lines.append("RDMA HCAs:")
    hcas = report["hcas"]
    if not hcas:
        lines.append("  (none discovered)")
    else:
        for h in hcas:
            status = "ACTIVE" if h["active"] else "DOWN"
            netdev = h["netdev"] or "-"
            mtu = str(h["mtu"]) if h["mtu"] is not None else "-"
            cidr = h["ipv4_cidr"] or "-"
            lines.append(
                f"  - {h['name']:<14} {status:<6} netdev={netdev:<12} "
                f"mtu={mtu:<5} gid={h['gid_index']} rate={h['rate']} ip={cidr}"
            )

    if report["mr_probe"] is not None:
        lines.append("")
        probe = report["mr_probe"]
        if probe.get("ok"):
            lines.append(
                f"mlx5 UMA MR probe ({probe.get('hca_name')}): OK "
                f"(relaxed_ordering={probe.get('relaxed_ordering')}, "
                f"qp_created={probe.get('qp_created')}, "
                f"max_inline_data={probe.get('max_inline_data')})"
            )
        else:
            lines.append(
                f"mlx5 UMA MR probe ({probe.get('hca_name', '-')}): FAILED "
                f"({probe.get('error', 'unknown error')})"
            )

    if report.get("vllm") is not None:
        lines.append("")
        vi = report["vllm"]
        if vi.get("installed"):
            lines.append(
                f"vLLM integration: v{vi.get('version')} "
                f"(entry_point={vi.get('plugin_entry_point')}, "
                f"rdma_hook={vi.get('rdma_hook_ok')}, "
                f"flex_hook={vi.get('flex_hook_ok')})"
            )
            lines.append(
                f"  Example: vllm serve <model> --tensor-parallel-size {report['tp_size']} "
                "--enforce-eager"
            )
        else:
            lines.append(f"vLLM integration: unavailable ({vi.get('error', 'not installed')})")

    if report["warnings"]:
        lines.append("")
        lines.append("Warnings:")
        for w in report["warnings"]:
            lines.append(f"  ! {w}")

    lines.append("")
    lines.append("Recommended exports:")
    for key, value in report["recommended_env"].items():
        lines.append(f"export {key}={value}")
    if report["tp_size"] == 3:
        lines.append(
            "# Optional per-rank switchless triangle map:\n"
            '# export VLLM_SPARK_TP_HCA_MAP="0:rocep1s0f0,rocep1s0f1;'
            '1:rocep1s0f1,rocep1s0f0;2:rocep1s0f0,rocep1s0f1"'
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vllm-spark-tp",
        description="Diagnostics and helper CLI for vllm-spark-tp on GB10/SM121 clusters.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    doc = sub.add_parser(
        "doctor",
        help="Inspect GPU UMA, ConnectX-7 HCAs, MTU, GID index, and print recommended exports.",
    )
    doc.add_argument(
        "--tp", type=int, default=3, help="Target tensor-parallel world size (default: 3)."
    )
    doc.add_argument("--json", action="store_true", help="Emit JSON output instead of text.")
    doc.add_argument(
        "--probe-mr",
        action="store_true",
        help="Run a live mlx5 ibv_reg_mr / QP probe against the first available HCA.",
    )
    doc.add_argument(
        "--check-vllm",
        action="store_true",
        help="Check vLLM version, plugin entry point, and Flex-TP/UMA RDMA hook installation.",
    )
    doc.add_argument("--sysfs-ib-root", default="/sys/class/infiniband", help=argparse.SUPPRESS)
    doc.add_argument("--sysfs-net-root", default="/sys/class/net", help=argparse.SUPPRESS)
    doc.add_argument("--sysfs-cpu-root", default="/sys/devices/system/cpu", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        if args.tp < 2:
            parser.error("--tp must be >= 2")
        report = run_doctor(
            tp_size=args.tp,
            probe_mr=args.probe_mr,
            check_vllm=args.check_vllm,
            sysfs_ib_root=args.sysfs_ib_root,
            sysfs_net_root=args.sysfs_net_root,
            sysfs_cpu_root=args.sysfs_cpu_root,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_doctor_report(report))
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
