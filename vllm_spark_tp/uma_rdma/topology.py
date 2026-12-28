"""Hardware topology discovery for Grace-Blackwell (GB10/SM121) UMA RoCE meshes."""

from __future__ import annotations

import fcntl
import ipaddress
import os
import socket
import struct
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SIOCGIFADDR = 0x8915
_SIOCGIFNETMASK = 0x891B


def is_uma_cuda_device(device_index: int = 0) -> bool:
    """Return True if the CUDA device shares coherent unified memory with the CPU."""
    import torch

    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(device_index)
    return bool(getattr(props, "is_integrated", False))


def detect_high_freq_cores(sysfs_cpu_root: str | Path = "/sys/devices/system/cpu") -> list[int]:
    """Return online CPU IDs sorted by descending max clock (P-cores first).

    On NVIDIA GB10 (20 cores), Cortex-X925 cores (3900 MHz) rank ahead of
    Cortex-A725 cores (2808 MHz), breaking ties by descending CPU index so
    proxy threads default to cores 19, 18, 17, ...
    """
    root = Path(sysfs_cpu_root)
    if not root.exists():
        return []
    entries: list[tuple[int, int]] = []
    for cpu_dir in root.glob("cpu[0-9]*"):
        suffix = cpu_dir.name[3:]
        if not suffix.isdigit():
            continue
        cpu_id = int(suffix)
        freq_file = cpu_dir / "cpufreq" / "cpuinfo_max_freq"
        try:
            max_khz = int(freq_file.read_text().strip())
        except OSError:
            max_khz = 0
        except ValueError:
            max_khz = 0
        entries.append((max_khz, cpu_id))
    entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [cpu_id for _, cpu_id in entries]


def filter_hcas(
    hcas: Sequence[dict[str, Any]],
    *,
    require_active: bool = True,
    nccl_ib_hca: str | None = None,
) -> list[str]:
    """Filter discovered RDMA HCAs, honoring NCCL_IB_HCA (= exact, ^ exclude) syntax."""
    spec = nccl_ib_hca if nccl_ib_hca is not None else os.getenv("NCCL_IB_HCA", "")
    spec = spec.strip()
    exclude = spec.startswith("^")
    if exclude:
        spec = spec[1:]
    exact_match = spec.startswith("=")
    if exact_match:
        spec = spec[1:]

    names_filter: list[str] = []
    if spec:
        for tok in spec.split(","):
            name = tok.strip().split(":", 1)[0].strip()
            if name:
                names_filter.append(name)

    selected: list[str] = []
    for hca in hcas:
        name = str(hca.get("name", ""))
        if not name:
            continue
        if require_active and int(hca.get("active_ports", 0)) <= 0:
            continue
        if names_filter:
            if exact_match:
                matched = any(name == pat for pat in names_filter)
            else:
                matched = any(name == pat or name.startswith(pat) for pat in names_filter)
            if (exclude and matched) or (not exclude and not matched):
                continue
        selected.append(name)
    return selected


def select_gid_index(
    hca_name: str | None = None,
    default: int = 3,
    *,
    sysfs_ib_root: str | Path = "/sys/class/infiniband",
) -> int:
    """Return GID index for RoCEv2 IPv4 traffic (honors NCCL_IB_GID_INDEX first)."""
    raw = os.getenv("NCCL_IB_GID_INDEX")
    if raw is not None and raw.strip():
        try:
            return max(0, int(raw.strip()))
        except ValueError:
            return default

    if hca_name:
        types_dir = Path(sysfs_ib_root) / hca_name / "ports" / "1" / "gid_attrs" / "types"
        gids_dir = Path(sysfs_ib_root) / hca_name / "ports" / "1" / "gids"
        if types_dir.is_dir() and gids_dir.is_dir():
            first_roce_v2: int | None = None
            for idx in range(64):
                t_file = types_dir / str(idx)
                g_file = gids_dir / str(idx)
                if not t_file.exists() or not g_file.exists():
                    continue
                try:
                    gtype = t_file.read_text().strip()
                    gval = g_file.read_text().strip().lower()
                except OSError:
                    continue
                if "roce v2" not in gtype.lower():
                    continue
                if first_roce_v2 is None:
                    first_roce_v2 = idx
                if gval.startswith("0000:0000:0000:0000:0000:ffff:"):
                    return idx
            if first_roce_v2 is not None:
                return first_roce_v2
    return default


def get_interface_ipv4_cidr(netdev: str) -> str | None:
    """Return IPv4 CIDR (e.g. '10.10.52.2/30') via Linux fcntl ioctl (no iproute2 needed)."""
    if not sys.platform.startswith("linux") or not netdev:
        return None
    ifreq = struct.pack("256s", netdev.encode("ascii")[:15])
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            addr_res = fcntl.ioctl(sock.fileno(), _SIOCGIFADDR, ifreq)
            mask_res = fcntl.ioctl(sock.fileno(), _SIOCGIFNETMASK, ifreq)
        ip = socket.inet_ntoa(addr_res[20:24])
        mask = socket.inet_ntoa(mask_res[20:24])
        return str(ipaddress.IPv4Interface(f"{ip}/{mask}"))
    except OSError:
        return None


def discover_hca_ipv4_networks(
    hcas: Sequence[str],
    *,
    sysfs_ib_root: str | Path = "/sys/class/infiniband",
) -> dict[str, str]:
    """Map each HCA name to its IPv4 CIDR via pure-Python ioctl, falling back to iproute2."""
    out: dict[str, str] = {}
    for hca in hcas:
        ndev_file = Path(sysfs_ib_root) / hca / "ports" / "1" / "gid_attrs" / "ndevs" / "0"
        if not ndev_file.exists():
            continue
        try:
            netdev = ndev_file.read_text().strip()
        except OSError:
            continue
        if not netdev:
            continue
        cidr = get_interface_ipv4_cidr(netdev)
        if cidr is not None:
            out[hca] = cidr
            continue
        try:
            proc = subprocess.run(
                ["ip", "-o", "-4", "addr", "show", "dev", netdev],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
        except OSError:
            continue
        if proc.returncode != 0:
            continue
        for line in proc.stdout.splitlines():
            parts = line.split()
            if "inet" in parts:
                idx = parts.index("inet")
                if idx + 1 < len(parts):
                    out[hca] = parts[idx + 1]
                    break
    return out


def match_peer_hcas_by_subnet(
    rank: int,
    world_size: int,
    all_rank_hca_cidrs: Sequence[dict[str, str]],
    *,
    fallback_hcas: Sequence[str] | None = None,
    use_override: bool = True,
) -> list[str]:
    """Match each peer rank (ascending) to the local HCA sharing a direct IPv4 subnet."""
    if use_override:
        override = parse_hca_map_override(rank, world_size)
        if override is not None:
            return override

    local_nets = {
        hca: ipaddress.IPv4Interface(cidr).network for hca, cidr in all_rank_hca_cidrs[rank].items()
    }
    chosen: list[str] = []
    local_names = list(all_rank_hca_cidrs[rank].keys()) or list(fallback_hcas or [])
    for p in range(world_size):
        if p == rank:
            continue
        peer_nets = {
            hca: ipaddress.IPv4Interface(cidr).network
            for hca, cidr in all_rank_hca_cidrs[p].items()
        }
        matched: str | None = None
        for lhca, lnet in local_nets.items():
            if any(pnet == lnet for pnet in peer_nets.values()):
                matched = lhca
                break
        if matched is None:
            if not local_names:
                raise ValueError(f"No HCA available on rank {rank} for peer {p}")
            matched = local_names[len(chosen) % len(local_names)]
        chosen.append(matched)
    return chosen


def parse_hca_map_override(rank: int, world_size: int) -> list[str] | None:
    """Parse VLLM_SPARK_TP_HCA_MAP='0:hcaA,hcaB;1:hcaC,hcaD;2:hcaE,hcaF'."""
    raw = os.getenv("VLLM_SPARK_TP_HCA_MAP", "").strip()
    if not raw:
        return None
    mapping: dict[int, list[str]] = {}
    for entry in raw.split(";"):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        r_str, h_str = entry.split(":", 1)
        mapping[int(r_str.strip())] = [h.strip() for h in h_str.split(",") if h.strip()]
    hcas = mapping.get(rank)
    if hcas is None or len(hcas) < world_size - 1:
        return None
    return hcas[: world_size - 1]


def plan_peer_hcas(
    rank: int,
    world_size: int,
    available_hcas: Sequence[str],
    *,
    use_override: bool = True,
) -> list[str]:
    """Assign one HCA per peer rank in ascending peer-rank order.

    Topology patterns:
      - N=2: uses the primary active HCA (dual-rail striping supported via
        override/extension when 2 ports are active on the same peer).
      - N=3 (switchless triangle): assigns distinct direct ConnectX-7 ports to
        peer (rank+1)%3 and peer (rank+2)%3 so both 1-hop RDMA_WRITE_WITH_IMM
        transfers fire simultaneously with zero switch hops.
      - N=4: round-robins across active HCAs for all 3 peers.
    """
    if world_size < 2 or world_size > 4:
        raise ValueError(f"world_size must be in [2, 4], got {world_size}")
    if use_override:
        override = parse_hca_map_override(rank, world_size)
        if override is not None:
            return override
    if not available_hcas:
        raise ValueError("No active RDMA HCAs available for peer mapping")

    num_peers = world_size - 1
    if world_size == 3 and len(available_hcas) >= 2:
        # Distinct direct port per peer on a switchless 3-node triangle.
        return [available_hcas[i] for i in range(num_peers)]
    return [available_hcas[i % len(available_hcas)] for i in range(num_peers)]
