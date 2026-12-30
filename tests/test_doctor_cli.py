"""CPU unit tests for `vllm-spark-tp doctor` CLI and sysfs HCA helpers."""

from __future__ import annotations

import json
from pathlib import Path

from vllm_spark_tp.cli import format_doctor_report, main, run_doctor
from vllm_spark_tp.uma_rdma.topology import build_recommended_env, read_hca_sysfs_info


def _write_sysfs_fixture(
    tmp_path: Path,
    *,
    hcas: list[tuple[str, str, str, int, int | None, str, str]],
) -> tuple[Path, Path, Path]:
    """Create mock /sys/class/infiniband, /sys/class/net, and /sys/devices/system/cpu."""
    ib_root = tmp_path / "infiniband"
    net_root = tmp_path / "net"
    cpu_root = tmp_path / "cpu"
    ib_root.mkdir()
    net_root.mkdir()
    cpu_root.mkdir()

    for name, state, netdev, mtu, gid_idx, rate, link_layer in hcas:
        port1 = ib_root / name / "ports" / "1"
        (port1 / "gid_attrs" / "ndevs").mkdir(parents=True)
        (port1 / "gid_attrs" / "types").mkdir(parents=True)
        (port1 / "gids").mkdir(parents=True)
        (port1 / "state").write_text(state + "\n")
        (port1 / "rate").write_text(rate + "\n")
        (port1 / "link_layer").write_text(link_layer + "\n")
        (port1 / "gid_attrs" / "ndevs" / "0").write_text(netdev + "\n")
        if gid_idx is not None:
            (port1 / "gid_attrs" / "types" / str(gid_idx)).write_text("RoCE v2\n")
            (port1 / "gids" / str(gid_idx)).write_text("0000:0000:0000:0000:0000:ffff:0a0a:3402\n")
        nd = net_root / netdev
        nd.mkdir(parents=True)
        (nd / "mtu").write_text(f"{mtu}\n")

    # 2 P-cores + 2 E-cores
    for cpu_id, khz in [(0, 2808000), (1, 2808000), (18, 3900000), (19, 3900000)]:
        freq = cpu_root / f"cpu{cpu_id}" / "cpufreq"
        freq.mkdir(parents=True)
        (freq / "cpuinfo_max_freq").write_text(f"{khz}\n")

    return ib_root, net_root, cpu_root


def test_read_hca_sysfs_info_active_and_down(tmp_path: Path) -> None:
    ib_root, net_root, _ = _write_sysfs_fixture(
        tmp_path,
        hcas=[
            ("rocep1s0f0", "4: ACTIVE", "enp1s0f0np0", 9000, 3, "200 Gb/sec", "Ethernet"),
            ("rocep1s0f1", "1: DOWN", "enp1s0f1np1", 1500, None, "200 Gb/sec", "Ethernet"),
        ],
    )
    infos = read_hca_sysfs_info(sysfs_ib_root=ib_root, sysfs_net_root=net_root)
    assert len(infos) == 2
    assert infos[0]["name"] == "rocep1s0f0"
    assert infos[0]["active"] is True
    assert infos[0]["mtu"] == 9000
    assert infos[0]["gid_index"] == 3
    assert infos[0]["link_layer"] == "Ethernet"
    assert infos[1]["name"] == "rocep1s0f1"
    assert infos[1]["active"] is False
    assert infos[1]["active_ports"] == 0
    assert infos[1]["mtu"] == 1500


def test_doctor_cli_tp3_json_and_text(tmp_path: Path, capsys) -> None:
    ib_root, net_root, cpu_root = _write_sysfs_fixture(
        tmp_path,
        hcas=[
            ("rocep1s0f0", "4: ACTIVE", "enp1s0f0np0", 9000, 3, "200 Gb/sec", "Ethernet"),
            ("rocep1s0f1", "4: ACTIVE", "enp1s0f1np1", 9000, 3, "200 Gb/sec", "Ethernet"),
        ],
    )
    rc = main(
        [
            "doctor",
            "--tp",
            "3",
            "--json",
            "--sysfs-ib-root",
            str(ib_root),
            "--sysfs-net-root",
            str(net_root),
            "--sysfs-cpu-root",
            str(cpu_root),
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["tp_size"] == 3
    assert data["top_cpu_cores"][:2] == [19, 18]
    env = data["recommended_env"]
    assert env["VLLM_SPARK_TP_RDMA_MAX_BYTES"] == "2097152"
    assert env["VLLM_SPARK_TP_SINGLE_CTA_BYTES"] == "16384"
    assert env["NCCL_IB_HCA"] == "rocep1s0f0,rocep1s0f1"
    assert env["NCCL_IB_GID_INDEX"] == "3"
    assert env["NCCL_IB_SUBNET_AWARE_ROUTING"] == "1"
    assert env["NCCL_SWITCHLESS_BIDIRECTIONAL"] == "1"

    text = format_doctor_report(data)
    assert "export NCCL_SWITCHLESS_BIDIRECTIONAL=1" in text
    assert "VLLM_SPARK_TP_HCA_MAP" in text


def test_doctor_cli_tp2_omits_switchless_flags(tmp_path: Path, capsys) -> None:
    ib_root, net_root, cpu_root = _write_sysfs_fixture(
        tmp_path,
        hcas=[("rocep1s0f0", "4: ACTIVE", "enp1s0f0np0", 9000, 3, "200 Gb/sec", "Ethernet")],
    )
    rc = main(
        [
            "doctor",
            "--tp",
            "2",
            "--json",
            "--sysfs-ib-root",
            str(ib_root),
            "--sysfs-net-root",
            str(net_root),
            "--sysfs-cpu-root",
            str(cpu_root),
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    env = data["recommended_env"]
    assert env["VLLM_SPARK_TP_RDMA_MAX_BYTES"] == "4194304"
    assert "NCCL_SWITCHLESS_BIDIRECTIONAL" not in env
    assert "NCCL_IB_SUBNET_AWARE_ROUTING" not in env


def test_doctor_warns_on_low_mtu_and_down_ports(tmp_path: Path) -> None:
    ib_root, net_root, cpu_root = _write_sysfs_fixture(
        tmp_path,
        hcas=[("rocep1s0f0", "4: ACTIVE", "enp1s0f0np0", 1500, 3, "200 Gb/sec", "Ethernet")],
    )
    report = run_doctor(
        tp_size=3,
        sysfs_ib_root=str(ib_root),
        sysfs_net_root=str(net_root),
        sysfs_cpu_root=str(cpu_root),
    )
    assert any("MTU 1500" in w for w in report["warnings"])

    down_root = tmp_path / "down"
    down_root.mkdir()
    ib2, net2, cpu2 = _write_sysfs_fixture(
        down_root,
        hcas=[("rocep1s0f0", "1: DOWN", "enp1s0f0np0", 9000, 3, "200 Gb/sec", "Ethernet")],
    )
    report2 = run_doctor(
        tp_size=3,
        sysfs_ib_root=str(ib2),
        sysfs_net_root=str(net2),
        sysfs_cpu_root=str(cpu2),
    )
    assert any("PORT_DOWN" in w for w in report2["warnings"])


def test_build_recommended_env_no_hcas() -> None:
    env = build_recommended_env(tp_size=2, hca_infos=[])
    assert env["VLLM_SPARK_TP_RDMA_MAX_BYTES"] == "4194304"
    assert "NCCL_IB_HCA" not in env
    assert env["NCCL_IB_GID_INDEX"] == "3"
