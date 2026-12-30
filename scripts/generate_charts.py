#!/usr/bin/env python3
"""Generate dark-mode hero benchmark chart strictly from committed v0.4.0 JSON receipts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "roce_triangle_bench.png"

BG = "#0d1117"
PANEL_BG = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#58a6ff"
GREEN = "#3fb950"
SLATE = "#6e7681"
AMBER = "#d29922"


def _fmt_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes // (1024 * 1024)} MiB"
    return f"{num_bytes // 1024} KiB"


def main() -> None:
    tp3 = json.loads((RESULTS / "gb10_roce_tp3_v040.json").read_text())
    tp2 = json.loads((RESULTS / "gb10_roce_tp2_v040.json").read_text())
    e2e_tp3 = json.loads((RESULTS / "serve_e2e_tp3_qwen3_8b_fp8_summary.json").read_text())

    # Show representative TP=3 points from 4 KiB through 4 MiB crossover.
    keep_sizes = {4096, 16384, 65536, 262144, 1048576, 2097152, 4194304}
    tp3_rows = [r for r in tp3["all_reduce_cuda_graph"] if r["bytes"] in keep_sizes]
    tp2_4k = next(r for r in tp2["all_reduce_cuda_graph"] if r["bytes"] == 4096)
    e2e_rows = e2e_tp3["comparison"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(16.4, 6.8),
        dpi=200,
        facecolor=BG,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.24},
    )

    # ---- Super title & footer ----
    fig.text(
        0.045,
        0.935,
        "vllm-spark-tp v0.4.0  ·  Live 3-Node GB10 (SM121) 200G ConnectX-7 RoCEv2 & vLLM Serving",
        fontsize=15.0,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.045,
        0.893,
        "Switchless 200GbE triangle  ·  MTU 9000  ·  RoCEv2 GID 3  ·  "
        "vec128 + shard-only RS + selective CQ  ·  0-ULP rank-identical SHA-256",
        fontsize=10.0,
        color=MUTED,
    )

    # ---- Panel 1: TP=3 Switchless Triangle AllReduce ----
    ax1.set_facecolor(PANEL_BG)
    labels1 = [_fmt_bytes(r["bytes"]) for r in tp3_rows]
    uma1 = [r["uma_rdma_med_us"] for r in tp3_rows]
    nccl1 = [r["nccl_med_us"] for r in tp3_rows]
    x1 = np.arange(len(labels1))
    w1 = 0.36

    ax1.bar(
        x1 - w1 / 2,
        uma1,
        w1,
        color=GREEN,
        edgecolor="#238636",
        linewidth=0.8,
        label="uma_rdma (v0.4.0, 0-ULP)",
    )
    ax1.bar(
        x1 + w1 / 2,
        nccl1,
        w1,
        color=SLATE,
        edgecolor="#484f58",
        linewidth=0.8,
        label="Tuned NCCL (Ring)",
    )

    ax1.set_title(
        "TP=3 Switchless Triangle AllReduce (lower is better)",
        fontsize=12,
        fontweight="bold",
        color=TEXT,
        pad=26,
        loc="left",
    )
    ax1.text(
        0.0,
        1.03,
        f"TP=2 4 KiB: {tp2_4k['uma_rdma_med_us']:.2f} vs {tp2_4k['nccl_med_us']:.2f} µs "
        f"({tp2_4k['nccl_med_us'] / tp2_4k['uma_rdma_med_us']:.2f}×)  ·  "
        "NCCL fallback: >2 MiB (TP=3), >4 MiB (TP=2)  ·  raw µs ratios",
        transform=ax1.transAxes,
        fontsize=8.2,
        color=BLUE,
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels1, fontsize=9.4, color=TEXT)
    ax1.set_ylabel("Median Latency (µs)", fontsize=10, color=TEXT)
    ax1.set_ylim(0, max(max(uma1), max(nccl1)) * 1.25)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, alpha=0.8)
    ax1.set_axisbelow(True)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax1.spines[spine].set_color(GRID)

    y_scale1 = max(max(uma1), max(nccl1))
    for i, r in enumerate(tp3_rows):
        u_val = r["uma_rdma_med_us"]
        n_val = r["nccl_med_us"]
        sp = n_val / u_val
        top_y = max(u_val, n_val)
        ax1.text(
            x1[i] - w1 / 2,
            u_val + y_scale1 * 0.013,
            f"{u_val:.0f}" if u_val >= 100 else f"{u_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=GREEN,
            fontweight="bold",
        )
        ax1.text(
            x1[i] + w1 / 2,
            n_val + y_scale1 * 0.013,
            f"{n_val:.0f}" if n_val >= 100 else f"{n_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=MUTED,
        )
        if sp >= 1.0:
            badge_text = f"{sp:.2f}×"
            badge_color = GREEN
            badge_bg = "#12261e"
            badge_edge = "#2ea043"
        else:
            badge_text = f"{sp:.2f}×\n(NCCL)"
            badge_color = AMBER
            badge_bg = "#2b2111"
            badge_edge = "#9e6a03"
        ax1.text(
            x1[i],
            top_y + y_scale1 * 0.082,
            badge_text,
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=badge_color,
            bbox=dict(
                boxstyle="round,pad=0.20", facecolor=badge_bg, edgecolor=badge_edge, linewidth=0.8
            ),
        )

    leg1 = ax1.legend(
        loc="upper left",
        frameon=True,
        facecolor=PANEL_BG,
        edgecolor=GRID,
        fontsize=8.6,
        labelcolor=TEXT,
    )
    leg1.get_frame().set_alpha(0.95)

    # ---- Panel 2: Live vllm serve E2E (Qwen3-8B-FP8, TP=3 Flex-TP) ----
    ax2.set_facecolor(PANEL_BG)
    labels2 = [f"c={r['concurrency']}" for r in e2e_rows]
    plug2 = [r["decode_tok_per_s_per_user"]["plugin"] for r in e2e_rows]
    nccl2 = [r["decode_tok_per_s_per_user"]["nccl"] for r in e2e_rows]
    x2 = np.arange(len(labels2))
    w2 = 0.36

    ax2.bar(
        x2 - w2 / 2,
        plug2,
        w2,
        color=BLUE,
        edgecolor="#1f6feb",
        linewidth=0.8,
        label="Flex-TP + uma_rdma",
    )
    ax2.bar(
        x2 + w2 / 2,
        nccl2,
        w2,
        color=SLATE,
        edgecolor="#484f58",
        linewidth=0.8,
        label="Flex-TP + tuned NCCL",
    )

    ax2.set_title(
        "Live vllm serve TP=3 · Qwen3-8B-FP8 (higher is better)",
        fontsize=12,
        fontweight="bold",
        color=TEXT,
        pad=26,
        loc="left",
    )
    ax2.text(
        0.0,
        1.03,
        "vLLM 0.35.0rc1 · 512 in / 128 out · CUDA graphs ON · greedy exact match · raw ratios",
        transform=ax2.transAxes,
        fontsize=8.2,
        color=BLUE,
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontsize=9.6, color=TEXT)
    ax2.set_ylabel("Decode Speed (tok/s/user)", fontsize=10, color=TEXT)
    ax2.set_ylim(0, max(plug2) * 1.28)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, alpha=0.8)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax2.spines[spine].set_color(GRID)

    y_scale2 = max(plug2)
    for i, r in enumerate(e2e_rows):
        p_val = r["decode_tok_per_s_per_user"]["plugin"]
        n_val = r["decode_tok_per_s_per_user"]["nccl"]
        pct = (p_val / n_val - 1.0) * 100.0
        ax2.text(
            x2[i] - w2 / 2,
            p_val + y_scale2 * 0.014,
            f"{p_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=BLUE,
            fontweight="bold",
        )
        ax2.text(
            x2[i] + w2 / 2,
            n_val + y_scale2 * 0.014,
            f"{n_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=MUTED,
        )
        ax2.text(
            x2[i],
            max(p_val, n_val) + y_scale2 * 0.085,
            f"+{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=BLUE,
            bbox=dict(
                boxstyle="round,pad=0.20", facecolor="#122136", edgecolor="#1f6feb", linewidth=0.8
            ),
        )

    leg2 = ax2.legend(
        loc="upper right",
        frameon=True,
        facecolor=PANEL_BG,
        edgecolor=GRID,
        fontsize=8.6,
        labelcolor=TEXT,
    )
    leg2.get_frame().set_alpha(0.95)

    # ---- Source footer ----
    fig.text(
        0.045,
        0.03,
        "Sources: results/gb10_roce_tp3_v040.json · gb10_roce_tp2_v040.json · "
        "serve_e2e_tp3_qwen3_8b_fp8_summary.json   |   "
        "github.com/erickmsoftware/vllm-spark-tp   (Apache-2.0)",
        fontsize=8.2,
        color=MUTED,
    )

    fig.subplots_adjust(left=0.068, right=0.975, top=0.77, bottom=0.165, wspace=0.22)
    fig.savefig(OUT, facecolor=BG, dpi=200)
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
