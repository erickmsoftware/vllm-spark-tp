#!/usr/bin/env python3
"""Generate dark-mode hero benchmark chart strictly from committed JSON receipts."""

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


def _short_model_label(geometry: str, batch_size: int) -> str:
    if "Llama-3-70B" in geometry:
        name = "Llama-3-70B\n(64/8)"
    else:
        name = "Qwen3-235B-style\n(64/4, kv_dup=2)"
    return f"{name}\nB={batch_size}"


def main() -> None:
    tp3 = json.loads((RESULTS / "gb10_roce_tp3_t16k.json").read_text())
    tp2 = json.loads((RESULTS / "gb10_roce_tp2_bench.json").read_text())
    flex = json.loads((RESULTS / "gb10_roce_tp3_flex_layer.json").read_text())

    # Keep 4 KiB .. 1 MiB for clean visual scale; note 4 MiB crossover explicitly.
    tp3_rows = [r for r in tp3["all_reduce_cuda_graph"] if r["bytes"] <= 1024 * 1024]
    tp2_4k = next(r for r in tp2["all_reduce_cuda_graph"] if r["bytes"] == 4096)
    flex_rows = flex["cases"]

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
        figsize=(16, 6.8),
        dpi=200,
        facecolor=BG,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.24},
    )

    # ---- Super title & footer ----
    fig.text(
        0.045,
        0.935,
        "vllm-spark-tp  ·  Live 3-Node GB10 (SM121) 200G ConnectX-7 RoCEv2 Benchmarks",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.045,
        0.893,
        "Switchless 200GbE triangle  ·  MTU 9000  ·  RoCEv2 GID 3  ·  "
        "CUDA Graph replay (BF16, 200 iters)  ·  0-ULP rank-identical SHA-256",
        fontsize=10.2,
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
        label="uma_rdma (0-ULP)",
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
        f"({tp2_4k['speedup_vs_nccl']:.2f}×)  ·  NCCL fallback: >1 MiB (TP=3), >2 MiB (TP=2)",
        transform=ax1.transAxes,
        fontsize=8.3,
        color=BLUE,
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels1, fontsize=9.8, color=TEXT)
    ax1.set_ylabel("Median Latency (µs)", fontsize=10, color=TEXT)
    ax1.set_ylim(0, max(nccl1) * 1.24)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, alpha=0.8)
    ax1.set_axisbelow(True)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax1.spines[spine].set_color(GRID)

    for i, r in enumerate(tp3_rows):
        u_val = r["uma_rdma_med_us"]
        n_val = r["nccl_med_us"]
        sp = n_val / u_val
        top_y = max(u_val, n_val)
        ax1.text(
            x1[i] - w1 / 2,
            u_val + max(nccl1) * 0.014,
            f"{u_val:.1f}" if u_val >= 100 else f"{u_val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=GREEN,
            fontweight="bold",
        )
        ax1.text(
            x1[i] + w1 / 2,
            n_val + max(nccl1) * 0.014,
            f"{n_val:.1f}" if n_val >= 100 else f"{n_val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=MUTED,
        )
        if sp >= 1.0:
            badge_text = f"{sp:.2f}×"
            badge_color = GREEN
            badge_bg = "#12261e"
            badge_edge = "#2ea043"
        else:
            badge_text = f"{sp:.2f}× (NCCL)"
            badge_color = AMBER
            badge_bg = "#2b2111"
            badge_edge = "#9e6a03"
        ax1.text(
            x1[i],
            top_y + max(nccl1) * 0.092,
            badge_text,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=badge_color,
            bbox=dict(
                boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor=badge_edge, linewidth=0.8
            ),
        )

    leg1 = ax1.legend(
        loc="upper left",
        frameon=True,
        facecolor=PANEL_BG,
        edgecolor=GRID,
        fontsize=8.8,
        labelcolor=TEXT,
    )
    leg1.get_frame().set_alpha(0.95)

    # ---- Panel 2: Flex-TP TP=3 vs PP=3 Decode Layer ----
    ax2.set_facecolor(PANEL_BG)
    labels2 = [_short_model_label(r["model_geometry"], r["batch_size"]) for r in flex_rows]
    uma2 = [r["flex_tp3_uma_med_us"] / 1000.0 for r in flex_rows]
    pp2 = [r["pp3_layer_med_us"] / 1000.0 for r in flex_rows]
    x2 = np.arange(len(labels2))
    w2 = 0.36

    ax2.bar(
        x2 - w2 / 2,
        uma2,
        w2,
        color=BLUE,
        edgecolor="#1f6feb",
        linewidth=0.8,
        label="Flex-TP TP=3 (uma_rdma)",
    )
    ax2.bar(
        x2 + w2 / 2,
        pp2,
        w2,
        color=SLATE,
        edgecolor="#484f58",
        linewidth=0.8,
        label="Serialized PP=3",
    )

    ax2.set_title(
        "Flex-TP TP=3 vs PP=3 Decode Layer (BF16, kv_len=512)",
        fontsize=12,
        fontweight="bold",
        color=TEXT,
        pad=26,
        loc="left",
    )
    all_argmax = all(r["uma_vs_nccl_argmax_match"] for r in flex_rows)
    ax2.text(
        0.0,
        1.03,
        "Virtual head/MLP padding (no fork)  ·  argmax: "
        f"{'4/4' if all_argmax else 'partial'}  ·  ratios from raw µs",
        transform=ax2.transAxes,
        fontsize=8.3,
        color=BLUE,
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontsize=8.4, color=TEXT)
    ax2.set_ylabel("Median Layer Latency (ms)", fontsize=10, color=TEXT)
    ax2.set_ylim(0, max(pp2) * 1.24)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.7, alpha=0.8)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax2.spines[spine].set_color(GRID)

    for i, r in enumerate(flex_rows):
        u_ms = r["flex_tp3_uma_med_us"] / 1000.0
        p_ms = r["pp3_layer_med_us"] / 1000.0
        sp = r["pp3_layer_med_us"] / r["flex_tp3_uma_med_us"]
        ax2.text(
            x2[i] - w2 / 2,
            u_ms + max(pp2) * 0.014,
            f"{u_ms:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=BLUE,
            fontweight="bold",
        )
        ax2.text(
            x2[i] + w2 / 2,
            p_ms + max(pp2) * 0.014,
            f"{p_ms:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=MUTED,
        )
        ax2.text(
            x2[i],
            max(u_ms, p_ms) + max(pp2) * 0.092,
            f"{sp:.2f}×",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color=BLUE,
            bbox=dict(
                boxstyle="round,pad=0.22", facecolor="#122136", edgecolor="#1f6feb", linewidth=0.8
            ),
        )

    leg2 = ax2.legend(
        loc="upper right",
        frameon=True,
        facecolor=PANEL_BG,
        edgecolor=GRID,
        fontsize=8.8,
        labelcolor=TEXT,
    )
    leg2.get_frame().set_alpha(0.95)

    # ---- Source footer ----
    fig.text(
        0.045,
        0.03,
        "Sources: results/gb10_roce_tp3_t16k.json · gb10_roce_tp2_bench.json · "
        "gb10_roce_tp3_flex_layer.json   |   "
        "github.com/erickmsoftware/vllm-spark-tp   (Apache-2.0)",
        fontsize=8.3,
        color=MUTED,
    )

    fig.subplots_adjust(left=0.068, right=0.975, top=0.77, bottom=0.165, wspace=0.23)
    fig.savefig(OUT, facecolor=BG, dpi=200)
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
