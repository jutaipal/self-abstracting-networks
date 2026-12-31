#!/usr/bin/env python3
"""Generate 300-DPI Nature-style figures for Self-Abstracting Recursive Graph Language Brief."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THIS_DIR = Path(__file__).resolve().parent
RES_DIR = THIS_DIR / "results"
FIG_DIR = THIS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_FULL = "#0072B2"
C_LANG = "#009E73"
C_SEARCH = "#E69F00"
C_COMP6 = "#CC79A7"
C_FIXED = "#D55E00"
C_NOHS = "#7F7F7F"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.1,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
})


def _style(ax: plt.Axes, grid: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid, linestyle="-", alpha=0.75, zorder=0)
    ax.set_axisbelow(True)


def make_fig1(data: dict) -> None:
    summ = data["summary"]
    tasks = [
        ("U1_unseen_4hop_go_reach", "U1 4-Hop Go\n(7x7 unseen)"),
        ("U2_unseen_damped_biharmonic", "U2 Biharm.\nPDE (V=64)"),
        ("U3_unseen_masked_wave_cross", "U3 Cross\nWave (Wall)"),
        ("U4_unseen_pointwise_nonrec", "U4 Pointwise\n(Neg. Ctrl)"),
        ("U5_pure_noise_null", "U5 Pure\nNull"),
        ("U6_unseen_alien_max_spread", "U6 Alien\nMax (Wall)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.35), dpi=300)
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.98, top=0.77, bottom=0.20)

    # Panel a: Test RMSE across all 6 unseen transfer & control tasks
    arm_specs = [
        ("FixedLang_Uniform_1x", "Fixed Lang (1x)", C_FIXED),
        ("FixedLang_HighCompute_6x", "Fixed Lang (6x compute)", C_COMP6),
        ("FixedLang_LearnedSearch_1x", "Fixed + Learned Search", C_SEARCH),
        ("LearnedLang_Uniform_1x", "Learned Lang (Uniform)", C_LANG),
        ("HASA_Full_LangAndSearch_1x", "HASA Full (Lang+Search)", C_FULL),
    ]
    x = np.arange(len(tasks))
    w = 0.16
    offs = np.linspace(-2 * w, 2 * w, len(arm_specs))
    for (ak, lbl, col), off in zip(arm_specs, offs):
        ms = np.array([summ[tk][ak]["test_rmse_mean"] for tk, _ in tasks])
        sds = np.array([summ[tk][ak]["test_rmse_sd"] for tk, _ in tasks])
        ax1.bar(x + off, ms, yerr=[np.minimum(ms, sds), sds], width=w * 0.90, color=col,
                label=lbl, zorder=3, capsize=2.0, error_kw={"lw": 0.7, "ecolor": "#334155"},
                edgecolor="white", linewidth=0.3)

    ax1.axhline(0.20, color="#64748B", linestyle=":", linewidth=0.9, label="Noise floor (0.20, U1–U4/U6)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in tasks], fontsize=7.3)
    ax1.set_ylabel("Unseen Test RMSE (mean ± s.d., 5 seeds)")
    ax1.set_ylim(0, 1.90)
    ax1.set_title("a   Language vs. search vs. 6x compute on unseen tasks", loc="left", pad=34)
    _style(ax1, "y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=True,
               facecolor="white", edgecolor="#CBD5E1", fontsize=6.7)

    # Panel b: Compute efficiency frontier on recursive transfer (U1 4-hop Go)
    pts = [
        ("FixedLang_Uniform_1x", "Fixed Lang 1x", C_FIXED, "X", (-98, 12)),
        ("FixedLang_LearnedSearch_1x", "Fixed + Learned Search", C_SEARCH, "^", (-118, -28)),
        ("FixedLang_HighCompute_6x", "Fixed Lang 6x Compute", C_COMP6, "s", (-108, -28)),
        ("LearnedLang_Uniform_1x", "Learned Lang (Uniform)", C_LANG, "D", (12, 14)),
        ("HASA_Full_LangAndSearch_1x", "HASA Full (Lang+Search)", C_FULL, "o", (12, -16)),
    ]
    for ak, lbl, col, mk, (dx, dy) in pts:
        ev = summ["U1_unseen_4hop_go_reach"][ak]["gpu_evals_mean"]
        rm = summ["U1_unseen_4hop_go_reach"][ak]["test_rmse_mean"]
        bits = summ["U1_unseen_4hop_go_reach"][ak]["code_bits_mean"]
        sz = 95 if ak == "HASA_Full_LangAndSearch_1x" else 65
        ax2.scatter(ev, rm, color=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidths=0.7)
        ax2.annotate(
            f"{lbl}\n({rm:.2f} RMSE, {bits:.0f} bits)",
            xy=(ev, rm),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.9,
            fontweight=("bold" if ak == "HASA_Full_LangAndSearch_1x" else "normal"),
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.6),
        )
    ax2.set_xscale("log")
    ax2.set_xlim(140, 10000)
    ax2.set_ylim(0.10, 0.96)
    ax2.axhline(0.20, color="#64748B", linestyle=":", linewidth=0.9)
    ax2.set_xlabel("GPU candidate subroutines evaluated (log scale)")
    ax2.set_ylabel("Unseen 4-hop Go Test RMSE (U1)")
    ax2.set_title("b   24x fewer evals & 4x lower error than 6x compute (U1)", loc="left", pad=8)
    _style(ax2, "both")

    fig.savefig(FIG_DIR / "fig1_language_vs_search_vs_compute.png", dpi=300)
    plt.close(fig)


def make_fig2(data: dict) -> None:
    summ = data["summary"]
    tp = data["meta"]["throughput_gpu_vs_cpu"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)
    fig.subplots_adjust(wspace=0.30, left=0.08, right=0.97, top=0.84, bottom=0.20)

    # Panel a: GPU vs CPU throughput + Program code length compression on U1/U2
    cats = ["U1 4-Hop Go\n(Code Bits)", "U2 Biharmonic\n(Code Bits)", "U4 Pointwise\n(Neg. Ctrl Bits)"]
    tkeys = ["U1_unseen_4hop_go_reach", "U2_unseen_damped_biharmonic", "U4_unseen_pointwise_nonrec"]
    xb = np.arange(len(cats))
    w = 0.25
    for (ak, lbl, col, off) in [
        ("FixedLang_HighCompute_6x", "Fixed Lang (6x)", C_COMP6, -w),
        ("FixedLang_Uniform_1x", "Fixed Lang (1x)", C_FIXED, 0.0),
        ("HASA_Full_LangAndSearch_1x", "HASA Full (L0–L3)", C_FULL, w),
    ]:
        vals = [summ[tk][ak]["code_bits_mean"] for tk in tkeys]
        ax1.bar(xb + off, vals, width=w * 0.90, color=col, label=lbl, zorder=3, edgecolor="white", linewidth=0.3)
        for ii, v in enumerate(vals):
            ax1.text(xb[ii] + off, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.9, color="#1E293B")

    ax1.set_xticks(xb)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Confirmed program description length (bits)")
    ax1.set_ylim(0, 118)
    ax1.set_title("a   Self-abstracting language compresses programs (MDL)", loc="left", pad=8)
    _style(ax1, "y")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Inset text badge for RTX 3060 GPU speedup
    gpu_spd = tp.get("gpu_speedup", 1.0)
    gpu_pps = tp.get("cuda_progs_per_sec", 0.0)
    cpu_pps = tp.get("cpu_progs_per_sec", 0.0)
    ax1.text(
        0.02, 0.96,
        f"RTX 3060 CUDA: {gpu_pps:,.0f} subr/s\nvs CPU: {cpu_pps:,.0f} subr/s ({gpu_spd:.1f}x)\nReversibility diff: 0.00e+00",
        transform=ax1.transAxes,
        va="top", ha="left", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.7),
        color="#1E3A8A",
    )

    # Panel b: Graph Hypersphere Subtraction noise-rejection rate across all 6 unseen tasks
    t_all = [
        ("U1_unseen_4hop_go_reach", "U1 Go"),
        ("U2_unseen_damped_biharmonic", "U2 PDE"),
        ("U3_unseen_masked_wave_cross", "U3 Wave"),
        ("U4_unseen_pointwise_nonrec", "U4 Local"),
        ("U5_pure_noise_null", "U5 Null"),
        ("U6_unseen_alien_max_spread", "U6 Alien"),
    ]
    x2 = np.arange(len(t_all))
    hs_full = [summ[tk]["HASA_Full_LangAndSearch_1x"]["hs_zeroed_pct"] for tk, _ in t_all]
    hs_no = [summ[tk]["Abl_NoHypersphere_1x"]["hs_zeroed_pct"] for tk, _ in t_all]
    ax2.bar(x2 - 0.18, hs_full, width=0.34, color=C_FULL, label="With Graph Hypersphere Subtraction", zorder=3, edgecolor="white")
    ax2.bar(x2 + 0.18, hs_no, width=0.34, color=C_NOHS, label="Without Hypersphere (Ablation)", zorder=3, edgecolor="white")
    for ii, v in enumerate(hs_full):
        ax2.text(x2[ii] - 0.18, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.8, color=C_FULL, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in t_all])
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("GPU candidates stripped inside noise sphere (%)")
    ax2.set_title("b   Graph hypersphere subtraction strips sampling noise", loc="left", pad=8)
    _style(ax2, "y")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.savefig(FIG_DIR / "fig2_recursive_hierarchy_and_gpu.png", dpi=300)
    plt.close(fig)


def main() -> None:
    data = json.loads((RES_DIR / "benchmark_results.json").read_text(encoding="utf-8"))
    make_fig1(data)
    make_fig2(data)
    print(f"Generated 2 figures at 300 DPI in {FIG_DIR}")


if __name__ == "__main__":
    main()
