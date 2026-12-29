#!/usr/bin/env python3
"""Generate publication-quality 300-DPI 3-panel figure for Stage 3 Symbolic Reasoning & Unified API."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
RES_PATH = BASE_DIR / "runs" / "stage3_symbolic_reasoning" / "stage3_symbolic_results.json"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    data = json.loads(RES_PATH.read_text(encoding="utf-8"))
    t3a = data["task_3a_parity_switch"]
    t3b = data["task_3b_dyck_ast_routing"]
    t3c = data["task_3c_unified_api_law2"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # --------------------------------------------------------------------------
    # PANEL A: Task 3A — Hidden k-XOR Parity + Rare 4-Bit Switch (Law 1)
    # --------------------------------------------------------------------------
    ax = axes[0]
    models = [
        ("Additive\nRidge\n(25p)", "Additive_Ridge_Ceiling"),
        ("Greedy\n2-Way\n(301p)", "Greedy_2Way_Crystal"),
        ("Blackbox\nMLP\n(19,841p)", "Blackbox_MLP"),
        ("Fluid-Wormhole\nPure Crystal\n(4p: 4,960x)", "FluidWormhole_PureSymbolicCrystal"),
    ]
    labels = [m[0] for m in models]
    r2_all = [t3a[m[1]]["test_r2"] for m in models]
    r2_rare = [t3a[m[1]]["rare_4and_r2"] for m in models]

    x = np.arange(len(models))
    w = 0.36
    b1 = ax.bar(x - w / 2, r2_all, w, label="Overall Test $R^2$", color="#0072B2", edgecolor="white", linewidth=0.6)
    b2 = ax.bar(x + w / 2, r2_rare, w, label="Rare 4-AND Tail $R^2$ (6.25%)", color="#E69F00", edgecolor="white", linewidth=0.6)

    ax.axhline(0.0, color="#444444", linewidth=0.8, linestyle="-")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Held-Out Test $R^2$")
    ax.set_ylim(-0.68, 1.40)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("A. Hidden 3-XOR + Rare 4-AND Barrier\n(Law 1 Fluid-Wormhole -> Pure Symbolic Crystal)", pad=8)

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            y_off = 0.025 if val >= 0 else -0.025
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + y_off,
                f"{val:+.2f}",
                ha="center", va=va, fontsize=7.8, fontweight="bold", color="#222222",
            )

    null_fwer = 100.0 * t3a["null_control_20x"]["fwer"]
    rec_n = t3a["mean_true_recovered_of_3"]
    ax.text(
        0.03, 0.97,
        f"Exact Symbolic Recovery: {rec_n:.1f}/3 atoms, 0 false\n20x Permuted Null FWER: {null_fwer:.1f}%",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#EDF6FC", edgecolor="#0072B2", linewidth=0.8),
    )
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # --------------------------------------------------------------------------
    # PANEL B: Task 3B — Dyck-2 + Arithmetic AST Verification (Wall 4)
    # --------------------------------------------------------------------------
    ax = axes[1]
    curves = t3b["curves"]
    style_map = [
        ("Random_Router", "Random", "#888888", ":", 1.6),
        ("Entropy_Only", "Entropy Only", "#D55E00", "--", 2.0),
        ("ZeroLabel_RawOOD", "ZL Raw OOD", "#CC79A7", "-.", 1.7),
        ("ZeroLabelCollisionRouter", "ZL Collision ($p_{T0}$)", "#009E73", "-", 2.6),
        ("Oracle_UpperBound", "Oracle Bound", "#222222", ":", 1.8),
    ]
    for key, label, col, ls, lw in style_map:
        if key not in curves:
            continue
        c = curves[key]
        b_pct = np.asarray(c["budgets"]) * 100.0
        err_pct = np.asarray(c["err_curve"]) * 100.0
        ax.plot(b_pct, err_pct, label=f"{label} ({c['aurc']:.3f})", color=col, linestyle=ls, linewidth=lw)

    ax.set_xlim(0, 60)
    ax.set_ylim(-1.0, 36.5)
    ax.set_xlabel("Tier-1 Exact AST Parser Escalation Budget (%)")
    ax.set_ylabel("Verification Error Rate (%)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_title("B. Nested Dyck-2 + Arithmetic AST Verification\n(Wall 4 Zero-Label Inference-Time Routing)", pad=8)
    ax.legend(title="Router (AURC $\\downarrow$)", title_fontsize=7.4, loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.3)

    clean_abs = 100.0 * t3b["clean_null_abstention"]
    cross_ent = 100.0 * t3b["cross_bracket_err_ent_20pct"]
    cross_zl = 100.0 * t3b["cross_bracket_err_zl_20pct"]
    ax.text(
        0.02, 0.97,
        f"Clean Null Abstention: {clean_abs:.2f}%\n"
        f"Cross-Brk@20%: {cross_ent:.0f}% -> {cross_zl:.0f}%",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EDF9F4", edgecolor="#009E73", linewidth=0.8),
    )

    # --------------------------------------------------------------------------
    # PANEL C: Task 3C — Live Unified API Law 2 (warp_gate='fixed' vs 'kraft')
    # --------------------------------------------------------------------------
    ax = axes[2]
    cats = [
        "Standard Null\nLW FWER (%)\n(20 trials)",
        "Low-Cost Stress\nNull LW FWER (%)\n(20 trials)",
        "Masked Rare-Tail\nBarrier Recovery (%)\n(10 trials)",
    ]
    fixed_vals = [
        100.0 * t3c["fixed_null_lw_fwer"],
        100.0 * t3c["stress_fixed_lw_fwer"],
        100.0 * t3c["fixed_barrier_recovery"],
    ]
    kraft_vals = [
        100.0 * t3c["kraft_null_lw_fwer"],
        100.0 * t3c["stress_kraft_lw_fwer"],
        100.0 * t3c["kraft_barrier_recovery"],
    ]

    x3 = np.arange(len(cats))
    w3 = 0.35
    bf = ax.bar(x3 - w3 / 2, fixed_vals, w3, label='warp_gate="fixed" (default)', color="#D55E00", edgecolor="white", linewidth=0.6)
    bk = ax.bar(x3 + w3 / 2, kraft_vals, w3, label='warp_gate="kraft" (Law 2)', color="#0072B2", edgecolor="white", linewidth=0.6)

    ax.axhline(5.0, color="#666666", linestyle=":", linewidth=1.0, label="Nominal $\\alpha = 5\\%$ FWER cap")
    ax.set_xticks(x3)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("C. Live Unified API Homotopy Landscape Warp\n(Law 2 Zero-Val-Peeking Kraft Guard)", pad=8)

    for bars in (bf, bk):
        for bar in bars:
            val = bar.get_height()
            y_pos = val + 2.2 if val >= 5.0 else 6.8
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{val:.0f}%",
                ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#222222",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85),
            )

    ax.text(
        0.03, 0.72,
        f"Barrier Power Preserved:\n"
        f"fixed $\\Delta$MDL = {t3c['fixed_mean_delta_mdl_bits']:+.1f}b (rare {t3c['fixed_mean_rare_nll_drop']:+.2f}b)\n"
        f"kraft $\\Delta$MDL = {t3c['kraft_mean_delta_mdl_bits']:+.1f}b (rare {t3c['kraft_mean_rare_nll_drop']:+.2f}b)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF8ED", edgecolor="#D55E00", linewidth=0.8),
    )
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.7)

    fig.suptitle(
        "Stage 3 Cross-Domain Symbolic Reasoning & Live Unified-API Verification of Laws 1–3",
        fontsize=12.0, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    png_path = FIG_DIR / "stage3_symbolic_and_unified_api.png"
    pdf_path = FIG_DIR / "stage3_symbolic_and_unified_api.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[PLOT] Saved {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
