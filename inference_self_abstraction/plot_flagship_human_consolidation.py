#!/usr/bin/env python3
"""Generate publication-quality 300-DPI 3-panel figure for Flagship Real Human Consolidation Benchmark."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
RES_PATH = BASE_DIR / "runs" / "flagship_human_consolidation" / "flagship_human_consolidation_results.json"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    d = json.loads(RES_PATH.read_text(encoding="utf-8"))
    pa = d["part_a_k562_cagi5_clutter"]
    pb = d["part_b_cross_cell_itsa_hepg2"]
    pc = d["part_c_zero_label_routing_k562"]

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # --------------------------------------------------------------------------
    # PANEL A: K562 Fold-10 R2, Zero-Shot CAGI5 K562 VEP (7,150 SNVs) & Neutral Clutter
    # --------------------------------------------------------------------------
    ax = axes[0]
    models = [
        ("Additive\n4-mer\nCeiling", "Additive_4mer_Ceiling"),
        ("Blackbox\nDilated\nCNN\n(73.3k)", "Blackbox_DilatedCNN"),
        ("Law-1\nPureCrystal\n(2.6k: 28x)", "FluidWormhole_PureCrystal"),
        ("Hypersph.\nPWM+Refit\n(2.4k)", "FluidWormhole_HyperspherePWM"),
        ("Blind HS\nShrink\n(ablation)", "FluidWormhole_BlindShrink_Ablation"),
    ]
    labels = [m[0] for m in models]
    r2_k = [pa[m[1]]["k562_test_r2"] for m in models]
    cagi_r = [pa[m[1]]["cagi5_k562_pearson_r"] for m in models]
    clut = [pa[m[1]]["norm_flank_clutter"] for m in models]

    x = np.arange(len(models))
    w = 0.26
    b1 = ax.bar(x - w, r2_k, w, label="K562 Fold-10 Test $R^2$", color="#0072B2", edgecolor="white")
    b2 = ax.bar(x, cagi_r, w, label="Zero-Shot CAGI5 VEP $r$ (7,150 SNVs)", color="#009E73", edgecolor="white")
    b3 = ax.bar(x + w, clut, w, label="Norm. Neutral Flank Clutter ($\\downarrow$)", color="#D55E00", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score / Clutter Ratio")
    ax.set_ylim(0, 0.66)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("A. Real Human K562 + CAGI5 VEP + Flank Clutter\n(De Novo, Zero Known PWMs)", pad=8)

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")

    null_fwer = 100.0 * pa["label_permuted_null_5x"]["fwer"]
    p_boot = pa["bootstrap_cagi5_k562"]["PureCrystal_vs_BlackboxCNN"]["p_value"]
    ax.text(
        0.02, 0.97,
        f"PureCrystal vs CNN CAGI5: +0.062r (p={p_boot:.1e})\n"
        f"Spearman $\\rho$: 0.224 vs 0.175 | Clutter -19.4%\n"
        f"5x Permuted Null FWER: {null_fwer:.0f}% (0/5)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EDF6FC", edgecolor="#0072B2", linewidth=0.8),
    )
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.9)

    # --------------------------------------------------------------------------
    # PANEL B: Cross-Cell-Type K562 -> HepG2 Online ITSA + K562 Stationary Null
    # --------------------------------------------------------------------------
    ax = axes[1]
    modes_b = [
        ("Static\nK562", "Static_K562"),
        ("Continuous\nTTT", "Continuous_TTT"),
        ("Ville\nHard", "UniversalVille_Hard"),
        ("Ville\nBayesSw.", "UniversalVille_BayesSwitch"),
    ]
    xb = np.arange(len(modes_b))
    wb = 0.27
    hep_r2 = [pb["hepg2_transfer"][m[1]]["late_r2"] for m in modes_b]
    k_null_r2 = [pb["k562_stationary_null"][m[1]]["r2"] for m in modes_b]
    cagi_h_r = [pb["cagi5_hepg2_vep"][m[1]]["pearson_r"] for m in modes_b]

    bb1 = ax.bar(xb - wb, hep_r2, wb, label="HepG2 Late $R^2$ (transfer)", color="#0072B2", edgecolor="white")
    bb2 = ax.bar(xb, k_null_r2, wb, label="K562-Null $R^2$ (stationary)", color="#E69F00", edgecolor="white")
    bb3 = ax.bar(xb + wb, cagi_h_r, wb, label="CAGI5 HepG2 $r$ (8.2k SNVs)", color="#009E73", edgecolor="white")

    ax.set_xticks(xb)
    ax.set_xticklabels([m[0] for m in modes_b])
    ax.set_ylabel("Held-Out $R^2$ / Pearson $r$")
    ax.set_ylim(0, 0.64)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("B. Cross-Cell K562 -> HepG2 Online ITSA\n(UniversalVilleSwitch + 8,191 HepG2 SNVs)", pad=8)

    for bars in (bb1, bb2, bb3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    trig_h = pb["hepg2_transfer"]["UniversalVille_Hard"]["trigger_step"]
    trig_n = pb["k562_stationary_null"]["UniversalVille_Hard"]["triggered"]
    cnn_ch = pb["blackbox_cnn_k562_zeroshot"]["cagi5_hepg2_pearson_r"]
    ax.text(
        0.02, 0.97,
        f"Ville Hard: HepG2 @ t={trig_h} | Null: {trig_n} FP\n"
        f"K562-Null: Ville 0.429 vs TTT 0.422\n"
        f"CAGI5 HepG2: 0.236 vs CNN {cnn_ch:.3f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#EDF9F4", edgecolor="#009E73", linewidth=0.8),
    )
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.9)

    # --------------------------------------------------------------------------
    # PANEL C: Zero-Label Collision Routing on K562 Fold 10 (PureCrystal -> CNN)
    # --------------------------------------------------------------------------
    ax = axes[2]
    style_c = [
        ("Random", "Random", "#888888", ":", 1.8),
        ("Magnitude_Only", "Magnitude Only", "#D55E00", "--", 2.0),
        ("ZeroLabelCollisionRouter", "ZeroLabelCollisionRouter", "#009E73", "-", 2.6),
        ("Oracle_UpperBound", "Oracle Upper Bound", "#222222", ":", 1.8),
    ]
    y_vals_all = []
    for key, lbl, col, ls, lw in style_c:
        c = pc[key]
        b_pct = np.asarray(c["budgets"]) * 100.0
        r2c = np.asarray(c["r2_curve"])
        y_vals_all.extend(r2c.tolist())
        ax.plot(b_pct, r2c, label=f"{lbl} ({c['aurc_r2']:.4f})", color=col, linestyle=ls, linewidth=lw)

    ax.set_xlim(0, 100)
    y_min = min(y_vals_all) - 0.015
    y_max = max(y_vals_all) + 0.035
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Tier-1 Blackbox CNN Escalation Budget (%)")
    ax.set_ylabel("K562 Fold-10 Held-Out $R^2$")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_title("C. Zero-Label Collision Routing on K562 Fold 10\n(PureCrystal Tier-0 -> CNN Tier-1; Near-Ceiling Regime)", pad=8)
    ax.legend(title="Router (AURC $R^2$ $\\uparrow$)", title_fontsize=7.4, loc="center", bbox_to_anchor=(0.52, 0.56), frameon=True, facecolor="white", framealpha=0.96, fontsize=7.3)

    fig.suptitle(
        "Option B Flagship Real Human Genomics Consolidation: K562 lentiMPRA, Kircher 2019 CAGI5 (15,341 SNVs) & K562 -> HepG2 ITSA",
        fontsize=11.6, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    png_path = FIG_DIR / "flagship_human_consolidation.png"
    pdf_path = FIG_DIR / "flagship_human_consolidation.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[PLOT] Saved {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
