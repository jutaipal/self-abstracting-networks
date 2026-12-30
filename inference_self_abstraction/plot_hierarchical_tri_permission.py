#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figure for Hierarchical Tri-Permission Reversible ITSA."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "runs" / "hierarchical_tri_permission" / "hierarchical_tri_permission_results.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    d = json.loads(DATA_PATH.read_text(encoding="utf-8"))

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

    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.8), dpi=300)
    fig.patch.set_facecolor("white")

    c_gray = "#7f8c8d"
    c_red = "#d64541"
    c_orange = "#e67e22"
    c_blue = "#2e86de"
    c_teal = "#10ac84"
    c_purple = "#7d5fff"

    # ------------------------------------------------------------------
    # Panel A: C1 Correlated-Difference Trap (r = 0.96)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    c1 = d["c1_correlated_difference"]
    m1_keys = ["Static_Pooled", "Online_LMS", "ADWIN_Ridge", "Full_Kalman", "HierarchicalTriPerm_ITSA"]
    m1_lbls = ["Static\nPooled", "Online\nLMS", "ADWIN\nRidge", "Full\nKalman", "HierTriPerm\nITSA"]
    x1 = np.arange(len(m1_keys))
    rmse1 = [c1[k]["post_late_rmse"] for k in m1_keys]
    null1 = [c1[k]["pre_null_drift"] for k in m1_keys]
    w = 0.38
    b1 = ax.bar(x1 - w / 2, rmse1, width=w, color=[c_gray, c_orange, c_orange, c_blue, c_teal], label="Post-Shift Late RMSE")
    b2 = ax.bar(x1 + w / 2, null1, width=w, color="#2c3e50", alpha=0.80, label="Pre-Shift Null Drift")
    for rect, v in zip(b1, rmse1):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for rect, v in zip(b2, null1):
        if v > 0.02:
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x1)
    ax.set_xticklabels(m1_lbls)
    ax.set_ylabel("Error / Drift (RMSE)")
    ax.set_ylim(0, 2.85)
    ax.set_title("A. Correlated-Difference Trap (r = 0.96)")
    ax.legend(loc="upper right", frameon=False)
    ax.text(0.03, 0.92, "ITSA CatErr: 0.0% vs\n54.6% Pooled / 2.5% Kalman", transform=ax.transAxes,
            fontsize=7.8, va="top", bbox=dict(boxstyle="round,pad=0.25", fc="#eefaf5", ec=c_teal, lw=0.8))

    # ------------------------------------------------------------------
    # Panel B: C2 Gradual Continuous Cosine Drift (1,000 steps)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    c2 = d["c2_gradual_cosine_drift"]
    m2_keys = ["Static_Base", "FrozenEdit_ITSA_NoKalman", "ADWIN_Ridge_OraclePair", "Full_Kalman_OraclePair", "HierarchicalTriPerm_DualRate"]
    m2_lbls = ["Static\nBase", "Frozen\nITSA", "ADWIN\n(Oracle)", "Kalman\n(Oracle)", "Dual-Rate\nITSA"]
    x2 = np.arange(len(m2_keys))
    pr2 = [c2[k]["pair_rmse"] for k in m2_keys]
    ad2 = [c2[k]["anchor_drift"] for k in m2_keys]
    b1 = ax.bar(x2 - w / 2, pr2, width=w, color=[c_gray, c_red, c_orange, c_blue, c_teal], label="Drifting Pair RMSE")
    b2 = ax.bar(x2 + w / 2, ad2, width=w, color="#8e44ad", alpha=0.80, label="Uncollided Anchor Drift")
    for rect, v in zip(b1, pr2):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for rect, v in zip(b2, ad2):
        if v > 0.02:
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x2)
    ax.set_xticklabels(m2_lbls)
    ax.set_ylabel("Error / Drift (RMSE)")
    ax.set_ylim(0, 2.48)
    ax.set_title("B. Continuous Cosine Drift (1,000 Steps)")
    ax.legend(loc="upper right", frameon=False)
    ax.text(0.03, 0.92, "De novo refined feat_4 → and_4_5\nAnchor=0.000, Null=0.000", transform=ax.transAxes,
            fontsize=7.7, va="top", bbox=dict(boxstyle="round,pad=0.25", fc="#eefaf5", ec=c_teal, lw=0.8))

    # ------------------------------------------------------------------
    # Panel C: C3 Misleading Early Evidence Trap (20 seeds)
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    c3 = d["c3_misleading_early_evidence"]
    cats3 = ["Eager\nSingle-Perm", "Online\nLMS", "Tri-Permission\nITSA"]
    contam3 = [c3["eager_post_prefix_contamination"], c3["lms_post_prefix_contamination"], c3["tri_post_prefix_contamination"]]
    x3 = np.arange(3)
    bars3 = ax.bar(x3, contam3, width=0.52, color=[c_red, c_orange, c_teal])
    for rect, v in zip(bars3, contam3):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x3)
    ax.set_xticklabels(cats3)
    ax.set_ylabel("Post-Prefix Contamination RMSE (t=28..120)")
    ax.set_ylim(0, 0.48)
    ax.set_title("C. Misleading Early Evidence (t < 28, 20 Seeds)")
    ax.text(0.46, 0.92,
            f"Eager False PREDICT: {100*c3['eager_false_predict_rate']:.0f}%\n"
            f"Tri-Perm Retained: {100*c3['tri_investigated_or_retained_rate']:.0f}%\n"
            f"Tri-Perm False PREDICT: {100*c3['tri_false_predict_rate']:.0f}%",
            transform=ax.transAxes, fontsize=8.0, va="top",
            bbox=dict(boxstyle="round,pad=0.28", fc="#eefaf5", ec=c_teal, lw=0.8))

    # ------------------------------------------------------------------
    # Panel D: C4 Long-Horizon (2,400-Step, 8-Episode) Accounting
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    c4 = d["c4_long_horizon_hierarchical"]
    m4_keys = ["Static_Base", "Full_Kalman_Linear", "ADWIN_Resetting_Ridge", "FlatDormant_ITSA", "HierarchicalTriPerm_ITSA"]
    m4_lbls = ["Static\nBase", "Full\nKalman", "ADWIN\nRidge", "Flat\nDormant", "HierTriPerm\nITSA"]
    x4 = np.arange(len(m4_keys))
    rmse4 = [c4[k]["rmse_2400"] for k in m4_keys]
    cat4 = [100.0 * c4[k]["cat_rate_2400"] for k in m4_keys]
    bars4 = ax.bar(x4, rmse4, width=0.55, color=[c_gray, c_blue, c_orange, c_purple, c_teal])
    for rect, v, cr in zip(bars4, rmse4, cat4):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.04, f"{v:.2f}\n({cr:.0f}%)",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x4)
    ax.set_xticklabels(m4_lbls)
    ax.set_ylabel("2,400-Step Causal RMSE (CatErr %)")
    ax.set_ylim(0, 2.55)
    ax.set_title("D. Long-Horizon 8-Episode Stream (2,400 Steps)")
    ht = c4["HierarchicalTriPerm_ITSA"]
    ft = c4["FlatDormant_ITSA"]
    ax.text(0.36, 0.93,
            f"Null FP: {ht['null_false_promotions']} | Blind XOR3 Invented: {ht['n_inventions']}\n"
            f"Hier vs Flat: {ft['wall_ms']/ht['wall_ms']:.2f}× faster, {ht['memory_compression_ratio']:.2f}× less mem\n"
            f"(Note: Ep7 parent-child cancellation favors Flat)",
            transform=ax.transAxes, fontsize=7.3, va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f7f5ff", ec=c_purple, lw=0.8))

    # ------------------------------------------------------------------
    # Panel E: C5A Uncertainty-Directed Active EIG (4-Way Confounded)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    c5a = d["c5_active_eig_and_real_grb2"]["c5a_4way_confounded"]
    vals5a = [c5a["Passive_Random"]["mean_queries_to_99pct"], c5a["Active_VersionSpace_EIG"]["mean_queries_to_99pct"]]
    bars5a = ax.bar([0, 1], vals5a, width=0.48, color=[c_gray, c_teal])
    for rect, v in zip(bars5a, vals5a):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f} queries", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Passive / Random\nObservation", "Active Version-Space\nEIG Query"])
    ax.set_ylabel("Mean Observations to 99% ID (15 Trials)")
    ax.set_ylim(0, 82)
    ax.set_title("E. Active EIG: 4-Way Confounded Hypotheses")
    speedup = vals5a[0] / max(vals5a[1], 1e-6)
    ax.text(0.45, 0.88, f"{speedup:.1f}× fewer observations\n(Median: 68.0 → 2.0)\nMatches Lean Thm 13",
            transform=ax.transAxes, fontsize=8.0, va="top",
            bbox=dict(boxstyle="round,pad=0.28", fc="#eefaf5", ec=c_teal, lw=0.8))

    # ------------------------------------------------------------------
    # Panel F: C5B External Real Human GRB2-SH3 (2VWF.pdb Blind Validation)
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    c5b = d["c5_active_eig_and_real_grb2"]["c5b_real_grb2_sh3_active_eig"]
    budgets = [500, 1500, 3000]
    rnd_p = [100.0 * c5b[f"B_{b}"]["Random_Query"]["blind_top20_pdb_8A_prec"] for b in budgets]
    eig_p = [100.0 * c5b[f"B_{b}"]["Active_EIG_Query"]["blind_top20_pdb_8A_prec"] for b in budgets]
    bg_rate = 100.0 * c5b["B_500"]["Random_Query"]["bg_contact_rate"]
    xf = np.arange(len(budgets))
    b1 = ax.bar(xf - w / 2, rnd_p, width=w, color=c_gray, label="Random Query")
    b2 = ax.bar(xf + w / 2, eig_p, width=w, color=c_blue, label="Active EIG (Blind to PDB)")
    ax.axhline(bg_rate, color=c_red, ls="--", lw=1.1, label=f"Background <8Å ({bg_rate:.1f}%)")
    for rect, v in zip(b1, rnd_p):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0)
    for rect, v in zip(b2, eig_p):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xf)
    ax.set_xticklabels([f"B = {b}" for b in budgets])
    ax.set_ylabel("Blind Top-20 Tertiary Contact <8Å (%)")
    ax.set_ylim(0, 48)
    ax.set_title("F. Real GRB2-SH3 Active EIG (Honest Regime Boundary)")
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)
    ax.text(0.03, 0.94, "B=500: Active EIG wins (35% vs 25%,\n2.2× more resolved pairs); B≥1500:\nRandom matches/beats (inflection bias)",
            transform=ax.transAxes, fontsize=7.1, va="top",
            bbox=dict(boxstyle="round,pad=0.23", fc="#fff8eb", ec=c_orange, lw=0.8))

    fig.suptitle(
        "Hierarchical Tri-Permission Reversible ITSA: 5 Discriminating Counterexamples, Long-Horizon Accounting & External GRB2-SH3",
        fontsize=12.2, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    png_path = FIG_DIR / "hierarchical_tri_permission_itsa.png"
    pdf_path = FIG_DIR / "hierarchical_tri_permission_itsa.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
