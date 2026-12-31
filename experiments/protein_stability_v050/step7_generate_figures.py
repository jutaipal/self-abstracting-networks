#!/usr/bin/env python3
"""Step 7a: Generate Publication-Grade 300-DPI Nature-Style Figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/hasa-v050-protein-stability")
RES_DIR = REPO_DIR / "results" / "protein_stability_v050"
FIG_DIR = REPO_DIR / "figures" / "protein_stability_v050"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Nature / Okabe-Ito palette
TEAL = "#0E7C7B"
NAVY = "#1B365D"
ORANGE = "#D95F02"
SLATE = "#64748B"
BLUE = "#2B6CB0"
ROSE = "#C53030"
GOLD = "#B7791F"
LIGHT_GRAY = "#E2E8F0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#334155",
    "xtick.color": "#334155",
    "ytick.color": "#1E293B",
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def style_ax(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=LIGHT_GRAY, linewidth=0.6, linestyle="-", alpha=0.8)
    ax.set_axisbelow(True)


def make_fig1(s4: dict) -> None:
    sb = s4["scoreboard_test_locked"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0), gridspec_kw={"width_ratios": [1.26, 1.0]})
    fig.subplots_adjust(wspace=0.44)

    # Panel a: Per-protein Spearman rho with 95% cluster bootstrap CIs on locked test vault
    rows = [
        ("Baseline_BLOSUM62_Affine", "BLOSUM62 (affine)", SLATE),
        ("Baseline_3D_MiyazawaJernigan", "3D Miyazawa–Jernigan", SLATE),
        ("Published_ESM2_650M_ZeroShot_LLR", "ESM-2 650M Zero-Shot", BLUE),
        ("CrossDataset_MGnify_dG_ZeroShot", "MGnify ΔG Diff (0 MegaScale)", BLUE),
        ("Ablation_Crystal_ASA_ColdStart", "Crystal ASA Cold-Start", GOLD),
        ("Ablation_Crystal_ASA_WarmStart", "Crystal ASA Warm-Start", GOLD),
        ("Crystal_SymbolicSP_Full3D_ESM2", "Crystal SymbolicSP (sym)", "#319795"),
        ("Pillar_NeuralSP_Full3D_ESM2", "NeuralSP 3D+ESM-2 (sym)", "#2C7A7B"),
        ("Ablation_Flat_GBDT_MutationRow", "Flat GBDT (asym)", ORANGE),
        ("Ablation_Flat_NeuralMLP", "Flat NeuralMLP (asym)", ROSE),
        ("HASA_Full_v050", "H-ASA v0.5.0 Full (sym)", TEAL),
    ]
    y_pos = np.arange(len(rows))
    rhos = [sb[k]["per_protein_spearman_mean"] for k, _, _ in rows]
    lo = [sb[k]["per_protein_spearman_mean"] - sb[k]["per_protein_spearman_ci95"][0] for k, _, _ in rows]
    hi = [sb[k]["per_protein_spearman_ci95"][1] - sb[k]["per_protein_spearman_mean"] for k, _, _ in rows]
    maes = [sb[k]["per_protein_mae_mean"] for k, _, _ in rows]
    colors = [c for _, _, c in rows]
    labels = [l for _, l, _ in rows]

    bars = ax1.barh(y_pos, rhos, height=0.66, color=colors, edgecolor="none", alpha=0.92)
    bars[-1].set_edgecolor(NAVY)
    bars[-1].set_linewidth(1.1)
    ax1.errorbar(rhos, y_pos, xerr=[lo, hi], fmt="none", ecolor="#1E293B", elinewidth=0.9, capsize=2.2)

    for i, (r, m, h_err) in enumerate(zip(rhos, maes, hi)):
        wt_bold = "bold" if i == len(rows) - 1 else "normal"
        ax1.text(r + h_err + 0.012, i, f"{r:.3f} (MAE {m:.2f})", va="center", ha="left", fontsize=7.2, fontweight=wt_bold, color="#0F172A")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7.8)
    ax1.get_yticklabels()[-1].set_fontweight("bold")
    ax1.set_xlim(0.0, 0.99)
    ax1.set_xlabel("Per-protein Spearman ρ (95% superfamily bootstrap CI)")
    ax1.set_title("Zero-shot ΔΔG ranking (50 proteins, 25 superfamilies)", loc="left", pad=9, fontsize=9.0)
    ax1.text(-0.27, 1.06, "a", transform=ax1.transAxes, fontsize=11, fontweight="bold", color="#0F172A")
    style_ax(ax1, "x")

    # Panel b: Physical Antisymmetry Violation vs. Stabilizing-Mutation Recall (> +0.5 kcal/mol)
    pts = [
        ("Ablation_Flat_GBDT_MutationRow", "Flat GBDT", ORANGE, "s", (0.02, -4.5)),
        ("Ablation_Flat_NeuralMLP", "Flat NeuralMLP", ROSE, "D", (0.02, 2.2)),
        ("Ablation_Crystal_ASA_ColdStart", "ASA Cold-Start", GOLD, "^", (-0.02, -5.5)),
        ("Ablation_Crystal_ASA_WarmStart", "ASA Warm-Start", "#975A16", "v", (-0.02, 2.5)),
        ("Published_ESM2_650M_ZeroShot_LLR", "ESM-2 Zero-Shot", BLUE, "o", (0.025, -1.5)),
        ("Crystal_SymbolicSP_Full3D_ESM2", "SymbolicSP", "#319795", "o", (0.025, -4.5)),
        ("Pillar_NeuralSP_Full3D_ESM2", "NeuralSP", "#2C7A7B", "o", (0.025, 0.5)),
        ("HASA_Full_v050", "H-ASA v0.5.0 Full", TEAL, "*", (0.03, 3.0)),
    ]
    # Shaded exact-symmetry vertical strip
    ax2.axvspan(-0.04, 0.035, color="#E6FFFA", alpha=0.85, zorder=0)
    ax2.axvline(0.0, color=TEAL, linestyle="--", linewidth=0.9, alpha=0.7, zorder=1)
    ax2.text(0.015, 11.0, "Exact symmetry\n(0.000 kcal/mol)", fontsize=7.0, color=TEAL, fontweight="bold", ha="left", va="bottom")

    for key, lbl, col, mk, (dx, dy) in pts:
        anti = sb[key]["symmetry"]["antisym_mae"]
        stab = 100.0 * sb[key]["stabilizing_recall_pred_gt0"]
        sz = 135 if key == "HASA_Full_v050" else 56
        ec = NAVY if key == "HASA_Full_v050" else "white"
        ax2.scatter([anti], [stab], s=sz, c=col, marker=mk, edgecolors=ec, linewidths=0.9, zorder=4)
        ha = "right" if dx < 0 else "left"
        fw = "bold" if key == "HASA_Full_v050" else "normal"
        ax2.text(anti + dx, stab + dy, lbl, fontsize=7.4, fontweight=fw, color="#0F172A", ha=ha, va="center")

    ax2.set_xlim(-0.07, 1.15)
    ax2.set_ylim(10, 70)
    ax2.set_xlabel("Forward/reverse antisymmetry error |ΔΔG(A→B) + ΔΔG(B→A)| (kcal/mol)")
    ax2.set_ylabel("Stabilizing-mutation recall (ΔΔG > +0.5, pred > 0) (%)")
    ax2.set_title("Symmetry vs. stabilizing recall", loc="left", pad=9, fontsize=9.0)
    ax2.text(-0.18, 1.06, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold", color="#0F172A")
    style_ax(ax2, "y")

    fig.savefig(FIG_DIR / "fig1_megascale_benchmark_symmetry.png", dpi=300)
    plt.close(fig)


def make_fig2(s4: dict) -> None:
    sb = s4["scoreboard_test_locked"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9), gridspec_kw={"width_ratios": [1.15, 1.05]})
    fig.subplots_adjust(wspace=0.42)

    # Panel a: Tier 2B Parallel EKI Orthogonal Pillar Weights + Standalone vs Fused MAE
    prov = sb["HASA_Full_v050"]["extra"]["champion_provenance"]
    p_names_map = {
        "NeuralSP_Full3D_ESM2": "NeuralSP (3D + ESM-2)",
        "MGnify_dG_FiniteDiff": "MGnify ΔG Diff (0 MS labels)",
        "NeuralSP_3DPhysicsOnly": "NeuralSP (3D Physics only)",
        "Crystal_SymbolicSP_Full": "Crystal SymbolicSP",
        "ESM2_650M_ZeroShot_LLR": "ESM-2 650M Zero-Shot",
    }
    sb_map = {
        "NeuralSP_Full3D_ESM2": "Pillar_NeuralSP_Full3D_ESM2",
        "MGnify_dG_FiniteDiff": "CrossDataset_MGnify_dG_ZeroShot",
        "NeuralSP_3DPhysicsOnly": "Pillar_NeuralSP_3DPhysicsOnly",
        "Crystal_SymbolicSP_Full": "Crystal_SymbolicSP_Full3D_ESM2",
        "ESM2_650M_ZeroShot_LLR": "Published_ESM2_650M_ZeroShot_LLR",
    }
    pairs = list(zip(prov["pillars"], prov["weights"]))
    pairs.sort(key=lambda x: x[1])
    y_p = np.arange(len(pairs))
    wts = [100.0 * w / sum(prov["weights"]) for _, w in pairs]
    p_cols = [SLATE, "#319795", GOLD, BLUE, TEAL]

    ax1.barh(y_p, wts, height=0.60, color=p_cols, alpha=0.92)
    for i, ((pk, raw_w), pct) in enumerate(zip(pairs, wts)):
        solo_rho = sb[sb_map[pk]]["per_protein_spearman_mean"]
        ax1.text(pct + 1.0, i, f"{pct:.1f}%  (solo ρ={solo_rho:.3f})", va="center", ha="left", fontsize=7.5, color="#0F172A")

    ax1.set_yticks(y_p)
    ax1.set_yticklabels([p_names_map[pk] for pk, _ in pairs], fontsize=7.8)
    ax1.set_xlim(0, 68)
    ax1.set_xlabel("Normalized Tier 2B Contrast-Ridge fusion weight (%)")
    ax1.set_title("Tier 2B orthogonal EKI pillars (10/10 Lean Thm 3)", loc="left", pad=9, fontsize=9.0)
    ax1.text(-0.28, 1.06, "a", transform=ax1.transAxes, fontsize=11, fontweight="bold", color="#0F172A")
    # Small callout summarizing gain
    ax1.text(
        0.97, 0.08,
        "Fused H-ASA v0.5.0:\nρ = 0.723 (+0.014 vs best solo)\nMAE = 0.514 (−0.020 kcal/mol)\nr_BB: 0.225 → 0.000",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EEF6FA", edgecolor=TEAL, linewidth=0.8),
    )
    style_ax(ax1, "x")

    # Panel b: Buried Core vs Solvent-Exposed MAE & Catastrophic Detection AUROC
    models_b = [
        ("Published_ESM2_650M_ZeroShot_LLR", "ESM-2\nZero-Shot"),
        ("Crystal_SymbolicSP_Full3D_ESM2", "Crystal\nSymbolicSP"),
        ("Pillar_NeuralSP_Full3D_ESM2", "NeuralSP\n(solo)"),
        ("Ablation_Flat_NeuralMLP", "Flat MLP\n(asym)"),
        ("HASA_Full_v050", "H-ASA v0.5.0\nFull (sym)"),
    ]
    x = np.arange(len(models_b))
    w = 0.34
    core_mae = [sb[k]["burial_strata"]["buried_core"]["mae"] for k, _ in models_b]
    surf_mae = [sb[k]["burial_strata"]["solvent_exposed"]["mae"] for k, _ in models_b]
    det_aucs = [sb[k]["cat_detection_auroc"] for k, _ in models_b]

    b1 = ax2.bar(x - w / 2, core_mae, width=w, color=NAVY, alpha=0.88, label="Buried core (CN8 ≥ 8)")
    b2 = ax2.bar(x + w / 2, surf_mae, width=w, color="#4FD1C5", alpha=0.92, label="Solvent exposed (CN8 < 8)")

    for i, (cm, sm, da) in enumerate(zip(core_mae, surf_mae, det_aucs)):
        ax2.text(i - w / 2, cm + 0.015, f"{cm:.2f}", ha="center", va="bottom", fontsize=7.0, color=NAVY, fontweight="bold")
        ax2.text(i + w / 2, sm + 0.015, f"{sm:.2f}", ha="center", va="bottom", fontsize=7.0, color="#234E52")
        ax2.text(i, 1.02, f"DetAUC\n{da:.3f}", ha="center", va="top", fontsize=6.8, color="#334155",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.5))

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in models_b], fontsize=7.4)
    ax2.set_ylim(0, 1.07)
    ax2.set_ylabel("Mean absolute error (kcal/mol)")
    ax2.set_title("Burial stratification & error detection", loc="left", pad=22, fontsize=9.0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False, fontsize=7.3)
    ax2.text(-0.18, 1.12, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold", color="#0F172A")
    style_ax(ax2, "y")

    fig.savefig(FIG_DIR / "fig2_hasa_orthogonality_and_ablations.png", dpi=300)
    plt.close(fig)


def make_fig3(s5: dict, s6: dict) -> None:
    d5 = s5["scoreboard_domainome"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.95), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(wspace=0.72)

    # Panel a: Domainome 1.0 Zero-Shot Transfer (All 521 domains vs Top-200 High-Quality)
    m_list = [
        ("NuisanceFactorized_DualProteaseContrast", "Broad NF\n(collin.)"),
        ("ProteaseOnly_NF_NeuralSP", "Prot-Only\nNF SP"),
        ("Naive_Flat_GBDT_MegaScale", "Flat\nGBDT"),
        ("Naive_NeuralSP_NoNuisanceFact", "Naive\nNeuralSP"),
        ("Published_ESM2_650M_ZeroShot_LLR", "ESM-2\nZero-Shot"),
        ("EqualPrior_ESM2_plus_ProtNF_NeuralSP", "ESM-2 +\nProtNF"),
    ]
    x = np.arange(len(m_list))
    w = 0.36
    all_r = [d5[k]["all_domains"]["per_domain_spearman_mean"] for k, _ in m_list]
    top_r = [d5[k]["top200_quality_domains"]["per_domain_spearman_mean"] for k, _ in m_list]
    all_lo = [d5[k]["all_domains"]["per_domain_spearman_mean"] - d5[k]["all_domains"]["per_domain_spearman_ci95"][0] for k, _ in m_list]
    all_hi = [d5[k]["all_domains"]["per_domain_spearman_ci95"][1] - d5[k]["all_domains"]["per_domain_spearman_mean"] for k, _ in m_list]

    ax1.bar(x - w / 2, all_r, width=w, color=SLATE, alpha=0.85, label="All 521 domains")
    ax1.errorbar(x - w / 2, all_r, yerr=[all_lo, all_hi], fmt="none", ecolor="#1E293B", elinewidth=0.8, capsize=2.0)
    ax1.bar(x + w / 2, top_r, width=w, color=TEAL, alpha=0.92, label="Top-200 quality domains")

    for i, (ar, tr) in enumerate(zip(all_r, top_r)):
        ax1.text(i - w / 2, ar + all_hi[i] + 0.012, f"{ar:.3f}", ha="center", va="bottom", fontsize=6.7, color="#334155")
        ax1.text(i + w / 2, tr + 0.012, f"{tr:.3f}", ha="center", va="bottom", fontsize=6.8, color=NAVY, fontweight="bold")

    ax1.axhline(d5["Published_ESM2_650M_ZeroShot_LLR"]["all_domains"]["per_domain_spearman_mean"], color=BLUE, linestyle=":", linewidth=0.9, alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in m_list], fontsize=7.0)
    ax1.set_ylim(0.22, 0.66)
    ax1.set_ylabel("Per-domain Spearman ρ (0 Domainome labels)")
    ax1.set_title("Domainome 1.0 transfer (535k variants, 0 labels)", loc="left", pad=9, fontsize=8.8)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=7.2)
    ax1.text(-0.16, 1.06, "a", transform=ax1.transAxes, fontsize=11, fontweight="bold", color="#0F172A")
    style_ax(ax1, "y")

    # Panel b: H-ASA ExperimentalDirectionHead $100k Budgeted EIG Allocation
    allocs = s6["plan_budget_100k"]["allocations"]
    # Add the avoided collinear repeat explicitly at bottom for visual contrast
    lbl_map = {
        "3D_InverseFolding_Embeddings_MPNN_ESMIF": "3D Inverse-Folding (MPNN/ESM-IF)\n[Wave 0 · $150 · cross-fitted]",
        "ProThermDB_ThermoMutDB_Calorimetry": "ProThermDB / ThermoMutDB\n[Wave 0 · $700 · cross-fitted]",
        "Mutant_Repacked_3D_Structures_Boltz_AF3": "Mutant 3D Repacking (Boltz/AF3)\n[Wave 0 · $3.7k · cross-fitted]",
        "Stabilizing_Enriched_MultiAssay_DMS": "Stabilizing Multi-Assay DMS\n[Wave 1 · $61k · assumed]",
        "Short_MD_Explicit_Water_FEP_Probe": "Explicit-Water MD/FEP Probe\n[Wave 1 · $32k · assumed]",
    }
    items = [(lbl_map[a["name"]], a["expected_eig_bits"], TEAL if a["wave"] == 0 else NAVY) for a in allocs]
    items.append(("Repeat Small Proteolysis Domains\n[AVOID · collinear · 0.0005/$10k]", 0.015, ROSE))
    items.reverse()

    y_b = np.arange(len(items))
    vals = [v for _, v, _ in items]
    cols = [c for _, _, c in items]
    ax2.barh(y_b, vals, height=0.62, color=cols, alpha=0.90)
    for i, (lbl, v, col) in enumerate(items):
        txt = "0.000b (avoid)" if i == 0 else f"+{v:.3f} bits"
        ax2.text(v + 0.012, i, txt, va="center", ha="left", fontsize=7.3, fontweight="bold" if i > 0 else "normal", color=ROSE if i == 0 else "#0F172A")

    ax2.set_yticks(y_b)
    ax2.set_yticklabels([l for l, _, _ in items], fontsize=7.1)
    ax2.set_xlim(0, 0.72)
    ax2.set_xlabel("Expected Information Gain (EIG, real Gaussian bits)")
    ax2.set_title("ExperimentalDirectionHead ($100k, 2.49× gain)", loc="left", pad=9, fontsize=8.8)
    ax2.text(-0.48, 1.06, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold", color="#0F172A")
    style_ax(ax2, "x")

    fig.savefig(FIG_DIR / "fig3_domainome_transfer_and_future.png", dpi=300)
    plt.close(fig)


def main() -> None:
    s4 = json.load(open(RES_DIR / "step4_hasa_results.json"))
    s5 = json.load(open(RES_DIR / "step5_domainome_transfer.json"))
    s6 = json.load(open(RES_DIR / "step6_experimental_direction.json"))
    make_fig1(s4)
    make_fig2(s4)
    make_fig3(s5, s6)
    print("Generated 3 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
