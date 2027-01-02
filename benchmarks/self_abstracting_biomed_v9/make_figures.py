"""Generate publication-grade 300-DPI figures for `Self_Abstracting_Biomed_V9_Report.pdf`."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_RES_PATH = _THIS_DIR / "results" / "biomed_v9_results.json"
_FIG_DIR = _THIS_DIR / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CBD5E1",
})


def make_fig1(data: dict) -> None:
    """Figure 1: HIV Data-Scaling Law (41,073 compounds) + Multi-Dialect Transfer Across 11 Clinical/Tox Endpoints."""
    exp1 = data["exp1_scale_and_multidialect"]
    sc = exp1["hiv_data_scaling"]["scales"]
    eps = exp1["multidialect_clinical"]["endpoints"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.35), gridspec_kw={"width_ratios": [1.0, 1.38]})

    # --- Panel A: HIV Data-Scaling Phase Transition ---
    keys_order = ["N_500", "N_2000", "N_8000", "N_20000", "N_FULL"]
    xs = [sc[k]["n_avail_mean"] for k in keys_order]

    curves = [
        ("Pure_SparseMPNN_12ch", "Pure Sparse MPNN (12-ch)", "#D97706", "s", "--"),
        ("Scratch_Crystal_Only", "Scratch Crystal (~1,600 ops)", "#64748B", "^", ":"),
        ("ZeroShot_MultiDialect_Macro", "Zero-Shot Multi-Dialect Macros", "#0F766E", "D", "-."),
        ("BiomedLangV9_EntropyMDL_Hybrid", "BiomedLangV9 TempCal+MDL Hybrid", "#1D4ED8", "o", "-"),
    ]
    for ak, lbl, col, mk, ls in curves:
        ys = [sc[k]["summary"][ak]["auroc_mean"] for k in keys_order]
        es = [sc[k]["summary"][ak]["auroc_std"] for k in keys_order]
        ax1.plot(xs, ys, marker=mk, linestyle=ls, linewidth=2.0 if "Hybrid" in ak else 1.55,
                 markersize=5.8, color=col, label=lbl, zorder=4 if "Hybrid" in ak else 3)
        ax1.fill_between(xs, np.array(ys) - np.array(es) * 0.5, np.array(ys) + np.array(es) * 0.5,
                         color=col, alpha=0.10)

    # Annotate final gap cleanly
    y_hyb_end = sc["N_FULL"]["summary"]["BiomedLangV9_EntropyMDL_Hybrid"]["auroc_mean"]
    y_mp_end = sc["N_FULL"]["summary"]["Pure_SparseMPNN_12ch"]["auroc_mean"]
    ax1.annotate(
        f"Full N=32.6k:\nHybrid {y_hyb_end:.3f}\nvs MPNN {y_mp_end:.3f}\n({y_hyb_end - y_mp_end:+.3f})",
        xy=(xs[-1], y_hyb_end), xytext=(xs[-2] * 0.36, y_hyb_end + 0.015),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.0),
        fontsize=7.2, fontweight="bold", color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.7),
    )

    ax1.set_xscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["500", "2k", "8k", "20k", "32.6k\n(Full)"], fontsize=7.8)
    ax1.set_ylim(0.47, 0.79)
    ax1.set_xlabel("Available Labeled Training + Confirm Compounds (Log Scale)")
    ax1.set_ylabel("Locked Unseen-Scaffold Test AUROC (~8.2k Mols)")
    ax1.set_title("A. HIV Antiviral Data-Scaling Law (41,073 Mols, 0% FD)")
    ax1.legend(loc="lower right", fontsize=7.0)
    ax1.grid(True, linestyle=":", alpha=0.45)

    # --- Panel B: 3-Dialect Transfer & TempCal Hybrid across key clinical/tox/organ endpoints ---
    ep_order = [
        ("ClinTox_CT_TOX", "ClinTox\n(1.5k)"),
        ("Tox21_SR-MMP", "SR-MMP\n(5.8k)"),
        ("Tox21_NR-AhR", "NR-AhR\n(6.5k)"),
        ("Tox21_SR-p53", "SR-p53\n(6.8k)"),
        ("Tox21_SR-ARE", "SR-ARE\n(5.8k)"),
        ("BBBP", "BBBP\n(2.0k)"),
        ("BACE", "BACE\n(1.5k)"),
        ("SIDER_Hepatobiliary", "SIDER\nLiver"),
        ("SIDER_Renal", "SIDER\nRenal"),
    ]
    bx = np.arange(len(ep_order))
    w = 0.20
    bar_arms = [
        ("Pure_SparseMPNN_12ch", "Pure MPNN (12-ch)", "#D97706", -1.5 * w),
        ("ZeroShot_PhysChem_Only", "Zero-Shot PhysChem", "#94A3B8", -0.5 * w),
        ("ZeroShot_MultiDialect_Macro", "Zero-Shot 3-Dialect", "#0F766E", 0.5 * w),
        ("BiomedLangV9_EntropyMDL_Hybrid", "V9 TempCal+MDL Hybrid", "#1D4ED8", 1.5 * w),
    ]
    for ak, lbl, col, dx in bar_arms:
        vals = [eps[k]["summary"][ak]["auroc_mean"] for k, _ in ep_order]
        bars = ax2.bar(bx + dx, vals, width=w, color=col, edgecolor="#1E293B", linewidth=0.45, label=lbl)
        if ak == "BiomedLangV9_EntropyMDL_Hybrid":
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2 + 0.03, v + 0.016, f"{v:.2f}", ha="center", va="bottom",
                         fontsize=6.5, fontweight="bold", color="#1E3A8A")

    ax2.set_xticks(bx)
    ax2.set_xticklabels([l for _, l in ep_order], fontsize=7.4)
    ax2.set_ylim(0.45, 1.08)
    ax2.set_ylabel("Held-Out Murcko Scaffold Test AUROC (5 Splits)")
    ax2.set_title("B. Three-Dialect Transfer & TempCal Hybrid (0/55 Null FD)")
    ax2.legend(loc="upper right", ncol=2, fontsize=6.9)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout(pad=1.2)
    fig.savefig(_FIG_DIR / "fig1_hiv_scaling_and_multidialect.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    """Figure 2: Experiment 2 — True Exact-ID Cross-Scale Biomedical Knowledge Graph Integration."""
    kg = data["exp2_tripartite_biomed_kg"]
    t2a = kg["task2a_drugbank_tripartite"]
    t2b = kg["task2b_decagon_x_human_ppi"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.15))

    # --- Panel A: DrugBank Tripartite Polypharmacy (Transductive + Cold-Start Unseen Drug) ---
    reg_a = ["Transductive DDI\n(Known Drugs, Edge Split)", "Inductive Cold-Start\n(Unseen Drugs, 0 DDI Edges)"]
    xa = np.arange(2)
    w = 0.19
    arms_a = [
        ("SingleScale_DDI_Only", "Single-Scale DDI Only", "#94A3B8", -1.5 * w),
        ("CrossScale_DDI_Plus_DTI", "+ UniProt Drug-Target (DTI)", "#0F766E", -0.5 * w),
        ("CrossScale_Tripartite_Crystal", "+ DTI + MeSH Disease (Crystal)", "#0284C7", 0.5 * w),
        ("CrossScale_Tripartite_Hybrid", "Tripartite Hybrid (Crystal+MLP)", "#1D4ED8", 1.5 * w),
    ]
    for ak, lbl, col, dx in arms_a:
        vals = [
            t2a["transductive_edge_split"]["summary"][ak]["auroc_mean"],
            t2a["inductive_cold_start_drug"]["summary"][ak]["auroc_mean"],
        ]
        errs = [
            t2a["transductive_edge_split"]["summary"][ak]["auroc_std"],
            t2a["inductive_cold_start_drug"]["summary"][ak]["auroc_std"],
        ]
        bars = ax1.bar(xa + dx, vals, width=w, yerr=errs, capsize=2.5, color=col, edgecolor="#1E293B", linewidth=0.55, label=lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=7.0, fontweight=("bold" if v > 0.73 and ak != "SingleScale_DDI_Only" else "normal"), color="#0F172A")

    ax1.annotate("+0.238 cold-start\nunlock via DTI\nmeta-paths!", xy=(1 - 0.5 * w, 0.745), xytext=(0.45, 0.62),
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.1), fontsize=7.4, fontweight="bold", color="#0F766E",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDFA", edgecolor="#5EEAD4", lw=0.8))
    ax1.set_xticks(xa)
    ax1.set_xticklabels(reg_a, fontsize=8.3)
    ax1.set_ylim(0.42, 1.07)
    ax1.set_ylabel("Held-Out Polypharmacy Link AUROC (3 Seeds)")
    ax1.set_title("A. DrugBank Tripartite Graph (48.5k DDI x 1.2k Proteins x 5.5k Diseases)")
    ax1.legend(loc="upper right", fontsize=6.9)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.text(0.02, 0.05, "Exact DBxxxxx ID Join (79.6% DTI, 66.1% Disease) | Null FD: 0.0% (0/6)",
             transform=ax1.transAxes, fontsize=7.0, bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.8), color="#166534")

    # --- Panel B: Decagon Drug-Target x 21,868-Gene Human PPI Interactome ---
    reg_b = ["Transductive DTI\n(Known Genes, Edge Split)", "Inductive Cold-Start\n(Unseen Human Genes, 0 DTI)"]
    xb = np.arange(2)
    wb = 0.23
    arms_b = [
        ("SingleScale_DTI_Bipartite_Only", "Single-Scale DTI Bipartite Only", "#94A3B8", -wb),
        ("CrossScale_DTI_Plus_HumanPPI_Crystal", "+ 21.9k-Gene Human PPI (Crystal)", "#0F766E", 0.0),
        ("CrossScale_DTI_Plus_HumanPPI_Hybrid", "+ 21.9k-Gene Human PPI (Hybrid)", "#1D4ED8", wb),
    ]
    for ak, lbl, col, dx in arms_b:
        vals = [
            t2b["transductive_edge_split"]["summary"][ak]["auroc_mean"],
            t2b["inductive_cold_start_gene"]["summary"][ak]["auroc_mean"],
        ]
        errs = [
            t2b["transductive_edge_split"]["summary"][ak]["auroc_std"],
            t2b["inductive_cold_start_gene"]["summary"][ak]["auroc_std"],
        ]
        bars = ax2.bar(xb + dx, vals, width=wb, yerr=errs, capsize=2.5, color=col, edgecolor="#1E293B", linewidth=0.55, label=lbl)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=7.2, fontweight=("bold" if "HumanPPI" in ak else "normal"), color="#0F172A")

    ax2.annotate("+0.379 cold-start\nunlock via 1/2-hop\nHuman PPI!", xy=(1 + wb, 0.905), xytext=(0.42, 0.80),
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.1, connectionstyle="arc3,rad=-0.12"), fontsize=7.3, fontweight="bold", color="#1D4ED8",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8))
    ax2.set_xticks(xb)
    ax2.set_xticklabels(reg_b, fontsize=8.3)
    ax2.set_ylim(0.42, 1.09)
    ax2.set_ylabel("Held-Out Drug-Target Link AUROC (3 Seeds)")
    ax2.set_title("B. Decagon Targets x Human PPI (18.7k DTI x 338.6k PPIs, 91% Gene Join)")
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), fontsize=6.9)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.text(0.02, 0.05, "Exact Entrez Gene ID Join (3,318/3,648 = 91.0%) | Null FD: 0.0% (0/6)",
             transform=ax2.transAxes, fontsize=7.0, bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.8), color="#166534")

    fig.tight_layout(pad=1.2)
    fig.savefig(_FIG_DIR / "fig2_tripartite_biomed_kg.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(data: dict) -> None:
    """Figure 3: Scale 3 O(E) Sparse Proteins/Oncology (`DD`, `NCI1`, `ENZYMES`, `PROTEINS`) + 4-Scale Operator Reuse."""
    s3 = data["exp3_large_protein_oncology"]["datasets"]
    op_map = data["cross_scale_operator_reuse_map"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.10), gridspec_kw={"width_ratios": [1.38, 1.0]})

    # --- Panel A: Scale 3 Sparse SGL + Block-MDL + TempCal Hybrid ---
    ds_order = [
        ("DD", "DD 3D Proteins\n(N=1,178, Vmax=5,748\n2,414x mem saved)"),
        ("NCI1", "NCI1 Oncology\n(N=4,110 graphs\n265k bonds)"),
        ("ENZYMES", "ENZYMES (K=6)\n(N=600, Wall 2\nSolved: +0.117!)"),
        ("PROTEINS", "PROTEINS\n(N=1,113 folds\nVmax=620)"),
    ]
    x = np.arange(len(ds_order))
    w = 0.20
    arms = [
        ("BagOfNodes_Linear", "Bag-of-Nodes Linear", "#94A3B8", -1.5 * w),
        ("Pure_SparseGNN_Matched", "Pure Sparse GNN (TempCal)", "#D97706", -0.5 * w),
        ("BiomedLangV9_BlockMDL_Crystal", "V9 Block-MDL Crystal", "#0F766E", 0.5 * w),
        ("BiomedLangV9_TempCal_Hybrid", "V9 TempCal+MDL Hybrid", "#1D4ED8", 1.5 * w),
    ]
    for ak, lbl, col, dx in arms:
        vals = [s3[k]["summary"][ak]["auroc_mean"] for k, _ in ds_order]
        bars = ax1.bar(x + dx, vals, width=w, color=col, edgecolor="#1E293B", linewidth=0.50, label=lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=6.6, fontweight=("bold" if "Hybrid" in ak else "normal"), color="#0F172A")

    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in ds_order], fontsize=7.8)
    ax1.set_ylim(0.50, 0.98)
    ax1.set_ylabel("5-Fold Stratified Test AUROC")
    ax1.set_title("A. O(E) Sparse Macromolecular 3D Proteins & Oncology (0/20 Null FD)")
    ax1.legend(loc="upper right", ncol=2, fontsize=6.9)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # --- Panel B: 4-Scale Operator Reuse Census ---
    ops = ["LOG1P_ABS", "MUL", "DIV_SAFE", "NBR_MEAN", "NBR_SUM", "SUB", "MAX", "SUM", "CROSS_PATH", "PPI_2HOP"]
    scales = [
        ("Scale2_SmallMol_Clinical_Tox_ADR", "Small Mols\n& Clinical"),
        ("Scale3_3DProteins_DD_NCI1_ENZYMES", "3D Proteins\n& NCI1"),
        ("Scale4_DrugBank_Tripartite_KG", "DrugBank\nTripartite"),
        ("Scale5_Decagon_x_HumanPPI_Interactome", "Decagon x\nHuman PPI"),
    ]
    mat = np.zeros((len(ops), len(scales)), dtype=np.float64)
    for i, op in enumerate(ops):
        for j, (sk, _) in enumerate(scales):
            mat[i, j] = op_map.get(sk, {}).get(op, 0)
    disp = np.log1p(mat)
    ax2.imshow(disp, cmap="YlGnBu", aspect="auto")
    for i in range(len(ops)):
        for j in range(len(scales)):
            v = int(mat[i, j])
            ax2.text(j, i, str(v), ha="center", va="center", fontsize=7.6,
                     fontweight=("bold" if v > 0 else "normal"),
                     color=("white" if disp[i, j] > 1.8 else "#0F172A"))
    ax2.set_xticks(np.arange(len(scales)))
    ax2.set_xticklabels([l for _, l in scales], fontsize=7.6)
    ax2.set_yticks(np.arange(len(ops)))
    ax2.set_yticklabels(ops, fontsize=7.5, family="monospace")
    ax2.set_title("B. Cross-Scale Shared Graph-Language\nOperator Reuse Census")

    fig.tight_layout(pad=1.2)
    fig.savefig(_FIG_DIR / "fig3_large_dd_nci1_blockmdl.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    with open(_RES_PATH) as f:
        data = json.load(f)
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    print("Saved 3 figures to", _FIG_DIR)
