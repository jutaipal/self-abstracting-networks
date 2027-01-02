"""Generate Nature/Science house-style 300-DPI figures for `Self_Abstracting_Biomed_V10_Report.pdf`."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_RES_PATH = _THIS_DIR / "results" / "biomed_v10_results.json"
_FIG_DIR = _THIS_DIR / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)

# House-style Nature / Okabe-Ito typography & axes
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 9.4,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

# Muted house-style scientific palette (matching reference Protein Stability brief)
C_SLATE = "#64748B"
C_BLUE = "#3B82F6"
C_STEEL = "#5B9BD5"
C_TEAL = "#0F766E"
C_AMBER = "#D97706"
C_INK = "#1E293B"
C_RED = "#C2410C"


def _panel_label(ax, letter: str) -> None:
    ax.text(-0.11, 1.07, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold", color="#0F172A", va="top")


def make_fig1(data: dict) -> None:
    """Figure 1: a, Scale 0 Quantum Chemistry (QM8, 21.8k mols) R^2 & tail error reduction;
    b, EPA Mechanistic Toxicology (ToxCast-617) & 3-Fold OOF Calibration across 9 endpoints."""
    e2 = data["exp2_quantum_toxcast_muv"]
    qm = e2["part2a_qm8_quantum"]["endpoints"]
    tc = e2["part2bc_toxcast_and_wall_bd"]["toxcast_6_families"]
    wb = e2["part2bc_toxcast_and_wall_bd"]["wall_bd_oof_and_5dialect"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.35), gridspec_kw={"width_ratios": [0.85, 1.55]})

    # --- Panel a: QM8 Quantum Chemistry ---
    qm_keys = [("QM8_E1-CC2", "E1-CC2\n(S1 excitation)"), ("QM8_E2-CC2", "E2-CC2\n(S2 excitation)")]
    x = np.arange(len(qm_keys))
    w = 0.25
    q_arms = [
        ("BiomedLangV10_Quantum_Crystal", "Symbolic crystal", C_SLATE, -w),
        ("Pure_SparseMPNN_12ch", "Pure MPNN (12-ch)", C_STEEL, 0.0),
        ("BiomedLangV10_Quantum_Hybrid", "SAN hybrid (crystal + MPNN)", C_TEAL, w),
    ]
    for ak, lbl, col, dx in q_arms:
        vals = [qm[k]["summary"][ak]["r2_mean"] for k, _ in qm_keys]
        bars = ax1.bar(x + dx, vals, width=w, color=col, label=lbl, zorder=3)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=7.3, fontweight=("bold" if "Hybrid" in ak else "normal"), color=C_INK)

    # Callout on catastrophic tail reduction
    ax1.annotate("−70% tail errors\n(1.0% → 0.3%)", xy=(0 + w, 0.915), xytext=(-0.38, 0.965),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9), fontsize=7.0, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in qm_keys], fontsize=8.1)
    ax1.set_ylim(0.50, 1.10)
    ax1.set_ylabel("Unseen-scaffold test R² (21,786 mols)")
    ax1.set_title("Scale 0: QM8 quantum excitation energies", fontsize=9.0, pad=8, color=C_INK)
    ax1.legend(loc="upper right", fontsize=7.0)
    ax1.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    _panel_label(ax1, "a")

    # --- Panel b: ToxCast-617 + Wall B OOF ---
    b_items = [
        ("tc", "Tanguay_ZF_120hpf_ActivityScore", "Zebrafish\n120hpf"),
        ("tc", "APR_HepG2_CellLoss_72h_dn", "HepG2\nliver"),
        ("tc", "BSK_hDFCGF_Proliferation_down", "Human\nfibrobl."),
        ("tc", "ATG_PXRE_CIS_up", "Liver\nPXR"),
        ("tc", "NVS_NR_hER", "Human\nER bind"),
        ("tc", "TOX21_TR_LUC_GH3_Antagonist", "Thyroid\nTR-ant"),
        ("wb", "BACE", "BACE\n(OOF)"),
        ("wb", "BBBP", "BBBP\n(OOF)"),
        ("wb", "ClinTox_CT_TOX", "ClinTox\n(OOF)"),
    ]
    bx = np.arange(len(b_items))
    wb_w = 0.25
    b_arms = [
        ("Pure_SparseMPNN_12ch", "Pure MPNN (12-ch)", C_STEEL, -wb_w),
        ("ZS", "Zero-shot multi-dialect", C_AMBER, 0.0),
        ("BiomedLangV10_OOF_Hybrid", "SAN 3-fold OOF hybrid", C_TEAL, wb_w),
    ]
    for ak, lbl, col, dx in b_arms:
        vals = []
        for src, k, _ in b_items:
            sm = (tc[k] if src == "tc" else wb[k])["summary"]
            v = (sm["ZeroShot_MultiDialect_LOFO"]["auroc_mean"] if src == "tc" else sm["ZeroShot_5Dialect_Plus_ToxCast_QM8"]["auroc_mean"]) if ak == "ZS" else sm[ak]["auroc_mean"]
            vals.append(v)
        bars = ax2.bar(bx + dx, vals, width=wb_w, color=col, label=lbl, zorder=3)
        if ak == "BiomedLangV10_OOF_Hybrid":
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2 + 0.02, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                         fontsize=6.8, fontweight="bold", color=C_TEAL)

    ax2.axvline(5.5, color="#94A3B8", linestyle="--", linewidth=0.8)
    ax2.set_xticks(bx)
    ax2.set_xticklabels([l for _, _, l in b_items], fontsize=7.3)
    ax2.set_ylim(0.45, 1.07)
    ax2.set_ylabel("Unseen-scaffold test AUROC (5 splits)")
    ax2.set_title("ToxCast-617 EPA families & 3-fold OOF clinical calibration", fontsize=9.0, pad=8, color=C_INK)
    ax2.legend(loc="upper left", ncol=3, fontsize=7.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    _panel_label(ax2, "b")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(_FIG_DIR / "fig1_qm8_toxcast_oof.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    """Figure 2: a, Human Disease-Gene Causality x 21.9k Human PPI;
    b, Honest Cross-Scale Sparsity Audit on ChSe-Decagon & GF-Miner."""
    kg = data["exp1_quadripartite_human_kg"]
    t1a = kg["task1a_clinical_side_effects"]
    t1b = kg["task1b_disease_gene_causality"]
    t1c = kg["task1c_drugbank_dti_gene_ontology"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.20))

    # --- Panel a: Human Disease-Gene x Human PPI ---
    x = np.arange(2)
    w = 0.24
    arms_b = [
        ("SingleScale_DG_Only", "Disease-gene only", C_SLATE, -w),
        ("CrossScale_DG_Plus_PPI_Drug_Crystal", "+ Human PPI & drug (crystal)", C_STEEL, 0.0),
        ("CrossScale_DG_Plus_PPI_Drug_Hybrid", "+ Human PPI & drug (hybrid)", C_TEAL, w),
    ]
    for ak, lbl, col, dx in arms_b:
        vals = [t1b["transductive_edge_split"]["summary"][ak]["auroc_mean"], t1b["inductive_cold_start_gene"]["summary"][ak]["auroc_mean"]]
        errs = [t1b["transductive_edge_split"]["summary"][ak]["auroc_std"], t1b["inductive_cold_start_gene"]["summary"][ak]["auroc_std"]]
        bars = ax1.bar(x + dx, vals, width=w, yerr=errs, capsize=2.2, color=col, label=lbl, zorder=3, error_kw=dict(lw=0.8, ecolor="#334155"))
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.016, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=7.3, fontweight=("bold" if "Hybrid" in ak else "normal"), color=C_INK)

    ax1.annotate("+0.171 cold-start\nvia 21.9k Human PPI", xy=(1 + w, 0.70), xytext=(0.48, 0.75),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9, connectionstyle="arc3,rad=-0.12"),
                 fontsize=7.3, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Transductive edge split\n(519 diseases, 7,294 genes)", "Cold-start unseen gene\n(0 known disease links)"], fontsize=7.9)
    ax1.set_ylim(0.42, 0.94)
    ax1.set_ylabel("Held-out causal link AUROC (3 seeds)")
    ax1.set_title("Human disease–gene causality × 21.9k Human PPI", fontsize=9.0, pad=8, color=C_INK)
    ax1.legend(loc="upper right", fontsize=6.9)
    ax1.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    _panel_label(ax1, "a")

    # --- Panel b: Honest Sparsity Audit ---
    cats = ["ChSe-Decagon\ntransductive\n(72k links)", "ChSe-Decagon\ncold-start\n(283 drugs)", "DrugBank DTI\n× GO transd.\n(15k links)", "DrugBank DTI\n× GO cold\n(1-row GO)"]
    single_v = [
        t1a["transductive_edge_split"]["summary"]["SingleScale_SE_Only"]["auroc_mean"],
        t1a["inductive_cold_start_drug"]["summary"]["SingleScale_SE_Only"]["auroc_mean"],
        t1c["transductive_edge_split"]["summary"]["SingleScale_DTI_Only"]["auroc_mean"],
        t1c["inductive_cold_start_protein"]["summary"]["SingleScale_DTI_Only"]["auroc_mean"],
    ]
    cross_v = [
        t1a["transductive_edge_split"]["summary"]["CrossScale_Quadripartite_Hybrid"]["auroc_mean"],
        t1a["inductive_cold_start_drug"]["summary"]["CrossScale_Quadripartite_Hybrid"]["auroc_mean"],
        t1c["transductive_edge_split"]["summary"]["CrossScale_DTI_Plus_GO_Hybrid"]["auroc_mean"],
        t1c["inductive_cold_start_protein"]["summary"]["CrossScale_DTI_Plus_GO_Hybrid"]["auroc_mean"],
    ]
    xb = np.arange(len(cats))
    wb2 = 0.30
    b1 = ax2.bar(xb - wb2 / 2, single_v, width=wb2, color=C_SLATE, label="Single-scale graph only", zorder=3)
    b2 = ax2.bar(xb + wb2 / 2, cross_v, width=wb2, color=C_TEAL, label="Cross-scale integrated hybrid", zorder=3)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, color=C_INK)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=7.4)
    ax2.set_ylim(0.42, 0.99)
    ax2.set_ylabel("Held-out link AUROC (3 seeds)")
    ax2.set_title("Clinical side effects & Gene Ontology sparsity audit", fontsize=9.0, pad=8, color=C_INK)
    ax2.legend(loc="upper left", fontsize=7.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    _panel_label(ax2, "b")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(_FIG_DIR / "fig2_human_genomics_and_se_kg.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(data: dict) -> None:
    """Figure 3: a, 4 new biomedical graph benchmarks + DD 2-hop motifs; b, Ultra-scale MUV-93k screening."""
    s3 = data["exp3_oncology_genotox_motifs"]["datasets"]
    muv = data["exp2_quantum_toxcast_muv"]["part2d_muv_93k_screening"]["assays"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.25), gridspec_kw={"width_ratios": [1.35, 0.95]})

    # --- Panel a: Graph Benchmarks ---
    ds_order = [
        ("Mutagenicity", "Mutagenicity\n(4,337 Ames)"),
        ("NCI109", "NCI109\n(4,127 tumor)"),
        ("DHFR", "DHFR\n(756 enz.)"),
        ("COX2", "COX2\n(467 small-N)"),
        ("DD", "DD 3D\n(Vmax=5,748)"),
    ]
    x = np.arange(len(ds_order))
    w = 0.21
    arms = [
        ("BagOfNodes_Linear", "Bag-of-nodes", C_SLATE, -1.5 * w),
        ("Pure_SparseGNN_Matched", "Pure sparse GNN", C_STEEL, -0.5 * w),
        ("BiomedLangV10_BlockMDL_Crystal", "2-hop crystal", C_AMBER, 0.5 * w),
        ("BiomedLangV10_TempCal_Hybrid", "SAN 2-hop hybrid", C_TEAL, 1.5 * w),
    ]
    for ak, lbl, col, dx in arms:
        vals = [s3[k]["summary"][ak]["auroc_mean"] for k, _ in ds_order]
        bars = ax1.bar(x + dx, vals, width=w, color=col, label=lbl, zorder=3)
        if ak in ("Pure_SparseGNN_Matched", "BiomedLangV10_TempCal_Hybrid"):
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", va="bottom",
                         fontsize=6.6, fontweight=("bold" if "Hybrid" in ak else "normal"), color=C_INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in ds_order], fontsize=7.5)
    ax1.set_ylim(0.45, 1.03)
    ax1.set_ylabel("5-fold stratified test AUROC")
    ax1.set_title("Genotoxicity, oncology, enzyme & 2-hop 3D protein graphs", fontsize=9.0, pad=8, color=C_INK)
    ax1.legend(loc="upper center", ncol=4, fontsize=6.6, columnspacing=0.9, handlelength=1.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    _panel_label(ax1, "a")

    # --- Panel b: MUV-93k ---
    m_keys = list(muv.keys())
    xm = np.arange(len(m_keys))
    wm = 0.25
    m_arms = [
        ("Pure_SparseMPNN_12ch", "Pure MPNN (12-ch)", C_STEEL, -wm),
        ("ZeroShot_5Dialect_Macro", "Symbolic crystal", C_SLATE, 0.0),
        ("BiomedLangV10_OOF_Hybrid", "SAN OOF hybrid", C_TEAL, wm),
    ]
    for ak, lbl, col, dx in m_arms:
        vals = [muv[k]["summary"][ak]["auroc_mean"] for k in m_keys]
        bars = ax2.bar(xm + dx, vals, width=wm, color=col, label=lbl, zorder=3)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.2f}", ha="center", va="bottom",
                     fontsize=6.2, fontweight=("bold" if "Hybrid" in ak else "normal"), color=C_INK)
    ax2.set_xticks(xm)
    ax2.set_xticklabels([f"{k}\n(~14.7k, 0.2%)" for k in m_keys], fontsize=7.3)
    ax2.set_ylim(0.42, 0.98)
    ax2.set_ylabel("Unseen-scaffold test AUROC (3 splits)")
    ax2.set_title("MUV-93k ultra-rare virtual screening (0.20% active)", fontsize=9.0, pad=8, color=C_INK)
    ax2.legend(loc="upper right", fontsize=6.9)
    ax2.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    _panel_label(ax2, "b")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(_FIG_DIR / "fig3_genotox_oncology_muv.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads(_RES_PATH.read_text())
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    print("Generated house-style 300-DPI figures in", _FIG_DIR)
