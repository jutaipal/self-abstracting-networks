"""Generate 3 publication-grade 300-DPI figures for `Self_Abstracting_Biomed_V10_Report.pdf`."""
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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.7,
    "axes.titlesize": 9.7,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CBD5E1",
})


def make_fig1(data: dict) -> None:
    """Figure 1: Brand-New Scale 0 Quantum Chemistry (`QM8`, 21.8k) + EPA `ToxCast-617` (6 Bio Families) + Wall B OOF."""
    e2 = data["exp2_quantum_toxcast_muv"]
    qm = e2["part2a_qm8_quantum"]["endpoints"]
    tc = e2["part2bc_toxcast_and_wall_bd"]["toxcast_6_families"]
    wb = e2["part2bc_toxcast_and_wall_bd"]["wall_bd_oof_and_5dialect"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.25), gridspec_kw={"width_ratios": [0.75, 1.55]})

    # --- Panel A: Scale 0 QM8 Quantum Electronic Excitation (R^2) ---
    qm_keys = [("QM8_E1-CC2", "E1-CC2\n(S1 Excitation\n21.8k mols)"), ("QM8_E2-CC2", "E2-CC2\n(S2 Excitation\n21.8k mols)")]
    x = np.arange(len(qm_keys))
    w = 0.25
    q_arms = [
        ("Pure_SparseMPNN_12ch", "Pure Sparse MPNN (12-ch)", "#D97706", -w),
        ("BiomedLangV10_Quantum_Crystal", "V10 Quantum Crystal", "#0F766E", 0.0),
        ("BiomedLangV10_Quantum_Hybrid", "V10 Quantum Hybrid", "#1D4ED8", w),
    ]
    for ak, lbl, col, dx in q_arms:
        vals = [qm[k]["summary"][ak]["r2_mean"] for k, _ in qm_keys]
        bars = ax1.bar(x + dx, vals, width=w, color=col, edgecolor="#1E293B", linewidth=0.55, label=lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=7.2, fontweight=("bold" if "Hybrid" in ak else "normal"), color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in qm_keys], fontsize=8.0)
    ax1.set_ylim(0.50, 1.08)
    ax1.set_ylabel("Unseen-Scaffold Test R² (3 Murcko Splits)")
    ax1.set_title("A. Scale 0: QM8 Quantum Chemistry\n(21,786 Mols, 0% Null FD)")
    ax1.legend(loc="upper right", fontsize=6.8)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # --- Panel B: ToxCast-617 (6 Families) + Wall B OOF (BACE, BBBP, ClinTox) ---
    b_items = [
        ("tc", "Tanguay_ZF_120hpf_ActivityScore", "Zebrafish\n120-hpf"),
        ("tc", "APR_HepG2_CellLoss_72h_dn", "HepG2\nLiver"),
        ("tc", "BSK_hDFCGF_Proliferation_down", "Human\nFibrobl."),
        ("tc", "ATG_PXRE_CIS_up", "Liver\nPXR"),
        ("tc", "NVS_NR_hER", "Human\nER Bind"),
        ("tc", "TOX21_TR_LUC_GH3_Antagonist", "Thyroid\nTR-Ant"),
        ("wb", "BACE", "BACE\n(OOF)"),
        ("wb", "BBBP", "BBBP\n(OOF)"),
        ("wb", "ClinTox_CT_TOX", "ClinTox\n(OOF)"),
    ]
    bx = np.arange(len(b_items))
    wb_w = 0.25
    b_arms = [
        ("Pure_SparseMPNN_12ch", "Pure MPNN (12-ch OOF)", "#D97706", -wb_w),
        ("ZS", "Zero-Shot Multi-Dialect", "#0F766E", 0.0),
        ("BiomedLangV10_OOF_Hybrid", "V10 3-Fold OOF Hybrid", "#1D4ED8", wb_w),
    ]
    for ak, lbl, col, dx in b_arms:
        vals = []
        for src, k, _ in b_items:
            sm = (tc[k] if src == "tc" else wb[k])["summary"]
            if ak == "ZS":
                v = sm["ZeroShot_MultiDialect_LOFO"]["auroc_mean"] if src == "tc" else sm["ZeroShot_5Dialect_Plus_ToxCast_QM8"]["auroc_mean"]
            else:
                v = sm[ak]["auroc_mean"]
            vals.append(v)
        bars = ax2.bar(bx + dx, vals, width=wb_w, color=col, edgecolor="#1E293B", linewidth=0.45, label=lbl)
        if ak == "BiomedLangV10_OOF_Hybrid":
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2 + 0.02, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                         fontsize=6.6, fontweight="bold", color="#1E3A8A")
    ax2.axvline(5.5, color="#64748B", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.set_xticks(bx)
    ax2.set_xticklabels([l for _, _, l in b_items], fontsize=7.3)
    ax2.set_ylim(0.45, 1.07)
    ax2.set_ylabel("Unseen-Scaffold Test AUROC (5 Murcko Splits)")
    ax2.set_title("B. ToxCast-617 EPA Mechanistic Families (Left) & 3-Fold OOF Wall B (Right)")
    ax2.legend(loc="upper left", ncol=3, fontsize=6.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout(pad=1.2)
    fig.savefig(_FIG_DIR / "fig1_qm8_toxcast_oof.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    """Figure 2: Three New Exact-ID Human Clinical & Genomics KGs (`DG-AssocMiner`, `ChSe-Decagon`, `GF-Miner`)."""
    kg = data["exp1_quadripartite_human_kg"]
    t1a = kg["task1a_clinical_side_effects"]
    t1b = kg["task1b_disease_gene_causality"]
    t1c = kg["task1c_drugbank_dti_gene_ontology"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.05))

    # --- Panel A: Human Disease-Gene Causality (DG-AssocMiner x 21.9k Human PPI x Drug Targets) ---
    x = np.arange(2)
    w = 0.23
    arms_b = [
        ("SingleScale_DG_Only", "Single-Scale Disease-Gene Only", "#94A3B8", -w),
        ("CrossScale_DG_Plus_PPI_Drug_Crystal", "+ 21.9k Human PPI & Drug (Crystal)", "#0F766E", 0.0),
        ("CrossScale_DG_Plus_PPI_Drug_Hybrid", "+ 21.9k Human PPI & Drug (Hybrid)", "#1D4ED8", w),
    ]
    for ak, lbl, col, dx in arms_b:
        vals = [t1b["transductive_edge_split"]["summary"][ak]["auroc_mean"], t1b["inductive_cold_start_gene"]["summary"][ak]["auroc_mean"]]
        errs = [t1b["transductive_edge_split"]["summary"][ak]["auroc_std"], t1b["inductive_cold_start_gene"]["summary"][ak]["auroc_std"]]
        bars = ax1.bar(x + dx, vals, width=w, yerr=errs, capsize=2.5, color=col, edgecolor="#1E293B", linewidth=0.55, label=lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=7.3, fontweight=("bold" if "PPI" in ak else "normal"), color="#0F172A")
    ax1.annotate("+0.171 cold-start\nunlock via Human PPI!", xy=(1 + w, 0.695), xytext=(0.42, 0.74),
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.1, connectionstyle="arc3,rad=-0.12"), fontsize=7.3, fontweight="bold", color="#1D4ED8",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8))
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Transductive Disease-Gene\n(519 Diseases, 7,294 Genes)", "Cold-Start Unseen Gene\n(0 Known Disease Links!)"], fontsize=8.2)
    ax1.set_ylim(0.42, 0.94)
    ax1.set_ylabel("Held-Out Causal Link AUROC (3 Seeds)")
    ax1.set_title("A. Human Disease-Gene Causality x Human PPI (86.4% Entrez Join)")
    ax1.legend(loc="upper right", fontsize=6.9)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # --- Panel B: Clinical Side Effects (ChSe-Decagon) & Gene Ontology (GF-Miner) Summary ---
    cats = [
        "ChSe-Decagon\nTransductive\n(72k SE edges)",
        "ChSe-Decagon\nCold-Start Drug\n(283-drug wall)",
        "DrugBank DTI x\nGO Transductive\n(15k DTI edges)",
        "DrugBank DTI x\nGO Cold-Start\n(1-row GO wall)",
    ]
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
    b1 = ax2.bar(xb - wb2 / 2, single_v, width=wb2, color="#94A3B8", edgecolor="#1E293B", linewidth=0.55, label="Single-Scale Only")
    b2 = ax2.bar(xb + wb2 / 2, cross_v, width=wb2, color="#1D4ED8", edgecolor="#1E293B", linewidth=0.55, label="Cross-Scale Integrated Hybrid")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, color="#0F172A")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=7.5)
    ax2.set_ylim(0.42, 0.99)
    ax2.set_ylabel("Held-Out Link AUROC (3 Seeds)")
    ax2.set_title("B. Clinical Side Effects (ChSe) & Gene Ontology (GF) — Honest Sparsity Audit")
    ax2.legend(loc="upper left", fontsize=7.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout(pad=1.2)
    fig.savefig(_FIG_DIR / "fig2_human_genomics_and_se_kg.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(data: dict) -> None:
    """Figure 3: Four New Biomedical Graph Benchmarks (`Mutagenicity`, `NCI109` Transfer, `DHFR`, `COX2`, `DD` 2-Hop) + `MUV-93k`."""
    s3 = data["exp3_oncology_genotox_motifs"]["datasets"]
    muv = data["exp2_quantum_toxcast_muv"]["part2d_muv_93k_screening"]["assays"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.10), gridspec_kw={"width_ratios": [1.38, 0.95]})

    # --- Panel A: 5 Biomedical Graph Benchmarks (Mutagenicity, NCI109, DHFR, COX2, DD 2-Hop) ---
    ds_order = [
        ("Mutagenicity", "Mutagenicity\nAmes (4,337)\n+0.033 vs GNN"),
        ("NCI109", "NCI109 Tumor\n(4,127, ZS=+0.023)\n+0.044 vs GNN"),
        ("DHFR", "DHFR Enzyme\n(756)\n+0.038 vs GNN"),
        ("COX2", "COX2 (467)\nSmall-N\n+0.052 vs GNN"),
        ("DD", "DD 3D (1,178)\nVmax=5,748\n2-Hop Motifs"),
    ]
    x = np.arange(len(ds_order))
    w = 0.20
    arms = [
        ("BagOfNodes_Linear", "Bag-of-Nodes Linear", "#94A3B8", -1.5 * w),
        ("Pure_SparseGNN_Matched", "Pure Sparse GNN (TempCal)", "#D97706", -0.5 * w),
        ("BiomedLangV10_BlockMDL_Crystal", "V10 2-Hop Crystal", "#0F766E", 0.5 * w),
        ("BiomedLangV10_TempCal_Hybrid", "V10 2-Hop TempCal Hybrid", "#1D4ED8", 1.5 * w),
    ]
    for ak, lbl, col, dx in arms:
        vals = [s3[k]["summary"][ak]["auroc_mean"] for k, _ in ds_order]
        bars = ax1.bar(x + dx, vals, width=w, color=col, edgecolor="#1E293B", linewidth=0.48, label=lbl)
        if ak in ("Pure_SparseGNN_Matched", "BiomedLangV10_TempCal_Hybrid"):
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom",
                         fontsize=6.4, fontweight=("bold" if "Hybrid" in ak else "normal"), color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in ds_order], fontsize=7.4)
    ax1.set_ylim(0.45, 1.04)
    ax1.set_ylabel("5-Fold Stratified Test AUROC")
    ax1.set_title("A. Genotoxicity, Oncology, Enzyme & 2-Hop 3D Proteins (0/25 Null FD)")
    ax1.legend(loc="upper center", ncol=2, fontsize=6.7)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # --- Panel B: MUV-93k Ultra-Rare (0.20%) Virtual Screening ---
    m_keys = list(muv.keys())
    xm = np.arange(len(m_keys))
    wm = 0.25
    m_arms = [
        ("Pure_SparseMPNN_12ch", "Pure MPNN (12-ch)", "#D97706", -wm),
        ("ZeroShot_5Dialect_Macro", "Zero-Shot 5-Dialect", "#0F766E", 0.0),
        ("BiomedLangV10_OOF_Hybrid", "V10 OOF Hybrid", "#1D4ED8", wm),
    ]
    for ak, lbl, col, dx in m_arms:
        vals = [muv[k]["summary"][ak]["auroc_mean"] for k in m_keys]
        bars = ax2.bar(xm + dx, vals, width=wm, color=col, edgecolor="#1E293B", linewidth=0.50, label=lbl)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, color="#0F172A")
    ax2.set_xticks(xm)
    ax2.set_xticklabels([f"{k}\n(~14.7k, 0.2%)" for k in m_keys], fontsize=7.4)
    ax2.set_ylim(0.42, 0.98)
    ax2.set_ylabel("Unseen-Scaffold Test AUROC (3 Splits)")
    ax2.set_title("B. Ultra-Scale MUV-93k Virtual Screening (0.20% Actives)")
    ax2.legend(loc="upper right", fontsize=6.7)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout(pad=1.2)
    fig.savefig(_FIG_DIR / "fig3_genotox_oncology_muv.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads(_RES_PATH.read_text())
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    print("Saved 3 v10 figures to", _FIG_DIR)
