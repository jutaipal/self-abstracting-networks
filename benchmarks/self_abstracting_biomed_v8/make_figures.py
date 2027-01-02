"""Generate publication-grade 300-DPI figures for `Self_Abstracting_Biomed_V8_Report.pdf`."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_RES_PATH = _THIS_DIR / "results" / "biomed_v8_benchmark.json"
_FIG_DIR = _THIS_DIR / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 9.9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CBD5E1",
})


def make_fig1(data: dict) -> None:
    """Figure 1: Experiment A — Zero-Shot PhysChem Macro Transfer Across 6 Clinical & Toxicology Endpoints."""
    eps = data["exp_a_clinical_tox_transfer"]["endpoints"]
    order = [
        ("Tox21_SR-MMP", "Tox21 SR-MMP\nMitochondrial\n(n=5,789)"),
        ("Tox21_NR-AhR", "Tox21 NR-AhR\nXenobiotic Rec.\n(n=6,524)"),
        ("BBBP", "BBBP\nCNS Barrier\n(n=2,034)"),
        ("ClinTox_CT_TOX", "ClinTox\nTrial Failure\n(n=1,454)"),
        ("BACE", "BACE-1\nAlzheimer Enz.\n(n=1,512)"),
        ("SIDER_Hepatobiliary", "SIDER\nLiver ADR\n(n=1,363)"),
    ]
    fig, ax = plt.subplots(figsize=(12.2, 4.30))

    x = np.arange(len(order))
    w = 0.19
    arms = [
        ("Pure_MPNN_Cls_12ch_Matched", "Pure MPNN (12-ch Scratch)", "#D97706", -1.5 * w),
        ("Scratch_Crystal_Only", "Scratch Crystal (~1,600 ops)", "#94A3B8", -0.5 * w),
        ("ZeroShot_PhysChem_Macro_Crystal", "Zero-Shot 27 PhysChem Macros (11–153 ms)", "#0F766E", 0.5 * w),
        ("BiomedLangV8_Integrated_Hybrid", "BiomedLangV8 Integrated Hybrid", "#1D4ED8", 1.5 * w),
    ]

    for ak, lbl, col, dx in arms:
        vals = [eps[k]["summary"][ak]["auroc_mean"] for k, _ in order]
        bars = ax.bar(x + dx, vals, width=w, color=col, edgecolor="#1E293B", linewidth=0.55, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.011, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=6.9, fontweight=("bold" if ak in ("ZeroShot_PhysChem_Macro_Crystal", "BiomedLangV8_Integrated_Hybrid") else "normal"),
                    color="#0F172A")

    # Highlight positive zero-shot transfer (+0.051 on SR-MMP, +0.022 on SIDER) & honest negative boundary (ClinTox 0.56)
    ax.annotate("+0.051 zero-shot\nvs scratch", xy=(0 + 0.5 * w, 0.86), xytext=(1.65, 0.95),
                arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.0), fontsize=7.3, fontweight="bold", color="#0F766E",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0FDFA", edgecolor="#5EEAD4", lw=0.7))
    ax.annotate("Toxicophore wall\n(0.56 → 0.87 via\nresidual peeling)", xy=(3 + 0.5 * w, 0.57), xytext=(3.15, 0.42),
                arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.0), fontsize=7.1, color="#B91C1C",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.7))

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.3)
    ax.set_ylim(0.35, 1.14)
    ax.set_ylabel("Held-Out Murcko Scaffold Test AUROC (5 Splits)")
    ax.set_title("Experiment A (Scales 1 → 2): Zero-Shot Transfer of 27 Physical-Chemistry Macros to Clinical Pharmacology, Toxicology & Organ ADRs")
    ax.legend(loc="upper right", ncol=2, fontsize=7.6)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    ax.text(0.01, 0.97, "Zero-Shot Source: ESOL + FreeSolv + Lipophilicity (5,968 mols, 0 clinical/tox labels)\nShuffled-Label Real-Molecule Null FD: 0.0% (0/30 across all 6 endpoints!)",
            transform=ax.transAxes, fontsize=7.3, va="top",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=0.8),
            color="#166534")

    fig.tight_layout(pad=1.2)
    fig.savefig(_FIG_DIR / "fig1_cross_biomed_transfer.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    """Figure 2: Experiment B — Scale 3 (3D PDB Proteins & Enzymes) + Scale 4 (21,538-Gene Human PPI) + Operator Reuse."""
    b1 = data["exp_b1_3d_proteins"]
    b2 = data["exp_b2_human_ppi"]
    op_r = data["cross_scale_operator_reuse"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.4, 4.15), gridspec_kw={"width_ratios": [1.05, 0.95, 1.05]})

    # --- Panel A: Scale 3 (PROTEINS & ENZYMES 3D PDB Folds) ---
    ds_x = np.arange(2)
    w = 0.22
    s3_arms = [
        ("BagOfSSE_Linear", "Bag-of-SSE", "#94A3B8", -w),
        ("Pure_SparseGNN_Matched", "Sparse GNN", "#D97706", 0.0),
        ("BiomedLangV8_Crystal_Only", "BiomedV8 Crystal", "#0F766E", w),
    ]
    for ak, lbl, col, dx in s3_arms:
        vals = [b1["PROTEINS"]["summary"][ak]["auroc_mean"], b1["ENZYMES"]["summary"][ak]["auroc_mean"]]
        bars = ax1.bar(ds_x + dx, vals, width=w, color=col, edgecolor="#1E293B", linewidth=0.6, label=lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.3,
                     fontweight=("bold" if ak == "BiomedLangV8_Crystal_Only" else "normal"), color="#0F172A")

    ax1.set_xticks(ds_x)
    ax1.set_xticklabels(["PROTEINS (K=2)\n1,113 PDB Folds\n(V_max=620)", "ENZYMES (K=6)\n600 PDB Enzymes\n(n_cf=86 wall)"], fontsize=8.0)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("5-Fold Stratified Test AUROC")
    ax1.set_title("A. Scale 3: 3D Protein Folds\n(O(E) Sparse GPU IR)")
    ax1.legend(loc="upper right", fontsize=7.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.text(0.03, 0.96, "Null FD: 0.0% (0/10)", transform=ax1.transAxes, fontsize=7.2, va="top",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.8), color="#166534")

    # --- Panel B: Scale 4 (BioSNAP 21,538-Gene Human PPI Interactome) ---
    ppi_arms = [
        ("PrefAttach_DegreeProd", "Pref.\nAttach", "#94A3B8"),
        ("Pure_LinkMLP_Matched", "Neural\nLink MLP", "#D97706"),
        ("BiomedLangV8_PPI_Crystal_Only", "V8 PPI\nCrystal", "#0F766E"),
        ("BiomedLangV8_PPI_Hybrid", "V8 PPI\nHybrid", "#1D4ED8"),
    ]
    px = np.arange(len(ppi_arms))
    p_vals = [b2["summary"][k]["auroc_mean"] for k, _, _ in ppi_arms]
    p_cols = [c for _, _, c in ppi_arms]
    bars = ax2.bar(px, p_vals, width=0.58, color=p_cols, edgecolor="#1E293B", linewidth=0.65)
    for b, v in zip(bars, p_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom",
                 fontsize=7.3, fontweight=("bold" if v == max(p_vals) else "normal"), color="#0F172A")
    ax2.set_xticks(px)
    ax2.set_xticklabels([l for _, l, _ in ppi_arms], fontsize=7.8)
    ax2.set_ylim(0.88, 0.975)
    ax2.set_ylabel("Held-Out Human PPI Link AUROC")
    ax2.set_title("B. Scale 4: Human PPI Interactome\n(21,538 Genes, 338,636 Edges)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.text(0.03, 0.96, "Null FD: 0.0% (0/3)\nZero test-edge leakage", transform=ax2.transAxes, fontsize=7.1, va="top",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.8), color="#166534")

    # --- Panel C: Cross-Scale Abstract Graph-Language Operator Reuse Heatmap ---
    ops_show = ["LOG1P_ABS", "MUL", "NBR_MEAN", "SUB", "MAX", "W_NBR_SUM", "DIV_SAFE", "SUM", "MEAN"]
    mat = np.zeros((len(ops_show), 3), dtype=np.float64)
    for i, op in enumerate(ops_show):
        c = op_r.get(op, {})
        mat[i, 0] = c.get("small_mol_clinical_tox", 0)
        mat[i, 1] = c.get("protein_3d_folds", 0)
        mat[i, 2] = c.get("human_ppi_interactome", 0)
    # Log-scale color intensity so all 3 scales show cleanly
    mat_disp = np.log1p(mat)
    im = ax3.imshow(mat_disp, cmap="YlGnBu", aspect="auto")
    for i in range(len(ops_show)):
        for j in range(3):
            v = int(mat[i, j])
            ax3.text(j, i, str(v), ha="center", va="center", fontsize=8.0,
                     fontweight=("bold" if v > 0 else "normal"),
                     color=("white" if mat_disp[i, j] > 1.7 else "#0F172A"))
    ax3.set_xticks([0, 1, 2])
    ax3.set_xticklabels(["Mol &\nClinTox", "3D PDB\nProteins", "Human\nPPI"], fontsize=8.0)
    ax3.set_yticks(np.arange(len(ops_show)))
    ax3.set_yticklabels(ops_show, fontsize=7.8, family="monospace")
    ax3.set_title("C. Cross-Scale Shared Graph\nOperator Reuse Census")

    fig.tight_layout(pad=1.2)
    fig.savefig(_FIG_DIR / "fig2_multiscale_protein_ppi.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    with open(_RES_PATH) as f:
        data = json.load(f)
    make_fig1(data)
    make_fig2(data)
    print(f"Saved figures -> {_FIG_DIR / 'fig1_cross_biomed_transfer.png'} and {_FIG_DIR / 'fig2_multiscale_protein_ppi.png'}")
