"""Generate Nature/Science house-style 300-DPI figures for `Self_Abstracting_Biomed_V11_Report.pdf`."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_RES_PATH = _THIS_DIR / "results" / "biomed_v11_results.json"
_FIG_DIR = _THIS_DIR / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 9.3,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.4,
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

C_SLATE = "#64748B"
C_STEEL = "#5B9BD5"
C_TEAL = "#0F766E"
C_AMBER = "#D97706"
C_INK = "#1E293B"
C_RED = "#C2410C"


def _panel_label(ax, letter: str) -> None:
    ax.text(-0.11, 1.07, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold", color="#0F172A", va="top")


def make_fig1(data: dict) -> None:
    """Figure 1: a, Full EBI Human GOA cracking Wall 2 (Cold-Start Unseen-Protein DTI 0.500 -> 0.912);
    b, 4-Scale Clinical Polypharmacy (DDI x UniProt DTI x Full EBI GOA x CTD Disease)."""
    e1 = data["exp1_full_ebi_goa_4scale"]
    t1a = e1["task1a_full_ebi_goa_dti"]
    t1b = e1["task1b_4scale_polypharmacy_goa"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.25), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel a: DrugBank DTI x Full EBI GOA ---
    x = np.arange(2)
    w = 0.19
    arms_a = [
        ("SingleScale_DTI_Only", "Single-scale DTI", C_SLATE, -1.5 * w),
        ("BioSNAP_GF_Miner_1RowGO", "BioSNAP GF (1-row GO)", C_AMBER, -0.5 * w),
        ("Full_EBI_GOA_MF_Only", "Full EBI GOA (MF only)", C_STEEL, 0.5 * w),
        ("Full_EBI_GOA_All3_Hybrid", "Full EBI GOA (F+P+C)", C_TEAL, 1.5 * w),
    ]
    for ak, lbl, col, dx in arms_a:
        vals = [
            t1a["transductive_edge_split"]["summary"][ak]["auroc_mean"],
            t1a["inductive_cold_start_protein"]["summary"][ak]["auroc_mean"],
        ]
        errs = [
            t1a["transductive_edge_split"]["summary"][ak]["auroc_std"],
            t1a["inductive_cold_start_protein"]["summary"][ak]["auroc_std"],
        ]
        bars = ax1.bar(x + dx, vals, width=w, yerr=errs, capsize=2.0, color=col, label=lbl, zorder=3,
                       error_kw=dict(lw=0.8, ecolor="#334155"))
        for b, v, er in zip(bars, vals, errs):
            ax1.text(b.get_x() + b.get_width() / 2, v + er + 0.014, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=6.9, fontweight=("bold" if "All3" in ak else "normal"), color=C_INK)

    ax1.annotate("+0.312 over 1-row GO\n(5,977 shared GO terms)", xy=(1 + 1.5 * w, 0.922), xytext=(0.56, 0.995),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9, connectionstyle="arc3,rad=-0.10"),
                 fontsize=6.7, fontweight="bold", color=C_TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Transductive edge split\n(15,138 DTI links)", "Cold-start unseen protein\n(0 known DTI links)"], fontsize=7.9)
    ax1.set_ylim(0.42, 1.20)
    ax1.set_ylabel("Held-out link AUROC (3 seeds)")
    ax1.set_title("DrugBank DTI × official EBI Human GOA (99.4% match)", fontsize=8.9, pad=8, color=C_INK)
    ax1.legend(loc="upper left", ncol=2, fontsize=6.3, columnspacing=0.75)
    ax1.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    _panel_label(ax1, "a")

    # --- Panel b: 4-Scale Clinical Polypharmacy ---
    xb = np.arange(2)
    wb = 0.21
    arms_b = [
        ("SingleScale_DDI_Only", "DDI only", C_SLATE, -1.5 * wb),
        ("CrossScale_DDI_DTI_v9", "+ UniProt DTI (v9)", C_STEEL, -0.5 * wb),
        ("CrossScale_4Scale_Plus_GOA_Crystal", "4-scale + GOA (crystal)", C_AMBER, 0.5 * wb),
        ("CrossScale_4Scale_Plus_GOA_Hybrid", "4-scale + GOA (hybrid)", C_TEAL, 1.5 * wb),
    ]
    for ak, lbl, col, dx in arms_b:
        vals = [
            t1b["transductive_4scale"]["summary"][ak]["auroc_mean"],
            t1b["cold_start_4scale"]["summary"][ak]["auroc_mean"],
        ]
        bars = ax2.bar(xb + dx, vals, width=wb, color=col, label=lbl, zorder=3)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=6.9, fontweight=("bold" if "Hybrid" in ak else "normal"), color=C_INK)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(["Transductive DDI\n(48,514 drug pairs)", "Cold-start unseen drug\n(0 known DDI links)"], fontsize=7.9)
    ax2.set_ylim(0.42, 1.07)
    ax2.set_ylabel("Held-out DDI AUROC (3 seeds)")
    ax2.set_title("4-scale polypharmacy (DDI × DTI × EBI GOA × Disease)", fontsize=8.9, pad=8, color=C_INK)
    ax2.legend(loc="upper right", fontsize=6.7)
    ax2.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    _panel_label(ax2, "b")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(_FIG_DIR / "fig1_ebi_goa_and_4scale.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    """Figure 2: a, 4-Order-of-Magnitude QM9 (133,885 DFT mols) Data-Scaling Law;
    b, Explicit 4-6 Param Physical Uncertainty Law (sigma_phys) vs Neural LogVar MLP (Delta NLL bits/mol)."""
    e2 = data["exp2_qm9_134k_admet_reg_uncertainty"]
    sc = e2["part2a_qm9_134k_scaling_uncertainty"]["scales"]
    u_gap = e2["part2a_qm9_134k_scaling_uncertainty"]["uncertainty_transfer"]
    u_alp = e2["part2a_qm9_alpha_134k"]["uncertainty_transfer"]
    tdc_r = e2["part2b_tdc_admet_reg_uncertainty"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.30), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # --- Panel a: QM9 4-Order-of-Magnitude Scaling ---
    keys = ["N_500", "N_2000", "N_8000", "N_32000", "N_FULL"]
    ns = [sc[k]["n_avail_mean"] for k in keys]
    curves = [
        ("Morgan_ECFP4_Ridge", "Morgan ECFP4-2048 Ridge", C_SLATE, "--", "s"),
        ("Scratch_Crystal_Only", "12-term symbolic crystal", C_AMBER, ":", "^"),
        ("Pure_SparseMPNN_12ch", "Pure MPNN (12-ch)", C_STEEL, "-.", "o"),
        ("BiomedLangV11_Hybrid", "SAN hybrid (crystal + MPNN)", C_TEAL, "-", "D"),
    ]
    for ak, lbl, col, ls, mk in curves:
        ys = [sc[k]["summary"][ak]["r2_mean"] for k in keys]
        ax1.plot(ns, ys, label=lbl, color=col, linestyle=ls, marker=mk, markersize=5.2, linewidth=1.7, zorder=4)

    ax1.annotate("Full 106k: R²=0.931\n(QM9 α: R²=0.987,\nCatRes=99.97%)",
                 xy=(ns[-1], 0.9305), xytext=(620, 0.978),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9, connectionstyle="arc3,rad=-0.08"),
                 fontsize=7.0, fontweight="bold", color=C_TEAL, va="top")
    ax1.set_xscale("log")
    ax1.set_xticks(ns)
    ax1.set_xticklabels(["500", "2k", "8k", "32k", "106k"], fontsize=7.8)
    ax1.set_ylim(0.48, 1.01)
    ax1.set_xlabel("Training molecules N (log scale, locked 26.7k unseen-scaffold test)")
    ax1.set_ylabel("Unseen-scaffold test R² (QM9 gap)")
    ax1.set_title("4-order-of-magnitude quantum scaling (133,885 QM9 mols)", fontsize=8.9, pad=8, color=C_INK)
    ax1.legend(loc="lower right", fontsize=6.9)
    ax1.grid(True, linestyle=":", alpha=0.4, zorder=0)
    _panel_label(ax1, "a")

    # --- Panel b: Explicit Physical Uncertainty Law Delta NLL (bits/mol, negative = better!) ---
    ds_u = [
        ("QM9 gap\n(26.7k test)", u_gap["SAN_phys_sigma"]["nll_bits_per_mol"] - u_gap["SAN_const"]["nll_bits_per_mol"],
         u_gap["MPNN_plus_SAN_sigma"]["nll_bits_per_mol"] - u_gap["MPNN_const"]["nll_bits_per_mol"],
         u_gap["SAN_neural_mlp_sigma"]["nll_bits_per_mol"] - u_gap["SAN_const"]["nll_bits_per_mol"]),
        ("QM9 alpha\n(26.7k test)", u_alp["SAN_phys_sigma"]["nll_bits_per_mol"] - u_alp["SAN_const"]["nll_bits_per_mol"],
         u_alp["MPNN_plus_SAN_sigma"]["nll_bits_per_mol"] - u_alp["MPNN_const"]["nll_bits_per_mol"],
         u_alp["SAN_neural_mlp_sigma"]["nll_bits_per_mol"] - u_alp["SAN_const"]["nll_bits_per_mol"]),
        ("TDC LD50\n(7,385 in-vivo)", tdc_r["TDC_ld50_zhu"]["uncertainty"]["SAN_phys"]["nll_bits_per_mol"] - tdc_r["TDC_ld50_zhu"]["uncertainty"]["SAN_const"]["nll_bits_per_mol"],
         tdc_r["TDC_ld50_zhu"]["uncertainty"]["ECFP4_plus_SAN_sigma"]["nll_bits_per_mol"] - tdc_r["TDC_ld50_zhu"]["uncertainty"]["ECFP4_const"]["nll_bits_per_mol"],
         tdc_r["TDC_ld50_zhu"]["uncertainty"]["SAN_mlp"]["nll_bits_per_mol"] - tdc_r["TDC_ld50_zhu"]["uncertainty"]["SAN_const"]["nll_bits_per_mol"]),
        ("TDC PPBR\n(1,614 clin.)", tdc_r["TDC_ppbr_az"]["uncertainty"]["SAN_phys"]["nll_bits_per_mol"] - tdc_r["TDC_ppbr_az"]["uncertainty"]["SAN_const"]["nll_bits_per_mol"],
         tdc_r["TDC_ppbr_az"]["uncertainty"]["ECFP4_plus_SAN_sigma"]["nll_bits_per_mol"] - tdc_r["TDC_ppbr_az"]["uncertainty"]["ECFP4_const"]["nll_bits_per_mol"],
         tdc_r["TDC_ppbr_az"]["uncertainty"]["SAN_mlp"]["nll_bits_per_mol"] - tdc_r["TDC_ppbr_az"]["uncertainty"]["SAN_const"]["nll_bits_per_mol"]),
    ]
    xu = np.arange(len(ds_u))
    wu = 0.25
    v_san = [d[1] for d in ds_u]
    v_trf = [d[2] for d in ds_u]
    v_mlp = [d[3] for d in ds_u]

    b1 = ax2.bar(xu - wu, v_san, width=wu, color=C_TEAL, label="SAN σ_phys (4–6 params)", zorder=3)
    b2 = ax2.bar(xu, v_trf, width=wu, color=C_STEEL, label="σ_phys → MPNN / ECFP4", zorder=3)
    b3 = ax2.bar(xu + wu, v_mlp, width=wu, color=C_RED, alpha=0.85, label="Neural LogVar MLP (OOD)", zorder=3)

    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            dy = 0.012 if v >= 0 else -0.014
            ax2.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.2f}", ha="center", va=va, fontsize=6.7, color=C_INK)

    ax2.axhline(0.0, color="#334155", linewidth=0.9)
    ax2.set_xticks(xu)
    ax2.set_xticklabels([d[0] for d in ds_u], fontsize=7.6)
    ax2.set_ylim(-0.29, 0.46)
    ax2.set_ylabel("Δ NLL vs. const σ (bits/mol, ↓ better)")
    ax2.set_title("Physical variance laws σ_phys vs. Neural LogVar MLP", fontsize=8.9, pad=8, color=C_INK)
    ax2.legend(loc="upper right", fontsize=6.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    ax2.text(-0.14, 1.07, "b", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", color="#0F172A", va="top")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(_FIG_DIR / "fig2_qm9_134k_scaling_uncertainty.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(data: dict) -> None:
    """Figure 3: a, Orthogonal Predictive Value Over 2048-bit Morgan ECFP4 across 12 Clinical ADMET &
    438k-Library PCBA HTS Endpoints; b, Warm-Start 44.8k Dialect Transfer & Ultra-Rare MUV Boundary."""
    e3 = data["exp3_tdc_admet_motifs_pcba"]
    e4 = data["exp4_clinical_dialect_transfer"]["endpoints"]
    t3a = e3["part3a_tdc_admet_binary"]
    ct = e3["part3b_walls_clintox_muv"]["clintox_wall3"]["summary"]
    pcba = e3["part3c_pcba_hts"]["assays"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.35), gridspec_kw={"width_ratios": [1.55, 0.85]})

    # --- Panel a: 12 Clinical ADMET + PCBA HTS Endpoints ---
    items = [
        ("hERG", t3a["TDC_herg"]["summary"]),
        ("DILI", t3a["TDC_dili"]["summary"]),
        ("Ames", t3a["TDC_ames"]["summary"]),
        ("CYP3A4", t3a["TDC_cyp3a4_veith"]["summary"]),
        ("CYP2D6", t3a["TDC_cyp2d6_veith"]["summary"]),
        ("CYP2C9", t3a["TDC_cyp2c9_veith"]["summary"]),
        ("P-gp", t3a["TDC_pgp_broccatelli"]["summary"]),
        ("ClinTox", ct),
        ("PCBA\n588342", pcba["PCBA-588342"]["summary"]),
        ("PCBA\n504339", pcba["PCBA-504339"]["summary"]),
        ("PCBA\n485364", pcba["PCBA-485364"]["summary"]),
        ("PCBA\n652104", pcba["PCBA-652104"]["summary"]),
    ]
    x = np.arange(len(items))
    w = 0.26
    v_fp = [sm["Morgan_ECFP4_Logistic"]["auroc_mean"] for _, sm in items]
    v_san = [sm["V11_OOF_Hybrid"]["auroc_mean"] for _, sm in items]
    v_bl = [sm["Orthogonal_Blend_ECFP4_V11"]["auroc_mean"] for _, sm in items]

    ax1.bar(x - w, v_fp, width=w, color=C_SLATE, label="Morgan ECFP4-2048", zorder=3)
    ax1.bar(x, v_san, width=w, color=C_STEEL, label="SAN v11 hybrid", zorder=3)
    b_bl = ax1.bar(x + w, v_bl, width=w, color=C_TEAL, label="Orthogonal blend (ECFP4 + SAN)", zorder=3)

    for bi, (b, vf, vb) in enumerate(zip(b_bl, v_fp, v_bl)):
        delta = vb - vf
        if delta >= 0.010:
            ax1.text(b.get_x() + b.get_width() / 2, vb + 0.008, f"+{delta:.2f}", ha="center", va="bottom",
                     fontsize=6.3, fontweight="bold", color=C_TEAL)

    ax1.axvline(7.5, color="#94A3B8", linestyle="--", linewidth=0.8, ymax=0.86)
    ax1.set_xticks(x)
    ax1.set_xticklabels([nm for nm, _ in items], fontsize=7.0)
    ax1.set_ylim(0.68, 1.04)
    ax1.set_ylabel("Unseen-scaffold test AUROC")
    ax1.set_title("Orthogonal blend value over Morgan ECFP4 (TDC clinical ADMET & PCBA HTS)", fontsize=8.8, pad=8, color=C_INK)
    ax1.legend(loc="upper center", ncol=3, fontsize=6.7, columnspacing=1.0)
    ax1.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    _panel_label(ax1, "a")

    # --- Panel b: Warm-Start 44.8k Dialect Transfer + Local Motif + MUV Boundary ---
    cats_b = ["P-gp\n(Warm\ndialect)", "hERG\n(Warm\ndialect)", "DILI\n(Neg.\ntransfer)", "Ames\n(+LOCAL\nMOTIF)", "ClinTox\n(OOF\nblend)"]
    deltas_b = [
        e4["TDC_pgp_broccatelli"]["delta_auroc"],
        e4["TDC_herg"]["delta_auroc"],
        e4["TDC_dili"]["delta_auroc"],
        t3a["TDC_ames"]["summary"]["V11_LocalMotif_Crystal"]["auroc_mean"] - t3a["TDC_ames"]["summary"]["V10_Global_Crystal"]["auroc_mean"],
        ct["Orthogonal_Blend_ECFP4_V11"]["auroc_mean"] - ct["Morgan_ECFP4_Logistic"]["auroc_mean"],
    ]
    cols_b = [C_TEAL if d > 0 else C_RED for d in deltas_b]
    xb2 = np.arange(len(cats_b))
    bars2 = ax2.bar(xb2, deltas_b, width=0.56, color=cols_b, zorder=3)
    for b, d in zip(bars2, deltas_b):
        va = "bottom" if d >= 0 else "top"
        dy = 0.004 if d >= 0 else -0.005
        ax2.text(b.get_x() + b.get_width() / 2, d + dy, f"{d:+.3f}", ha="center", va=va, fontsize=7.0, fontweight="bold", color=C_INK)

    ax2.axhline(0.0, color="#334155", linewidth=0.9)
    ax2.set_xticks(xb2)
    ax2.set_xticklabels(cats_b, fontsize=7.0)
    ax2.set_ylim(-0.085, 0.120)
    ax2.set_ylabel("Δ AUROC vs. matched ablation")
    ax2.set_title("Ablations: dialect transfer & motif audit", fontsize=8.8, pad=8, color=C_INK)
    ax2.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
    _panel_label(ax2, "b")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(_FIG_DIR / "fig3_admet_pcba_orthogonal_value.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = json.loads(_RES_PATH.read_text())
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    print("Generated 3 house-style 300-DPI figures for biomed-v11.")


if __name__ == "__main__":
    main()
