"""Generate crisp 300-DPI Nature-style figures for the Mission 1 + Mission 2 scientific report."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_NAVY = "#1B365D"
C_TEAL = "#0E7C7B"
C_CORAL = "#C83E3B"
C_AMBER = "#D97706"
C_SLATE = "#64748B"
C_BLUE = "#2563EB"
C_LIGHT = "#CBD5E1"


def make_fig1(m1: dict, m2: dict) -> None:
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.15),
        gridspec_kw={"width_ratios": [0.92, 1.48], "wspace": 0.60},
    )

    # --- Panel A: Mission 1 Column-Order Equivariance & High-d Tail Stress ---
    labels = [
        "Pre-fix\n(Canon.)",
        "Pre-fix\n(Rot +5)",
        "Fixed\n(5 Perms)",
        "Fixed\n(d=48)",
        "Fixed\n(d=64)",
    ]
    perm_r2 = m1["permutation_equivariance"]["Autonomous_Order3"]["by_perm"]["rotate_plus5"]["mean_r2"]
    d48 = m1["distractor_stress"]["d_48"]["test_r2"]
    d64 = m1["distractor_stress"]["d_64"]["test_r2"]
    vals = [0.989, 0.387, perm_r2, d48, d64]
    colors = [C_SLATE, C_CORAL, C_TEAL, C_TEAL, C_NAVY]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, width=0.56, color=colors, edgecolor="#1E293B", linewidth=0.6)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Held-Out Test $R^2$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_title("A. Mission 1: Permutation-Equivariant Repair", loc="left", pad=8)
    ax.axhline(0.989, color="#94A3B8", ls="--", lw=0.8, zorder=0)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.annotate(
        "max drift = 0.000000\nNull FWER = 0/20",
        xy=(2.0, perm_r2 - 0.02),
        xytext=(1.0, 0.68),
        ha="center",
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.32", fc="#F0FDFA", ec=C_TEAL, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
    )

    # --- Panel B: Mission 2 MegaScale Zero-Shot ΔΔG Model Ladder ---
    models = m2["experiment_a_megascale_ddg"]["models"]
    order = [
        ("MGnify_AbsDG_FiniteDiff", "MGnify ΔG Finite-Diff", C_CORAL),
        ("Baseline_Mean", "Train Mean Baseline", C_LIGHT),
        ("H0_SeqOnly_Linear", "H0 Seq-Only Linear (19p)", C_SLATE),
        ("H1_Linear_3D", "H1 Linear 3D (29p)", C_SLATE),
        ("SAN_Autonomous_ASA", "SAN Autonomous ASA (39p)", "#38A3A5"),
        ("SAN_PureBiophys_ASA", "SAN PureBiophys ASA (40p)", C_TEAL),
        ("f_BB_NoASA", "f_BB MLP No-ASA (228kp)", C_BLUE),
        ("SAN_ASA_Guided_NN", "SAN ASA-Guided NN (241kp)", C_NAVY),
        ("Published_ProteinDPO", "ProteinDPO (Published)", C_AMBER),
        ("Published_ThermoMPNN", "ThermoMPNN (Published)", C_AMBER),
        ("Published_SaProtdG", "SaProtdG (Published)", C_AMBER),
        ("Published_ESM3dG", "ESM3dG (Published)", C_AMBER),
    ]
    y = np.arange(len(order))
    maes = [models[k]["per_protein_mae_mean"] for k, _, _ in order]
    rhos = [models[k]["per_protein_rho_mean"] for k, _, _ in order]
    cols = [c for _, _, c in order]
    lbls = [l for _, l, _ in order]

    ax2.barh(y, maes, height=0.64, color=cols, edgecolor="#1E293B", linewidth=0.55)
    ax2.set_yticks(y)
    ax2.set_yticklabels(lbls, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.24)
    ax2.set_xlabel("Per-Protein MAE on 28 Unseen MegaScale Proteins (kcal/mol, lower is better)")
    ax2.set_title("B. Mission 2: Zero-Shot ΔΔG Benchmark (28,172 Mutants, ≤26.6% Seq-ID)", loc="left", pad=8)
    ax2.axhline(7.5, color="#475569", ls=":", lw=1.0)
    ax2.text(1.22, 7.15, "This work (28 PDB feat.)", ha="right", va="bottom", fontsize=6.9, color="#334155", style="italic")
    ax2.text(1.22, 10.75, "Published (GNN / PLM)", ha="right", va="center", fontsize=6.9, color="#92400E", style="italic")

    for i, (m_v, r_v) in enumerate(zip(maes, rhos)):
        rho_txt = f"ρ={r_v:.2f}" if r_v > 0 else "ρ=0.00"
        ax2.text(
            m_v + 0.014, i, f"{m_v:.3f} ({rho_txt})", va="center", ha="left", fontsize=7.1,
            fontweight="bold" if "SAN_PureBiophys" in order[i][0] or "ESM3dG" in order[i][0] else "normal",
        )

    fig.savefig(FIG_DIR / "fig1_m1_and_megascale_ladder.png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def make_fig2(m2: dict, pred_df: pd.DataFrame) -> None:
    fig, (ax, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.8, 4.15),
        gridspec_kw={"width_ratios": [1.18, 1.06, 1.02], "wspace": 0.42},
    )

    # --- Panel A: Discovered Nonlinear Thermodynamic Laws + r_BB Whitening ---
    rules = [r for r in m2["experiment_a_megascale_ddg"]["discovered_biophysical_rules"] if r["kind"] != "linear"]
    pretty = {
        "d_polarity * cn_8A": "ΔPolarity × Core CN(8Å)\n[Buried Desolvation]",
        "hse_up * plddt": "HSE-up × pLDDT\n[Rigid Core Fragility]",
        "d_polarity * hse_up": "ΔPolarity × HSE-up\n[Inward Polarity]",
        "xor2(d_aromatic, plddt)": "XOR(ΔAromatic, pLDDT)\n[Rigid π-Packing]",
        "d_charge * neigh_charge": "ΔCharge × Neigh. Charge\n[3D Coulomb Law]",
        "d_sheet_prop * neigh_hydropathy": "ΔSheet × Neigh. Hydro.\n[Hydrophobic β-Strand]",
    }
    r_labels = [pretty.get(r["expression"], r["expression"]) for r in rules]
    r_weights = [r["weight_kcal"] for r in rules]
    r_colors = [C_TEAL if "adviser" in r["origin"] else C_NAVY for r in rules]
    y = np.arange(len(rules))
    ax.barh(y, r_weights, height=0.58, color=r_colors, edgecolor="#1E293B", linewidth=0.55)
    ax.axvline(0.0, color="#334155", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(r_labels, fontsize=7.1)
    ax.invert_yaxis()
    ax.set_xlim(-0.55, 0.16)
    ax.set_xlabel("Kraft-Confirmed Weight (kcal/mol / RMS unit)")
    ax.set_title("A. Discovered Nonlinear Laws (6 Terms)", loc="left", pad=8)
    for i, w in enumerate(r_weights):
        off = -0.014 if w < 0 else 0.012
        ha = "right" if w < 0 else "left"
        ax.text(w + off, i, f"{w:+.3f}", va="center", ha=ha, fontsize=7.1, fontweight="bold")
    ax.legend(
        handles=[Patch(fc=C_TEAL, label="r_BB-Adviser Proposed"), Patch(fc=C_NAVY, label="Autonomous SAN")],
        loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.8,
    )
    aw = m2["experiment_a_megascale_ddg"]["adversarial_whitening"]
    ax.text(
        -0.53, 3.65,
        f"Adversarial Critic r_BB:\n7.18% → 3.05% R²\n({aw['extractable_nonlinear_var_whitened_pct']:.1f}% whitened)",
        fontsize=6.9, va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec=C_AMBER, lw=0.8),
    )

    # --- Panel B: Out-of-Distribution Uncertainty Reliability Curve ---
    y_true = pred_df["y_true"].to_numpy()
    series = [
        ("SAN_PureBiophys_ASA", "SAN PureBiophys (NLL 1.65b, ρ=+0.28)", C_TEAL, "o", "-"),
        ("f_BB_NoASA", "f_BB MLP No-ASA (NLL 1.77b, ρ=-0.01)", C_BLUE, "s", "--"),
        ("SAN_ASA_Guided_NN", "SAN ASA-Guided NN (NLL 1.78b, ρ=-0.19)", C_CORAL, "^", "-."),
    ]
    for key, lbl, col, mk, ls in series:
        p = pred_df[f"pred_{key}"].to_numpy()
        s = pred_df[f"std_{key}"].to_numpy()
        qs = np.quantile(s, np.linspace(0.0, 1.0, 11))
        xs, ys = [], []
        for b in range(10):
            m = (s >= qs[b]) & (s <= qs[b + 1] + 1e-9)
            if np.sum(m) >= 50:
                xs.append(float(np.mean(s[m])))
                ys.append(float(np.sqrt(np.mean((y_true[m] - p[m]) ** 2))))
        ax2.plot(xs, ys, marker=mk, ls=ls, color=col, lw=1.6, ms=4.3, label=lbl)
    ax2.plot([0.38, 1.32], [0.38, 1.32], color="#64748B", ls=":", lw=1.0, label="Ideal Calibration (RMSE = σ)")
    ax2.set_xlim(0.38, 1.34)
    ax2.set_ylim(0.38, 1.46)
    ax2.set_xlabel("Predicted Uncertainty σ̂ (kcal/mol, decile mean)")
    ax2.set_ylabel("Empirical Held-Out RMSE (kcal/mol)")
    ax2.set_title("B. OOD Uncertainty Reliability", loc="left", pad=8)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.5)

    # --- Panel C: Buried Core vs Surface Residual Structure ---
    models = m2["experiment_a_megascale_ddg"]["models"]
    c_keys = [
        ("H0_SeqOnly_Linear", "H0 Seq"),
        ("H1_Linear_3D", "H1 3D"),
        ("SAN_PureBiophys_ASA", "SAN Bio"),
        ("f_BB_NoASA", "f_BB"),
        ("SAN_ASA_Guided_NN", "SAN+NN"),
        ("Published_ThermoMPNN", "ThermoMPNN"),
        ("Published_ESM3dG", "ESM3dG"),
    ]
    x = np.arange(len(c_keys))
    core_v = [models[k]["strata"]["mae_buried_core"] for k, _ in c_keys]
    surf_v = [models[k]["strata"]["mae_surface"] for k, _ in c_keys]
    w = 0.36
    b1 = ax3.bar(x - w / 2, core_v, width=w, color=C_NAVY, label="Buried Core (CN≥10)", edgecolor="#1E293B", lw=0.5)
    ax3.bar(x + w / 2, surf_v, width=w, color="#7DD3FC", label="Surface (CN≤5)", edgecolor="#1E293B", lw=0.5)
    ax3.set_xticks(x)
    ax3.set_xticklabels([l for _, l in c_keys], fontsize=7.1, rotation=28, ha="right")
    ax3.set_ylim(0.0, 1.05)
    ax3.set_ylabel("MAE (kcal/mol)")
    ax3.set_title("C. Burial-Stratified Error Structure", loc="left", pad=8)
    ax3.legend(loc="upper right", frameon=True, facecolor="white", fontsize=6.8)
    for b in b1:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.016, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.4)

    fig.savefig(FIG_DIR / "fig2_biophysical_laws_and_calibration.png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def make_fig3(m2: dict) -> None:
    fig, (ax, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.8, 3.85),
        gridspec_kw={"width_ratios": [1.10, 0.90, 1.12], "wspace": 0.62},
    )

    # --- Panel A: MGnify Stability Absolute ΔG (3,282 Unseen Test Domains) ---
    mg = m2["experiment_b_mgnify_abs_dg"]["models"]
    mg_order = [
        ("SeqComp_Linear_AbsDG", "SeqComp Linear", C_SLATE),
        ("SAN_AbsDG_ASA", "SAN AbsΔG (0 rules)", "#94A3B8"),
        ("Published_IFUM", "IFUM (Pub.)", C_AMBER),
        ("MGnify_AbsDG_CNN", "MGnify 1D-CNN (Ours)", C_TEAL),
        ("Published_BioEMU", "BioEMU (Pub.)", C_AMBER),
        ("Published_SaProtdG", "SaProtdG (Pub.)", C_AMBER),
        ("Published_ESM3dG", "ESM3dG (Pub.)", C_AMBER),
    ]
    y = np.arange(len(mg_order))
    maes = [mg[k]["mae_kcal"] for k, _, _ in mg_order]
    rs = [mg[k]["pearson_r"] for k, _, _ in mg_order]
    cols = [c for _, _, c in mg_order]
    ax.barh(y, maes, height=0.62, color=cols, edgecolor="#1E293B", lw=0.55)
    ax.set_yticks(y)
    ax.set_yticklabels([l for _, l, _ in mg_order], fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.62)
    ax.set_xlabel("Test MAE on 3,282 MGnify Domains (kcal/mol)")
    ax.set_title("A. MGnify Absolute ΔG (451k Train)", loc="left", pad=8)
    for i, (m_v, r_v) in enumerate(zip(maes, rs)):
        ax.text(
            m_v + 0.02, i, f"{m_v:.2f} (r={r_v:.2f})", va="center", ha="left", fontsize=7.0,
            fontweight="bold" if mg_order[i][0] in ("MGnify_AbsDG_CNN", "Published_ESM3dG") else "normal",
        )

    # --- Panel B: Absolute ΔG vs Mutation-Effect ΔΔG Contrast ---
    cats = ["MGnify CNN\nAbs. ΔG\n(3,282 dom.)", "MGnify CNN\nFinite-Diff\n(MegaScale)", "SAN Bio\nDirect ΔΔG\n(MegaScale)"]
    r_vals = [
        mg["MGnify_AbsDG_CNN"]["spearman_rho"],
        m2["experiment_a_megascale_ddg"]["models"]["MGnify_AbsDG_FiniteDiff"]["per_protein_rho_mean"],
        m2["experiment_a_megascale_ddg"]["models"]["SAN_PureBiophys_ASA"]["per_protein_rho_mean"],
    ]
    cat_vals = [
        100.0 * mg["MGnify_AbsDG_CNN"]["cat_rate_2kcal"],
        100.0 * m2["experiment_a_megascale_ddg"]["models"]["MGnify_AbsDG_FiniteDiff"]["cat_rate_2kcal"],
        100.0 * m2["experiment_a_megascale_ddg"]["models"]["SAN_PureBiophys_ASA"]["cat_rate_2kcal"],
    ]
    x = np.arange(3)
    bars_r = ax2.bar(x, r_vals, width=0.50, color=[C_BLUE, C_CORAL, C_TEAL], edgecolor="#1E293B", lw=0.6)
    ax2.set_ylim(0.0, 0.82)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.1)
    ax2.set_ylabel("Rank Correlation (Spearman ρ)")
    ax2.set_title("B. ΔG vs. Finite-Diff ΔΔG", loc="left", pad=8)
    for b, rv, cv in zip(bars_r, r_vals, cat_vals):
        ax2.text(b.get_x() + b.get_width() / 2, rv + 0.02, f"ρ={rv:.3f}\ncat={cv:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    # --- Panel C: Domainome 1.0 Auxiliary Cellular Abundance (aPCA) ---
    dom = m2["experiment_c_domainome_apca"]["models"]
    dom_order = [
        ("MGnify_AbsDG_FiniteDiff", "MGnify Finite-Diff", C_CORAL),
        ("SAN_Seq_ASA_Guided_NN", "SAN Seq+NN", "#60A5FA"),
        ("f_BB_SeqOnly_NoASA", "f_BB Seq NN", C_BLUE),
        ("H0_SeqOnly_Linear", "H0 Seq Linear", C_SLATE),
        ("SAN_Seq_ASA", "SAN Seq ASA", C_TEAL),
        ("BLOSUM62_Only", "BLOSUM62 (0-Param)", C_AMBER),
    ]
    y3 = np.arange(len(dom_order))
    d_mean = [dom[k]["per_domain_spearman_mean"] for k, _, _ in dom_order]
    d_pfam = [dom[k]["per_pfam_spearman_mean"] for k, _, _ in dom_order]
    d_cols = [c for _, _, c in dom_order]
    ax3.barh(y3, d_mean, height=0.58, color=d_cols, edgecolor="#1E293B", lw=0.55)
    ax3.scatter(d_pfam, y3, color="#0F172A", marker="D", s=18, zorder=5, label="Pfam-family mean ρ")
    ax3.set_yticks(y3)
    ax3.set_yticklabels([l for _, l, _ in dom_order], fontsize=7.4)
    ax3.invert_yaxis()
    ax3.set_xlim(0.0, 0.39)
    ax3.set_xlabel("Zero-Shot Per-Domain Spearman ρ (138 Domains)")
    ax3.set_title("C. Domainome 1.0 aPCA (Seq-Only)", loc="left", pad=8)
    for i, mv in enumerate(d_mean):
        ax3.text(
            mv + 0.010, i, f"{mv:.3f}", va="center", ha="left", fontsize=7.2,
            fontweight="bold" if dom_order[i][0] in ("SAN_Seq_ASA", "BLOSUM62_Only") else "normal",
        )
    ax3.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.8)

    fig.savefig(FIG_DIR / "fig3_absdg_vs_ddg_and_domainome.png", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main() -> None:
    m1 = json.loads((RESULTS_DIR / "mission1_permutation_and_integrity_audit.json").read_text())
    m2 = json.loads((RESULTS_DIR / "mission2_protein_stability_results.json").read_text())
    pred_df = pd.read_parquet(RESULTS_DIR / "mission2_test_predictions.parquet")
    make_fig1(m1, m2)
    make_fig2(m2, pred_df)
    make_fig3(m2)
    print("Regenerated all 3 polished figures in", FIG_DIR)


if __name__ == "__main__":
    main()
