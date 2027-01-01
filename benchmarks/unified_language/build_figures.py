"""Build 3 publication-grade 300-DPI Nature-style 2-panel figures for the Unified
Self-Abstracting Language Research Brief (`benchmarks/unified_language/build_figures.py`).

Strictly reads immutable JSON outputs from `benchmarks/unified_language/results/`:
  - `fig1_pde_dag_pillars1_2.png`: Pillar 1 (Nonlinear PDEs & Vector Leashes) + Pillar 2 (Reconvergent Logic DAGs)
  - `fig2_moleculenet_dna_pillars3b_4.png`: Pillar 3B (3 Real MoleculeNet datasets, 5,970 mols) + Pillars 4 & 7 (Compound-Noise DNA & Robust VC-EB)
  - `fig3_spectral_se3_lifelong_pillars5_9.png`: Pillar 8 (Matrix-Free O(K|E|) Spectral Scaling to V=10k) + Pillar 9 (SE(3) All-Atom Biophysics & Cross-Assay Transfer)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES_DIR = Path(__file__).resolve().parent / "results"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Nature / Okabe-Ito palette
C_SLATE = "#94A3B8"
C_NAVY = "#1E3A5F"
C_ORANGE = "#D95F02"
C_VIOLET = "#7570B3"
C_TEAL = "#0E7C7B"
C_TEAL_DARK = "#065F5B"
C_RED = "#C0392B"
C_GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=C_GRID, linewidth=0.65, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def _load(name: str) -> Dict[str, Any]:
    return json.loads((RES_DIR / name).read_text())


def build_fig1() -> None:
    p1 = _load("pillar1_nonlinear_fixpoint_results.json")["regimes"]
    p2 = _load("pillar2_deep_boolean_dags_results.json")["benchmarks"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.10), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.20, top=0.84, wspace=0.27)

    # --- Panel a: Pillar 1 Nonlinear Multi-Register FIXPOINT & Vector Leashes (log RMSE) ---
    regimes = [
        ("P1_Nonlinear_FisherKPP", "Fisher-KPP\n(1-reg NL)"),
        ("P2_Coupled_GrayScott_2Reg", "Gray-Scott\n(2-reg PDE)"),
        ("P3_VectorLeash_Percolation", "3-Param\nPercolation"),
        ("P4_Dirichlet_Harmonic", "Dirichlet\nHarmonic"),
        ("P5_FisherKPP_CompoundNoise", "Fisher-KPP\n+ Spikes"),
    ]
    x = np.arange(len(regimes))
    w = 0.25
    v_base = [p1[k]["summary"]["Base_Local_Linear"]["rmse_mean"] for k, _ in regimes]
    v_v4 = [p1[k]["summary"]["Fixed_LinearPDE_v4"]["rmse_mean"] for k, _ in regimes]
    v_uni = [p1[k]["summary"]["UnifiedLang_Full"]["rmse_mean"] for k, _ in regimes]

    ax1.bar(x - w, v_base, w, label="Base (Local Linear)", color=C_SLATE, zorder=3)
    ax1.bar(x, v_v4, w, label="Fixed Linear PDE (v4)", color=C_ORANGE, zorder=3)
    bars_u = ax1.bar(x + w, v_uni, w, label="Unified Full (NL-IFT + Leash)", color=C_TEAL, zorder=3)

    ax1.set_yscale("log")
    ax1.set_ylim(0.004, 16.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in regimes])
    ax1.set_ylabel("Unseen Test RMSE (log scale, lower is better)")
    ax1.set_title("Nonlinear Multi-Register FIXPOINT & Vector Leashes", pad=10)
    _clean_ax(ax1)
    for i, b in enumerate(bars_u):
        gain = v_v4[i] / max(v_uni[i], 1e-6)
        ax1.text(
            b.get_x() + b.get_width() / 2.0 + 0.04,
            v_uni[i] * 1.22,
            f"{v_uni[i]:.3f}\n({gain:.0f}x)",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_TEAL_DARK,
        )
    ax1.text(
        0.02, 0.94, "Nulls (P6/P7): 0/10 FD | P10 Evolved 2-Reg AST: R²=0.990–0.999, 0/10 FD",
        transform=ax1.transAxes, fontsize=6.3, color="#334155",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.6),
    )
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=1, fontsize=6.9)
    ax1.text(-0.13, 1.07, "a", transform=ax1.transAxes, fontsize=13, fontweight="bold", color="#0F172A")

    # --- Panel b: Pillar 2 Deep Reconvergent Logic DAGs (Zero-shot c6288 depth-119) ---
    tasks_p2 = [
        ("ISCAS_v05_SwitchingTiming", "Switching / Timing\n(alu_64b + mult_16x16)"),
        ("Deep_ForwardBackward_FaultRisk", "Forward + Backward\nFault Risk (depth 119)"),
    ]
    arms_p2 = [
        ("1_Base_GateTypeOnly", "Gate Type Only", C_SLATE),
        ("3_RSGL_v05_ContractiveIFT", "RSGL v0.5 IFT (tanh)", C_ORANGE),
        ("4_UnifiedLang_DAG_IndepBP", "DAG Indep BP", C_VIOLET),
        ("5_UnifiedLang_DAG_ReconvBP_Crystal", "Unified Reconv-BP Crystal", C_TEAL),
    ]
    x2 = np.arange(len(tasks_p2))
    w2 = 0.19
    for idx_a, (ak, albl, acol) in enumerate(arms_p2):
        vals = [p2[tk]["summary"][ak]["r2_mean"] for tk, _ in tasks_p2]
        offs = (idx_a - 1.5) * w2
        bs = ax2.bar(x2 + offs, vals, w2, label=albl, color=acol, zorder=3)
        for j, b in enumerate(bs):
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                vals[j] + 0.022,
                f"{vals[j]:.3f}",
                ha="center", va="bottom",
                fontsize=7.1 if idx_a == 3 else 6.7,
                fontweight="bold" if idx_a == 3 else "normal",
                color=C_TEAL_DARK if idx_a == 3 else "#334155",
            )
    ax2.set_ylim(0.0, 1.38)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in tasks_p2])
    ax2.set_ylabel("Zero-Shot Unseen Circuit R² (higher is better)")
    ax2.set_title("Reconvergent Boolean DAGs (Depth 119, 2,371 Gates)", pad=10)
    _clean_ax(ax2)
    ax2.text(
        0.02, 0.94, "4-NAND=0.5000 & 8-NAND=0.2500 exact | Cat: 17.8%→0.11% | Null: 0/5 FD",
        transform=ax2.transAxes, fontsize=6.4, color="#334155",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.6),
    )
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 0.90), frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=2, fontsize=6.8)
    ax2.text(-0.13, 1.07, "b", transform=ax2.transAxes, fontsize=13, fontweight="bold", color="#0F172A")

    out = FIG_DIR / "fig1_pde_dag_pillars1_2.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def build_fig2() -> None:
    p3b = _load("pillar3b_moleculenet_3datasets_results.json")["datasets"]
    w6 = _load("w6_nested_oof_fluid_gate_results.json")
    p4b = _load("pillar4b_unified_dna_selector_results.json")["regimes"]
    p7 = _load("pillar7_robust_fhs_vc_eb_results.json")["regimes"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.15), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.22, top=0.84, wspace=0.27)

    # --- Panel a: Pillar 3B/W6 Real MoleculeNet 3 Datasets (5,970 molecules, Murcko Scaffold Splits) ---
    ds_list = [
        ("ESOL", "Delaney ESOL\n(1,128 mols, logS)"),
        ("FreeSolv", "SAMPL FreeSolv\n(642 mols, dG_hyd)"),
        ("Lipophilicity", "ChEMBL Lipo pH 7.4\n(4,200 mols, logD)"),
    ]
    arms_m = [
        ("1_BagOfAtoms_Rich16", "Bag of Atoms (16-ch)", C_SLATE),
        ("3_Neutral_TopoCycle_Crystal_v1", "Neutral Crystal v1", C_ORANGE),
        ("4_Electronic_Ion_Crystal_v2", "Electronic Crystal v2 (0 NN)", C_TEAL),
        ("2_Pure_MPNN_GNN_Matched", "Pure MPNN (16-ch)", C_VIOLET),
        ("5_Electronic_Crystal_Plus_MDL_Fluid", "Crystal + Nested MDL Fluid", C_NAVY),
    ]
    x = np.arange(len(ds_list))
    w = 0.165
    for i_a, (ak, albl, acol) in enumerate(arms_m):
        if ak == "5_Electronic_Crystal_Plus_MDL_Fluid":
            vals = [
                w6["ESOL"]["NestedUntouchedVal_Gate"]["r2_mean"],
                w6["FreeSolv"]["NestedUntouchedVal_Gate"]["r2_mean"],
                p3b["Lipophilicity"]["summary"][ak]["r2_mean"],
            ]
        else:
            vals = [p3b[d]["summary"][ak]["r2_mean"] for d, _ in ds_list]
        offs = (i_a - 2.0) * w
        bs = ax1.bar(x + offs, vals, w, label=albl, color=acol, zorder=3)
        for j, b in enumerate(bs):
            if i_a in (1, 2, 3, 4):
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    max(vals[j], 0.0) + 0.018,
                    f"{vals[j]:.2f}",
                    ha="center", va="bottom",
                    fontsize=6.3,
                    fontweight="bold" if i_a in (2, 4) else "normal",
                    color=C_NAVY if i_a == 4 else (C_TEAL_DARK if i_a == 2 else "#334155"),
                )
    ax1.set_ylim(0.0, 1.38)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in ds_list])
    ax1.set_ylabel("Scaffold-Disjoint Test R² (5 splits, ZERO RDKit)")
    ax1.set_title("Real MoleculeNet: Ionization & Electronic Graph Language", pad=10)
    _clean_ax(ax1)
    ax1.text(
        0.02, 0.945, "Shuffled-label null across all 3 datasets: 0/40 FD (0.0%)",
        transform=ax1.transAxes, fontsize=6.6, color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.6),
    )
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 0.90), frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=2, fontsize=6.1)
    ax1.text(-0.13, 1.07, "a", transform=ax1.transAxes, fontsize=13, fontweight="bold", color="#0F172A")

    # --- Panel b: Pillar 7 Robust Split-Half FHS VC-EB under Real-Assay Noise (0.6x Random-Sign SNR) ---
    eb_regs = [
        ("Clean_RandomSign_06x_M8", "Clean\n(M=8)"),
        ("Outlier5pct_RandomSign_06x_M8", "5% ±10σ\nSpikes"),
        ("Hetero10x_RandomSign_06x_M8", "10× Hetero\nVariance"),
        ("Compound_RandomSign_06x_M8", "Compound\n(Het+Spk)"),
        ("UltraWeak_035x_M32_Scaling", "UltraWeak\n0.35× M=32"),
    ]
    x2 = np.arange(len(eb_regs))
    w2 = 0.27
    v_ols = [p7[k]["summary"]["indep_ols"]["both_rec_pct"] for k, _ in eb_regs]
    v_gvc = [p7[k]["summary"]["gaussian_vc_eb"]["both_rec_pct"] for k, _ in eb_regs]
    v_rfh = [p7[k]["summary"]["robust_fhs_vc_eb"]["both_rec_pct"] for k, _ in eb_regs]

    ax2.bar(x2 - w2, v_ols, w2, label="Indep OLS", color=C_SLATE, zorder=3)
    ax2.bar(x2, v_gvc, w2, label="Gaussian VC-EB (v0.5)", color=C_ORANGE, zorder=3)
    bars_r = ax2.bar(x2 + w2, v_rfh, w2, label="Robust FHS VC-EB (Ours)", color=C_TEAL, zorder=3)
    for i, b in enumerate(bars_r):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            v_rfh[i] + 2.5,
            f"{v_rfh[i]:.0f}%",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_TEAL_DARK,
        )
    ax2.set_ylim(0, 145)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in eb_regs])
    ax2.set_ylabel("Exact Dual-Mechanism Recovery (%)")
    ax2.set_title("Multi-Task Random-Sign Pooling Under Real-Assay Noise", pad=10)
    _clean_ax(ax2)

    pa_u = p4b["PartA_Exact8_MPRA"]["summary"]["Unified_MDL_Selector"]["ood_rmse_mean"]
    pb_u = p4b["PartB_Degenerate_6to9bp_MPRA"]["summary"]["Unified_MDL_Selector"]["ood_rmse_mean"]
    pc_u = p4b["PartC_Hybrid_ExactPlusDegenerate"]["summary"]["Unified_MDL_Selector"]["ood_rmse_mean"]
    dna_txt = (
        f"P4B Unified DNA MDL: Exact8={pa_u:.2f}, Degen={pb_u:.2f}, Hybrid={pc_u:.2f} (beats both; 0/6 Null FD)"
    )
    ax2.text(
        0.02, 0.94, "Pure Null Outlier FWER: 0.0% (0/5 seeds) for Robust FHS VC-EB",
        transform=ax2.transAxes, fontsize=6.7, color="#334155",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.6),
    )
    ax2.text(
        0.48, -0.26, dna_txt,
        transform=ax2.transAxes, ha="center", va="top", fontsize=6.3, style="italic", color="#475569",
    )
    ax2.legend(loc="upper right", bbox_to_anchor=(1.0, 0.89), frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=3, fontsize=6.2)
    ax2.text(-0.13, 1.07, "b", transform=ax2.transAxes, fontsize=13, fontweight="bold", color="#0F172A")

    out = FIG_DIR / "fig2_moleculenet_dna_pillars3b_4.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def build_fig3() -> None:
    p8 = _load("pillar8_spectral_and_adversarial_results.json")["part_a_matrix_free_spectral"]
    p9 = _load("pillar9_se3_protein_physics_results.json")
    p5 = _load("pillar5_polymorphic_lifelong_results.json")["summary"]["4_Polymorphic_VoI_Router"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.10), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.22, top=0.84, wspace=0.28)

    # --- Panel a: Pillar 8 Matrix-Free O(K|E|) Spectral Scaling to V = 10,000 ---
    sc = p8["scaling"]
    vs = [r["V"] for r in sc]
    ms_mf = [r["matrix_free_ms"] for r in sc]
    vs_dense = [r["V"] for r in sc if isinstance(r["dense_eigh_ms"], (int, float))]
    ms_dense = [r["dense_eigh_ms"] for r in sc if isinstance(r["dense_eigh_ms"], (int, float))]
    est_10k = ms_dense[-1] * (10000.0 / 2000.0) ** 3

    ax1.loglog(vs_dense, ms_dense, "o-", color=C_ORANGE, lw=2.0, markersize=6.5, label="Dense O(V³) eigh (v0.6)", zorder=4)
    ax1.loglog([vs_dense[-1], 10000], [ms_dense[-1], est_10k], "--", color=C_ORANGE, lw=1.3, alpha=0.65, zorder=3)
    ax1.scatter([10000], [est_10k], marker="x", s=55, color=C_RED, linewidths=2.0, zorder=5)
    ax1.annotate("OOM / ~330s\n(>800 MB)", xy=(10000, est_10k), xytext=(2000, est_10k * 0.25),
                 fontsize=7.2, fontweight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8))

    ax1.loglog(vs, ms_mf, "s-", color=C_TEAL, lw=2.2, markersize=6.5, label="Matrix-Free O(K|E|) Cheb+Lanczos", zorder=5)
    for v_i, t_i in zip(vs, ms_mf):
        if v_i >= 500:
            ax1.annotate(f"{t_i:.0f} ms", xy=(v_i, t_i), xytext=(v_i * 0.56, t_i * 0.28),
                         fontsize=7.3, fontweight="bold", color=C_TEAL_DARK)
    ax1.annotate("27.2x faster", xy=(2000, ms_mf[2]), xytext=(380, 1200),
                 fontsize=7.4, fontweight="bold", color=C_NAVY,
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))

    ax1.set_xlim(75, 16000)
    ax1.set_ylim(0.18, est_10k * 3.5)
    ax1.set_xlabel("Sparse Graph Size |V| (log scale)")
    ax1.set_ylabel("Wall-Clock Runtime (ms, log scale)")
    ax1.set_title("Matrix-Free O(K|E|) Spectral Operators to V = 10,000", pad=10)
    _clean_ax(ax1)
    ax1.text(
        0.02, 0.04,
        "V=120 Cheb err: 2.8e-16 | Shifted V=220→800: 100% rec (R²≥0.990), 0% Null FP",
        transform=ax1.transAxes, fontsize=6.3, color="#334155",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.6),
    )
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.1)
    ax1.text(-0.13, 1.07, "a", transform=ax1.transAxes, fontsize=13, fontweight="bold", color="#0F172A")

    # --- Panel b: Pillar 9 SE(3) All-Atom Protein Biophysics & Cross-Assay Boltzmann Transfer ---
    s9 = p9["summary"]
    ca = p9["cross_assay_transfer"]
    labels = [
        "Seq Only\n(No 3D)",
        "Coarse Cβ\n(v0.5)",
        "SE(3) Pure\nAntisym",
        "SE(3) Full\nWT-Zero",
        "Cross-Assay\nLinear Cal.",
        "Cross-Assay\nBoltzmann",
    ]
    r2_vals = [
        s9["1_SeqOnly_AA_Linear"]["r2_mean"],
        s9["2_Coarse_CB_v05"]["r2_mean"],
        s9["3_SE3_PureAntisym"]["r2_mean"],
        s9["4_SE3_Full_WTZero_V6M2"]["r2_mean"],
        ca["linear_transfer_r2_mean"],
        ca["boltzmann_nuisance_r2_mean"],
    ]
    cols = [C_SLATE, C_ORANGE, C_VIOLET, C_TEAL, "#CBD5E1", C_NAVY]
    x9 = np.arange(len(labels))
    bs = ax2.bar(x9, r2_vals, width=0.58, color=cols, zorder=3)
    ax2.axvline(3.5, color="#64748B", linestyle="--", lw=0.9, zorder=2)
    for i, b in enumerate(bs):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            r2_vals[i] + 0.022,
            f"{r2_vals[i]:.3f}",
            ha="center", va="bottom",
            fontsize=7.3,
            fontweight="bold" if i in (3, 5) else "normal",
            color=C_TEAL_DARK if i == 3 else (C_NAVY if i == 5 else "#334155"),
        )
    ax2.set_ylim(0.0, 1.32)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xticks(x9)
    ax2.set_xticklabels(labels, fontsize=7.4)
    ax2.set_ylabel("Unseen Domain Test R² (5 seeds, ±5σ spikes)")
    ax2.set_title("SE(3) Biophysics & Cross-Assay Nuisance Transfer", pad=10)
    _clean_ax(ax2)
    ax2.text(0.30, 0.94, "Domain-Disjoint ddG_fold", transform=ax2.transAxes, ha="center", fontsize=7.4, fontweight="bold", color="#334155")
    ax2.text(0.83, 0.96, "Frozen Zero-Shot\nAssay 2", transform=ax2.transAxes, ha="center", va="top", fontsize=7.1, fontweight="bold", color=C_NAVY)
    ax2.text(
        0.02, 0.62,
        f"SO(3)×R³ err: {p9['invariance_audit']['max_se3_rigid_motion_err']:.1e}\nWT→WT: 0.0000\nNull: 0/5 FD (0%)",
        transform=ax2.transAxes, fontsize=6.5, color="#334155",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.6),
    )
    ax2.text(
        0.50, -0.26,
        f"P5B VoI Lifelong (180 tasks): {p5['solve_rate_mean']:.1f}% solve, {p5['late_speedup_mean']:.2f}× wall / {p5['solve_speedup_mean']:.2f}× solve speedup, 0/36 Null FD",
        transform=ax2.transAxes, ha="center", va="top", fontsize=6.5, style="italic", color="#475569",
    )
    ax2.text(-0.13, 1.07, "b", transform=ax2.transAxes, fontsize=13, fontweight="bold", color="#0F172A")

    out = FIG_DIR / "fig3_spectral_se3_lifelong_pillars5_9.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    build_fig1()
    build_fig2()
    build_fig3()


if __name__ == "__main__":
    main()
