#!/usr/bin/env python3
"""Generate 300-DPI Nature-style figures for the Bidirectional Neural Residual H-ASA Brief."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH_DIR = Path(__file__).resolve().parent
RES_DIR = BENCH_DIR / "results"
FIG_DIR = BENCH_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito / Nature colorblind-safe palette
C_BIDIR = "#0072B2"    # deep blue (Bidirectional H-ASA)
C_NEURAL = "#D55E00"   # vermilion (Neural-Only)
C_SYMB = "#009E73"     # bluish green (Symbolic-Only)
C_STACK = "#E69F00"    # orange (Residual Stacking)
C_ONEWAY = "#CC79A7"   # reddish purple (One-Way Injection)
C_ABL1 = "#56B4E9"     # sky blue (No Rebalance)
C_ABL2 = "#7F7F7F"     # neutral slate (Wide Uncalibrated)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
})


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(axis=grid_axis, linestyle="-", alpha=0.75, zorder=0)
    ax.set_axisbelow(True)


def make_fig1(data: dict) -> None:
    summ = data["summary"]
    regimes = [
        ("R1_pure_null", "R1 Null"),
        ("R2_confounder_leakage", "R2 Confound."),
        ("R3_pure_symbolic_ood", "R3 Symb. OOD"),
        ("R4_interaction_only_xor3", "R4 XOR3+Prod"),
        ("R5_coupled_mult_synergy", "R5 Coupled"),
        ("R6_masked_weak_plus_dense", "R6 Weak+Dense"),
        ("R7_pure_dense_nonabstract", "R7 Pure Dense"),
        ("R8_regime_sign_shift_ood", "R8 Sign Shift"),
        ("R9_real_esol_solubility", "R9 ESOL Real"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.45), dpi=300)
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.98, top=0.75, bottom=0.20)

    # Panel a: OOD RMSE ratio relative to Neural_Only (log2 scale, <1 = beats Neural_Only!)
    arms_plot = [
        ("Bidirectional_HASA", "Bidirectional H-ASA", C_BIDIR, "o", 6.5),
        ("OneWay_Injection", "One-Way Injection", C_ONEWAY, "s", 4.8),
        ("Residual_Stacking", "Residual Stacking", C_STACK, "^", 4.8),
        ("Symbolic_Only", "Symbolic Only", C_SYMB, "D", 4.5),
    ]
    x = np.arange(len(regimes))
    ax1.axhline(1.0, color=C_NEURAL, linestyle="--", linewidth=1.2, label="Neural Only (ref = 1.0x)", zorder=1)
    offsets = [-0.18, -0.06, 0.06, 0.18]
    for (arm_key, label, col, mk, ms), off in zip(arms_plot, offsets):
        ratios = []
        for reg_key, _ in regimes:
            ref = max(summ[reg_key]["Neural_Only"]["ood_rmse_mean"], 1e-6)
            val = summ[reg_key][arm_key]["ood_rmse_mean"]
            ratios.append(val / ref)
        ax1.scatter(x + off, ratios, color=col, marker=mk, s=ms**2, label=label, zorder=3, edgecolors="white", linewidths=0.4)

    ax1.set_yscale("log")
    ax1.set_ylim(0.04, 3.2)
    ax1.set_yticks([0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    ax1.set_yticklabels(["0.05x", "0.10x", "0.25x", "0.50x", "1.0x", "2.0x"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in regimes], rotation=32, ha="right")
    ax1.set_ylabel("OOD RMSE relative to Neural Only (lower is better)")
    ax1.set_title("a   Out-of-distribution error across 9 regimes (5 seeds)", loc="left", pad=38)
    _style_ax(ax1, "y")

    # Direct callouts for biggest wins & honest boundary
    ax1.annotate("16.4x lower\n(5/5 seeds)", xy=(3 - 0.18, 0.151 / 2.476), xytext=(3.65, 0.068),
                 fontsize=7.0, fontweight="bold", color=C_BIDIR,
                 arrowprops=dict(arrowstyle="->", color=C_BIDIR, lw=0.8))
    ax1.annotate("11.0x lower\n(alpha=0)", xy=(2 - 0.18, 0.152 / 1.672), xytext=(0.30, 0.155),
                 fontsize=7.0, color=C_BIDIR,
                 arrowprops=dict(arrowstyle="->", color=C_BIDIR, lw=0.8))
    ax1.annotate("Honest boundary\n(+8% vs Neural)", xy=(6 - 0.18, 0.587 / 0.542), xytext=(5.15, 2.05),
                 fontsize=6.8, color="#334155",
                 arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8))
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), frameon=True,
               facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", ncol=3, fontsize=7.0)

    # Panel b: Interpretable Coverage vs OOD Catastrophic Resistance (mean across signal regimes R2-R9)
    sig_regs = [rk for rk, _ in regimes if rk != "R1_pure_null"]
    arms_b = [
        ("Neural_Only", "Neural Only", C_NEURAL, "X"),
        ("Symbolic_Only", "Symbolic Only", C_SYMB, "D"),
        ("Residual_Stacking", "Residual Stacking", C_STACK, "^"),
        ("OneWay_Injection", "One-Way Injection", C_ONEWAY, "s"),
        ("Abl_NoRebalance", "Abl: No Rebalance", C_ABL1, "v"),
        ("Bidirectional_HASA", "Bidirectional H-ASA", C_BIDIR, "o"),
    ]
    for arm_key, label, col, mk in arms_b:
        ic_m = np.mean([summ[rk][arm_key]["ic_var_mean"] for rk in sig_regs]) * 100.0
        cat_res_m = np.mean([100.0 - summ[rk][arm_key]["ood_cat_pct"] for rk in sig_regs])
        id_rmse_geo = float(np.exp(np.mean([np.log(max(summ[rk][arm_key]["id_rmse_mean"], 1e-4)) for rk in sig_regs])))
        sz = 95 if arm_key == "Bidirectional_HASA" else 65
        ax2.scatter(ic_m, cat_res_m, color=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidths=0.7)
        dx, dy = 2.0, 0.8
        if arm_key == "Symbolic_Only":
            dx, dy = -34.0, -3.2
        elif arm_key == "Neural_Only":
            dx, dy = 3.5, -1.2
        elif arm_key == "OneWay_Injection":
            dx, dy = -48.0, 0.8
        elif arm_key == "Residual_Stacking":
            dx, dy = -46.0, -3.6
        elif arm_key == "Abl_NoRebalance":
            dx, dy = -46.0, 0.2
        elif arm_key == "Bidirectional_HASA":
            dx, dy = -44.0, 2.2
        ax2.annotate(
            f"{label}\n(geo ID RMSE {id_rmse_geo:.2f})",
            xy=(ic_m, cat_res_m),
            xytext=(ic_m + dx, cat_res_m + dy),
            fontsize=6.9,
            fontweight=("bold" if arm_key == "Bidirectional_HASA" else "normal"),
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.6),
        )

    ax2.set_xlim(-6, 108)
    ax2.set_ylim(68, 100.5)
    ax2.set_xlabel("Mean interpretable variance coverage across R2–R9 (%)")
    ax2.set_ylabel("Mean OOD catastrophic-error resistance (%)")
    ax2.set_title("b   Accuracy–interpretability–robustness frontier (R2–R9)", loc="left", pad=8)
    _style_ax(ax2, "both")

    fig.savefig(FIG_DIR / "fig1_predictive_and_ood.png", dpi=300)
    plt.close(fig)


def make_fig2(data: dict) -> None:
    summ = data["summary"]
    runs = data["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.05), dpi=300)
    fig.subplots_adjust(wspace=0.30, left=0.08, right=0.97, top=0.86, bottom=0.20)

    # Panel a: Remaining Neural Sobolev H2 Hessian Energy (log1p scale)
    reg_list = [
        ("R2_confounder_leakage", "R2 Conf."),
        ("R3_pure_symbolic_ood", "R3 Symb."),
        ("R4_interaction_only_xor3", "R4 XOR3"),
        ("R5_coupled_mult_synergy", "R5 Coupl."),
        ("R6_masked_weak_plus_dense", "R6 Weak"),
        ("R7_pure_dense_nonabstract", "R7 Dense"),
        ("R8_regime_sign_shift_ood", "R8 Shift"),
        ("R9_real_esol_solubility", "R9 ESOL"),
    ]
    x = np.arange(len(reg_list))
    w = 0.20
    bar_specs = [
        ("Neural_Only", "Neural Only", C_NEURAL, -1.5 * w),
        ("Residual_Stacking", "Residual Stacking", C_STACK, -0.5 * w),
        ("OneWay_Injection", "One-Way Injection", C_ONEWAY, 0.5 * w),
        ("Bidirectional_HASA", "Bidirectional H-ASA", C_BIDIR, 1.5 * w),
    ]
    for arm_key, label, col, off in bar_specs:
        vals = [summ[rk][arm_key]["hess_h2_mean"] for rk, _ in reg_list]
        ax1.bar(x + off, vals, width=w * 0.92, color=col, label=label, zorder=3, edgecolor="white", linewidth=0.3)

    ax1.set_yscale("symlog", linthresh=0.2)
    ax1.set_ylim(0, 120)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in reg_list], rotation=30, ha="right")
    ax1.set_ylabel("Remaining Fluid Hessian energy H2 (symlog)")
    ax1.set_title("a   Abstraction reduces remaining neural curvature (H2)", loc="left", pad=8)
    _style_ax(ax1, "y")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", ncol=2, fontsize=7.0)

    # Annotate exact zero on R3 and R4 without collision
    ax1.annotate("0.00\n(dropped)", xy=(1 + 1.5 * w, 0.02), xytext=(1.06, 1.35),
                 fontsize=6.4, color=C_BIDIR, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_BIDIR, lw=0.7))
    ax1.annotate("0.00", xy=(2 + 1.5 * w, 0.02), xytext=(2.42, 0.42),
                 fontsize=6.7, color=C_BIDIR, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_BIDIR, lw=0.7))

    # Panel b: Round-by-round crystallization trajectory on R5 (seed 42) and R4 (seed 42)
    r5_s42 = [r for r in runs if r["regime"] == "R5_coupled_mult_synergy" and r["arm"] == "Bidirectional_HASA" and r["seed"] == 42][0]
    r4_s42 = [r for r in runs if r["regime"] == "R4_interaction_only_xor3" and r["arm"] == "Bidirectional_HASA" and r["seed"] == 42][0]
    r5_neural = [r for r in runs if r["regime"] == "R5_coupled_mult_synergy" and r["arm"] == "Neural_Only" and r["seed"] == 42][0]
    r4_neural = [r for r in runs if r["regime"] == "R4_interaction_only_xor3" and r["arm"] == "Neural_Only" and r["seed"] == 42][0]

    # Plot Normalized Residual Variance & Confirm RMSE from Round 0 (intercept/Neural-only baseline) through rounds
    r5_x = [0] + [rd["round"] for rd in r5_s42["rounds"]]
    r5_rv = [1.0] + [rd["resid_var_ratio"] for rd in r5_s42["rounds"]]
    r5_h2_rel = [1.0] + [rd["hess_h2"] / max(r5_neural["complexity"]["hessian_energy_h2"], 1e-6) for rd in r5_s42["rounds"]]

    r4_x = [0] + [rd["round"] for rd in r4_s42["rounds"]]
    r4_rv = [1.0] + [rd["resid_var_ratio"] for rd in r4_s42["rounds"]]
    r4_h2_rel = [1.0] + [rd["hess_h2"] / max(r4_neural["complexity"]["hessian_energy_h2"], 1e-6) for rd in r4_s42["rounds"]]

    ax2.plot(r5_x, r5_rv, marker="o", color=C_BIDIR, lw=2.0, label="R5 Coupled: residual var share", zorder=4)
    ax2.plot(r5_x, r5_h2_rel, marker="s", color=C_BIDIR, lw=1.5, ls="--", label="R5 Coupled: Fluid H2 / Neural H2", zorder=3)
    ax2.plot(r4_x, r4_rv, marker="^", color=C_SYMB, lw=2.0, label="R4 XOR3: residual var share", zorder=4)
    ax2.plot(r4_x, r4_h2_rel, marker="D", color=C_SYMB, lw=1.5, ls="--", label="R4 XOR3: Fluid H2 / Neural H2", zorder=3)

    ax2.annotate("R5 Rd 1: Fluid finds\nx0*x1*x2 & x0*x1", xy=(1, r5_rv[1]), xytext=(1.15, 0.36),
                 fontsize=6.9, color=C_BIDIR,
                 arrowprops=dict(arrowstyle="->", color=C_BIDIR, lw=0.8))
    ax2.annotate("R5 Rd 2: composes sin(x0*x1),\nprunes sin(x0)sin(x1)", xy=(2, r5_rv[2]), xytext=(1.65, 0.17),
                 fontsize=6.8, color=C_BIDIR,
                 arrowprops=dict(arrowstyle="->", color=C_BIDIR, lw=0.8))
    ax2.annotate("R4 Rd 1: Fluid spots xor3,\nCrystal absorbs -> alpha=0", xy=(1, r4_rv[1]), xytext=(1.05, 0.62),
                 fontsize=6.9, color=C_SYMB,
                 arrowprops=dict(arrowstyle="->", color=C_SYMB, lw=0.8))

    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(["Init (0)", "Round 1", "Round 2", "Round 3"])
    ax2.set_ylim(-0.04, 1.08)
    ax2.set_ylabel("Fraction of initial target var / Neural H2")
    ax2.set_title("b   Progressive transfer across rounds (seed 42)", loc="left", pad=8)
    _style_ax(ax2, "y")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    fig.savefig(FIG_DIR / "fig2_complexity_and_synergy.png", dpi=300)
    plt.close(fig)


def make_fig3(data: dict, diag: dict) -> None:
    summ = data["summary"]
    law3 = diag["law3_decoy_injection"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=300)
    fig.subplots_adjust(wspace=0.30, left=0.08, right=0.97, top=0.86, bottom=0.19)

    # Panel a: Ablation study on key discriminating regimes
    abl_regs = [
        ("R1_pure_null", "R1 Null\n(OOD RMSE)"),
        ("R3_pure_symbolic_ood", "R3 Symb. OOD\n(OOD RMSE)"),
        ("R4_interaction_only_xor3", "R4 XOR3\n(OOD RMSE)"),
        ("R9_real_esol_solubility", "R9 ESOL Real\n(OOD RMSE)"),
    ]
    x = np.arange(len(abl_regs))
    w = 0.24
    abl_arms = [
        ("Bidirectional_HASA", "Bidirectional H-ASA", C_BIDIR, -w),
        ("Abl_NoRebalance", "No Rebalance (a=1)", C_ABL1, 0.0),
        ("Abl_WideUncalibrated", "Wide Uncalibrated", C_ABL2, w),
    ]
    for arm_key, label, col, off in abl_arms:
        means = np.array([summ[rk][arm_key]["ood_rmse_mean"] for rk, _ in abl_regs])
        sds = np.array([summ[rk][arm_key]["ood_rmse_sd"] for rk, _ in abl_regs])
        yerr_lo = np.minimum(means, sds)
        ax1.bar(x + off, means, yerr=[yerr_lo, sds], width=w * 0.90, color=col, label=label,
                zorder=3, capsize=2.5, error_kw={"lw": 0.8, "ecolor": "#334155"}, edgecolor="white", linewidth=0.3)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in abl_regs])
    ax1.set_ylabel("OOD RMSE (mean ± s.d., 5 seeds)")
    ax1.set_ylim(0, 1.68)
    ax1.set_title("a   Ablations: rebalancing & reversibility vs wide injection", loc="left", pad=8)
    _style_ax(ax1, "y")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    # Panel b: Law-3 Decoy Injection Stress Test (24 irrelevant channels bypassing Kraft firewall)
    modes = [
        ("none", "Kraft Firewall\n(0 decoys pass)", C_SYMB),
        ("additive_only", "Zero-Init Add.\n(24 decoys)", C_ABL1),
        ("calibrated_gated", "Zero-Init FiLM\n(24 decoys)", C_BIDIR),
        ("wide_uncalibrated", "Wide Concat\n(24 decoys, Law 3)", C_NEURAL),
    ]
    xb = np.arange(len(modes))
    id_m = [law3[k]["id_rmse_mean"] for k, _, _ in modes]
    ood_m = [law3[k]["ood_rmse_mean"] for k, _, _ in modes]
    ood_s = [law3[k]["ood_rmse_sd"] for k, _, _ in modes]
    cols = [c for _, _, c in modes]

    ax2.bar(xb - 0.18, id_m, width=0.34, color=cols, alpha=0.55, edgecolor="white", label="ID RMSE", zorder=3)
    ax2.bar(xb + 0.18, ood_m, yerr=ood_s, width=0.34, color=cols, alpha=0.95, edgecolor="white",
            capsize=2.5, error_kw={"lw": 0.8, "ecolor": "#334155"}, label="OOD RMSE (decoy shift)", zorder=3)

    for idx_m, (k, _, _) in enumerate(modes):
        wn = law3[k]["inj_norm_mean"]
        ax2.text(xb[idx_m] + 0.18, ood_m[idx_m] + ood_s[idx_m] + 0.05, f"{ood_m[idx_m]:.2f}\n||W||={wn:.1f}",
                 ha="center", va="bottom", fontsize=6.8, color="#1E293B")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl, _ in modes])
    ax2.set_ylabel("Test RMSE (24 shuffled decoy channels)")
    ax2.set_ylim(0, 1.92)
    ax2.set_title("b   Law-3 stress test: Kraft firewall vs wide decoys", loc="left", pad=8)
    _style_ax(ax2, "y")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    fig.savefig(FIG_DIR / "fig3_ablations_and_law3.png", dpi=300)
    plt.close(fig)


def main() -> None:
    data = json.loads((RES_DIR / "benchmark_results.json").read_text(encoding="utf-8"))
    diag = json.loads((RES_DIR / "targeted_diagnostics.json").read_text(encoding="utf-8"))
    make_fig1(data)
    make_fig2(data)
    make_fig3(data, diag)
    print(f"Generated 3 figures at 300 DPI in {FIG_DIR}")


if __name__ == "__main__":
    main()
