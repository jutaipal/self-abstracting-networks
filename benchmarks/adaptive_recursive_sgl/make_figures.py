"""Generate 3 publication-grade 300-DPI Nature-style figures for Adaptive Recursive SGL."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_RES_DIR = _THIS_DIR / "results"
_FIG_DIR = _THIS_DIR / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean Nature-inspired colorblind-safe palette
NAVY = "#1B365D"
TEAL = "#008080"
CORAL = "#D95F43"
GOLD = "#D4A017"
SLATE = "#64748B"
PURPLE = "#6A4C93"
GREEN = "#2E7D32"
LIGHT_GRAY = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def make_fig1_hypersphere() -> None:
    d = json.loads((_RES_DIR / "hypersphere_study.json").read_text())
    s = d["summary"]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.45), dpi=300)
    arms = [
        ("No_Hypersphere", "No HS", SLATE),
        ("Global_Isotropic_HS", "Global Iso HS", CORAL),
        ("Global_Isotropic_HS_Shrink", "Global HS + Shrink", GOLD),
        ("Adaptive_Support_PermShadow_HS", "Adaptive Shadow HS", TEAL),
    ]

    # Panel A: Counterexamples & Discovery (FD Rate on H2, H5; Recall on H4, H6)
    ax = axes[0]
    metrics = [
        ("H2\nFD Rate", "H2_scarce_confirm_discovery", "any_fd_rate"),
        ("H5 Struct.\nFD Rate", "H5_structured_graph_noise", "any_fd_rate"),
        ("H4 Rare\nRecall", "H4_rare_localized_signal", "recall_mean"),
        ("H6 Weak\nRecall", "H6_weak_complementary_pair", "recall_mean"),
    ]
    x = np.arange(len(metrics))
    w = 0.19
    for idx, (ak, label, col) in enumerate(arms):
        vals = [s[reg][ak][mk] for _, reg, mk in metrics]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=label, color=col, edgecolor="white", linewidth=0.5)
    ax.axvline(1.5, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax.text(0.5, 1.07, "Lower is better (FD)", ha="center", fontsize=7.2, color="#475569")
    ax.text(2.5, 1.07, "Higher is better (Recall)", ha="center", fontsize=7.2, color="#475569")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Rate (5-seed mean)")
    ax.set_title("A. Discovery & Two Counterexamples")

    # Panel B: Predictive RMSE across Low-SNR (H1), Rare Pocket (H4), Weak Partner (H6)
    ax = axes[1]
    rmse_items = [
        ("H1 Low-SNR\nTest RMSE", "H1_low_snr_predictive", "rmse_te_mean"),
        ("H4 Rare\nPocket RMSE", "H4_rare_localized_signal", "pocket_rmse_mean"),
        ("H6 Weak Pair\nTest RMSE", "H6_weak_complementary_pair", "rmse_te_mean"),
    ]
    x2 = np.arange(len(rmse_items))
    for idx, (ak, label, col) in enumerate(arms):
        vals = [s[reg][ak][mk] for _, reg, mk in rmse_items]
        bars = ax.bar(x2 + (idx - 1.5) * w, vals, width=w, label=label, color=col, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0, rotation=90)
    ax.set_xticks(x2)
    ax.set_xticklabels([m[0] for m in rmse_items])
    ax.set_ylim(0, 1.95)
    ax.set_ylabel("Test RMSE (lower is better)")
    ax.set_title("B. Predictive Error & Shrinkage")

    # Panel C: GPU Compute Efficiency at B=4,096 (H3)
    ax = axes[2]
    arm_labels = [a[1] for a in arms]
    ms_vals = [s["H3_gpu_compute_efficiency"][a[0]]["wall_ms_mean"] for a in arms]
    fit_vals = [s["H3_gpu_compute_efficiency"][a[0]]["ridge_fits_mean"] for a in arms]
    cols = [a[2] for a in arms]
    y_pos = np.arange(len(arms))
    bars = ax.barh(y_pos, ms_vals, height=0.55, color=cols, edgecolor="white")
    for b, ms, nf in zip(bars, ms_vals, fit_vals):
        ax.text(ms + 1.8, b.get_y() + b.get_height() / 2.0, f"{ms:.1f} ms ({nf:.0f} fits)", va="center", fontsize=7.2, color="#1E293B")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(arm_labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 132)
    ax.set_xlabel("Wall-clock time (ms) on RTX 3060 (B=4,096)")
    ax.set_title("C. GPU Pre-Stripping Efficiency (H3)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(_FIG_DIR / "fig1_hypersphere_regimes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_meta_rules_and_5actions() -> None:
    d = json.loads((_RES_DIR / "adaptive_benchmark.json").read_text())
    t2 = d["track2_meta_rules"]
    t3 = d["track3_adaptive_director"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.85), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.55]})

    # Panel A: Track 2 Learned Meta-Rules (Compositional vs Shallow Curriculum)
    ax = axes[0]
    rules = [
        ("R0_ATOM_ONLY", "R0 Atom\nFallback"),
        ("R1_EXTRACT_PAIR", "R1 Extract\nSubgraph"),
        ("R2_SELF_COMPOSE_1", "R2 Unary\nSelf-Comp"),
        ("R3_SELF_COMPOSE_2", "R3 Binary\nSelf-Comp"),
        ("R4_CROSS_COMPOSE", "R4 Cross\nCompose"),
        ("R5_DECAY_PRUNE", "R5 Decay\nPrune"),
        ("R6_BLOAT_DEC_WRAP", "R6 Bloat\n(Decoy)"),
    ]
    comp_rates = [t2["compositional_summary"]["rule_enable_rate"].get(rk, 0.0) for rk, _ in rules]
    shal_rates = [t2["shallow_summary"]["rule_enable_rate"].get(rk, 0.0) for rk, _ in rules]
    y = np.arange(len(rules))
    h = 0.36
    ax.barh(y - h / 2, comp_rates, height=h, label="Compositional (4-hop Go -> L2)", color=TEAL)
    ax.barh(y + h / 2, shal_rates, height=h, label="Shallow Counterexample (-> L0)", color=CORAL)
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in rules])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.18)
    ax.set_xlabel("Enable rate across 5 seeds")
    ax.set_title("A. Learned Language-Writing Meta-Rules")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Track 3 Per-Family Solve Rate Across 8 Opaque Mixed Tasks
    ax = axes[1]
    fams = [
        ("M1_deep_recursive_go", "M1\nGo 4-hop\n(A1:Rep)"),
        ("M2_memory_even_parity", "M2\nParity\n(A2:Mem)"),
        ("M3_bridge_tie_ambiguous", "M3\n3-Reg Tie\n(A3:Obs)"),
        ("M4_alien_max_depth", "M4\nAlien Max\n(Wall)"),
        ("M5_hybrid_symbolic_plus_dense", "M5\nHybrid\n(A5:Neu)"),
        ("M6_shallow_counterexample", "M6\nShallow\n(A0:Stop)"),
        ("M7_rare_localized_motif", "M7\nRare 4%\n(A0:Stop)"),
        ("M8_structured_noise_null", "M8\nStruct Null\n(A0:Stop)"),
    ]
    arms_p = [
        ("Fixed_Level0_1x", "Level-0 1x (50.0%)", SLATE),
        ("Fixed_Level0_4x_Enum", "Level-0 4x Enum (50.0%)", GOLD),
        ("Fixed_Recursive_L2_Always", "Recursive L2 Always (62.5%)", CORAL),
        ("HASA_Adaptive_Director", "H-ASA Adaptive 5-Action (92.5%)", NAVY),
    ]
    x = np.arange(len(fams))
    w = 0.20
    for idx, (ak, label, col) in enumerate(arms_p):
        vals = [t3["family_summary"][fk][ak]["solve_rate"] for fk, _ in fams]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=label, color=col, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f[1] for f in fams], fontsize=7.0)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Unseen Test Solve Rate (5 seeds)")
    ax.set_title("B. Opaque Mixed-Regime Solve Rate (H-ASA = Oracle 92.5%)")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    fig.tight_layout()
    fig.savefig(_FIG_DIR / "fig2_meta_rules_and_5actions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_all_in_cost() -> None:
    d = json.loads((_RES_DIR / "adaptive_benchmark.json").read_text())
    t3 = d["track3_adaptive_director"]
    arm_sum = t3["arm_summary"]
    sb = t3["shared_budget_table"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.65), dpi=300)

    # Panel A: All-In Work per Solved Task (F + H*c) / (H*sr) vs Task Horizon H
    ax = axes[0]
    H_grid = np.geomspace(4, 512, 120)
    plot_arms = [
        ("Fixed_Level0_1x", "Level-0 1x (50% solved, F=0)", SLATE, "--"),
        ("Fixed_Level0_4x_Enum", "Level-0 4x Enum (50% solved, F=0)", GOLD, "-."),
        ("Fixed_Recursive_L2_Always", "Recursive L2 Always (62.5%, F=557k)", CORAL, ":"),
        ("Fixed_Neural_Always", "Neural Always (62.5%, F=0)", PURPLE, "--"),
        ("HASA_Adaptive_Director", "H-ASA Adaptive (92.5%, F=2.03M)", NAVY, "-"),
    ]
    for ak, label, col, ls in plot_arms:
        F_a = arm_sum[ak]["setup_work_F"]
        c_a = arm_sum[ak]["mean_online_work_c"]
        sr_a = arm_sum[ak]["solve_rate_all"]
        wps = (F_a + H_grid * c_a) / (H_grid * sr_a)
        ax.plot(H_grid, wps / 1000.0, label=label, color=col, linestyle=ls, linewidth=2.0 if ak == "HASA_Adaptive_Director" else 1.5)

    # Annotate exact break-even points
    be_4x = t3["breakeven_horizons"]["HASA_vs_Level0_4x_work_per_solved"]
    be_rl = t3["breakeven_horizons"]["HASA_vs_Recursive_Always_work_per_solved"]
    y_be_4x = (arm_sum["HASA_Adaptive_Director"]["setup_work_F"] + be_4x * arm_sum["HASA_Adaptive_Director"]["mean_online_work_c"]) / (be_4x * arm_sum["HASA_Adaptive_Director"]["solve_rate_all"]) / 1000.0
    y_be_rl = (arm_sum["HASA_Adaptive_Director"]["setup_work_F"] + be_rl * arm_sum["HASA_Adaptive_Director"]["mean_online_work_c"]) / (be_rl * arm_sum["HASA_Adaptive_Director"]["solve_rate_all"]) / 1000.0
    ax.scatter([be_4x, be_rl], [y_be_4x, y_be_rl], color=[GOLD, CORAL], edgecolor=NAVY, zorder=5, s=42)
    ax.annotate(f"H*={be_4x:.1f} vs L0-4x", xy=(be_4x, y_be_4x), xytext=(4.3, y_be_4x * 0.72),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9), fontsize=7.2, fontweight="bold", color=NAVY)
    ax.annotate(f"H*={be_rl:.1f} vs Rec-L2", xy=(be_rl, y_be_rl), xytext=(5.0, y_be_rl * 0.42),
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9), fontsize=7.2, fontweight="bold", color=CORAL)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Task Horizon H (number of unseen mixed tasks)")
    ax.set_ylabel("All-in work per solved task (thousands)")
    ax.set_title("A. All-In Cost Amortization (F + H·c) / (H·solve)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9)

    # Panel B: Reliability vs Online Cost Pareto & Shared-Ceiling Reconciliation (e27a8c94!)
    ax = axes[1]
    ceils = ["150000", "400000", "800000", "1500000", "3000000"]
    c_labels = ["150k", "400k", "800k", "1.5M", "3.0M"]
    sb_arms = [
        ("Fixed_Level0_4x_Enum", "Level-0 4x Enum (50% cap)", GOLD),
        ("Fixed_Recursive_L2_Always", "Recursive L2 Always (62.5% cap)", CORAL),
        ("Fixed_Memory_Always", "Memory Always (62.5% cap)", TEAL),
        ("HASA_Adaptive_Director", "H-ASA Adaptive (92.5% cap)", NAVY),
    ]
    x = np.arange(len(ceils))
    w = 0.19
    for idx, (ak, label, col) in enumerate(sb_arms):
        vals = [sb[c][ak]["expected_solved_tasks"] for c in ceils]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=label, color=col, edgecolor="white", linewidth=0.5)
    ax.annotate("e27a8c94 regime:\nF_setup > B_ceil\n(H-ASA=0 solved)", xy=(3.28, 0.8), xytext=(0.45, 22.0),
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0), fontsize=7.1,
                bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=CORAL, lw=0.8), color="#7F1D1D")
    ax.annotate("Overtakes L0-4x &\nRec-L2 at 3.0M", xy=(4.28, 32.6), xytext=(2.45, 38.0),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0), fontsize=7.1, fontweight="bold", color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(c_labels)
    ax.set_ylim(0, 46)
    ax.set_xlabel("Equal All-In Shared Work Ceiling B_ceil (after subtracting F_setup)")
    ax.set_ylabel("Expected Unseen Tasks Solved")
    ax.set_title("B. Shared-Ceiling Reconciliation with e27a8c94")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9)

    fig.tight_layout()
    fig.savefig(_FIG_DIR / "fig3_all_in_cost_and_reconciliation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_hypersphere()
    make_fig2_meta_rules_and_5actions()
    make_fig3_all_in_cost()
    print("Generated 3 figures in", _FIG_DIR)
