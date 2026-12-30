"""Generate airy 2-panel Nature/Science-style figures for the Recursive H-ASA Falsification Report."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.75,
    "xtick.color": "#1F2937",
    "ytick.color": "#1F2937",
    "text.color": "#111827",
})

TEAL = "#0E7490"
GREEN = "#047857"
AMBER = "#D97706"
SLATE = "#64748B"
RED = "#B91C1C"
PURPLE = "#6D28D9"
SKY = "#0284C7"


def make_fig1(syn: dict) -> None:
    s = syn["summary_by_arm"]
    c = syn["paired_contrasts"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.98, top=0.87, bottom=0.22, wspace=0.40)

    # Panel a: Net Utility across all 10 matched arms (120 unseen renamed-tool tasks)
    arms_order = [
        ("RandomRouting", "Random", SLATE),
        ("A0_restricted_flat", "A0\nno ext", SLATE),
        ("B_shuffled_hint", "B_shuf\nbad", RED),
        ("A_flat_neutral", "A: Flat\n0 hint", AMBER),
        ("JointRefitAll", "Joint\nRefit", AMBER),
        ("FixedHeuristic", "Fixed\nr_BB", AMBER),
        ("D_shuffled_hint", "D_shuf\nH-ASA", SKY),
        ("B_flat_hint", "B: Flat\n+hint", PURPLE),
        ("C_hasa_neutral", "C: H-ASA\n0 hint", TEAL),
        ("D_hasa_hint", "D: H-ASA\n+hint", GREEN),
    ]
    xs = np.arange(len(arms_order))
    vals = [s[k]["mean_net_utility"] for k, _, _ in arms_order]
    errs = [s[k]["se_net_utility"] for k, _, _ in arms_order]
    cols = [col for _, _, col in arms_order]

    bars = ax1.bar(xs, vals, yerr=errs, width=0.62, color=cols, capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#374151"}, alpha=0.92)
    ax1.axhline(s["B_flat_hint"]["mean_net_utility"], color=PURPLE, ls="--", lw=0.85, alpha=0.65)
    for b, (k, _, _) in zip(bars, arms_order):
        mae = s[k]["mean_test_mae"]
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, h + s[k]["se_net_utility"] + 0.025, f"{mae:.2f}", ha="center", va="bottom", fontsize=6.5, color="#1F2937")

    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl, _ in arms_order], fontsize=6.4)
    ax1.set_ylabel("Mean Net Utility (ΔMAE − 0.08·Cost)", fontsize=8.3)
    ax1.set_ylim(0.0, 1.04)
    ax1.set_title("120 unseen renamed-tool tasks (numbers = test MAE)", fontsize=8.8, fontweight="bold", pad=8)
    ax1.text(-0.12, 1.06, "a", transform=ax1.transAxes, fontsize=11, fontweight="bold")

    # Panel b: Forest plot of Astra's paired Net Utility & MAE contrasts (95% bootstrap CIs)
    c_items = [
        ("Hierarchy (no hint)\nC − A (Utility)", c["utility_C_minus_A_hierarchy_no_hint"], TEAL),
        ("Misleading hint\nD_shuf − B_shuf", c["utility_Dshuf_minus_Bshuf_misleading_hint"], SKY),
        ("vs. JointRefitAll\nC − JointRefit", c["utility_C_minus_JointRefit"], TEAL),
        ("vs. FixedHeuristic\nC − Fixed (V_dir)", c["utility_C_minus_FixedHeur"], TEAL),
        ("Access only (MAE)\nA0 − A", c["mae_A0_minus_A_access_gain"], AMBER),
        ("Hierarchy (+hint)\nD − B (Utility)", c["utility_D_minus_B_hierarchy_with_hint"], GREEN),
        ("Unaided vs Hint\nC − B (Utility)", c["utility_C_minus_B_unaided_hasa_vs_prompted_flat"], GREEN),
        ("Hint gap in H-ASA\nC − D (MAE)", c["mae_C_minus_D_hint_gain_hasa"], SLATE),
    ]
    ys = np.arange(len(c_items))[::-1]
    ax2.axvline(0.0, color="#6B7280", ls=":", lw=0.9)
    for y_pos, (lbl, ci, col) in zip(ys, c_items):
        m = ci["mean_diff"]
        lo = ci["ci95_lo"]
        hi = ci["ci95_hi"]
        ax2.errorbar(m, y_pos, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3, markersize=5)
        ax2.text(hi + 0.018, y_pos, f"{m:+.3f}", va="center", ha="left", fontsize=6.9, color="#1F2937")

    ax2.set_yticks(ys)
    ax2.set_yticklabels([lbl for lbl, _, _ in c_items], fontsize=7.0)
    ax2.set_xlabel("Paired difference (95% bootstrap CI; >0 favors H-ASA)", fontsize=8.0)
    ax2.set_xlim(-0.08, 0.78)
    ax2.set_title("Paired falsification contrasts (N = 120 tasks)", fontsize=8.8, fontweight="bold", pad=8)
    ax2.text(-0.34, 1.06, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold")

    fig.savefig(FIG_DIR / "hasa_fig1_2x2_and_contrasts.png", dpi=300)
    plt.close(fig)


def make_fig2(syn: dict, mega: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.60), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.98, top=0.84, bottom=0.22, wspace=0.28)

    # Panel a: Per-family Net Utility across all 6 fresh unseen families
    fams = [
        ("unseen_local_xor", "Local\nXOR"),
        ("unseen_hidden_sign_Z", "Hidden Z\n(World 1)"),
        ("unseen_pure_noise_paired", "Pure Noise\n(World 2)"),
        ("unseen_correlated_suppressor", "Correl.\nSuppress."),
        ("unseen_formulation_cubic", "Cubic\nFormul."),
        ("unseen_coupled_multi", "Coupled\nMulti"),
    ]
    pf = syn["per_family_by_arm"]
    x = np.arange(len(fams))
    w = 0.20
    arm_series = [
        ("A_flat_neutral", "A: Flat (0 hint)", AMBER),
        ("FixedHeuristic", "Fixed r_BB rule", SLATE),
        ("B_flat_hint", "B: Flat (+hint)", PURPLE),
        ("C_hasa_neutral", "C: H-ASA (0 hint)", TEAL),
    ]
    for idx, (arm, lbl, col) in enumerate(arm_series):
        ys = [pf[fk][arm]["net_utility"] for fk, _ in fams]
        ax1.bar(x + (idx - 1.5) * w, ys, width=w, label=lbl, color=col, alpha=0.92)
    ax1.axhline(0.0, color="#4B5563", lw=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in fams], fontsize=7.2)
    ax1.set_ylabel("Mean Net Utility", fontsize=8.3)
    ax1.set_ylim(-0.25, 1.62)
    ax1.legend(frameon=False, fontsize=6.9, ncol=2, loc="upper right")
    ax1.set_title("Per-family transfer on fresh unseen families", fontsize=8.8, fontweight="bold", pad=8)
    ax1.text(-0.12, 1.08, "a", transform=ax1.transAxes, fontsize=11, fontweight="bold")

    # Panel b: Retrospective MegaScale Untouched-Cluster Transfer (7 held-out clusters, 12 proteins, 36 tasks)
    ms = mega["summary_by_arm"]
    m_arms = [
        ("A0_restricted_flat", "A0\n(no ext)", SLATE),
        ("FixedHeuristic", "Fixed\nr_BB", RED),
        ("B_shuffled_hint", "B_shuf\n(bad)", RED),
        ("A_flat_neutral", "A: Flat\n(0 hint)", AMBER),
        ("C_hasa_synth_zeroshot", "C: Synth\n0-shot!", SKY),
        ("JointRefitAll", "Joint\nRefit", AMBER),
        ("B_flat_hint", "B: Flat\n(+hint)", PURPLE),
        ("C_hasa_cluster_transfer", "C: H-ASA\n(0 hint!)", TEAL),
    ]
    xm = np.arange(len(m_arms))
    y_m = [ms[k]["mean_net_utility"] for k, _, _ in m_arms]
    c_m = [col for _, _, col in m_arms]
    bars2 = ax2.bar(xm, y_m, width=0.64, color=c_m, alpha=0.92)
    ax2.axhline(0.0, color="#4B5563", lw=0.7)
    for b, (k, _, _) in zip(bars2, m_arms):
        cost = ms[k]["mean_action_cost"]
        h = b.get_height()
        y_txt = h + 0.005 if h >= 0 else h - 0.011
        ax2.text(b.get_x() + b.get_width() / 2.0, y_txt, f"c={cost:.1f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=6.4, color="#1F2937")
    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, lbl, _ in m_arms], fontsize=6.8)
    ax2.set_ylabel("Mean Net Utility (kcal/mol)", fontsize=8.3)
    ax2.set_ylim(-0.095, 0.095)
    ax2.set_title("Retrospective MegaScale (7 untouched clusters)", fontsize=8.8, fontweight="bold", pad=8)
    ax2.text(-0.14, 1.08, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold")

    fig.savefig(FIG_DIR / "hasa_fig2_families_and_megascale.png", dpi=300)
    plt.close(fig)


def main() -> None:
    syn = json.loads((RESULTS_DIR / "hasa_2x2_synthetic_falsification.json").read_text())
    mega = json.loads((RESULTS_DIR / "hasa_megascale_retrospective_benchmark.json").read_text())
    make_fig1(syn)
    make_fig2(syn, mega)
    print("Generated figures/hasa_fig1_2x2_and_contrasts.png and figures/hasa_fig2_families_and_megascale.png")


if __name__ == "__main__":
    main()
