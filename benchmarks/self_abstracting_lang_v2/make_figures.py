"""Generate 300-DPI Nature-style figures for Self-Abstracting Graph Language V2."""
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

NAVY = "#1B365D"
TEAL = "#008080"
CORAL = "#D95F43"
GOLD = "#D4A017"
SLATE = "#64748B"
PURPLE = "#6A4C93"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def make_fig1() -> None:
    d = json.loads((_RES_DIR / "lang_v2_benchmark.json").read_text())
    p1 = d["part1_multidomain_language"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.75), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Panel A: Per-task solve rate across T1..T8
    ax = axes[0]
    tasks = [
        ("T1_unbounded_11x11_reach", "T1\n11x11\nFixpoint"),
        ("T2_shifted_27node_parity", "T2\n27-node\nParity"),
        ("T3_biharmonic_reaction_pde", "T3\nBiharm.\nPDE"),
        ("T4_m4_wall2_non_greedy", "T4\nM4 Max\nWall 2"),
        ("T5_morphological_abs_transfer", "T5\nSym |a-b|\n(Wall)"),
        ("T6_alien_pointwise_bloat_test", "T6\nAlien\nBloat"),
        ("T7_shallow_counterexample", "T7\nShallow\n2-op"),
        ("T8_structured_noise_null", "T8\nStruct.\nNull"),
    ]
    arms = [
        ("Flat_Level0_Greedy", "L0 Greedy (17.5%)", SLATE),
        ("Flat_Level0_ResidualBeam", "L0 Residual Beam (42.5%)", GOLD),
        ("Fixed_Depth_Lang_NoFixpoint", "Fixed-Depth DAG (65.0%)", PURPLE),
        ("Unpruned_Bloat_Library", "Unpruned Bloat (65.0%, 40% FD)", CORAL),
        ("HASA_LangV2_Full", "H-ASA LangV2 Scoped (82.5%, 0% FD)", NAVY),
    ]
    x = np.arange(len(tasks))
    w = 0.16
    for idx, (ak, label, col) in enumerate(arms):
        vals = [p1["task_summary"][tk][ak]["solve_rate"] for tk, _ in tasks]
        ax.bar(x + (idx - 2.0) * w, vals, width=w, label=label, color=col, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([t[1] for t in tasks], fontsize=6.9)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Unseen Shifted Solve Rate (5 seeds)")
    ax.set_title("A. Multi-Domain Transfer, FIXPOINT & Bloat Stress Test (T1–T8)")
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.6)

    # Panel B: Online Work vs NRMSE & Cross-Task Primitive Transfer Speedup
    ax = axes[1]
    arm_keys = [a[0] for a in arms]
    arm_short = ["L0\nGreedy", "L0\nResBeam", "Fixed-Depth\nDAG", "Unpruned\nBloat", "H-ASA\nLangV2"]
    arm_cols = [a[2] for a in arms]
    works = [p1["arm_summary"][ak]["mean_online_work"] / 1000.0 for ak in arm_keys]
    nrmses = [p1["arm_summary"][ak]["mean_nrmse_non_null"] for ak in arm_keys]
    dials = [p1["arm_summary"][ak]["mean_active_dialect"] for ak in arm_keys]

    y = np.arange(len(arms))
    bars = ax.barh(y, works, height=0.55, color=arm_cols, edgecolor="white")
    for b, wk, nr, dl in zip(bars, works, nrmses, dials):
        ax.text(wk + 0.8, b.get_y() + b.get_height() / 2.0,
                f"{wk:.1f}k  (NRMSE {nr:.2f}, d={dl:.1f})", va="center", fontsize=6.9, color="#1E293B")
    ax.set_yticks(y)
    ax.set_yticklabels(arm_short)
    ax.invert_yaxis()
    ax.set_xlim(0, 74)
    ax.set_xlabel("Mean online work per task (thousands)")
    ax.set_title("B. Dialect Scoping Halves Work & Error")

    # Inset callout cleanly in open top-right whitespace (next to short 16.7k L0 bars!)
    pt = p1["primitive_transfer_to_memory"]
    ax.text(
        0.97, 0.96,
        f"Go P1_step -> 2-Reg Parity:\n{pt['mean_work_cold_start']/1000:.1f}k -> {pt['mean_work_with_P1_transfer']/1000:.1f}k work\n({pt['mean_speedup_x']:.2f}x faster; 343->49 sched.)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.30", fc="#F0F7F7", ec=TEAL, lw=0.8), color="#134E4A",
    )

    fig.tight_layout()
    fig.savefig(_FIG_DIR / "fig1_multidomain_lang_v2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    d = json.loads((_RES_DIR / "lang_v2_benchmark.json").read_text())
    p2 = d["part2_wall1_wall2_director"]
    prev = p2["prev_77a4da4a_ref"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.60), dpi=300, gridspec_kw={"width_ratios": [0.95, 1.35]})

    # Panel A: Wall 1 Setup Cost Breakdown (77a4da4a Exhaustive vs LangV2 Selective Surrogate)
    ax = axes[0]
    cats = ["Exhaustive Director\n(77a4da4a)", "Selective Surrogate\nDirector V2"]
    f_lang = [prev["prev_F_lang"] / 1000.0, p2["F_lang_v2"] / 1000.0]
    f_dir = [prev["prev_F_dir"] / 1000.0, p2["F_dir_v2"] / 1000.0]
    x = np.arange(2)
    ax.bar(x, f_lang, width=0.48, label="Language Setup F_lang", color=TEAL, edgecolor="white")
    ax.bar(x, f_dir, width=0.48, bottom=f_lang, label="Director Setup F_dir", color=NAVY, edgecolor="white")
    ax.text(0, (f_lang[0] + f_dir[0]) + 55, f"2,035k total\n(92.5% solve)", ha="center", fontsize=7.5, fontweight="bold", color=CORAL)
    ax.annotate(
        "294k total (6.91x lower!)\n(92.5% solve, 0% FD)",
        xy=(1, f_lang[1] + f_dir[1] + 20), xytext=(1, 780),
        ha="center", fontsize=7.4, fontweight="bold", color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0),
    )
    ax.axhline(537.6, color=CORAL, linestyle="--", linewidth=1.2, label="e27a8c94 shared ceiling (537.6k)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 2450)
    ax.set_ylabel("Upfront Setup Work F_setup (thousands)")
    ax.set_title("A. Wall 1 Cracked: 6.91x Setup Reduction")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9)

    # Panel B: Shared-Budget Solved Tasks Across Ceilings (Including e27a8c94's 537.6k!)
    ax = axes[1]
    ceils_num = [300_000, 537_600, 800_000, 1_500_000, 3_000_000]
    ceils_lbl = ["300k", "537.6k\n(e27a8c94)", "800k", "1.5M", "3.0M"]

    # Exact baseline rates from 77a4da4a on the exact same M1..M8 unseen tasks
    def _solved(B: int, F: float, c: float, sr: float) -> float:
        return max(0.0, float(B) - F) / c * sr

    s_l4 = [_solved(b, 0.0, 71996.0, 0.500) for b in ceils_num]
    s_rl = [_solved(b, 556528.0, 50293.0, 0.625) for b in ceils_num]
    s_nu = [_solved(b, 0.0, 20638.0, 0.625) for b in ceils_num]
    s_77 = [_solved(b, 2034698.0, 27410.0, 0.925) for b in ceils_num]
    s_v2 = [p2["shared_budget_v2"][str(b)]["expected_solved_v2"] for b in ceils_num]

    x2 = np.arange(len(ceils_num))
    w = 0.16
    ax.bar(x2 - 2 * w, s_l4, width=w, label="Level-0 4x Enum (50% cap)", color=GOLD, edgecolor="white")
    ax.bar(x2 - 1 * w, s_rl, width=w, label="Recursive L2 Always (62.5% cap)", color=CORAL, edgecolor="white")
    ax.bar(x2 + 0 * w, s_nu, width=w, label="Neural Always (62.5% cap)", color=PURPLE, edgecolor="white")
    ax.bar(x2 + 1 * w, s_77, width=w, label="H-ASA 77a4da4a (92.5%, F=2.03M)", color=SLATE, edgecolor="white")
    ax.bar(x2 + 2 * w, s_v2, width=w, label="H-ASA LangV2 (92.5%, F=294k)", color=NAVY, edgecolor="white")

    ax.annotate("Survives 537.6k!\n(10.5 vs 0.0)", xy=(1 + 2 * w, s_v2[1] + 0.5), xytext=(0.45, 42),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0), fontsize=7.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.28", fc="#F0F7F7", ec=TEAL, lw=0.8), color=NAVY)
    ax.annotate("Beats ALL fixed\narms at 1.5M & 3.0M!", xy=(3 + 2 * w, s_v2[3] + 1.0), xytext=(1.95, 86),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0), fontsize=7.0, fontweight="bold", color=NAVY)

    ax.set_xticks(x2)
    ax.set_xticklabels(ceils_lbl)
    ax.set_ylim(0, 132)
    ax.set_xlabel("Equal All-In Shared Work Ceiling B_ceil (after subtracting F_setup)")
    ax.set_ylabel("Expected Unseen Tasks Solved")
    ax.set_title("B. Shared-Budget Dominance After Cutting F_setup 6.91x")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.6)

    fig.tight_layout()
    fig.savefig(_FIG_DIR / "fig2_wall1_setup_and_ceilings.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("Generated 2 figures in", _FIG_DIR)
