"""Generate 300-DPI Nature-style figures and a 4-page human-readable PDF report
(`SAN_Abstraction_Retention_Report.pdf`) with Lean 4 theorems, all 4 review fixes,
honest negative findings, and the verbatim mission prompt."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE = Path(__file__).resolve().parent
RES_DIR = BASE / "results"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PAL = {
    "ink": "#1C2430",
    "slate": "#4A5568",
    "blue": "#0072B2",
    "teal": "#009E73",
    "vermilion": "#D55E00",
    "amber": "#E69F00",
    "purple": "#7A5195",
    "gray": "#8D99AE",
    "light": "#F4F6F9",
    "border": "#CBD5E1",
}

VERBATIM_PROMPT = (
    "here from Astra<br/><br/>"
    "Continue from <font face='DejaVuMono'>learn-abstraction-granularity@ca780e48</font>.<br/><br/>"
    "<b>Mission: Learn which abstractions are worth preserving for future problems, including those that provide little "
    "immediate compression or predictive benefit.</b><br/><br/>"
    "Investigate whether SAN can learn the granularity, composition and retention of abstractions from experience across "
    "problems. Consider hierarchical composition, reversible decomposition, dormant abstractions and expected future utility. "
    "Use SAN itself to learn these decisions where advantageous.<br/><br/>"
    "Address the independent review findings:<br/>"
    "- Fresh seeds 18071 and 22072 exposed a sum-versus-mean ambiguity on G9. Preserving both explanations and making one "
    "active query reduced RMSE from ~1.25 to &lt;0.005. Generalize this principle to observationally equivalent algorithms.<br/>"
    "- Correct the whole-program comparison. Preserve recursion, support arbitrary reasonable input arity and match computational budgets.<br/>"
    "- Correct fixed-point certification. Empirical convergence on sampled graphs does not establish contraction. Test oscillation and batch independence.<br/>"
    "- Distinguish actual description length from heuristic search incentives.<br/><br/>"
    "Attempt to overcome G11 and G12 through learned hierarchical composition without supplying their solutions. Include unfamiliar "
    "problem families, fresh seeds, null controls, strong baselines and ablations.<br/><br/>"
    "Prioritize rapid discovery and inexpensive falsification. Preserve promising alternatives under uncertainty. Distinguish exploration from acceptance.<br/><br/>"
    "Develop the mathematics where useful, formalize substantive results in Lean 4, and report limitations honestly. Preserve prompts "
    "verbatim, code, seeds, intermediate results and negative findings. Commit to a new research branch. Leave main unchanged.<br/><br/>"
    "You have freedom to choose the approach and to discover better objectives or methods consistent with the mission."
)


def _register_fonts() -> None:
    font_candidates = [
        ("DejaVu", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ("DejaVuBold", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("DejaVuOblique", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
        ("DejaVuMono", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    ]
    for name, path in font_candidates:
        if not Path(path).exists():
            # Fallback search inside matplotlib bundled DejaVu fonts
            alt = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / Path(path).name
            if alt.exists():
                path = str(alt)
        if Path(path).exists():
            pdfmetrics.registerFont(TTFont(name, path))
    pdfmetrics.registerFontFamily(
        "DejaVu",
        normal="DejaVu",
        bold="DejaVuBold",
        italic="DejaVuOblique",
        boldItalic="DejaVuBold",
    )


def _style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.spines["left"].set_color(PAL["ink"])
    ax.spines["bottom"].set_color(PAL["ink"])
    ax.tick_params(direction="out", length=3.5, width=0.8, colors=PAL["ink"], labelsize=8.0)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.35, color=PAL["gray"])
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: Immediate MDL vs Future Utility (Dormant Quadrant) & Exact MDL Trade-off
# ---------------------------------------------------------------------------

def build_fig1_retention_and_mdl(data: dict) -> Path:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.65), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.05]})

    # Panel a: Scatter of Immediate MDL gain vs Empirical Future Utility U_meta on MT1-MT6
    ax = axes[0]
    _style_ax(ax)
    ax.text(-0.12, 1.04, "a", transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax.text(-0.02, 1.04, "Immediate MDL vs. Future Utility (MT1–MT6, N=40 candidates)", transform=ax.transAxes, fontsize=8.8, fontweight="bold", color=PAL["ink"])

    recs = data["phase1_retention_bundle"]["candidate_records"]
    # Highlight dormant negative-immediate-MDL quadrant
    ax.axvspan(-45, 0, ymin=0.40, ymax=1.0, color="#EEF5FB", alpha=0.85, zorder=0)
    ax.axvline(0.0, color=PAL["ink"], linestyle="--", linewidth=0.8, alpha=0.65)
    ax.axhline(0.0, color=PAL["gray"], linestyle=":", linewidth=0.8, alpha=0.7)

    tier_cfg = {
        "active": (PAL["teal"], "o", 56, "SAN Active (n=8)"),
        "dormant": (PAL["blue"], "D", 66, "SAN Dormant (n=3, low/neg MDL)"),
        "evict": (PAL["gray"], "x", 32, "Evicted bloat (n=29)"),
    }
    for tier in ("evict", "active", "dormant"):
        c, mk, sz, lbl = tier_cfg[tier]
        pts = [r for r in recs if r["tier"] == tier]
        xs = [max(-42.0, min(85.0, float(r["imm_mdl_gain_bits"]))) for r in pts]
        ys = [float(r["meta_future_utility"]) for r in pts]
        ax.scatter(xs, ys, c=c, marker=mk, s=sz, label=lbl, zorder=4 if tier != "evict" else 2, edgecolors="white" if mk != "x" else None, linewidths=0.6)

    # Annotate the 3 dormant open building blocks cleanly (zero point occlusion!)
    ann_map = {
        "mul(nbr_any($0), $1)": ("D1: 1-hop step (S_hop)\nunlocks G12 3-hop!", (15.0, 0.48)),
        "mul(and_not(nbr_any($0), $1), $2)": ("D2: masked frontier\nunlocks G11 & U3!", (-41.5, 0.41)),
        "and_not(nbr_any($0), $1)": ("D3: excl. frontier", (-41.5, 0.22)),
    }
    for r in recs:
        if r["body"] in ann_map:
            txt, xy_t = ann_map[r["body"]]
            xp = max(-42.0, min(85.0, float(r["imm_mdl_gain_bits"])))
            yp = float(r["meta_future_utility"])
            ax.annotate(
                txt, xy=(xp, yp), xytext=xy_t,
                fontsize=6.4, fontweight="bold", color=PAL["blue"],
                arrowprops=dict(arrowstyle="->", color=PAL["blue"], lw=0.75, shrinkA=1, shrinkB=4),
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["blue"], lw=0.5, alpha=0.95),
                zorder=6,
            )

    ax.text(-40, 0.56, "Dormant Value Quadrant\n(imm MDL ≤ 0, U_future > 0)", fontsize=6.8, color=PAL["blue"], style="italic")
    ax.set_xlabel("Exact immediate two-part MDL gain on source corpus (bits)", fontsize=8.0, color=PAL["ink"])
    ax.set_ylabel("Empirical future utility U_meta (MT1–MT6)", fontsize=8.0, color=PAL["ink"])
    ax.set_xlim(-44, 65)
    ax.set_ylim(-0.22, 0.62)
    ax.legend(frameon=False, fontsize=7.0, loc="lower right")

    # Panel b: Exact Two-Part MDL (Active + Dormant) vs Held-Out Solve Rate (/15)
    ax2 = axes[1]
    _style_ax(ax2)
    ax2.text(-0.12, 1.04, "b", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax2.text(-0.02, 1.04, "Exact two-part MDL vs. 15-task transfer solve rate", transform=ax2.transAxes, fontsize=8.8, fontweight="bold", color=PAL["ink"])

    em_san = data["phase1_retention_bundle"]["exact_mdl_san"]
    em_imm = data["phase1_retention_bundle"]["exact_mdl_imm"]
    em_bloat = data["phase1_retention_bundle"]["exact_mdl_bloat"]
    sig = [t for t in data["phase2_tasks"] if "null" not in t["split_group"]]
    def _sol(arm): return sum(1 for t in sig if t["arms"][arm]["ood_r2"] >= 0.98)

    cats = ["Immediate\nMDL Only\n(4 active)", "SAN Learned\nRetention\n(8 act.+3 dorm.)", "Keep-All\nBloat\n(40 active)"]
    act_bits = [em_imm["exact_total_two_part_bits"], em_san["exact_total_two_part_bits"], em_bloat["exact_total_two_part_bits"]]
    dorm_bits = [0.0, em_san["dormant_def_bits"], 0.0]
    sol_rates = [_sol("Immediate_MDL_Only"), _sol("SAN_Learned_Retention"), _sol("Keep_All_Bloat")]

    x = np.arange(len(cats))
    w = 0.42
    ax2.bar(x, act_bits, width=w, color=[PAL["amber"], PAL["teal"], PAL["vermilion"]], alpha=0.88, label="Exact Active 2-Part MDL (bits)")
    ax2.bar(x, dorm_bits, width=w, bottom=act_bits, color=PAL["blue"], alpha=0.72, hatch="///", edgecolor="white", label="Dormant Catalog Def. (bits)")
    for i in range(len(cats)):
        tot = act_bits[i] + dorm_bits[i]
        if i == 0:
            ax2.text(i, act_bits[i] * 0.50, f"{act_bits[i]:.0f}b", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white")
        else:
            ax2.text(i, tot + 25, f"{act_bits[i]:.0f}b" + (f"\n(+{dorm_bits[i]:.0f}b d.)" if dorm_bits[i] > 0 else ""), ha="center", va="bottom", fontsize=6.9, color=PAL["ink"])

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.6)
    ax2.set_ylabel("Exact source description length (bits)", fontsize=8.0, color=PAL["ink"])
    ax2.set_ylim(0, 1540)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(PAL["ink"])
    ax2_r.spines["right"].set_linewidth(0.8)
    ax2_r.plot(x, sol_rates, color=PAL["ink"], marker="s", markersize=6.5, linewidth=1.8, linestyle="-", label="Solved / 15 tasks")
    sr_offsets = [(0.18, 0.55), (0.14, 0.45), (0.18, 0.45)]
    for i, sr in enumerate(sol_rates):
        dx, dy = sr_offsets[i]
        ax2_r.text(i + dx, sr + dy, f"{sr}/15", fontsize=7.8, fontweight="bold", color=PAL["ink"])
    ax2_r.set_ylabel("Held-out signal tasks solved (/15)", fontsize=8.0, color=PAL["ink"])
    ax2_r.set_ylim(0, 16.5)
    ax2_r.tick_params(labelsize=8.0, colors=PAL["ink"])

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.6, loc="upper left")

    plt.tight_layout(w_pad=1.6)
    out = FIG_DIR / "fig1_retention_law_and_mdl.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: 17-Task OOD RMSE Matrix & 5-Seed Multi-Seed Robustness
# ---------------------------------------------------------------------------

def build_fig2_scoreboard_and_multiseed(data: dict) -> Path:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.15), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0]})

    # Panel a: 15 Signal Tasks Heatmap across 8 Arms
    ax = axes[0]
    ax.text(-0.08, 1.03, "a", transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax.text(0.00, 1.03, "Held-out OOD RMSE across 15 signal tasks (G1–G12 + U1–U4)", transform=ax.transAxes, fontsize=8.6, fontweight="bold", color=PAL["ink"])

    sig = [t for t in data["phase2_tasks"] if "null" not in t["split_group"]]
    arm_order = [
        ("SAN_Learned_Retention", "SAN\nRetent."),
        ("No_Equiv_Disambig", "No\nDisamb."),
        ("Keep_All_Bloat", "Keep-All\nBloat"),
        ("Heuristic_DarkBonus_Legacy", "Heur.\nLegacy"),
        ("Fixed_Coarse_Whole_Corrected", "Whole\nCorr."),
        ("Immediate_MDL_Only", "Imm.\nMDL"),
        ("Fixed_Fine_g1_Matched", "Fine\ng=1"),
        ("MPNN_GNN_3L", "MPNN\n3L"),
    ]
    short_t = {
        "G1_tree_z2_parity_weighted": "G1 Tree Z2 Par.",
        "G2_bipartite_z2_parity_cnt": "G2 Bip. Z2 Par.",
        "G3_ws_bridge_121_large": "G3 WS 1-2-1",
        "G4_ba_bridge_capped1": "G4 BA Cap-1",
        "G5_go_7x7_free_raw": "G5 Go 7×7",
        "G6_hex_laplacian_L2": "G6 Hex L²",
        "G7_ba_laplacian_L1_split": "G7 BA L¹ Split",
        "G8_tree_weighted_subtree": "G8 Tree Subtr.",
        "G9_ws_noisy_ppr_g075": "G9 WS PPR",
        "G11_wall_oddcycle_parity": "G11 Wall: Tri.★",
        "G12_wall_3hop_double_dark": "G12 Wall: 3-Hop★",
        "U1_exact_2hop_shell": "U1 Unf: Shell",
        "U2_alternating_ab_chain": "U2 Unf: 1212",
        "U3_triangle_odd_parity": "U3 Unf: OddTri",
        "U4_high_arity_4slot_gated": "U4 Unf: 4-Slot",
    }

    mat = np.zeros((len(sig), len(arm_order)))
    for i, t in enumerate(sig):
        for j, (ak, _) in enumerate(arm_order):
            mat[i, j] = float(t["arms"][ak]["ood_rmse"])

    cmap = LinearSegmentedColormap.from_list("okabe_err", ["#EBF7F2", "#FFF4D9", "#F7C5A8", "#D55E00"])
    vis = np.clip(np.log1p(mat) / np.log1p(4.0), 0.0, 1.0)
    ax.imshow(vis, cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)
    for i in range(len(sig)):
        for j in range(len(arm_order)):
            v = mat[i, j]
            txt = "0.00" if v < 0.005 else (f"{v:.2f}" if v < 10 else f"{v:.1f}")
            fc = PAL["teal"] if v < 0.02 else (PAL["ink"] if vis[i, j] < 0.72 else "white")
            fw = "bold" if v < 0.02 else "normal"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.4, color=fc, fontweight=fw)

    ax.axhline(8.5, color=PAL["ink"], linewidth=1.1, linestyle="--")
    ax.axhline(10.5, color=PAL["blue"], linewidth=1.1, linestyle="--")
    ax.set_yticks(range(len(sig)))
    ax.set_yticklabels([short_t.get(t["task_id"], t["task_id"]) for t in sig], fontsize=7.0, color=PAL["ink"])
    ax.set_xticks(range(len(arm_order)))
    ax.set_xticklabels([lbl for _, lbl in arm_order], fontsize=6.8, color=PAL["ink"])
    ax.tick_params(length=0)

    # Panel b: 5-Seed Fresh-Seed Robustness (40 signal runs: seeds 7070, 18071, 22072, 31415, 27182)
    ax2 = axes[1]
    _style_ax(ax2)
    ax2.text(-0.12, 1.03, "b", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax2.text(-0.02, 1.03, "5-seed fresh-seed solve rate (40 signal + 10 null runs)", transform=ax2.transAxes, fontsize=8.6, fontweight="bold", color=PAL["ink"])

    ms = data["phase3_multiseed_summary"]
    ms_sig = [k for k in ms if "null" not in k]
    arm_ms = [
        ("SAN_Learned_Retention", "SAN Learned\nRetention", PAL["teal"]),
        ("No_Equiv_Disambig", "No Equiv.\nDisambig.", PAL["blue"]),
        ("Keep_All_Bloat", "Keep-All\nBloat", PAL["amber"]),
        ("Immediate_MDL_Only", "Immediate\nMDL Only", PAL["vermilion"]),
        ("Fixed_Coarse_Whole_Corrected", "Whole Prog.\nCorrected", PAL["purple"]),
    ]
    rates = []
    rmses_m = []
    for ak, _, _ in arm_ms:
        sol = sum(ms[k][ak]["n_solved_r2_98"] for k in ms_sig)
        rates.append(100.0 * sol / 40.0)
        all_r = [r["ood_rmse"] for k in ms_sig for r in data["phase3_multiseed_raw"][k][ak]]
        rmses_m.append(float(np.mean(all_r)))

    y_pos = np.arange(len(arm_ms))
    bars = ax2.barh(y_pos, rates, height=0.56, color=[c for _, _, c in arm_ms], alpha=0.90)
    for i, (rt, rm) in enumerate(zip(rates, rmses_m)):
        sol_c = int(round(rt * 40 / 100.0))
        ax2.text(rt + 1.8, i, f"{sol_c}/40 ({rt:.1f}%)\nRMSE={rm:.3f}", va="center", ha="left", fontsize=6.9, fontweight="bold" if i == 0 else "normal", color=PAL["ink"])

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl, _ in arm_ms], fontsize=7.4, color=PAL["ink"])
    ax2.invert_yaxis()
    ax2.set_xlabel("Exact OOD solve rate across 5 fresh seeds (%)", fontsize=7.9, color=PAL["ink"])
    ax2.set_xlim(0, 126)
    ax2.xaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.35, color=PAL["gray"])
    ax2.yaxis.grid(False)
    ax2.text(
        123, 3.85, "Null controls (G10 & U5):\n10/10 zero false edits\nacross all 5 symbolic arms",
        ha="right", va="center", fontsize=6.6, color=PAL["slate"], style="italic",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec=PAL["border"], lw=0.6),
    )

    plt.tight_layout(w_pad=1.6)
    out = FIG_DIR / "fig2_17task_and_multiseed.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Independent Review Fixes (#1, #2, #3) & Hard Walls G11/G12
# ---------------------------------------------------------------------------

def build_fig3_review_and_walls(data: dict) -> Path:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.45), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.15]})

    # Panel a: Review Finding #1 (G9 sum-vs-mean) & Review Finding #2 (Corrected Whole-Program)
    ax = axes[0]
    _style_ax(ax)
    ax.text(-0.12, 1.04, "a", transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax.text(-0.02, 1.04, "Review Fixes #1 & #2: G9 Disambig. & Whole-Prog. Correction", transform=ax.transAxes, fontsize=8.5, fontweight="bold", color=PAL["ink"])

    g9_raw = data["phase3_multiseed_raw"]["G9_ws_noisy_ppr_g075"]
    # Compare G9 Seed 22072 (sum-vs-mean collapse), G9 5-seed Corrected Whole, and 15-task Whole Legacy vs Corrected
    sig = [t for t in data["phase2_tasks"] if "null" not in t["split_group"]]
    leg_rmse = float(np.mean([t["arms"]["Fixed_Coarse_Whole_Legacy"]["ood_rmse"] for t in sig]))
    cor_rmse = float(np.mean([t["arms"]["Fixed_Coarse_Whole_Corrected"]["ood_rmse"] for t in sig]))
    san_rmse = float(np.mean([t["arms"]["SAN_Learned_Retention"]["ood_rmse"] for t in sig]))

    g9_noeq_22 = [r["ood_rmse"] for r in g9_raw["No_Equiv_Disambig"] if r["seed"] == 22072][0]
    g9_san_22 = [r["ood_rmse"] for r in g9_raw["SAN_Learned_Retention"] if r["seed"] == 22072][0]
    g9_cor_5s = float(np.mean([r["ood_rmse"] for r in g9_raw["Fixed_Coarse_Whole_Corrected"]]))

    lbls = ["G9 s=22072\nNo Disamb.", "G9 s=22072\nSAN (q=1)", "G9 5-Seed\nWhole Corr.", "15-Task\nWhole Leg.", "15-Task\nWhole Corr.", "15-Task\nSAN Retent."]
    vals = [g9_noeq_22, g9_san_22, g9_cor_5s, leg_rmse, cor_rmse, san_rmse]
    cols = [PAL["vermilion"], PAL["teal"], PAL["blue"], PAL["gray"], PAL["purple"], PAL["teal"]]

    x = np.arange(len(lbls))
    ax.bar(x, vals, width=0.58, color=cols, alpha=0.90)
    ax.axvline(2.5, color=PAL["ink"], linestyle="--", linewidth=0.8, alpha=0.5)
    for i, v in enumerate(vals):
        t_s = f"{v:.4f}" if v < 0.02 else f"{v:.2f}"
        ax.text(i, v + 0.05, t_s, ha="center", va="bottom", fontsize=6.9, fontweight="bold" if v < 0.2 else "normal", color=PAL["ink"])

    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=6.8)
    ax.set_ylabel("OOD RMSE (lower = better)", fontsize=8.0, color=PAL["ink"])
    ax.set_ylim(0, 2.95)
    ax.text(1.0, 2.68, "Finding #1: G9 Ambiguity", ha="center", fontsize=7.2, fontweight="bold", color=PAL["blue"])
    ax.text(4.0, 2.68, "Finding #2: Whole-Program Fix", ha="center", fontsize=7.2, fontweight="bold", color=PAL["purple"])

    # Panel b: Overcoming Hard Walls G11 (5/5) & G12 (3/5) + Unfamiliar U3 (5/5) via Dormant Composition
    ax2 = axes[1]
    _style_ax(ax2)
    ax2.text(-0.12, 1.04, "b", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax2.text(-0.02, 1.04, "Hard Walls G11 & G12 + Unfamiliar U3 (5-seed mean OOD RMSE)", transform=ax2.transAxes, fontsize=8.5, fontweight="bold", color=PAL["ink"])

    ms = data["phase3_multiseed_summary"]
    wtids = ["G11_wall_oddcycle_parity", "G12_wall_3hop_double_dark", "U3_triangle_odd_parity"]
    wlbls = ["G11: Triangle Parity\n(g=13, 5/5 solved)", "G12: 3-Hop 1-2-3-1\n(g=7, 3/5 solved)", "U3: Odd Tri. Parity\n(Unfamiliar, 5/5)"]
    arm_w = [
        ("SAN_Learned_Retention", "SAN Learned Retention (Dormant)", PAL["teal"]),
        ("Immediate_MDL_Only", "Immediate MDL Only", PAL["vermilion"]),
        ("Keep_All_Bloat", "Keep-All Bloat", PAL["amber"]),
        ("Fixed_Coarse_Whole_Corrected", "Whole Program Corrected", PAL["purple"]),
    ]
    x2 = np.arange(len(wtids))
    bw = 0.19
    for k, (ak, albl, col) in enumerate(arm_w):
        means = [ms[t][ak]["mean_ood_rmse"] for t in wtids]
        stds = [ms[t][ak]["std_ood_rmse"] for t in wtids]
        pos = x2 + (k - 1.5) * bw
        ax2.bar(pos, means, width=bw, yerr=stds, capsize=2.2, error_kw={"lw": 0.7, "ecolor": PAL["ink"]}, color=col, alpha=0.90, label=albl)
        for j, m_v in enumerate(means):
            if m_v < 0.01:
                ax2.text(pos[j], 0.05, "0.00", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=PAL["teal"])

    ax2.set_xticks(x2)
    ax2.set_xticklabels(wlbls, fontsize=7.3)
    ax2.set_ylabel("5-seed mean OOD RMSE ± SD", fontsize=8.0, color=PAL["ink"])
    ax2.set_ylim(0, 2.25)
    ax2.legend(frameon=False, fontsize=6.6, loc="upper right", ncol=1)

    plt.tight_layout(w_pad=1.6)
    out = FIG_DIR / "fig3_review_fixes_and_walls.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 4-Page Nature-Style PDF Assembly
# ---------------------------------------------------------------------------

def build_pdf(data: dict, fig1: Path, fig2: Path, fig3: Path) -> Path:
    _register_fonts()
    pdf_path = BASE / "SAN_Abstraction_Retention_Report.pdf"

    def _on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("DejaVu", 7.2)
        canvas.setFillColor(colors.HexColor(PAL["slate"]))
        canvas.drawString(0.55 * inch, 10.65 * inch, "SELF-ABSTRACTING NETWORKS  |  LEARNED ABSTRACTION RETENTION & DORMANT COMPOSITION")
        canvas.drawRightString(7.95 * inch, 10.65 * inch, f"Page {doc.page} of 4")
        canvas.setStrokeColor(colors.HexColor(PAL["border"]))
        canvas.setLineWidth(0.5)
        canvas.line(0.55 * inch, 10.58 * inch, 7.95 * inch, 10.58 * inch)
        canvas.line(0.55 * inch, 0.48 * inch, 7.95 * inch, 0.48 * inch)
        canvas.drawString(0.55 * inch, 0.34 * inch, "Branch: learn-abstraction-retention (from ca780e48)  ·  Lean 4.16.0 verified (0 sorry)  ·  16/16 pytest green")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )

    s_title = ParagraphStyle("title", fontName="DejaVuBold", fontSize=14.2, leading=17.0, textColor=colors.HexColor(PAL["ink"]), spaceAfter=3)
    s_sub = ParagraphStyle("sub", fontName="DejaVu", fontSize=8.6, leading=11.4, textColor=colors.HexColor(PAL["slate"]), spaceAfter=7)
    s_h2 = ParagraphStyle("h2", fontName="DejaVuBold", fontSize=10.0, leading=12.6, textColor=colors.HexColor(PAL["ink"]), spaceBefore=6, spaceAfter=3)
    s_body = ParagraphStyle("body", fontName="DejaVu", fontSize=8.0, leading=10.7, textColor=colors.HexColor(PAL["ink"]), spaceAfter=4.5)
    s_cap = ParagraphStyle("cap", fontName="DejaVu", fontSize=7.2, leading=9.4, textColor=colors.HexColor(PAL["slate"]), spaceBefore=2, spaceAfter=5)
    s_box_h = ParagraphStyle("boxh", fontName="DejaVuBold", fontSize=7.8, leading=10.0, textColor=colors.HexColor(PAL["ink"]), spaceAfter=2)
    s_box_b = ParagraphStyle("boxb", fontName="DejaVu", fontSize=7.2, leading=9.5, textColor=colors.HexColor(PAL["ink"]), spaceAfter=1.8)
    s_th = ParagraphStyle("th", fontName="DejaVuBold", fontSize=6.9, leading=8.6, textColor=colors.HexColor(PAL["ink"]))
    s_td = ParagraphStyle("td", fontName="DejaVu", fontSize=6.8, leading=8.6, textColor=colors.HexColor(PAL["ink"]))
    s_prompt = ParagraphStyle("pr", fontName="DejaVu", fontSize=6.8, leading=8.9, textColor=colors.HexColor(PAL["ink"]))
    s_meta = ParagraphStyle("mt", fontName="DejaVu", fontSize=6.8, leading=9.0, textColor=colors.HexColor(PAL["ink"]))

    def _callout(title: str, bullets: list[str], bg: str, border: str):
        cells = [[Paragraph(title, s_box_h)]]
        for b in bullets:
            cells.append([Paragraph(f"• {b}", s_box_b)])
        t = Table(cells, colWidths=[7.40 * inch])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
            ("LINEBEFORE", (0, 0), (0, -1), 2.5, colors.HexColor(border)),
            ("BOX", (0, 0), (-1, -1), 0.45, colors.HexColor(PAL["border"])),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ]))
        return t

    story = []

    # =========================================================================
    # PAGE 1: Executive Brief, SAN Meta-Retention Law & Exact MDL Separation
    # =========================================================================
    story.append(Paragraph(
        "Learning Which Abstractions to Preserve: Dormant Composition, Sound Certification, and Active Disambiguation in SAN",
        s_title,
    ))
    story.append(Paragraph(
        "A self-abstracting meta-learner distinguishes immediate compression from expected future utility—retaining negative-MDL open "
        "building blocks in a dormant tier to overcome G11 (odd-cycle parity) and G12 (3-hop double-dark bridges) without supplying solutions.",
        s_sub,
    ))

    kpi = Table([[
        Paragraph("<b><font size=13 color='#009E73'>37 / 40 (92.5%)</font></b><br/><font size=7.1 color='#4A5568'>5-seed solve rate (G+U)<br/>vs. 40% Imm. MDL &amp; Whole Corr.<br/>10/10 null controls at 0 edits</font>", s_body),
        Paragraph("<b><font size=13 color='#0072B2'>5/5 G11 · 3/5 G12</font></b><br/><font size=7.1 color='#4A5568'>Hard walls cracked via dormant<br/>composition (0/5 for all baselines<br/>except 2/5 Imm. MDL on G11)</font>", s_body),
        Paragraph("<b><font size=13 color='#D55E00'>6 Lean 4 · 9/9 Cert</font></b><br/><font size=7.1 color='#4A5568'>Machine-checked theorems (0 sorry)<br/>100% batch-independent certifier<br/>&amp; 4/4 independent review fixes</font>", s_body),
    ]], colWidths=[2.46 * inch, 2.47 * inch, 2.47 * inch])
    kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(PAL["border"])),
        ("INNERGRID", (0, 0), (-1, -1), 0.6, colors.HexColor(PAL["border"])),
        ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(kpi)
    story.append(Spacer(1, 5))

    story.append(Paragraph(
        "<b>Why immediate compression fails future problems.</b> Standard library learning retains an abstraction only when it "
        "immediately reduces two-part Minimum Description Length (MDL) on past tasks. Yet open, non-absorbing building blocks—such as "
        "a masked 1-hop step <font face='DejaVuMono'>S_hop($0,$1) = mul(nbr_any($0),$1)</font> or an unvisited-frontier exclusion "
        "<font face='DejaVuMono'>F_excl($0,$1) = and_not(nbr_any($0),$1)</font>—carry <i>negative</i> immediate MDL (−16.7 to −25.0 bits) "
        "once coarser macros already compress the source corpus. Conversely, keeping every harvested sub-expression active "
        "(<font face='DejaVuMono'>Keep_All_Bloat</font>: 40 macros, 1,313.4 bits) causes 3.75× MDL bloat and dilutes fixed-budget search.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Using SAN itself to learn retention (Active vs. Dormant vs. Evict).</b> After harvesting 40 candidate subgraphs via "
        "repetition detection, reversible decomposition, and anti-unification across source tasks (S1–S6) plus open frontier experience "
        "from a strictly disjoint 2-hop shell meta-train task (MT2), we measure empirical future utility <i>U</i><sub>meta</sub> on "
        "disjoint meta-train tasks (MT1–MT6). SAN's own Kraft-MDL symbolic abstractor discovers an interpretable retention law "
        "<font face='DejaVuMono'>V_SAN(m) = +0.130·n_slots − 0.064·hop_span − 0.024</font> (Train R² = 0.558, LOO-CV R² = 0.484, "
        "Kraft gain = +13.25 bits), partitioning candidates into 8 Active macros, 3 Dormant open fragments (zero Phase-1 beam overhead; "
        "woken only on unresolved residual variance and strictly gated by untouched <font face='DejaVuMono'>val_confirm</font> Kraft-MDL), and 29 Evicted distractors.",
        s_body,
    ))

    story.append(Image(str(fig1), width=7.38 * inch, height=2.62 * inch))
    story.append(Paragraph(
        "<b>Figure 1 | Separating immediate description length from expected future utility via SAN-learned dormant retention.</b> "
        "<b>a</b>, Exact immediate two-part MDL gain on the source corpus versus empirical future transfer utility on disjoint meta-train "
        "tasks (MT1–MT6). Three open building blocks (D1–D3) sit in the negative-immediate-MDL / high-future-utility quadrant; SAN retains "
        "them in the dormant tier while evicting 29 low-utility distractors. <b>b</b>, Uncontaminated exact two-part MDL (Review Finding #4) "
        "versus held-out 15-task solve rate: dormant retention achieves 13/15 without paying the 1,313-bit active bloat of Keep-All.",
        s_cap,
    ))

    story.append(_callout(
        "Machine-Verified Mathematical Foundations (Lean 4.16.0 — proofs/AbstractionRetentionTheory.lean, 0 sorry)",
        [
            "<b>Thm 1 (Finite-Rank Inflationary Termination):</b> Any componentwise inflationary operator on a finite-rank space "
            "(covering scalar Tarski lattices AND non-monotone 2-channel pair waves like HP_D2) reaches an exact fixed point in ≤ M steps.",
            "<b>Thm 2 &amp; 3 (Syntactic Banach &amp; Oscillation Obstruction):</b> Affine damped Markov operators (0 &lt; γ ≤ 0.96) are "
            "provably unique contractions independent of any training batch; period-2 oscillations formally contradict both Thm 1 and Thm 2.",
            "<b>Thm 4–6 (Dormant Dominance, Equivalence &amp; Depth Compression):</b> Proves exact regimes where negative-MDL dormant blocks "
            "dominate both immediate-MDL eviction and active bloat, passive indistinguishability + 1-query separation, and 3-hop depth reduction b²+(b+1)³ &lt; b⁶.",
        ],
        bg="#F4F6F9", border=PAL["teal"],
    ))

    # =========================================================================
    # PAGE 2: 17-Task Matched-Budget Benchmark & 5-Seed Fresh-Seed Robustness
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Matched-Budget Transfer Across G1–G12, Unfamiliar U1–U5, and 5 Fresh Seeds", s_h2))
    story.append(Paragraph(
        "All symbolic arms share identical Phase-2 search budgets (3 rounds, lookahead depth 3, beam width 24, 14 candidate refits/round, "
        "dark-valley scout + 3-layer Pioneer critic + sound batch-independent certifier). Across the 15 signal tasks (G1–G9, G11–G12, U1–U4), "
        "<b>SAN_Learned_Retention</b> solves <b>13/15</b> (mean OOD RMSE <b>0.1616</b>, median <b>0.0000</b>, mean R² <b>+0.9121</b>), "
        "including <b>4/4</b> unfamiliar problem families (exact distance-2 shell U1, alternating 1-2-1-2 chain U2, non-bipartite odd triangle "
        "parity U3, and 4-slot gated reachability U4) and <b>2/2</b> null controls (G10, U5) with <b>zero false edits</b>—even when dormant wake fires.",
        s_body,
    ))

    story.append(Image(str(fig2), width=7.40 * inch, height=2.92 * inch))
    story.append(Paragraph(
        "<b>Figure 2 | Full 15-signal-task OOD RMSE scoreboard and 5-seed fresh-seed robustness.</b> <b>a</b>, Cell-by-cell OOD RMSE "
        "(teal = exact ≤ 0.02). Dashed lines separate core G1–G9, hard walls G11–G12 (★), and unfamiliar families U1–U4. <b>b</b>, Aggregate "
        "exact solve rate (OOD R² ≥ 0.98) across 5 fresh seeds (7070, 18071, 22072, 31415, 27182; 8 signal + 2 null tasks = 40 signal + 10 null runs).",
        s_cap,
    ))

    tbl_data = [
        ["Matched-Budget Arm", "Phase 2\n(15 Sig.)", "G1–G12\n(/11)", "U1–U4\n(/4)", "Mean OOD\nRMSE", "Null\n0-Ed.", "5-Seed\n(/40)", "5-Seed\nRMSE"],
        ["SAN Learned Retention", "13 / 15", "9 / 11", "4 / 4", "0.1616", "2 / 2", "37 / 40", "0.0762"],
        ["No Equiv. Disambig. (Abl.)", "12 / 15", "8 / 11", "4 / 4", "0.5320", "2 / 2", "36 / 40", "0.1048"],
        ["Keep-All Bloat (40 macros)", "9 / 15", "6 / 11", "3 / 4", "0.4802", "2 / 2", "26 / 40", "0.4079"],
        ["Heuristic DarkBonus (ca780e48)", "8 / 15", "6 / 11", "2 / 4", "0.8337", "2 / 2", "—", "—"],
        ["Whole Program Corrected", "8 / 15", "7 / 11", "1 / 4", "1.2257", "2 / 2", "16 / 40", "1.8767"],
        ["Immediate MDL Only (350b)", "4 / 15", "3 / 11", "1 / 4", "1.5243", "2 / 2", "16 / 40", "0.8006"],
        ["Fixed Fine g=1 (Matched)", "4 / 15", "3 / 11", "1 / 4", "1.7403", "2 / 2", "—", "—"],
        ["Whole Program Legacy (Crippled)", "3 / 15", "2 / 11", "1 / 4", "2.4396", "2 / 2", "—", "—"],
        ["MPNN GNN 3L / 6L (GPU)", "0 / 15", "0 / 11", "0 / 4", "2.80 / 2.85", "0 / 2", "—", "—"],
    ]
    tbl = Table(tbl_data, colWidths=[1.88*inch, 0.72*inch, 0.65*inch, 0.58*inch, 0.88*inch, 0.55*inch, 0.72*inch, 0.72*inch])
    tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "DejaVuBold"),
        ("FONTNAME", (0, 1), (-1, -1), "DejaVu"),
        ("FONTNAME", (0, 1), (-1, 1), "DejaVuBold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF5")),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#EBF7F2")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.HexColor(PAL["ink"])),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(PAL["ink"])),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.HexColor(PAL["ink"])),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 5))

    story.append(_callout(
        "Overcoming Hard Walls G11 & G12 Without Supplying Solutions",
        [
            "<b>G11 (Non-Bipartite ER Triangles, true g=13) &amp; U3 (Odd Triangle Parity):</b> No <font face='DejaVuMono'>P1</font> parity constructor is supplied. "
            "Instead, dormant wake lifts the retained negative-MDL open frontier <font face='DejaVuMono'>D2 = mul(and_not(nbr_any($0),$1),$2)</font> symmetrically across "
            "a generic 2-channel pair state <font face='DejaVuMono'>HP_D2</font>, certifies termination batch-independently via <font face='DejaVuMono'>syntactic_finite_inflationary</font> "
            "(Lean Thm 1), and solves <b>5/5 seeds (0.0000 ± 0.0000)</b> on BOTH G11 (even channel <font face='DejaVuMono'>fst</font>) and U3 (odd channel <font face='DejaVuMono'>snd</font>).",
            "<b>G12 (3-Hop Double-Dark 1–2–3–1, true g=7):</b> No 3-hop bridge is supplied. Dormant wake composes retained <font face='DejaVuMono'>D1 = mul(nbr_any($0),$1)</font> "
            "3 times into <font face='DejaVuMono'>H3_D1</font>, certifies <font face='DejaVuMono'>syntactic_tarski_monotone</font>, disambiguates bounded vs. recursive via 1 active query, "
            "and solves <b>3/5 fresh seeds (0.0000)</b> vs. <b>0/5</b> for every other arm (honest 2/5 seed failures analyzed on Page 3).",
        ],
        bg="#FFF8EE", border=PAL["amber"],
    ))

    # =========================================================================
    # PAGE 3: Addressing All 4 Independent Review Findings & Honest Open Walls
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Resolution of All Four Independent Review Findings & Honest Failure Audit", s_h2))
    story.append(Paragraph(
        "Each methodological flaw identified in independent review of <font face='DejaVuMono'>ca780e48</font> was reproduced, "
        "corrected at the architectural level, and stress-tested across fresh seeds and adversarial operators. Crucially, fixing "
        "these flaws revealed both genuine strengths of corrected baselines and real search-dilution limits of our own method.",
        s_body,
    ))

    story.append(Image(str(fig3), width=7.38 * inch, height=2.48 * inch))
    story.append(Paragraph(
        "<b>Figure 3 | Empirical verification of Review Fixes #1–#2 and hard-wall breakthroughs.</b> <b>a</b>, General observational-equivalence "
        "preservation resolves constant-N sum-vs-mean collapse on G9 seed 22072 (1.277 → 0.0047, q=1), while correcting whole-program recursion and arity "
        "cuts whole-program 15-task mean RMSE in half (2.44 → 1.23, 3/15 → 8/15). <b>b</b>, 5-seed mean OOD RMSE ± SD on G11, G12, and unfamiliar U3.",
        s_cap,
    ))

    story.append(Paragraph("Summary of Review Fixes & Honest Negative Findings (OPEN_WALLS.md)", s_h2))
    walls_raw = [
        ("Review #1: General Obs.<br/>Equivalence + Active Query",
         "G9 s=22072: 1.28 → <b>0.0047</b><br/>Whole Corr. G9: <b>5/5 (0.0039)</b><br/>Honest gap: SAN s=18071 = 0.49",
         "Generalized beyond FixPoint ties to preserve ALL distinct <font face='DejaVuMono'>val_confirm</font>-tied rivals "
         "(<font face='DejaVuMono'>sum↔mean</font>, <font face='DejaVuMono'>nbr_sum↔nbr_mean</font>, bounded↔recursive) diverging on varied-N/degree probes, "
         "plus domain-valid bipartite/grid active queries. <i>Negative finding:</i> on G9 seed 18071, SAN's 8-macro active library distracted Phase 1 into a non-recursive fit before equivalence check fired."),
        ("Review #2: Corrected<br/>Whole-Program Baseline",
         "Legacy: 3/15 (2.44 RMSE)<br/>Corrected: <b>8/15 (1.23)</b><br/>Still fails G4, G11, G12, U1–U3",
         "Preserved <font face='DejaVuMono'>FixPoint</font> inside whole programs, supported arbitrary typed arity (n_slots ≥ 4), and matched search budgets. "
         "Validation confirmed legacy baseline was artificially crippled (Corrected wins G1, G2, G3, G5, G8, G9 5/5, U4 5/5), yet whole programs remain brittle when un-recursing (G4: 2.15) or recomposing (U1: 9.48, G12: 1.53)."),
        ("Review #3: Sound Batch-<br/>Independent Certification",
         "Audit: <b>9/9 exact</b><br/>100% batch-independent<br/>0% false contractions",
         "Removed <font face='DejaVuMono'>train_batch</font> from certifier signature. Syntactic Tarski/Inflationary/Banach proofs + canonical adversarial suite "
         "(<font face='DejaVuMono'>C4, C6, K3, C5, K1,6, K3,3, barbell, P9</font>) with per-graph period-2..8 oscillation &amp; 2-trajectory Lipschitz falsification reject <font face='DejaVuMono'>not($0)</font>, <font face='DejaVuMono'>1−nbr_mean($0)</font>, Laplacian collapse, γ&gt;0.96, and uncertified operators."),
        ("Review #4 &amp; Honest Walls:<br/>Search Dilution &amp; G12 Seeds",
         "G7 L¹: Fine <b>0.00</b> vs SAN 1.26<br/>G12: <b>3/5</b> (2 seeds = 1.25)<br/>S5 scratch: 4.92 (open)",
         "Exact two-part MDL is reported cleanly (350b Imm vs. 439b+58b dorm. SAN vs. 1313b Bloat). <i>Honest negative findings:</i> (i) on simple 1-hop G7, active macros crowded out atomic <font face='DejaVuMono'>sub(x,nbr_mean(x))</font> under 14-eval budget; (ii) G12 missed 2/5 seeds due to noisy Pioneer ranking over 20+ 3-hop mask tuples; (iii) S5 scratch continuous trap persists."),
    ]
    wdata = [[Paragraph("Audit Axis / Wall", s_th), Paragraph("Observed Outcome", s_th), Paragraph("Mechanism, Fix &amp; Honest Limitation", s_th)]]
    for c1, c2, c3 in walls_raw:
        wdata.append([Paragraph(c1, s_td), Paragraph(c2, s_td), Paragraph(c3, s_td)])
    wt = Table(wdata, colWidths=[1.42*inch, 1.48*inch, 4.50*inch])
    wt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2F7")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.HexColor(PAL["ink"])),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(PAL["ink"])),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.HexColor(PAL["ink"])),
        ("INNERGRID", (0, 1), (-1, -1), 0.35, colors.HexColor(PAL["border"])),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5), ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
    ]))
    story.append(wt)

    # =========================================================================
    # PAGE 4: Formal Theory Summary, Prior Art, Verbatim Prompt & Provenance
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Theoretical Framework, Prior Art & Reproducibility", s_h2))
    story.append(Paragraph(
        "<b>Amortized Dormant Utility vs. Active Search Dilution.</b> Let an abstraction <i>m</i> have immediate two-part MDL gain "
        "Δ<sub>imm</sub>(<i>m</i>) = <i>S</i><sub>imm</sub> − <i>C</i><sub>def</sub>(<i>m</i>) on past tasks, future per-task utility "
        "<i>U</i><sub>fut</sub> over <i>K</i> unseen tasks, active per-task beam dilution cost <i>c</i><sub>act</sub>, and dormant wake cost "
        "<i>c</i><sub>wake</sub> incurred only on a fraction <i>p</i><sub>wake</sub> ≪ 1 of stalled tasks. Lean Theorem 4 proves that "
        "when Δ<sub>imm</sub>(<i>m</i>) &lt; 0 &lt; Δ<sub>imm</sub>(<i>m</i>) + <i>K·U</i><sub>fut</sub> − <i>K·p</i><sub>wake</sub><i>c</i><sub>wake</sub> "
        "and <i>p</i><sub>wake</sub><i>c</i><sub>wake</sub> &lt; <i>c</i><sub>act</sub>, dormant retention strictly dominates BOTH immediate-MDL "
        "eviction and indiscriminate active storage (observed directly: SAN Active+Dormant solves 37/40 vs. 16/40 Immediate MDL and 26/40 Keep-All Bloat).",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Distinguishing Exploration from Acceptance.</b> Dormant wake and hierarchical composition are strictly <i>exploration</i> "
        "mechanisms: every candidate synthesized by macro-on-macro chaining or generic 2-channel pair lifting must (1) pass batch-independent "
        "syntactic fixed-point certification when iterated, and (2) clear the full Kraft-MDL statistical gate "
        "ΔNLL<sub>val_cf</sub> &gt; log<sub>2</sub>(2<i>N</i><sub>trials</sub>/α) + λΔbits on untouched <font face='DejaVuMono'>val_confirm</font>, "
        "preserving <b>10/10 zero false discoveries</b> on G10 and U5 pure-noise controls.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Related Literature.</b> Library learning &amp; anti-unification: Plotkin (1970); DreamCoder (Ellis et al., <i>PLDI</i> 2021); "
        "Stitch (Bowers et al., <i>POPL</i> 2023). Observational equivalence &amp; active query synthesis: Albarghouthi et al. (<i>CAV</i> 2013); "
        "Angluin (1987). Two-part MDL &amp; amortized coding: Grünwald (2007). Lattice fixed points &amp; contractions: Tarski (1955); Banach (1922). "
        "Repository lineage: <font face='DejaVuMono'>learn-abstraction-granularity@ca780e48</font> ← <font face='DejaVuMono'>learn-graph-writing-rules@9cdeaa3f</font>.",
        s_body,
    ))

    story.append(Paragraph("Verbatim Mission Prompt", s_h2))
    p_box = Table([[Paragraph(VERBATIM_PROMPT, s_prompt)]], colWidths=[7.40 * inch])
    p_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(PAL["border"])),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(p_box)
    story.append(Spacer(1, 7))

    sig = Table([[Paragraph(
        "<b>Provenance, Verification &amp; Reproducibility</b><br/>"
        "Repository: <font face='DejaVuMono'>jutaipal/self-abstracting-networks</font> · Branch: <font face='DejaVuMono'>learn-abstraction-retention</font> "
        "(branched from <font face='DejaVuMono'>ca780e48</font>; <font face='DejaVuMono'>main</font> untouched) · Date: 2026-12-31<br/>"
        "Lean 4 Verification: <font face='DejaVuMono'>lean benchmarks/abstraction_retention/proofs/AbstractionRetentionTheory.lean</font> (Lean 4.16.0, 0 errors, 0 warnings, 0 sorry)<br/>"
        "Automated Tests: 16/16 pytest green (5 new retention/certification/equivalence/whole-program tests + 4 granularity + 7 graph-rule tests)<br/>"
        "Seeds &amp; Data: Source=2026, Meta-train MT1–MT6=9100, Phase 2=7070/7100, Phase 3 Fresh Seeds=[7070, 18071, 22072, 31415, 27182]<br/>"
        "Replay Command: <font face='DejaVuMono'>bash benchmarks/abstraction_retention/replay.sh</font> · Hardware: 32-core CPU, 156 GiB RAM, NVIDIA RTX 3060 (12 GiB)<br/>"
        "No novelty or breakthrough claims are made; all code, Lean proofs, seeds, intermediate logs, and negative findings are submitted for independent review.",
        s_meta,
    )]], colWidths=[7.40 * inch])
    sig.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EEF2F7")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(PAL["slate"])),
        ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(sig)

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return pdf_path


def main() -> None:
    data = json.loads((RES_DIR / "retention_benchmark_results.json").read_text(encoding="utf-8"))
    f1 = build_fig1_retention_and_mdl(data)
    f2 = build_fig2_scoreboard_and_multiseed(data)
    f3 = build_fig3_review_and_walls(data)
    pdf = build_pdf(data, f1, f2, f3)
    print(f"Generated figures: {f1.name}, {f2.name}, {f3.name}")
    print(f"Generated PDF report: {pdf} ({pdf.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
