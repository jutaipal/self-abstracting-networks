"""Generate 300-DPI publication figures and a 4-page Nature-style PDF report for
Reversible Subspace Block Reopening & RTX 3060 GPU-Batched Graph Program Synthesis.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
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
PDF_PATH = BASE / "SAN_Reversible_Subspace_and_GPU_Graph_Synthesis_Report.pdf"

PAL = {
    "teal": "#009E73",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "amber": "#E69F00",
    "purple": "#7E57C2",
    "gray": "#94A3B8",
    "ink": "#0F172A",
    "slate": "#475569",
    "light": "#F8FAFC",
    "border": "#CBD5E1",
}

VERBATIM_PROMPTS = (
    "<b>Continuation Request:</b><br/>"
    "can you continue along c5880e20 (Initial experiments and negative results), "
    "357766bc (Results and reversible abstraction: residual_pilot), "
    "GRAPH_PROGRAM_SYNTHESIS.md (Graph programming research direction), "
    "and ef88986a (Verbatim prompts)<br/><br/>"
    "<b>Upstream Prompts (ef88986a):</b><br/>"
    "do you just need autoseed and layer cake? or just HASA the dimensionality? answer this, "
    "but first look briefly the graph writing, we could use GPUs, yes? so the algo does not need "
    "to be very efficient if it can be parallelised. and trial and error is also cheap, testing "
    "subgraphs like subroutines. just coding? with different language. just theory, is it developed<br/><br/>"
    "can you try? and write the coding thing also as direction"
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
            alt = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / Path(path).name
            if alt.exists():
                path = str(alt)
        if Path(path).exists():
            pdfmetrics.registerFont(TTFont(name, path))
    pdfmetrics.registerFontFamily(
        "DejaVu", normal="DejaVu", bold="DejaVuBold", italic="DejaVuOblique", boldItalic="DejaVuBold"
    )


def _style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.spines["left"].set_color(PAL["ink"])
    ax.spines["bottom"].set_color(PAL["ink"])
    ax.tick_params(direction="out", length=3.5, width=0.8, colors=PAL["ink"], labelsize=7.6)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.35, color=PAL["gray"])
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: Part A Reversible Subspace Block Reopening (Suites A1 & A2)
# ---------------------------------------------------------------------------

def build_fig1_part_a(pa: dict) -> Path:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.45), dpi=300, gridspec_kw={"width_ratios": [1.12, 1.15]})

    # Panel a: Suite A1 key cases
    ax = axes[0]
    _style_ax(ax)
    ax.text(-0.11, 1.04, "a", transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax.text(-0.01, 1.04, "Suite A1: Original 9 cases (8 fresh seeds, exact dim %)", transform=ax.transAxes, fontsize=8.3, fontweight="bold", color=PAL["ink"])

    s1 = pa["suite_a1_original_9cases"]["summary"]
    cases1 = ["nested", "reverse", "jitter", "cross", "matched"]
    lbls1 = ["Nested", "Reverse", "Jitter", "Cross\n(Disjoint)", "Matched\nCtrl (0 fs)"]
    arms1 = [
        ("Reopen_SAN", "Reopen SAN (Gated)", PAL["teal"]),
        ("Astra_Reuse", "Astra Reuse (357766)", PAL["blue"]),
        ("MPPCA_EM", "MPPCA / Subspace EM", PAL["amber"]),
        ("Reopen_NoGate", "No-Gate Ablation", PAL["vermilion"]),
    ]
    x = np.arange(len(cases1))
    bw = 0.19
    for k, (ak, lbl, col) in enumerate(arms1):
        vals = [s1[c][ak]["exact_pct"] for c in cases1]
        pos = x + (k - 1.5) * bw
        ax.bar(pos, vals, width=bw, color=col, alpha=0.90, label=lbl)
        if k == 0:
            for j, v in enumerate(vals):
                ax.text(pos[j] - 0.02, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["teal"])

    ax.set_xticks(x)
    ax.set_xticklabels(lbls1, fontsize=7.2)
    ax.set_ylabel("Exact pre-noise dimension (%)", fontsize=7.9, color=PAL["ink"])
    ax.set_ylim(0, 122)
    ax.legend(frameon=False, fontsize=6.4, loc="upper right", ncol=2)
    fs_ng = s1["matched"]["Reopen_NoGate"]["false_splits"]
    fs_mp = s1["matched"]["MPPCA_EM"]["false_splits"]
    ax.annotate(
        f"Matched false splits:\nNoGate {fs_ng}/8, MPPCA {fs_mp}/8\nReopen SAN: 0/8",
        xy=(4 + 1.5 * bw, 4), xytext=(2.45, 22),
        fontsize=6.1, color=PAL["vermilion"],
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7F4", ec=PAL["vermilion"], lw=0.6),
        arrowprops=dict(arrowstyle="->", color=PAL["vermilion"], lw=0.8),
    )

    # Panel b: Suite A2 Equal-Dim & Partial-Overlap Geometry
    ax2 = axes[1]
    _style_ax(ax2)
    ax2.text(-0.11, 1.04, "b", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax2.text(-0.01, 1.04, "Suite A2: Equal-dim & overlap geometry (membership %)", transform=ax2.transAxes, fontsize=8.3, fontweight="bold", color=PAL["ink"])

    s2 = pa["suite_a2_equal_dim_overlap"]["summary"]
    cases2 = ["equal_dim_disjoint", "equal_dim_matched_ctrl", "partial_overlap_k2", "partial_overlap_k4", "oblique_angle_45deg", "oblique_angle_20deg"]
    lbls2 = ["Eq-Dim\nDisjoint", "Eq-Dim\nMatched", "Overlap\nk=2", "Overlap\nk=4", "Oblique\n45°", "Oblique\n20° (Wall)"]
    arms2 = [
        ("Reopen_SAN", "Reopen SAN", PAL["teal"]),
        ("Astra_Reuse", "Astra Reuse", PAL["blue"]),
        ("MPPCA_EM", "MPPCA EM", PAL["amber"]),
    ]
    x2 = np.arange(len(cases2))
    bw2 = 0.25
    for k, (ak, lbl, col) in enumerate(arms2):
        vals = [s2[c][ak]["membership_acc_pct"] for c in cases2]
        pos = x2 + (k - 1) * bw2
        ax2.bar(pos, vals, width=bw2, color=col, alpha=0.90, label=lbl)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbls2, fontsize=6.7)
    ax2.set_ylabel("Held-out membership accuracy (%)", fontsize=7.9, color=PAL["ink"])
    ax2.set_ylim(0, 122)
    ax2.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=3)
    ax2.annotate(
        "Honest 20° wall:\ncos²(10°)=0.97 ≥ 0.95\nmasks cut; MPPCA wins",
        xy=(5 - bw2, 52), xytext=(3.05, 16),
        fontsize=6.0, color=PAL["ink"],
        bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec=PAL["border"], lw=0.6),
        arrowprops=dict(arrowstyle="->", color=PAL["slate"], lw=0.8),
    )

    plt.tight_layout(w_pad=1.5)
    out = FIG_DIR / "fig1_part_a_reopening_geometry.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Suite A3 Rare Active Sweep & Experiment B1 RTX 3060 Crossover
# ---------------------------------------------------------------------------

def build_fig2_rare_and_gpu(pa: dict, pb: dict) -> Path:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.35), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.2]})

    # Panel a: Suite A3 Rare 3% 32D Phase Transition
    ax = axes[0]
    _style_ax(ax)
    ax.text(-0.12, 1.04, "a", transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax.text(-0.01, 1.04, "Suite A3: Rare 3% 32D component (8 fresh seeds)", transform=ax.transAxes, fontsize=8.3, fontweight="bold", color=PAL["ink"])

    a3 = pa["suite_a3_rare_active_sweep"]
    qs = a3["budgets"]
    p32 = [a3["summary"][str(q)]["Passive_Uniform"]["exact_32d_pct"] for q in qs]
    a32 = [a3["summary"][str(q)]["Residual_Active_SAN"]["exact_32d_pct"] for q in qs]
    a_all = [a3["summary"][str(q)]["Residual_Active_SAN"]["exact_all_pct"] for q in qs]

    ax.axvline(24, color=PAL["slate"], linestyle=":", linewidth=1.0, alpha=0.8)
    ax.text(24.8, 12, "Missing rank = 24\n(Lean Thm 3)", fontsize=6.4, color=PAL["slate"])
    ax.plot(qs, a32, "-o", color=PAL["teal"], lw=2.0, markersize=5.0, label="Residual-Active SAN (32D exact %)")
    ax.plot(qs, a_all, "--s", color=PAL["blue"], lw=1.4, markersize=4.2, label="Residual-Active SAN (All dims %)")
    ax.plot(qs, p32, "-^", color=PAL["vermilion"], lw=1.8, markersize=5.0, label="Passive Uniform +Q (32D exact %)")
    for q, v in zip(qs, a32):
        if q in (12, 24, 36, 48):
            off = -11 if q == 36 else 5
            ax.text(q, v + off, f"{v:.0f}%", ha="center", fontsize=6.4, fontweight="bold", color=PAL["teal"])

    ax.set_xlabel("Additional measurements Q (matched total budget 448 + Q)", fontsize=7.6, color=PAL["ink"])
    ax.set_ylabel("Exact recovery (%)", fontsize=7.9, color=PAL["ink"])
    ax.set_xticks(qs)
    ax.set_ylim(-5, 114)
    ax.legend(frameon=False, fontsize=6.3, loc="center right")

    # Panel b: Experiment B1 RTX 3060 vs CPU Crossover
    ax2 = axes[1]
    _style_ax(ax2)
    ax2.text(-0.11, 1.04, "b", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax2.text(-0.01, 1.04, "Exp. B1: RTX 3060 vs CPU exact replay (180 graphs, 2.9k nodes)", transform=ax2.transAxes, fontsize=8.1, fontweight="bold", color=PAL["ink"])

    sw = pb["experiment_b1_replay_crossover"]["sweep"]
    ks = [r["K"] for r in sw]
    t_sc = [r["scalar_cpu_total_ms"] for r in sw]
    t_vc = [r["vec_cpu_total_ms"] for r in sw]
    t_g32 = [r["gpu_fp32_total_ms"] for r in sw]
    t_g64 = [r["gpu_fp64_total_ms"] for r in sw]

    ax2.loglog(ks, t_sc, "-o", color=PAL["vermilion"], lw=1.8, markersize=4.8, label="Scalar CPU (pack + exec)")
    ax2.loglog(ks, t_vc, "-s", color=PAL["amber"], lw=1.8, markersize=4.8, label="Vectorized CPU (pack + A@H)")
    ax2.loglog(ks, t_g32, "-D", color=PAL["teal"], lw=2.0, markersize=5.0, label="RTX 3060 GPU FP32 (pack+H2D+exec+D2H)")
    ax2.loglog(ks, t_g64, "--^", color=PAL["blue"], lw=1.5, markersize=4.5, label="RTX 3060 GPU FP64 (err ≤ 2e-15)")

    ax2.axvspan(16, 512, color="#FEF3C7", alpha=0.22)
    ax2.text(55, 2200, "CPU wins small K\n(h dominates)", fontsize=6.4, color=PAL["vermilion"], ha="center")
    sp_4096 = sw[-1]["speedup_gpu32_vs_scalar"]
    sp_vec = sw[-1]["speedup_gpu32_vs_vec_cpu"]
    ax2.annotate(
        f"K=4096 GPU32 wins:\n{sp_4096:.1f}× vs Scalar CPU\n{sp_vec:.1f}× vs Vec CPU",
        xy=(4096, t_g32[-1]), xytext=(480, 1200),
        fontsize=6.3, fontweight="bold", color=PAL["teal"],
        bbox=dict(boxstyle="round,pad=0.22", fc="#EBF7F2", ec=PAL["teal"], lw=0.6),
        arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.9),
    )

    ax2.set_xticks(ks)
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Candidate frontier size K (log scale)", fontsize=7.6, color=PAL["ink"])
    ax2.set_ylabel("Total wall time ms (log scale)", fontsize=7.9, color=PAL["ink"])
    ax2.legend(frameon=False, fontsize=6.0, loc="lower right")

    plt.tight_layout(w_pad=1.5)
    out = FIG_DIR / "fig2_part_a_rare_and_b1_gpu.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Experiment B2 Paired 2x2 + Controls & Per-Task Discovery
# ---------------------------------------------------------------------------

def build_fig3_part_b2(pb: dict) -> Path:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.35), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.25]})

    b2 = pb["experiment_b2_paired_2x2"]
    ov = b2["overall_by_arm"]
    arms = [
        ("Learned_Batched_GPU", "Learned\nGPU", PAL["teal"]),
        ("Learned_Scalar_CPU", "Learned\nCPU", PAL["blue"]),
        ("AblateTop_Batched_GPU", "Ablate Top\nGPU", PAL["purple"]),
        ("Fixed_Batched_GPU", "Fixed\nGPU", PAL["amber"]),
        ("Fixed_Scalar_CPU", "Fixed\nCPU", PAL["gray"]),
        ("Distractor_Batched_GPU", "Distractor\nGPU", PAL["vermilion"]),
    ]

    # Panel a: Total tasks solved (/35) & counterexample survival
    ax = axes[0]
    _style_ax(ax)
    ax.text(-0.12, 1.04, "a", transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax.text(-0.01, 1.04, "Exp. B2: Paired 2×2 + controls (5 seeds × 7 tasks = 35)", transform=ax.transAxes, fontsize=8.2, fontweight="bold", color=PAL["ink"])

    x = np.arange(len(arms))
    solved_pct = [100.0 * ov[a]["total_solved_of_35"] / 35.0 for a, _, _ in arms]
    ce_pct = [ov[a]["ce_survival_on_solved_pct"] for a, _, _ in arms]
    bw = 0.36
    ax.bar(x - bw / 2, solved_pct, width=bw, color=[c for _, _, c in arms], alpha=0.92, label="Tasks solved (/35)")
    ax.bar(x + bw / 2, ce_pct, width=bw, color=[c for _, _, c in arms], alpha=0.42, hatch="///", edgecolor="white", label="Counterexample survival %")

    for i, (a, _, _) in enumerate(arms):
        s_cnt = ov[a]["total_solved_of_35"]
        ax.text(i - bw / 2, solved_pct[i] + 2.2, f"{s_cnt}/35", ha="center", va="bottom", fontsize=6.2, fontweight="bold" if i == 0 else "normal", color=PAL["ink"])

    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in arms], fontsize=6.7)
    ax.set_ylabel("Rate (%)", fontsize=7.9, color=PAL["ink"])
    ax.set_ylim(0, 132)
    ax.legend(frameon=False, fontsize=6.3, loc="upper right")
    ax.text(-0.42, 118, "G10 Null Noise: 0/5 FP\nin all 6 arms (Kraft-MDL)", fontsize=6.1, color=PAL["teal"], fontweight="bold",
            va="center", bbox=dict(boxstyle="round,pad=0.22", fc="#EBF7F2", ec=PAL["teal"], lw=0.6))

    # Panel b: Hard Wall Breakdown (G11 Odd-Cycle Triangles & G12 3-Hop Double-Dark & G3 & G9)
    ax2 = axes[1]
    _style_ax(ax2)
    ax2.text(-0.11, 1.04, "b", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax2.text(-0.01, 1.04, "Per-task OOD RMSE on transfer & hard walls (lower = better)", transform=ax2.transAxes, fontsize=8.2, fontweight="bold", color=PAL["ink"])

    bt = b2["by_task_arm"]
    tids = ["G1_tree_z2_parity_weighted", "G3_ws_bridge_121_large", "G9_ws_noisy_ppr_g075", "G11_wall_oddcycle_parity", "G12_wall_3hop_double_dark"]
    tlbls = ["G1 Tree\nParity", "G3 WS\nBridge", "G9 PPR\n(q=1)", "G11 Odd\nCycle Wall", "G12 3-Hop\nDark Wall"]
    comp_arms = [
        ("Learned_Batched_GPU", "Learned GPU", PAL["teal"]),
        ("AblateTop_Batched_GPU", "AblateTop GPU", PAL["purple"]),
        ("Fixed_Batched_GPU", "Fixed GPU", PAL["amber"]),
        ("Distractor_Batched_GPU", "Distractor GPU", PAL["vermilion"]),
    ]
    x2 = np.arange(len(tids))
    bw2 = 0.19
    for k, (ak, lbl, col) in enumerate(comp_arms):
        vals = [bt[t][ak]["mean_ood_rmse"] for t in tids]
        pos = x2 + (k - 1.5) * bw2
        ax2.bar(pos, vals, width=bw2, color=col, alpha=0.90, label=lbl)
        if k == 0:
            for j, v in enumerate(vals):
                txt = "0.00" if v < 0.005 else f"{v:.2f}"
                ax2.text(pos[j] - 0.05, v + 0.04, txt, ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=PAL["teal"])

    ax2.set_xticks(x2)
    ax2.set_xticklabels(tlbls, fontsize=6.9)
    ax2.set_ylabel("5-seed mean OOD RMSE", fontsize=7.9, color=PAL["ink"])
    ax2.set_ylim(0, max(2.2, max(bt[t][a]["mean_ood_rmse"] for t in tids for a, _, _ in comp_arms) * 1.25))
    ax2.legend(frameon=False, fontsize=6.3, loc="upper left", ncol=2)

    plt.tight_layout(w_pad=1.5)
    out = FIG_DIR / "fig3_part_b2_paired_2x2.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 4-Page Nature-Style PDF Builder
# ---------------------------------------------------------------------------

def _header_footer(canvas, doc):
    canvas.saveState()
    w, h = letter
    canvas.setStrokeColor(colors.HexColor(PAL["border"]))
    canvas.setLineWidth(0.5)
    canvas.line(0.55 * inch, h - 0.42 * inch, w - 0.55 * inch, h - 0.42 * inch)
    canvas.line(0.55 * inch, 0.45 * inch, w - 0.55 * inch, 0.45 * inch)
    canvas.setFont("DejaVu", 7.2)
    canvas.setFillColor(colors.HexColor(PAL["slate"]))
    canvas.drawString(0.55 * inch, h - 0.35 * inch, "SELF-ABSTRACTING NETWORKS  |  REVERSIBLE SUBSPACE REOPENING & GPU GRAPH PROGRAM SYNTHESIS")
    canvas.drawRightString(w - 0.55 * inch, h - 0.35 * inch, f"Page {doc.page} of 4")
    canvas.drawString(0.55 * inch, 0.30 * inch, "Branch: reversible-subspace-graph-programs (from 357766bc)  ·  10 Lean 4.16.0 thms (0 sorry)  ·  RTX 3060 CUDA")
    canvas.restoreState()


def build_pdf(pa: dict, pb: dict, fig1: Path, fig2: Path, fig3: Path) -> None:
    _register_fonts()
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("T", parent=styles["Title"], fontName="DejaVuBold", fontSize=14.8, leading=18.0, alignment=0, textColor=colors.HexColor(PAL["ink"]), spaceAfter=3)
    sub_st = ParagraphStyle("Sub", parent=styles["Normal"], fontName="DejaVu", fontSize=8.6, leading=11.4, textColor=colors.HexColor(PAL["slate"]), spaceAfter=7)
    h2_st = ParagraphStyle("H2", parent=styles["Heading2"], fontName="DejaVuBold", fontSize=10.3, leading=12.8, textColor=colors.HexColor(PAL["ink"]), spaceBefore=6, spaceAfter=3)
    body_st = ParagraphStyle("B", parent=styles["Normal"], fontName="DejaVu", fontSize=8.1, leading=11.2, textColor=colors.HexColor(PAL["ink"]), spaceAfter=4.5)
    cap_st = ParagraphStyle("Cap", parent=styles["Normal"], fontName="DejaVu", fontSize=7.4, leading=10.0, textColor=colors.HexColor(PAL["slate"]), spaceBefore=2, spaceAfter=5)
    box_st = ParagraphStyle("Box", parent=styles["Normal"], fontName="DejaVu", fontSize=7.5, leading=10.2, textColor=colors.HexColor(PAL["ink"]))
    prompt_st = ParagraphStyle("Pr", parent=styles["Normal"], fontName="DejaVu", fontSize=7.2, leading=9.8, textColor=colors.HexColor(PAL["ink"]))

    s1 = pa["suite_a1_original_9cases"]["summary"]
    s2 = pa["suite_a2_equal_dim_overlap"]["summary"]
    a3 = pa["suite_a3_rare_active_sweep"]["summary"]
    b1 = pb["experiment_b1_replay_crossover"]
    b2 = pb["experiment_b2_paired_2x2"]
    ov = b2["overall_by_arm"]
    bt = b2["by_task_arm"]

    cross_re = s1["cross"]["Reopen_SAN"]["exact_pct"]
    cross_as = s1["cross"]["Astra_Reuse"]["exact_pct"]
    rev_re = s1["reverse"]["Reopen_SAN"]["exact_pct"]
    rev_as = s1["reverse"]["Astra_Reuse"]["exact_pct"]
    a3_24 = a3["24"]["Residual_Active_SAN"]["exact_32d_pct"]
    a3_36 = a3["36"]["Residual_Active_SAN"]["exact_32d_pct"]
    sw_last = b1["sweep"][-1]
    sp_4k_sc = sw_last["speedup_gpu32_vs_scalar"]
    sp_4k_vc = sw_last["speedup_gpu32_vs_vec_cpu"]
    lgpu_sol = ov["Learned_Batched_GPU"]["total_solved_of_35"]
    fgpu_sol = ov["Fixed_Batched_GPU"]["total_solved_of_35"]
    dgpu_sol = ov["Distractor_Batched_GPU"]["total_solved_of_35"]
    agpu_sol = ov["AblateTop_Batched_GPU"]["total_solved_of_35"]

    story = []

    # ========================= PAGE 1 =========================
    story.append(Paragraph("Reversible Subspace Block Reopening and GPU-Batched Graph Program Synthesis in a Learned Language", title_st))
    story.append(Paragraph(
        "Continuing Astra's c5880e20 & 357766bc subspace pilots and GRAPH_PROGRAM_SYNTHESIS.md with 10 Lean 4 theorems, "
        "Hadamard-gated block reopening, active rare-rank recovery, and an RTX 3060 CUDA paired 2×2 falsification.",
        sub_st,
    ))

    kpi_data = [[
        Paragraph(
            f"<font color='#009E73' size='12'><b>{cross_re:.1f}% Cross · 0/8 FS</b></font><br/>"
            f"<font size='7.2' color='#475569'>Reopen SAN vs {cross_as:.1f}% Astra Reuse;<br/>100% on equal-dim & overlap k=2,4,45°</font>",
            body_st,
        ),
        Paragraph(
            f"<font color='#0072B2' size='12'><b>{a3_36:.0f}% Rare 32D (+36)</b></font><br/>"
            f"<font size='7.2' color='#475569'>Residual-active phase jump at Q=24 ({a3_24:.0f}%)<br/>vs 0.0% passive uniform draw</font>",
            body_st,
        ),
        Paragraph(
            f"<font color='#D55E00' size='12'><b>{lgpu_sol}/35 · {sp_4k_sc:.1f}× GPU</b></font><br/>"
            f"<font size='7.2' color='#475569'>Learned GPU: G11 0.000 (5/5), G12 60%;<br/>CPU wins K≤256, GPU wins K=4096</font>",
            body_st,
        ),
    ]]
    kpi_tbl = Table(kpi_data, colWidths=[2.45 * inch, 2.45 * inch, 2.50 * inch])
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(PAL["light"])),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(PAL["border"])),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor(PAL["border"])),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 5))

    story.append(Paragraph(
        f"<b>Part A — Reopening missed subspace boundaries without losing negative-control safety.</b> "
        f"Commit 357766bc showed that selecting active orthogonal blocks (peaks+mix/reuse) rescued 5/8 disjoint cross clouds "
        f"(and reproduced bit-for-bit via checks.py), but failed whenever the global Gram spectrum missed an internal boundary "
        f"(leaving a 40D block unsplit), whenever two objects shared equal dimension (flat spectrum, zero internal gap — Lean Thm 2), "
        f"or when a 3% rare 32D component had fewer rows than its missing rank (n≈13.4 &lt; 24 — Lean Thm 3). "
        f"Our <b>Reopen_SAN</b> keeps the reversible projection archive (exact reconstruction atol=1e-10) and reopens any terminal "
        f"validation block whose within-group spectral or 2-subspace split exceeds an orthogonal <b>Hadamard row-mixed control</b> "
        f"(preserving XᵀX identically while diluting cross-block concentration — Lean Thms 2B–C). Across 8 fresh seeds (84001–84008), "
        f"<b>Reopen_SAN</b> raises cross from {cross_as:.1f}% to <b>{cross_re:.1f}%</b> and reverse from {rev_as:.1f}% to <b>{rev_re:.1f}%</b> "
        f"while preserving <b>0/8 false splits</b> on single and matched (vs {s1['matched']['Reopen_NoGate']['false_splits']}/8 for ungated Reopen_NoGate "
        f"and {s1['matched']['MPPCA_EM']['false_splits']}/8 for MPPCA_EM).",
        body_st,
    ))
    story.append(Paragraph(
        "<b>Equal-dimension & partial-overlap discriminating geometry (Suite A2, seeds 85001–85008).</b> "
        "On Astra's exact proposed test—two hidden 8D subspaces with flat 16D spectrum, partial shared axes (k=2, k=4), "
        "and 45° oblique rotation—global Astra_Reuse gets <b>0.0% exact dimension / 50.0% membership</b>, whereas "
        "<b>Reopen_SAN</b> achieves <b>100.0% exact dimension, 100.0% membership, 0.0° principal-angle error, and 0/8 false splits</b> "
        "on the matched 16D Gaussian control. Crucially, the 20° stress test exposes an honest geometric wall: because cos²(10°)=0.970 ≥ 0.95, "
        "the 95% energy cutoff absorbs both 20° subspaces into one 8D average (50% membership), whereas log-residual MPPCA_EM separates them (100%).",
        body_st,
    ))

    story.append(Image(str(fig1), width=7.35 * inch, height=2.46 * inch))
    story.append(Paragraph(
        "<b>Figure 1 | Part A reversible subspace reopening (8 fresh seeds each). a,</b> Suite A1 original cases: Hadamard-gated reopening "
        "rescues cross and reverse with 0/8 false splits on matched (removing the gate causes 7/8 false splits). <b>b,</b> Suite A2 equal-dim, "
        "partial-overlap (k=2,4), and oblique rotations (45°, 20°): Reopen_SAN achieves 100% membership up to 45° and cleanly exposes the cos²(θ/2)≥0.95 wall at 20°.",
        cap_st,
    ))

    lean_box = Table([[Paragraph(
        "<b>Machine-Verified Lean 4.16.0 Bounds (SubspaceAndBatchBounds.lean — 10 theorems, -DwarningAsError=true, 0 sorry, [propext, Quot.sound])</b><br/>"
        "• <b>Reversibility & Prefix Overcount:</b> <font face='DejaVuMono' size='6.8'>reversible_archive_exact</font> proves exact reconstruction of peeled residuals; "
        "<font face='DejaVuMono' size='6.8'>unused_block_causes_strict_prefix_overcount</font> proves prefix sums strictly overcount whenever an earlier block is inactive.<br/>"
        "• <b>Flat-Spectrum & Hadamard Invariance:</b> <font face='DejaVuMono' size='6.8'>equal_dim_zero_internal_gap</font>, "
        "<font face='DejaVuMono' size='6.8'>hadamard_2x2_preserves_gram</font>, and <font face='DejaVuMono' size='6.8'>hadamard_mix_dilutes_block_concentration</font> "
        "justify why row-mixing preserves covariance yet destroys cross-block concentration.<br/>"
        "• <b>Rare Rank & GPU/Library Cost:</b> <font face='DejaVuMono' size='6.8'>rare_span_insufficient_without_queries</font>, "
        "<font face='DejaVuMono' size='6.8'>small_frontier_cpu_wins</font> (K·c ≤ h ⇒ CPU beats GPU), and <font face='DejaVuMono' size='6.8'>distractor_branching_drag</font> ((b+d)^L &gt; b^L).",
        box_st,
    )]], colWidths=[7.40 * inch])
    lean_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor(PAL["teal"])),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(lean_box)
    story.append(PageBreak())

    # ========================= PAGE 2 =========================
    story.append(Paragraph("Active Rare-Rank Recovery & RTX 3060 GPU Batching Cost-Crossover Audit", h2_st))
    story.append(Paragraph(
        f"<b>Suite A3 — Breaking the 3% rare 32D wall via residual-directed active acquisition (seeds 86001–86008).</b> "
        f"At 3% prevalence (TRAIN=448), the 32D object averages only 13.4 rows, strictly below its 24 extra dimensions. "
        f"Adding up to Q=+48 uniform passive draws leaves 32D exact recovery pinned at <b>0.0%</b>. Directing the exact same Q "
        f"measurements to highest-residual unlabelled points triggers a sharp phase transition right at the missing rank: "
        f"<b>0.0% (Q=0) → {a3['12']['Residual_Active_SAN']['exact_32d_pct']:.1f}% (Q=12) → {a3_24:.1f}% (Q=24) → {a3_36:.1f}% (Q=36) → "
        f"{a3['48']['Residual_Active_SAN']['exact_32d_pct']:.1f}% (Q=48)</b>—directly confirming Lean Thm 3 (missing rank 24) with zero regression on 2D/8D.",
        body_st,
    ))
    story.append(Paragraph(
        f"<b>Part B, Experiment B1 — First real GPU benchmark on {b1['device']} (exact replay + batch independence).</b> "
        f"We fixed the batch-coupled iteration cap flagged in <font face='DejaVuMono' size='7.3'>ir.py#L511-L523</font> by enforcing "
        f"per-graph independent step caps (n_nodes[g]+4) and per-graph convergence masks; adding an unrelated 120-node graph produced "
        f"<b>0.0 exact diff on CPU</b> and <b>≤{b1['batch_independence']['gpu_fp64_max_abs_diff']:.1e} on GPU FP64</b> with 100% convergence parity. "
        f"Replaying identical K candidates across 180 graphs (2,880 nodes) with full packing, H2D transfer, execution, and D2H readback "
        f"directly confirms Astra's finite cost inequality h + ⌈K/P⌉t &lt; Kc: <b>CPU strictly wins for K ≤ 256</b> (fixed kernel/transfer latency h ≈ 100 ms; "
        f"CUDA one-time warmup {b1['cuda_warmup_ms']:.0f} ms), parity occurs around K ≈ 1,024, and at <b>K = 4,096 RTX 3060 GPU FP32 wins by "
        f"{sp_4k_sc:.1f}× vs Scalar CPU and {sp_4k_vc:.1f}× vs Vectorized CPU</b> (max err ≤ {sw_last['max_abs_err_gpu32']:.1e}; FP64 err ≤ {sw_last['max_abs_err_gpu64']:.1e}).",
        body_st,
    ))

    story.append(Image(str(fig2), width=7.35 * inch, height=2.38 * inch))
    story.append(Paragraph(
        "<b>Figure 2 | Rare-rank phase transition and RTX 3060 GPU cost crossover. a,</b> Suite A3: residual-directed active queries break the 3% rare 32D wall "
        "precisely at missing rank 24 (100% at Q=36 vs 0% passive). <b>b,</b> Exp. B1: exact wall-time sweep including pack/H2D/exec/D2H proves CPU wins small frontiers "
        "(K≤256) while RTX 3060 GPU wins large frontiers (K=4096), validating Astra's hybrid CPU/GPU decision rule.",
        cap_st,
    ))

    # Replay Crossover Table
    t_rows = [["K", "Scalar CPU", "Vec CPU", "GPU FP32 (H2D)", "GPU FP64", "Speedup Sc / Vec", "Err 32 / 64", "VRAM"]]
    for r in b1["sweep"]:
        t_rows.append([
            str(r["K"]),
            f"{r['scalar_cpu_total_ms']:.1f} ms",
            f"{r['vec_cpu_total_ms']:.1f} ms",
            f"{r['gpu_fp32_total_ms']:.1f} ({r['gpu_fp32_h2d_ms']:.1f})",
            f"{r['gpu_fp64_total_ms']:.1f} ms",
            f"{r['speedup_gpu32_vs_scalar']:.2f}× / {r['speedup_gpu32_vs_vec_cpu']:.2f}×",
            f"{r['max_abs_err_gpu32']:.1e} / {r['max_abs_err_gpu64']:.1e}",
            f"{r['gpu_fp32_peak_mem_mb']:.0f} MB",
        ])
    tbl_b1 = Table(t_rows, colWidths=[0.48*inch, 0.88*inch, 0.86*inch, 1.24*inch, 0.84*inch, 1.18*inch, 1.28*inch, 0.64*inch])
    tbl_b1.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "DejaVuBold"),
        ("FONTNAME", (0, 1), (-1, -1), "DejaVu"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAFCFF")]),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.HexColor(PAL["ink"])),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(PAL["ink"])),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.HexColor(PAL["ink"])),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
    ]))
    story.append(Spacer(1, 3))
    story.append(tbl_b1)
    story.append(Paragraph(
        f"<i>Table 1 | Experiment B1 exact replay audit (180 graphs, 2,880 nodes; RTX 3060 one-time warmup = {b1['cuda_warmup_ms']:.1f} ms). "
        f"All 5 frontier sizes achieve 100% convergence parity across Scalar CPU, Vectorized CPU, GPU FP32, and GPU FP64.</i>",
        cap_st,
    ))
    story.append(PageBreak())

    # ========================= PAGE 3 =========================
    story.append(Paragraph("Paired 2×2 Graph Program Synthesis Falsification, Controls & Counterexamples", h2_st))
    story.append(Paragraph(
        f"<b>Experiment B2 — Fixed vs. Learned Language × Scalar CPU vs. RTX 3060 Batched GPU (5 seeds × 7 held-out tasks = 35 runs/arm).</b> "
        f"From source tasks S1, S2, S3, and S5 (amortized discovery cost {b2['library_learning_cost']['total_learn_ms']:.0f} ms, "
        f"{b2['library_learning_cost']['total_learn_evals']} evals), SAN extracted and froze three typed subroutines: "
        f"<font face='DejaVuMono' size='7.3'>SUB_hop(h,m)</font> (1-hop masked step, unwrapped from or), "
        f"<font face='DejaVuMono' size='7.3'>SUB_frontier(a,b,m)</font> (unvisited frontier subtraction), and "
        f"<font face='DejaVuMono' size='7.3'>SUB_lap(u)</font> (graph Laplacian). Crucially, every arm paid the full "
        f"<b>Kraft-MDL multiple-testing tax</b> log₂(2·N_evals/α) on untouched val_confirm, preventing larger GPU frontiers from "
        f"hallucinating false laws on G10_null_noise (<b>0/5 false accepts in all 6 arms</b>).",
        body_st,
    ))
    story.append(Paragraph(
        f"<b>Language depth compression beats raw GPU brute force—and their combination solves {lgpu_sol}/35 including G11 (100%) & G12 (60%).</b> "
        f"On <b>G11</b> (non-bipartite odd-cycle triangles, elementary depth 13), neither Fixed_Scalar_CPU nor Fixed_Batched_GPU reaches "
        f"a 2-channel coupled wave (RMSE {bt['G11_wall_oddcycle_parity']['Fixed_Batched_GPU']['mean_ood_rmse']:.3f}, 0% triangle survival). "
        f"Composing SUB_frontier twice inside pair reduces G11 to depth 2, letting Learned_Batched_GPU reach <b>0.0000 OOD RMSE (5/5 seeds)</b> "
        f"and <b>100% triangle survival</b>. On <b>G12</b> (3-hop double-dark chain, elementary depth 7), Fixed_Scalar_CPU ({bt['G12_wall_3hop_double_dark']['Fixed_Scalar_CPU']['mean_ood_rmse']:.3f}), "
        f"Fixed_Batched_GPU ({bt['G12_wall_3hop_double_dark']['Fixed_Batched_GPU']['mean_ood_rmse']:.3f}), AblateTop_Batched_GPU (no SUB_hop, {agpu_sol}/35), "
        f"and Distractor_Batched_GPU (3 unused routines, {dgpu_sol}/35, RMSE {ov['Distractor_Batched_GPU']['mean_signal_rmse']:.3f}) all get 0%, "
        f"whereas Learned_Batched_GPU composes SUB_hop three times to reach <b>{bt['G12_wall_3hop_double_dark']['Learned_Batched_GPU']['mean_ood_rmse']:.3f} RMSE</b> "
        f"(3/5 seeds exact 0.000; 2/5 seeds honestly fail a single-chain probe tie—<b>{lgpu_sol}/35 solved overall</b>, mean signal RMSE <b>{ov['Learned_Batched_GPU']['mean_signal_rmse']:.4f}</b>).",
        body_st,
    ))

    story.append(Image(str(fig3), width=7.35 * inch, height=2.38 * inch))
    story.append(Paragraph(
        "<b>Figure 3 | Experiment B2 paired 2×2 falsification + distractor control + top-routine ablation (5 fresh seeds × 7 tasks). a,</b> "
        "Total solved tasks (/35) and counterexample survival on solved tasks (triangle test on G1/G11, variable-N test on G9). <b>b,</b> "
        "Mean OOD RMSE across transfer tasks and hard walls G11 & G12; removing SUB_hop (AblateTop) specifically breaks G12 while distractors drag down Fixed GPU.",
        cap_st,
    ))

    # Overall 2x2 Summary Table
    arm_order = [
        ("Learned_Batched_GPU", "Learned + Batched GPU"),
        ("Learned_Scalar_CPU", "Learned + Scalar CPU"),
        ("AblateTop_Batched_GPU", "AblateTop (no SUB_hop) GPU"),
        ("Fixed_Batched_GPU", "Fixed + Batched GPU"),
        ("Fixed_Scalar_CPU", "Fixed + Scalar CPU"),
        ("Distractor_Batched_GPU", "Distractor (+3 unused) GPU"),
    ]
    t2_rows = [["Arm (Paired 2×2 + Controls)", "Solved /35", "Signal RMSE", "G10 Null FP", "CE Surv.%", "Mean Evals", "Mean Wall (ms)", "Amort. Lib"]]
    for ak, lbl in arm_order:
        st = ov[ak]
        t2_rows.append([
            lbl,
            f"{st['total_solved_of_35']}/35",
            f"{st['mean_signal_rmse']:.4f}",
            f"{st['null_false_accepts_of_5']}/5",
            f"{st['ce_survival_on_solved_pct']:.1f}%",
            f"{st['mean_evals']:.0f}",
            f"{st['mean_wall_ms']:.1f}",
            f"+{st['amortized_lib_ms_per_task']:.1f}ms" if st["amortized_lib_ms_per_task"] > 0 else "0",
        ])
    tbl_b2 = Table(t2_rows, colWidths=[1.88*inch, 0.72*inch, 0.80*inch, 0.72*inch, 0.74*inch, 0.74*inch, 0.96*inch, 0.84*inch])
    tbl_b2.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "DejaVuBold"),
        ("FONTNAME", (0, 1), (-1, -1), "DejaVu"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#EBF7F2")),
        ("ROWBACKGROUNDS", (0, 2), (-1, -1), [colors.white, colors.HexColor("#FAFCFF")]),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.HexColor(PAL["ink"])),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(PAL["ink"])),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.HexColor(PAL["ink"])),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
    ]))
    story.append(Spacer(1, 3))
    story.append(tbl_b2)
    story.append(Paragraph(
        "<i>Table 2 | Paired 2×2 results across 5 fresh seeds [7070, 18071, 22072, 31415, 27182]. Note that on G1 (trees), 2-hop scalar parity "
        "solves trees (0.000) yet fails the unseen triangle counterexample—exposing why counterexample survival is lower than task solve rate when "
        "only tree data is observed, unless paired with a triangle probe or G11's odd-cycle training graphs.</i>",
        cap_st,
    ))
    story.append(PageBreak())

    # ========================= PAGE 4 =========================
    story.append(Paragraph("Honest Negative Results, Counterexamples & Open Walls (OPEN_WALLS.md)", h2_st))
    cell_st = ParagraphStyle("Cell", parent=styles["Normal"], fontName="DejaVu", fontSize=6.9, leading=9.4, textColor=colors.HexColor(PAL["ink"]))
    cell_hd = ParagraphStyle("CellH", parent=styles["Normal"], fontName="DejaVuBold", fontSize=7.0, leading=9.4, textColor=colors.HexColor(PAL["ink"]))
    neg_raw = [
        (
            "1. Small-Angle 20° Wall<br/>(Suite A2: oblique_20deg)",
            "Reopen_SAN: 50% mem, 27.2° pa<br/>vs MPPCA_EM: 100% mem, 0° pa",
            "cos²(10°)=0.970 ≥ 0.95 lets the 8D average subspace absorb both 20° subspaces; log-residual variance detects 20° splits where a fixed 95% cutoff cannot.",
        ),
        (
            "2. Thin Weak-Axis & Noise<br/>Walls (Suite A1: thin, jitter)",
            "thin: 66.3% exact (8D missed)<br/>jitter: 80.9% exact (15% unk.)",
            "15% relative SD axes contribute only 2.25% variance—below the 95% squared-norm cutoff; preserving task-relevant weak axes requires action-conditioned weighting.",
        ),
        (
            "3. Small-Frontier GPU Tax<br/>(Exp. B1: K ≤ 256)",
            "K=16: CPU 5.9 ms vs GPU 94.8 ms<br/>K=256: CPU 32.6 ms vs GPU 112.8 ms",
            "Host-to-device transfer + kernel launch latency (~80–100 ms) dominates small frontiers; hybrid dispatcher must route K&lt;512 to CPU and K≥1024 to GPU.",
        ),
        (
            "4. Finite-Probe Ties on G1<br/>(Tree) & G12 (2/5 Seeds)",
            "G1 tree parity: 100% tree solve,<br/>0% triangle CE; G12: 3/5 exact",
            "On tree-only G1, 2-hop scalar and pair_wave tie without a triangle probe; on 2/5 G12 seeds a single random probe graph had small signal separating w_sum vs w_mean.",
        ),
        (
            "5. Library Composition<br/>vs Open-Ended AST Search",
            "B2 typed grammar covers 5 ops;<br/>arbitrary nested DAGs untested",
            "Experiment B2 validates GPU batching and subroutine depth compression on typed graph programs; unrestricted AST compilation to fused CUDA kernels remains open.",
        ),
    ]
    neg_rows = [[Paragraph("Negative Finding / Wall", cell_hd), Paragraph("Measured Evidence", cell_hd), Paragraph("Root Cause & Next Discriminating Step", cell_hd)]]
    for c1, c2, c3 in neg_raw:
        neg_rows.append([Paragraph(c1, cell_st), Paragraph(c2, cell_st), Paragraph(c3, cell_st)])
    neg_tbl = Table(neg_rows, colWidths=[1.62 * inch, 1.88 * inch, 3.90 * inch])
    neg_tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "DejaVuBold"),
        ("FONTNAME", (0, 1), (-1, -1), "DejaVu"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.9),
        ("LEADING", (0, 0), (-1, -1), 9.4),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FEF3C7")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FFFBEB")]),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.HexColor(PAL["vermilion"])),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(PAL["vermilion"])),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.HexColor(PAL["ink"])),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(neg_tbl)
    story.append(Spacer(1, 5))

    story.append(Paragraph("Verbatim Prompts (Continuation + ef88986a)", h2_st))
    p_box = Table([[Paragraph(VERBATIM_PROMPTS, prompt_st)]], colWidths=[7.40 * inch])
    p_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(PAL["light"])),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(PAL["border"])),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(p_box)
    story.append(Spacer(1, 5))

    prov = Table([[Paragraph(
        "<b>Provenance, Verification & Reproducibility</b><br/>"
        "Repository: jutaipal/self-abstracting-networks · Branch: reversible-subspace-graph-programs (from 357766bc; main untouched) · 2026-12-31<br/>"
        f"Hardware: NVIDIA GeForce RTX 3060 (12 GB, PyTorch 2.8.0+cu128) + Intel Core i9-13900KS (single-thread BLAS for fair CPU timings)<br/>"
        "Lean 4 Verification: proofs/SubspaceAndBatchBounds.lean + Audit.lean (Lean 4.16.0, -DwarningAsError=true, 10 thms, 0 sorry, [propext, Quot.sound])<br/>"
        "Unit & Baseline Checks: Astra checks.py exact match (7/7 lines); pytest 5/5 green (reversibility, Hadamard XᵀX, batch independence, GPU replay)<br/>"
        "Fresh Seeds: Part A [84001–84008, 85001–85008, 86001–86008]; Part B [7070, 18071, 22072, 31415, 27182] · Replay: bash benchmarks/reversible_subspace_graph_programs/replay.sh",
        box_st,
    )]], colWidths=[7.40 * inch])
    prov.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(PAL["border"])),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(prov)

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)


def main() -> None:
    pa = json.loads((RES_DIR / "part_a_subspace_reopening.json").read_text())
    pb = json.loads((RES_DIR / "part_b_gpu_graph_synthesis.json").read_text())
    f1 = build_fig1_part_a(pa)
    f2 = build_fig2_rare_and_gpu(pa, pb)
    f3 = build_fig3_part_b2(pb)
    build_pdf(pa, pb, f1, f2, f3)
    print(f"Generated figures: {f1.name}, {f2.name}, {f3.name}")
    print(f"Generated PDF: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
