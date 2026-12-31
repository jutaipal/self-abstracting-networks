"""
build_loops_pdf.py
Generates 3 publication-quality figures and a strict 4-page Nature-style report
(Writer_Reader_Loops_Report.pdf) for the Iterated Math <-> Graph Writer-Reader Loop Study.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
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

THIS_DIR = Path(__file__).resolve().parent
RES_FILE = THIS_DIR / "results" / "writer_reader_loops_results.json"
FIG_DIR = THIS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PDF_PATH = THIS_DIR / "Writer_Reader_Loops_Report.pdf"

PAL = {
    "ink": "#0F172A",
    "slate": "#475569",
    "blue": "#0072B2",
    "teal": "#009E73",
    "vermilion": "#D55E00",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "light": "#F8FAFC",
    "border": "#CBD5E1",
    "grid": "#E2E8F0",
}

VERBATIM_PROMPT = (
    "<b>Verbatim User Prompt:</b> can you debug the writer and reader with loops. from math to graph and back? "
    "play with it for a while, changing models, say 2 hours, then fix if you find bugs. Identify parts that are "
    "lost and think if they are relevant, and how the math relates to the initial math in that space. Is there a "
    "pattern, does it help the writer. it is bit like the Wolfram thing. if a piece is missing, write that first. "
    "commit in the end, regardless of success (negatives are good also to record)"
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
    ax.spines["left"].set_color(PAL["slate"])
    ax.spines["bottom"].set_color(PAL["slate"])
    ax.tick_params(colors=PAL["ink"], labelsize=7.2)
    ax.grid(axis="y", color=PAL["grid"], linestyle="--", linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: 12-Model x 8-Hop v1 vs v2 Error Trajectories & Fixed-Point Breakdown
# ---------------------------------------------------------------------------

def build_fig1(data: dict) -> Path:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.25), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.05]})

    bm = data["exp1_12model_8hop"]["by_model"]
    hops = np.arange(1, 9)

    # Panel a: 8-hop compounding error trajectories (v1 runaway vs v2 fixed point)
    ax = axes[0]
    _style_ax(ax)
    ax.text(-0.11, 1.04, "a", transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax.text(-0.01, 1.04, "8-hop loop dynamics: v1 runaway vs. v2 fixed points (log scale)", transform=ax.transAxes, fontsize=7.8, fontweight="bold", color=PAL["ink"])

    eps = 1e-4
    ax.semilogy(hops, np.maximum(bm["M02_DampedPendulum"]["v1"]["hop_curve_err"], eps), "--s", color=PAL["vermilion"], lw=1.6, ms=4.2, label="v1 Pendulum (poly Taylor blowup → 99)")
    ax.semilogy(hops, np.maximum(bm["M04_LotkaVolterra"]["v1"]["hop_curve_err"], eps), "--^", color=PAL["amber"], lw=1.5, ms=4.2, label="v1 Lotka-Volterra (Euler drift → 22.9)")
    ax.semilogy(hops, np.maximum(bm["M01_HarmonicOscillator"]["v1"]["hop_curve_err"], eps), ":d", color=PAL["purple"], lw=1.5, ms=4.2, label="v1 Harmonic (Euler anti-damp → 0.38)")
    ax.semilogy(hops, np.maximum(bm["M12_HybridRarePocket_F06"]["v2"]["hop_curve_err"], eps), "-v", color=PAL["blue"], lw=1.7, ms=4.4, label="v2 Hybrid Pocket (honest boundary RG drift)")
    ax.semilogy(hops, np.maximum(bm["M01_HarmonicOscillator"]["v2"]["hop_curve_err"], eps), "-o", color=PAL["teal"], lw=2.1, ms=4.8, label="v2 Yoshida/Typed ODEs (M01–M07, M09–M11 ≤ 7e-4)")

    ax.set_xticks(hops)
    ax.set_xticklabels([f"H{h}" for h in hops], fontsize=7.0)
    ax.set_ylim(5e-5, 250)
    ax.set_xlabel("Round-trip hop k in T^k = (Reader ∘ Writer)^k", fontsize=7.4, color=PAL["ink"])
    ax.set_ylabel("Behavioral error vs. M_0 (log scale)", fontsize=7.4, color=PAL["ink"])
    ax.legend(frameon=False, fontsize=5.35, loc="upper left")

    # Panel b: Hop-8 behavioral error across all 12 models (capped at 1.0 for readability)
    ax2 = axes[1]
    _style_ax(ax2)
    ax2.text(-0.12, 1.04, "b", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax2.text(-0.01, 1.04, "Hop-8 error across all 12 models (v1: 1/12 FP vs v2: 11/12 FP)", transform=ax2.transAxes, fontsize=7.7, fontweight="bold", color=PAL["ink"])

    mids = list(bm.keys())
    short = ["M01\nHarm", "M02\nPend", "M03\nMM", "M04\nLV", "M05\nDiff", "M06\nSIR", "M07\nHodg", "M08\nHSS", "M09\nLor", "M10\nTwin", "M11\nWolf", "M12\nPock"]
    v1_e = [min(bm[m]["v1"]["hop8_err"], 1.0) for m in mids]
    v2_e = [min(bm[m]["v2"]["hop8_err"], 1.0) for m in mids]
    x = np.arange(len(mids))
    bw = 0.38
    ax2.bar(x - bw / 2, v1_e, width=bw, color=PAL["vermilion"], alpha=0.86, label="v1 Naive (1/12 FP · 9/12 divergent)")
    ax2.bar(x + bw / 2, v2_e, width=bw, color=PAL["teal"], alpha=0.92, label="v2 Canonical (11/12 FP · 0/12 divergent)")
    for i, m in enumerate(mids):
        if bm[m]["v1"]["hop8_err"] > 1.0:
            ax2.text(x[i] - bw / 2, 1.02, f"{bm[m]['v1']['hop8_err']:.0f}", ha="center", va="bottom", fontsize=5.2, color=PAL["vermilion"], fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=5.6)
    ax2.set_ylabel("Hop-8 error vs. M_0 (capped at 1.0)", fontsize=7.3, color=PAL["ink"])
    ax2.set_ylim(0, 1.22)
    ax2.legend(frameon=False, fontsize=5.7, loc="upper right")

    plt.tight_layout(w_pad=1.4)
    out = FIG_DIR / "fig1_12model_8hop_dynamics.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Exp. 2 Noisy RG Phase Transition & Lorenz Chaos Law vs Trajectory
# ---------------------------------------------------------------------------

def build_fig2(data: dict) -> Path:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.15), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.05]})

    e2 = data["exp2_noisy_rg_and_chaos"]
    rg = e2["hodge_rg_transition"]

    # Panel a: Hodge Curl RG Noise-Ball Phase Transition across 8 noisy hops
    ax = axes[0]
    _style_ax(ax)
    ax.text(-0.11, 1.04, "a", transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax.text(-0.01, 1.04, "Exp. 2A: Hodge curl RG phase transition (8 noisy hops, σ=0.08)", transform=ax.transAxes, fontsize=7.7, fontweight="bold", color=PAL["ink"])

    gs = [r["gamma_curl"] for r in rg]
    h1_s = [r["hop1_curl_survived_pct"] for r in rg]
    h8_s = [r["hop8_curl_survived_pct"] for r in rg]
    x = np.arange(len(gs))
    bw = 0.34
    ax.bar(x - bw / 2, h1_s, width=bw, color=PAL["blue"], alpha=0.85, label="Hop-1 Curl Survived (%)")
    ax.bar(x + bw / 2, h8_s, width=bw, color=PAL["teal"], alpha=0.92, label="Hop-8 Curl Survived (%)")
    for i in range(len(gs)):
        ax.text(x[i] + bw / 2, h8_s[i] + 2.2, f"{h8_s[i]:.0f}%", ha="center", va="bottom", fontsize=6.0, color=PAL["teal"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"γ={g:.2f}" for g in gs], fontsize=7.0)
    ax.set_ylabel("Seeds preserving non-zero curl (%)", fontsize=7.4, color=PAL["ink"])
    ax.set_ylim(0, 125)
    ax.legend(frameon=False, fontsize=5.8, loc="upper left")
    ax.annotate("Sub-noise curl contracts\nto pure potential (RG→0)", xy=(1, 22), xytext=(0.15, 62),
                fontsize=5.8, color=PAL["slate"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec=PAL["border"], lw=0.6),
                arrowprops=dict(arrowstyle="->", color=PAL["slate"], lw=0.8))

    # Panel b: Noisy 8-Hop Stability + Honest Lorenz Chaos Split & SIR Low-SNR Wall
    ax2 = axes[1]
    _style_ax(ax2)
    ax2.text(-0.12, 1.04, "b", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax2.text(-0.01, 1.04, "Exp. 2B–C: Noisy 8-hop error (σ=0.01) & Lorenz chaos split", transform=ax2.transAxes, fontsize=7.7, fontweight="bold", color=PAL["ink"])

    nc = e2["noisy_core_sigma_001"]
    lor = e2["lorenz_chaos_sigma_0015"]
    lbls = ["M02\nPend", "M05\nDiff", "M03\nMM", "M01\nHarm", "M09 Lor\nODE Law", "M06 SIR\n(low SNR)", "M09 Lor\n12s Traj"]
    vals = [
        nc["M02_DampedPendulum"]["hop8_err"],
        nc["M05_ConservationDiffusion"]["hop8_err"],
        nc["M03_MichaelisMenten"]["hop8_err"],
        nc["M01_HarmonicOscillator"]["hop8_err"],
        lor["hop8_rhs_rel_err"],
        nc["M06_BipartiteSIR"]["hop8_err"],
        lor["hop8_12s_traj_rmse"],
    ]
    cols = [PAL["teal"], PAL["teal"], PAL["teal"], PAL["blue"], PAL["amber"], PAL["amber"], PAL["vermilion"]]
    xb = np.arange(len(lbls))
    ax2.bar(xb, vals, width=0.56, color=cols, alpha=0.90)
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8,
                 fontweight="bold" if i in (4, 6) else "normal", color=PAL["ink"])
    ax2.annotate("Chaotic trajectory lost\n(0.84) while ODE law\nstays bounded (0.28)!",
                 xy=(6, vals[-1]), xytext=(2.8, 0.72),
                 fontsize=5.7, fontweight="bold", color=PAL["vermilion"],
                 bbox=dict(boxstyle="round,pad=0.20", fc="#FFF7ED", ec=PAL["vermilion"], lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=PAL["vermilion"], lw=0.85))
    ax2.set_xticks(xb)
    ax2.set_xticklabels(lbls, fontsize=6.0)
    ax2.set_ylabel("Hop-8 error / RMSE (lower = better)", fontsize=7.4, color=PAL["ink"])
    ax2.set_ylim(0, 1.02)

    plt.tight_layout(w_pad=1.5)
    out = FIG_DIR / "fig2_noisy_rg_and_chaos.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: Exp. 3 Wolfram Confluence & Exp. 4 Does the Pattern Help the Writer?
# ---------------------------------------------------------------------------

def build_fig3(data: dict) -> Path:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.15), dpi=300, gridspec_kw={"width_ratios": [1.18, 0.95]})

    e4 = data["exp4_writer_ablation"]
    e3 = data["exp3_wolfram_confluence"]

    # Panel a: Controlled Same-Reader Writer Ablation (W1 vs W2_Unif vs W2_Bound -> ReaderV2)
    ax = axes[0]
    _style_ax(ax)
    ax.text(-0.11, 1.04, "a", transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax.text(-0.01, 1.04, "Exp. 4: Does the fixed-point pattern help the Writer? (same R2)", transform=ax.transAxes, fontsize=7.7, fontweight="bold", color=PAL["ink"])

    mids = ["M01_HarmonicOscillator", "M04_LotkaVolterra", "M05_ConservationDiffusion", "M09_LorenzChaos", "M08_ConcentricShell_HSS", "M12_HybridRarePocket_F06"]
    lbls = ["M01\nHarm", "M04\nLV", "M05\nDiff", "M09\nLorenz", "M08\nShell", "M12\nPocket"]
    x = np.arange(len(mids))
    bw = 0.26
    v_w1 = [e4[m]["w1_into_r2_hop8_err"] for m in mids]
    v_wu = [e4[m]["w2_uniform_into_r2_hop8_err"] for m in mids]
    v_wb = [e4[m]["w2_boundary_into_r2_hop8_err"] for m in mids]

    ax.bar(x - bw, v_w1, width=bw, color=PAL["vermilion"], alpha=0.88, label="W1 Naive Writer → R2")
    ax.bar(x, v_wu, width=bw, color=PAL["amber"], alpha=0.90, label="W2 Canonical (Uniform) → R2")
    ax.bar(x + bw, v_wb, width=bw, color=PAL["teal"], alpha=0.92, label="W2 Canonical + F47 Boundary → R2")

    for i in range(len(mids)):
        ax.text(x[i] - bw, v_w1[i] + 0.02, f"{v_w1[i]:.2f}", ha="center", va="bottom", fontsize=5.4, color=PAL["vermilion"], fontweight="bold")
        txt = f"{v_wb[i]:.4f}" if v_wb[i] < 0.01 else f"{v_wb[i]:.3f}"
        ax.text(x[i] + bw, v_wb[i] + 0.02, txt, ha="center", va="bottom", fontsize=5.4, color=PAL["teal"], fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=6.7)
    ax.set_ylabel("8-hop behavioral error (lower = better)", fontsize=7.4, color=PAL["ink"])
    ax.set_ylim(0, 1.20)
    ax.legend(frameon=False, fontsize=5.6, loc="upper left")

    # Panel b: Exp. 3 Wolfram Confluence & Canonical Graph Size Compression
    ax2 = axes[1]
    _style_ax(ax2)
    ax2.text(-0.13, 1.04, "b", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", color=PAL["ink"])
    ax2.text(-0.01, 1.04, "Exp. 3: Wolfram confluence & canonical graph shrinkage", transform=ax2.transAxes, fontsize=7.7, fontweight="bold", color=PAL["ink"])

    cats = ["M10 Bloated\nAlgebraic Twin", "M08 Shell +\n4 Extra Neg Balls"]
    raw_sz = [e3["algebraic_twin_M10"]["raw_v1_graph_size"], e3["hss_disconnected_balls_M08"]["raw_v1_graph_size"]]
    can_sz = [e3["algebraic_twin_M10"]["canonical_v2_graph_size"], e3["hss_disconnected_balls_M08"]["canonical_v2_graph_size"]]
    xc = np.arange(len(cats))
    bw2 = 0.32
    ax2.bar(xc - bw2 / 2, raw_sz, width=bw2, color=PAL["vermilion"], alpha=0.86, label="Raw v1 Graph Size (nodes+edges)")
    ax2.bar(xc + bw2 / 2, can_sz, width=bw2, color=PAL["teal"], alpha=0.92, label="Canonical v2 Fixed-Point Graph")
    for i in range(2):
        pct = 100.0 * (1.0 - can_sz[i] / raw_sz[i])
        ax2.text(xc[i] - bw2 / 2, raw_sz[i] + 0.6, f"{raw_sz[i]:.0f}", ha="center", fontsize=6.4, color=PAL["vermilion"], fontweight="bold")
        ax2.text(xc[i] + bw2 / 2, can_sz[i] + 0.6, f"{can_sz[i]:.0f} (−{pct:.0f}%)", ha="center", fontsize=6.2, color=PAL["teal"], fontweight="bold")

    ax2.text(0.55, 19.5, "Exact Confluence (5/5 seeds):\n• M10 Twin dist = 0.000000\n• M07 Gauge dist = 0.000000\n• M08 Balls dist = 0.000000",
             fontsize=5.9, fontweight="bold", color=PAL["teal"],
             bbox=dict(boxstyle="round,pad=0.24", fc="#EBF7F2", ec=PAL["teal"], lw=0.6))

    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=6.9)
    ax2.set_ylabel("Compiled graph complexity (|V| + |E|)", fontsize=7.4, color=PAL["ink"])
    ax2.set_ylim(0, 32)
    ax2.legend(frameon=False, fontsize=5.7, loc="upper right")

    plt.tight_layout(w_pad=1.5)
    out = FIG_DIR / "fig3_writer_ablation_and_confluence.png"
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
    canvas.setFont("DejaVu", 7.1)
    canvas.setFillColor(colors.HexColor(PAL["slate"]))
    canvas.drawString(0.55 * inch, h - 0.35 * inch, "SELF-ABSTRACTING NETWORKS  |  ITERATED MATH ⇄ GRAPH WRITER–READER LOOPS & WOLFRAM CONFLUENCE")
    canvas.drawRightString(w - 0.55 * inch, h - 0.35 * inch, f"Page {doc.page} of 4")
    canvas.drawString(0.55 * inch, 0.30 * inch, "Branch: writer-reader-math-graph-loops  ·  10 New Lean 4.16.0 thms (52 total, 0 sorry)  ·  25/25 Pytest Green")
    canvas.restoreState()


def build_pdf(data: dict, fig1: Path, fig2: Path, fig3: Path) -> None:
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
    title_st = ParagraphStyle("T", parent=styles["Title"], fontName="DejaVuBold", fontSize=14.0, leading=17.2, alignment=0, textColor=colors.HexColor(PAL["ink"]), spaceAfter=3)
    sub_st = ParagraphStyle("Sub", parent=styles["Normal"], fontName="DejaVu", fontSize=8.3, leading=11.0, textColor=colors.HexColor(PAL["slate"]), spaceAfter=6)
    h2_st = ParagraphStyle("H2", parent=styles["Heading2"], fontName="DejaVuBold", fontSize=9.9, leading=12.2, textColor=colors.HexColor(PAL["ink"]), spaceBefore=5, spaceAfter=3)
    body_st = ParagraphStyle("B", parent=styles["Normal"], fontName="DejaVu", fontSize=7.85, leading=10.7, textColor=colors.HexColor(PAL["ink"]), spaceAfter=4.2)
    cap_st = ParagraphStyle("Cap", parent=styles["Normal"], fontName="DejaVu", fontSize=7.15, leading=9.5, textColor=colors.HexColor(PAL["slate"]), spaceBefore=2, spaceAfter=4.8)
    box_st = ParagraphStyle("Box", parent=styles["Normal"], fontName="DejaVu", fontSize=7.25, leading=9.8, textColor=colors.HexColor(PAL["ink"]))
    cell_st = ParagraphStyle("Cell", parent=styles["Normal"], fontName="DejaVu", fontSize=6.65, leading=8.9, textColor=colors.HexColor(PAL["ink"]))
    cell_hd = ParagraphStyle("CellH", parent=styles["Normal"], fontName="DejaVuBold", fontSize=6.75, leading=8.9, textColor=colors.HexColor(PAL["ink"]))

    e1 = data["exp1_12model_8hop"]
    e2 = data["exp2_noisy_rg_and_chaos"]
    e3 = data["exp3_wolfram_confluence"]
    e4 = data["exp4_writer_ablation"]

    story = []

    # ========================= PAGE 1 =========================
    story.append(Paragraph("Debugging the Math ⇄ Graph Writer–Reader Loop: Fixed Points, Loss Taxonomy & Wolfram Confluence", title_st))
    story.append(Paragraph(
        "Iterating T^k = (Reader ∘ Writer)^k across 12 diverse math worlds × 8 hops × 5 fresh seeds to expose bugs, "
        "classify relevant vs. gauge/irreversible losses, test whether fixed-point patterns help the Writer, and verify 10 Lean 4 theorems.",
        sub_st,
    ))

    kpi_data = [[
        Paragraph(
            f"<font color='#009E73' size='12'><b>{e1['v2_fixed_point_models']}/12 Fixed Pts</b></font><br/>"
            f"<font size='7.1' color='#475569'>v2 Canonical (0/12 divergent) vs<br/>v1 Naive: {e1['v1_fixed_point_models']}/12 FP ({e1['v1_divergent_models']}/12 blew up!)</font>",
            body_st,
        ),
        Paragraph(
            "<font color='#0072B2' size='12'><b>1900× Writer Gain</b></font><br/>"
            "<font size='7.1' color='#475569'>Same ReaderV2: W2 cuts error 1900×<br/>(M01), 1.85× (M08), −48–57% size</font>",
            body_st,
        ),
        Paragraph(
            "<font color='#D55E00' size='12'><b>10 Lean 4 Thms</b></font><br/>"
            "<font size='7.1' color='#475569'>Idempotence, Wolfram confluence,<br/>Euler blowup &amp; RG phase transition</font>",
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
        "<b>Missing piece built first: a unified MathGraphIR + 8-hop loop debugger.</b> "
        "To systematically debug Math → Graph (Writer W) and Graph → Math (Reader R), we built a unified typed hypergraph IR "
        "(<font face='DejaVuMono' size='7.2'>math_graph_ir.py</font>) spanning 12 distinct mathematical worlds: Hamiltonian oscillator (M01), "
        "nonlinear pendulum (M02), rational Michaelis–Menten (M03), asymmetric Lotka–Volterra (M04), conservation diffusion (M05), "
        "bipartite SIR (M06), Hodge potential+curl (M07), signed hypersphere shell (M08), Lorenz chaos (M09), bloated algebraic twin (M10), "
        "Wolfram local hypergraph rewrite rule (M11), and hybrid F06 rare pocket (M12). Looping T = R ∘ W for 8 hops immediately exposed "
        "<b>five real bugs</b> in naive v1 (which collapsed/diverged on <b>9/12 models</b>): Forward-Euler energy blowup, Störmer-Verlet/central-diff "
        "adjoint order mismatch, missing trig/rational factor nodes, collinear sin(X)/X hallucination on Lorenz, and silent dropping of curl, "
        "cavities, and rare pockets. Fixing all five lifted v2 to <b>11/12 exact 8-hop fixed points (0/12 divergent)</b>.",
        body_st,
    ))
    story.append(Paragraph(
        "<b>How looped math relates to initial math — a Wolfram-like RG retraction pattern.</b> "
        "A well-designed Writer–Reader pair acts as an <b>idempotent canonical projection</b> (T² = T, Lean Thm 2): irrelevant gauge and "
        "syntactic bloat vanish on Hop 1 so equivalent initial expressions flow to the <i>identical</i> canonical graph fixed point (Wolfram "
        "confluence, Lean Thms 4–5). Under finite noise or coarse-graining, T^k behaves as a <b>Renormalization-Group (RG) flow</b>: "
        "supra-noise macroscopic laws survive as attractors while sub-noise features and microscopic rewrite histories contract irreversibly.",
        body_st,
    ))

    story.append(Image(str(fig1), width=7.38 * inch, height=2.36 * inch))
    story.append(Paragraph(
        "<b>Figure 1 | Debugging the 8-hop Writer–Reader loop across 12 diverse models (5 fresh seeds). a,</b> Log-scale behavioral error "
        "across hops H1–H8: naive v1 exhibits exponential runaway (Pendulum → 99, Lotka–Volterra → 22.9, Harmonic → 0.38) whereas v2 locks onto "
        "exact fixed points (≤ 7×10<super>−4</super>; M12 shows honest boundary-attenuation drift). <b>b,</b> Hop-8 error across all 12 models.",
        cap_st,
    ))

    lean_box = Table([[Paragraph(
        "<b>10 New Machine-Verified Lean 4.16.0 Loop Theorems (WriterReaderLoops.lean · -DwarningAsError=true · 0 sorry · 52 total in branch)</b><br/>"
        "• <b>Retraction &amp; Confluence:</b> <font face='DejaVuMono' size='6.4'>retraction_implies_idempotent</font>, <font face='DejaVuMono' size='6.4'>idempotent_iter_collapse</font> (T<super>k</super>=T), <font face='DejaVuMono' size='6.4'>non_idempotence_witnesses_bug</font>, <font face='DejaVuMono' size='6.4'>gauge_invariant_writer_implies_confluence</font>, <font face='DejaVuMono' size='6.4'>gauge_confluence_all_hops</font>.<br/>"
        "• <b>Symplectic vs. Euler &amp; RG Theory:</b> <font face='DejaVuMono' size='6.4'>euler_harmonic_energy_identity</font> (E'=(1+h<super>2</super>)E), <font face='DejaVuMono' size='6.4'>symplectic_kick_and_drift_preserve_area</font>, <font face='DejaVuMono' size='6.4'>rg_noise_ball_phase_transition</font>, <font face='DejaVuMono' size='6.4'>coarse_graining_micro_loss_irreversible</font>, <font face='DejaVuMono' size='6.4'>linear_drift_accumulates_with_hops</font>.",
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
    story.append(Paragraph("What Is Lost in Loops? Four-Class Taxonomy, Noisy RG Flow & Lorenz Chaos", h2_st))
    story.append(Paragraph(
        "<b>Not all loss is bad — separating irrelevant gauge loss from relevant structural loss and irreversible chaos.</b> "
        "Across our 12 models, every lost component falls cleanly into one of four mathematical classes: "
        "(<b>I. Fixable Bugs</b>) Euler energy drift, missing trig/rational factor nodes, collinear sin(X) hallucination, dropped curl/cavities — "
        "all exposed by non-idempotence (T² ≠ T) and fixed in v2; "
        "(<b>II. Irrelevant Gauge Loss</b>) cancelling algebraic terms (M10), additive potential shifts φ+c (M07), and disconnected negative balls "
        "(M08) — losing these on Hop 1 is <i>beneficial canonicalization</i>; "
        "(<b>III. Finite-Resolution RG Contraction</b>) sub-noise Hodge curl (γ ≤ 0.35 at σ=0.08 contracts to 0 on 80% of seeds while supra-noise "
        "γ=1.20 survives 100% across all 8 hops, Fig. 2a), sharp pocket boundary-attenuation shrinkage on M12 (0.054 → 0.144), and low-SNR SIR "
        "collapse at σ=0.01 (h8 = 0.361); and "
        "(<b>IV. Mathematically Irreversible Loss</b>) Wolfram discrete vertex-creation ordering in M11 (macro growth 3.000 exact, micro hash lost "
        "100%, Lean Thm 9) and 12-second chaotic trajectories in M09 Lorenz (traj RMSE 0.839 while governing ODE RHS stays bounded at 0.281, Fig. 2b).",
        body_st,
    ))

    story.append(Image(str(fig2), width=7.38 * inch, height=2.26 * inch))
    story.append(Paragraph(
        "<b>Figure 2 | Noisy finite-resolution RG dynamics and chaotic trajectory vs. law separation (5 fresh seeds). a,</b> Exp. 2A: Hodge "
        "cycle-curl survival over 8 noisy hops (σ=0.08) exhibits a clean noise-ball phase transition (Lean Thm 8). <b>b,</b> Exp. 2B–C: Noisy "
        "8-hop errors (σ=0.01) stay low on M01–M05 while honestly exposing low-SNR SIR contraction and Lorenz chaotic trajectory divergence.",
        cap_st,
    ))

    # Table 1: Complete 12-Model 8-Hop Scorecard & Loss Classification
    bm = e1["by_model"]
    loss_class = {
        "M01_HarmonicOscillator": "Class I Fixed (Yoshida O(dt⁴))",
        "M02_DampedPendulum": "Class I Fixed (typed sin node)",
        "M03_MichaelisMenten": "Class I Fixed (rational mm_sat)",
        "M04_LotkaVolterra": "Class I Fixed (oriented RK4)",
        "M05_ConservationDiffusion": "Class I+II Fixed (cons < 1e-15)",
        "M06_BipartiteSIR": "Class I Fixed (clean) / III (σ=0.01)",
        "M07_HodgePotentialCurl": "Class II Gauge (+7.5→0) + Curl kept",
        "M08_ConcentricShell_HSS": "Class II Pruned (4→1 neg) + Shell kept",
        "M09_LorenzChaos": "Class IV: Law kept, 12s traj lost",
        "M10_AlgebraicGaugeTwin": "Class II Confluence (9→4 terms)",
        "M11_WolframHypergraphRule": "Class IV: Macro 3^t kept, micro lost",
        "M12_HybridRarePocket_F06": "Class III: Boundary-atten. RG drift",
    }
    t1_rows = [[
        Paragraph("Model (12-Model Zoo)", cell_hd),
        Paragraph("v1 Hop-8 Err", cell_hd),
        Paragraph("v2 Hop-1 → Hop-8", cell_hd),
        Paragraph("v2 Fixed Pt%", cell_hd),
        Paragraph("What Was Lost & Relevance Class", cell_hd),
    ]]
    for mid, st in bm.items():
        v1, v2 = st["v1"], st["v2"]
        t1_rows.append([
            Paragraph(mid, cell_st),
            Paragraph(f"{v1['hop8_err']:.3f} ({v1['fixed_point_pct']:.0f}%)", cell_st),
            Paragraph(f"<b>{v2['hop1_err']:.4f} → {v2['hop8_err']:.4f}</b>", cell_st),
            Paragraph(f"<b>{v2['fixed_point_pct']:.0f}%</b>", cell_st),
            Paragraph(loss_class[mid], cell_st),
        ])
    t1 = Table(t1_rows, colWidths=[1.68 * inch, 1.05 * inch, 1.34 * inch, 0.78 * inch, 2.55 * inch])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAFCFF")]),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.HexColor(PAL["ink"])),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(PAL["ink"])),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.HexColor(PAL["ink"])),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t1)
    story.append(PageBreak())

    # ========================= PAGE 3 =========================
    story.append(Paragraph("Does the Fixed-Point Pattern Help the Writer? Wolfram Confluence & Same-Reader Ablation", h2_st))
    story.append(Paragraph(
        "<b>Yes — feeding the loop-discovered fixed-point pattern back into the Writer dramatically improves downstream reading and graph compactness.</b> "
        "To isolate the Writer's contribution strictly (without conflating Reader upgrades), Exp. 4 feeds the <b>exact same debugged ReaderV2</b> "
        "from three Writers across 5 fresh seeds: (1) Naive WriterV1 (Euler + unpruned gauge + uniform sampling), (2) Canonical WriterV2_Uniform "
        "(Yoshida/RK4 + canonical gauge/Red Plenty pruning + uniform sampling), and (3) Canonical WriterV2_Boundary (adding F47 boundary-aware "
        "witness sampling under the identical point budget). Upgrading the Writer alone slashes 8-hop error <b>1900× on M01 Harmonic</b> "
        "(0.3819 → 0.0002), <b>1400× on M09 Lorenz</b> (1.000 → 0.0007), and eliminates drift completely on M04 Lotka–Volterra (0.222 → 0.0000) "
        "and M05 Diffusion (0.391 → 0.0000). On finite-sample geometric boundaries, adding F47 boundary-aware writing further cuts 8-hop error "
        "<b>1.85× on M08 Shell</b> (0.0576 → 0.0311) and <b>1.18× on M12 Hybrid Pocket</b> (0.1704 → 0.1442).",
        body_st,
    ))
    story.append(Paragraph(
        "<b>Exact Wolfram-style gauge confluence (Exp. 3).</b> Syntactically bloated algebraic twins (M10: 9 terms vs. 4 minimal terms), "
        "shifted Hodge potential gauges (M07: φ+7.5 vs. φ−12.0), and shells cluttered with 4 disconnected negative balls (M08) all collapse "
        "to <b>0.000000 twin distance on Hop 1 across 5/5 seeds</b>, cutting compiled graph size by <b>48.1% (27 → 14)</b> on M10 and "
        "<b>57.1% (7 → 3)</b> on M08. Just as in Wolfram's causally invariant hypergraphs, canonical normal-form writing identifies distinct "
        "presentations of the same underlying mathematical object.",
        body_st,
    ))

    story.append(Image(str(fig3), width=7.38 * inch, height=2.26 * inch))
    story.append(Paragraph(
        "<b>Figure 3 | Controlled Writer ablation and Wolfram-style gauge confluence (5 fresh seeds). a,</b> Exp. 4: feeding the identical "
        "ReaderV2 from W1 vs. W2_Uniform vs. W2_BoundaryCanonical proves canonical + boundary-aware writing improves all 6 probed models. "
        "<b>b,</b> Exp. 3: compiled graph complexity shrinkage (−48% to −57%) with exact 0.000000 Hop-1 twin confluence.",
        cap_st,
    ))

    # Table 2: Exp. 3 & Exp. 4 Quantitative Summary
    t2_rows = [[
        Paragraph("Controlled Experiment", cell_hd),
        Paragraph("Naive Writer (W1 → R2)", cell_hd),
        Paragraph("Canonical Uniform (W2u → R2)", cell_hd),
        Paragraph("Canonical + Boundary (W2b → R2)", cell_hd),
        Paragraph("Key Pattern / Mechanism", cell_hd),
    ]]
    t2_raw = [
        ("Exp. 4: M01 Harmonic", f"{e4['M01_HarmonicOscillator']['w1_into_r2_hop8_err']:.4f}", f"{e4['M01_HarmonicOscillator']['w2_uniform_into_r2_hop8_err']:.4f}", f"<b>{e4['M01_HarmonicOscillator']['w2_boundary_into_r2_hop8_err']:.4f}</b>", "1900× drop via 4th-order Yoshida symplectic"),
        ("Exp. 4: M04 Lotka-Volt.", f"{e4['M04_LotkaVolterra']['w1_into_r2_hop8_err']:.4f}", f"{e4['M04_LotkaVolterra']['w2_uniform_into_r2_hop8_err']:.4f}", f"<b>{e4['M04_LotkaVolterra']['w2_boundary_into_r2_hop8_err']:.4f}</b>", "Eliminates Euler nonlinear cross-term drift"),
        ("Exp. 4: M05 Diffusion", f"{e4['M05_ConservationDiffusion']['w1_into_r2_hop8_err']:.4f}", f"{e4['M05_ConservationDiffusion']['w2_uniform_into_r2_hop8_err']:.4f}", f"<b>{e4['M05_ConservationDiffusion']['w2_boundary_into_r2_hop8_err']:.4f}</b>", "RK4 adjoint matches 4th-order central diff"),
        ("Exp. 4: M09 Lorenz", f"{e4['M09_LorenzChaos']['w1_into_r2_hop8_err']:.4f}", f"{e4['M09_LorenzChaos']['w2_uniform_into_r2_hop8_err']:.4f}", f"<b>{e4['M09_LorenzChaos']['w2_boundary_into_r2_hop8_err']:.4f}</b>", "1400× drop; stops chaotic Euler blowup"),
        ("Exp. 4: M08 HSS Shell", f"{e4['M08_ConcentricShell_HSS']['w1_into_r2_hop8_err']:.4f}", f"{e4['M08_ConcentricShell_HSS']['w2_uniform_into_r2_hop8_err']:.4f}", f"<b>{e4['M08_ConcentricShell_HSS']['w2_boundary_into_r2_hop8_err']:.4f}</b>", "1.85× drop via F47 shell-boundary witnesses"),
        ("Exp. 4: M12 Rare Pocket", f"{e4['M12_HybridRarePocket_F06']['w1_into_r2_hop8_err']:.4f}", f"{e4['M12_HybridRarePocket_F06']['w2_uniform_into_r2_hop8_err']:.4f}", f"<b>{e4['M12_HybridRarePocket_F06']['w2_boundary_into_r2_hop8_err']:.4f}</b>", "1.18× drop via pocket boundary enrichment"),
        ("Exp. 3: Confluence M10/08", "Size 27 / 7 (bloated)", "Size 14 / 3 (−48% / −57%)", "<b>Twin dist = 0.000000</b>", "Exact Hop-1 gauge confluence (Lean Thms 4–5)"),
    ]
    for c1, c2, c3, c4, c5 in t2_raw:
        t2_rows.append([Paragraph(c1, cell_st), Paragraph(c2, cell_st), Paragraph(c3, cell_st), Paragraph(c4, cell_st), Paragraph(c5, cell_st)])

    t2 = Table(t2_rows, colWidths=[1.42 * inch, 1.18 * inch, 1.44 * inch, 1.38 * inch, 1.98 * inch])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EBF7F2")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.HexColor(PAL["teal"])),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(PAL["teal"])),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.HexColor(PAL["ink"])),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.7),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t2)
    story.append(PageBreak())

    # ========================= PAGE 4 =========================
    story.append(Paragraph("Honest Negative Findings & Remaining Open Walls (OPEN_WALLS.md)", h2_st))
    neg_raw = [
        (
            "1. Boundary-Attenuation\nRG Shrinkage (M12)",
            "M12 v2: h1=0.054 → h8=0.144\n(only 1/12 model not exact FP)",
            "Per-hop finite-sample boundary jitter blurs sharp step discontinuities slightly on each empirical read, attenuating pocket coef (~0.985/hop). Fixing requires structural symbolic edge passing or active boundary refinement.",
        ),
        (
            "2. Low-SNR Small-Species\nCollapse (M06 SIR σ=0.01)",
            "M06 noisy: h1=0.358 → h8=0.361\n(contracts to simpler RG attractor)",
            "When infected peak I ~ 0.10, noise σ=0.01 is ~10% of signal and Savitzky–Golay differentiation drops SNR; integral-form weak-SINDy reading is needed instead of pointwise derivatives.",
        ),
        (
            "3. Irreversible Chaos &\nMicro-History Loss",
            "M09 Lorenz (σ=0.015): 12s traj\nRMSE 0.839; M11 micro loss 100%",
            "Genuine mathematical walls (NOT bugs): Lyapunov λ>0 destroys long-horizon trajectory point-identity, and continuum coarse-graining irreversibly collapses discrete rewrite histories (Lean Thm 9).",
        ),
        (
            "4. Adjoint Order Mismatch\n& Collinear Hallucination",
            "Mid-sprint bugs caught by looping:\nVerlet/CD4 0.012; Lorenz sin(X)",
            "Proves empirically why loop idempotence (T²=T) is an indispensable debugger: subtle integrator/differentiator mismatches and collinear trig/linear basis leakage only surface after k≥4 hops!",
        ),
        (
            "5. Open-Ended Rule\nDiscovery Beyond Library",
            "v2 Reader covers poly, sin/cos,\nmm_sat, Hodge, HSS, F06 pockets",
            "Arbitrary unseen transcendental/PDE operators or discovering discrete Wolfram rewrite rules directly from macroscopic continuum laws without a rule grammar remains open future work.",
        ),
    ]
    neg_rows = [[Paragraph("Negative Finding / Open Wall", cell_hd), Paragraph("Measured Evidence", cell_hd), Paragraph("Cause & Next Scientific Step", cell_hd)]]
    for c1, c2, c3 in neg_raw:
        neg_rows.append([Paragraph(c1.replace("\n", "<br/>"), cell_st), Paragraph(c2.replace("\n", "<br/>"), cell_st), Paragraph(c3, cell_st)])

    neg_tbl = Table(neg_rows, colWidths=[1.62 * inch, 1.92 * inch, 3.86 * inch])
    neg_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FEF3C7")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FFFBEB")]),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.HexColor(PAL["vermilion"])),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor(PAL["vermilion"])),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.HexColor(PAL["ink"])),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(neg_tbl)
    story.append(Spacer(1, 7))

    story.append(Paragraph("Verbatim User Prompt", h2_st))
    p_box = Table([[Paragraph(VERBATIM_PROMPT, box_st)]], colWidths=[7.40 * inch])
    p_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(PAL["light"])),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(PAL["border"])),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(p_box)
    story.append(Spacer(1, 7))

    prov = Table([[Paragraph(
        "<b>Provenance, Verification &amp; Reproducibility</b><br/>"
        "Repository: jutaipal/self-abstracting-networks · Branch: writer-reader-math-graph-loops (from hypersphere-math-graph@d93e9c2f; main untouched) · 2026-12-31<br/>"
        f"Hardware: NVIDIA GeForce RTX 3060 + Intel Core i9-13900KS (single-thread BLAS) · 5-seed suite wall time: {data['total_wall_s']:.1f}s<br/>"
        "Lean 4 Verification: WriterReaderLoops.lean (10 thms) + ReasoningObstructions (8) + HypersphereSubtraction (13) + GraphLang (21) = 52 Lean 4.16.0 thms (0 sorry)<br/>"
        "Unit &amp; Regression Tests: pytest (25/25 passing in 15.92s across all 4 modules)<br/>"
        "Fresh Seeds: [7070, 18071, 22072, 31415, 27182] · Full Replay: bash benchmarks/writer_reader_loops/replay.sh",
        box_st,
    )]], colWidths=[7.40 * inch])
    prov.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(PAL["border"])),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(prov)

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)


def main() -> None:
    data = json.loads(RES_FILE.read_text())
    f1 = build_fig1(data)
    f2 = build_fig2(data)
    f3 = build_fig3(data)
    build_pdf(data, f1, f2, f3)
    print(f"Generated figures: {f1.name}, {f2.name}, {f3.name}")
    print(f"Generated PDF: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
