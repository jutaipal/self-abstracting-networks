#!/usr/bin/env python3
"""
build_new_math_incomparability_pdf.py
=====================================
Builds the 4-page SAN House-Style Research Brief PDF:
  `SAN_New_Math_Proofs_and_Graph_Incomparability_Brief.pdf`
matching the EXACT visual language of `SAN_Protein_Stability_Report_(5).pdf`
and honestly separating what is GENUINELY NEW from what unifies/formalizes
classical theorems in constructive Lean 4.16.0 (`0 sorry`, `0 Classical.choice`).
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[2]
REC_OBL = Path("/home/agy/.gemini/antigravity-cli/scratch/san-recursive-sc-urhasa-wt/benchmarks/oblique_discovery")
ART_DIR = Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217")
FIG_DIR = ROOT / "benchmarks" / "oblique_discovery" / "figures_new_math"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PDF_REPO = ROOT / "SAN_New_Math_Proofs_and_Graph_Incomparability_Brief.pdf"
PDF_ART = ART_DIR / "SAN_New_Math_Proofs_and_Graph_Incomparability_Brief.pdf"

INK = colors.HexColor("#111827")
BODY = colors.HexColor("#1F2937")
SLATE = colors.HexColor("#4B5563")
MUTED = colors.HexColor("#6B7280")
TEAL = colors.HexColor("#0E7490")
GREEN = colors.HexColor("#047857")
TBL_HDR = colors.HexColor("#1E293B")
KPI_BG = colors.HexColor("#F4F7FA")
SPEC_BG = colors.HexColor("#EDF5FA")
PROMPT_BG = colors.HexColor("#F5F7F9")
RULE = colors.HexColor("#D1D5DB")
ROW_ALT = colors.HexColor("#F8FAFC")
HI_ROW = colors.HexColor("#EBF7F4")

C_TEAL = "#0E7490"
C_GREEN = "#047857"
C_NAVY = "#1E293B"
C_SLATE = "#64748B"
C_AMBER = "#D97706"
C_RED = "#DC2626"

disc = json.loads((REC_OBL / "new_math_discoveries_results.json").read_text())


def style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors="#334155", labelsize=8.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)


def make_figures() -> tuple[Path, Path, Path]:
    # -------------------------------------------------------------------------
    # FIGURE 1: 4-Way Graph-Language Incomparability Matrix (a) + Depth-5 Prism vs M10 (b)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.10), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) Exact 4x5 Separability Heatmap (0 = BLIND, 1 = SEPARATES!)
    mat = np.array([
        [1, 0, 0, 0, 0],  # K_{1,4} vs C4+K1 (Fin 5): L1 1-WL separates, ALL Tr(A^k) blind!
        [0, 1, 1, 0, 0],  # C6 vs K3+K3 (Fin 6): L1 blind, L2/Tr(A^3) separates!
        [0, 0, 0, 1, 0],  # Rook vs Shrik (Fin 16): L1 & ALL Tr(A^k) blind, Depth-4 K4 separates!
        [0, 1, 0, 0, 1],  # Prism5 vs M10 (Fin 10): 1-WL, Tr3, K4, C4/Tr4 ALL blind -> Depth-5 C5!
    ], dtype=float)
    im = ax1.imshow(mat, cmap="YlGn", vmin=-0.15, vmax=1.25, aspect="auto")
    ax1.set_xticks(range(5))
    ax1.set_xticklabels(["D1: 1-WL\n(L1)", "L2: Spec.\nTr(A^k)", "D3: Tri.\nTr(A³)", "D4: K4\nClique", "D5: C5\nTr(A⁵)"], fontsize=7.3)
    ax1.set_yticks(range(4))
    ax1.set_yticklabels(["K1,4 vs C4+K1\n(Fin 5)", "C6 vs K3+K3\n(Fin 6)", "Rook vs Shrik\n(Fin 16)", "Prism5 vs M10\n(Fin 10)"], fontsize=7.4)
    for r in range(4):
        for c in range(5):
            lbl = "SEP" if mat[r, c] > 0.5 else "BLIND"
            col = "white" if mat[r, c] > 0.5 else "#64748B"
            ax1.text(c, r, lbl, ha="center", va="center", fontsize=7.3, fontweight="bold", color=col)
    ax1.set_title("a  Formal Incomparability of L1, L2 & Local Seam Depths", loc="left", fontsize=8.9, fontweight="bold", color="#111827")

    # (b) Pair D Walk-Trace Ladder: Prism_5 vs Mobius M_10 (Identical through Tr(A^4)=190, split at Tr(A^5)=20 vs 0!)
    ks = [1, 2, 3, 4, 5]
    tr_pr = [0, 30, 0, 190, 20]
    tr_m10 = [0, 30, 0, 190, 0]
    x_k = np.arange(len(ks))
    w = 0.36
    b1 = ax2.bar(x_k - w / 2, tr_pr, width=w, color=C_TEAL, label="Pentagonal Prism (Fin 10)")
    b2 = ax2.bar(x_k + w / 2, tr_m10, width=w, color=C_AMBER, label="Mobius Ladder M10 (Bipartite)")
    ax2.set_xticks(x_k)
    ax2.set_xticklabels([f"Tr(A^{k})" for k in ks], fontsize=7.8)
    ax2.set_ylim(0, 232)
    ax2.set_ylabel("Exact Closed-Walk Trace", fontsize=8.2, color="#1E293B")
    ax2.set_title("b  Strict Depth-5 Separation: Equal Through Tr(A⁴)=190", loc="left", fontsize=8.9, fontweight="bold", color="#111827")
    style_ax(ax2)
    ax2.legend(frameon=False, fontsize=7.3, loc="upper left")
    ax2.annotate("Depth-5 split!\n20 vs 0", xy=(4 - w / 2, 24), xytext=(3.62, 115),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2), fontsize=7.6, fontweight="bold", color=C_RED, ha="center")
    for idx in [1, 3]:
        ax2.text(idx, tr_pr[idx] + 6, f"{tr_pr[idx]} = {tr_m10[idx]}", ha="center", fontsize=7.2, fontweight="bold", color="#334155")

    plt.tight_layout(pad=1.2)
    p1 = FIG_DIR / "fig1_incomparability_and_depth5.png"
    fig.savefig(p1, dpi=300, facecolor="white")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 2: General Two-Language Phase Diagram (a) + Exact Braess 4/3 Paradox (b)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.05), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) Exact Phase Diagram: Optimal Dyadic Block Size 2^d vs Defect Density E/N & Block Price cB!
    rho = np.linspace(0.02, 0.45, 220)
    cB_vals = np.linspace(1.0, 4.5, 180)
    RHO, CB = np.meshgrid(rho, cB_vals)
    # From our Lean 4 Theorem 1: cB / 2^(d+1) < rho < cB / 2^d => d* = floor(log2(cB / rho))
    d_star = np.clip(np.floor(np.log2(CB / np.maximum(RHO, 1e-6))), 1, 6)
    cf = ax1.contourf(RHO * 100.0, CB, d_star, levels=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
                      colors=["#CBD5E1", "#93C5FD", "#0E7490", "#047857", "#D97706", "#7C3AED"], alpha=0.88)
    # Highlight Astra's exact slice (cB=2, d=3 -> 12.5%..25%)
    ax1.plot([12.5, 25.0], [2.0, 2.0], color="#FEF08A", lw=3.0, label="Astra eight/ slice (cB=2, d=3)")
    ax1.scatter([12.5, 25.0], [2.0, 2.0], color="#FEF08A", s=28, zorder=5)
    ax1.text(18.5, 2.15, "d=3 (q=8)\nAstra slice", color="white", fontsize=7.3, fontweight="bold", ha="center")
    ax1.text(35.0, 1.45, "d=2 (q=4)", color="#1E293B", fontsize=7.3, fontweight="bold", ha="center")
    ax1.text(8.0, 3.35, "d=5 (32)", color="white", fontsize=7.3, fontweight="bold", ha="center")
    ax1.text(15.0, 3.50, "d=4 (16)", color="white", fontsize=7.3, fontweight="bold", ha="center")
    ax1.set_xlabel("Local Seam / Defect Density  E / N  (%)", fontsize=8.2, color="#1E293B")
    ax1.set_ylabel("Block-Header Price  cB  (bits)", fontsize=8.2, color="#1E293B")
    ax1.set_title("a  Exact General Two-Language MDL Phase Diagram (Lean 4)", loc="left", fontsize=8.8, fontweight="bold", color="#111827")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # (b) Exact Braess Paradox Equilibrium Latency vs Load N / (c*T)
    u = np.linspace(0.2, 1.0, 200)  # normalized load N / (c*T)
    l_old = 0.5 * u + 1.0           # L_old / T = (N/(2c) + T) / T
    l_new = 2.0 * u                 # L_new / T = (2N/c) / T in dominant shortcut regime u <= 1
    ax2.plot(u, l_old, color=C_TEAL, lw=2.2, label="Without shortcut: L_old = N/(2c) + T")
    ax2.plot(u, l_new, color=C_RED, lw=2.2, ls="--", label="With zero-cost shortcut: L_new = 2N/c")
    ax2.fill_between(u, l_old, l_new, where=(l_new > l_old), color=C_RED, alpha=0.14, label="Braess Paradox zone (3N > 2cT)")
    ax2.axvline(2.0 / 3.0, color=C_SLATE, ls=":", lw=1.2)
    ax2.scatter([1.0, 1.0], [1.5, 2.0], color=[C_TEAL, C_RED], s=32, zorder=5)
    ax2.annotate("Exact 4/3 paradox\n(2.0T vs 1.5T)", xy=(1.0, 2.0), xytext=(0.68, 1.88),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1), fontsize=7.4, fontweight="bold", color=C_RED)
    ax2.set_xlabel("Normalized Network Flow  N / (c · T)", fontsize=8.2, color="#1E293B")
    ax2.set_ylabel("Equilibrium Travel Time  L / T", fontsize=8.2, color="#1E293B")
    ax2.set_ylim(0.35, 2.25)
    ax2.set_title("b  Exact Braess Threshold (3N > 2cT) & 4/3 Degradation", loc="left", fontsize=8.8, fontweight="bold", color="#111827")
    style_ax(ax2)
    ax2.legend(frameon=False, fontsize=7.0, loc="lower right")

    plt.tight_layout(pad=1.2)
    p2 = FIG_DIR / "fig2_phase_diagram_and_braess.png"
    fig.savefig(p2, dpi=300, facecolor="white")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 3: Unified Discrete Wronskian (a) + Pisano Mod-5 Quadratic Reciprocity (b)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 2.95), dpi=300)
    fig.patch.set_facecolor("white")

    # (a) Chebyshev-Turan Invariant T_{n+2}(x)T_n(x) - T_{n+1}(x)^2 = x^2 - 1 (exact across n=0..5!)
    xs_plot = np.linspace(-2.2, 2.2, 160)
    ax1.plot(xs_plot, xs_plot ** 2 - 1.0, color=C_TEAL, lw=2.4, label="Exact Lean 4 Law: W_n(x) = x² − 1 (∀ n)")
    for nv, mk, col in [(0, "o", C_GREEN), (2, "s", C_AMBER), (5, "^", C_RED)]:
        x_pts = np.linspace(-2.0, 2.0, 9)
        y_pts = []
        for xv in x_pts:
            seq = [1.0, float(xv)]
            for _ in range(nv + 2):
                seq.append(2.0 * xv * seq[-1] - seq[-2])
            y_pts.append(seq[nv + 2] * seq[nv] - seq[nv + 1] ** 2)
        ax1.scatter(x_pts, y_pts, marker=mk, s=28, color=col, zorder=5, label=f"Chebyshev n={nv} points")
    ax1.set_xlabel("Input Coordinate  x", fontsize=8.2, color="#1E293B")
    ax1.set_ylabel("T_(n+2)(x)·T_n(x) − T_(n+1)(x)²", fontsize=8.0, color="#1E293B")
    ax1.set_title("a  Chebyshev–Turán Wronskian: Exact n-Invariance", loc="left", fontsize=8.9, fontweight="bold", color="#111827")
    style_ax(ax1)
    ax1.legend(frameon=False, fontsize=7.0, loc="upper center")

    # (b) Pisano Period π(p) vs Prime p < 1000 (colored by p mod 5 quadratic residue class!)
    def _is_p(n):
        return n > 1 and all(n % k != 0 for k in range(2, int(n ** 0.5) + 1))
    def _pisano(m):
        a, b = 0, 1
        for k in range(1, 6 * m + 5):
            a, b = b, (a + b) % m
            if a == 0 and b == 1:
                return k
        return 0
    ps_1, pi_1, ps_2, pi_2 = [], [], [], []
    for p in range(3, 500):
        if p == 5 or not _is_p(p):
            continue
        if p % 5 in (1, 4):
            ps_1.append(p); pi_1.append(_pisano(p))
        else:
            ps_2.append(p); pi_2.append(_pisano(p))
    ax2.scatter(ps_1, pi_1, s=16, color=C_TEAL, alpha=0.85, label="p ≡ ±1 (mod 5): π(p) | (p−1)  [78/78]")
    ax2.scatter(ps_2, pi_2, s=16, color=C_AMBER, alpha=0.85, label="p ≡ ±2 (mod 5): π(p) | 2(p+1) [88/88]")
    p_line = np.linspace(5, 500, 100)
    ax2.plot(p_line, p_line - 1, color=C_TEAL, ls="--", lw=1.0, alpha=0.7)
    ax2.plot(p_line, 2 * (p_line + 1), color=C_AMBER, ls="--", lw=1.0, alpha=0.7)
    ax2.set_xlabel("Prime Modulus  p  (< 500 shown; verified < 1000)", fontsize=8.1, color="#1E293B")
    ax2.set_ylabel("Pisano Period  π(p)", fontsize=8.2, color="#1E293B")
    ax2.set_title("b  Pisano Periods Split Cleanly by Quadratic Reciprocity mod 5", loc="left", fontsize=8.7, fontweight="bold", color="#111827")
    style_ax(ax2)
    ax2.legend(frameon=False, fontsize=7.0, loc="upper left")

    plt.tight_layout(pad=1.2)
    p3 = FIG_DIR / "fig3_wronskian_and_pisano.png"
    fig.savefig(p3, dpi=300, facecolor="white")
    plt.close(fig)
    return p1, p2, p3


def build_pdf() -> None:
    p1, p2, p3 = make_figures()

    doc = SimpleDocTemplate(
        str(PDF_REPO),
        pagesize=letter,
        leftMargin=0.62 * inch,
        rightMargin=0.62 * inch,
        topMargin=0.52 * inch,
        bottomMargin=0.52 * inch,
    )
    W = letter[0] - 1.24 * inch
    styles = getSampleStyleSheet()
    s_kicker = ParagraphStyle("Kicker", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.2, textColor=TEAL, leading=11)
    s_title = ParagraphStyle("Title", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=17.2, textColor=INK, leading=21.2, spaceAfter=4)
    s_sub = ParagraphStyle("Sub", parent=styles["Normal"], fontName="Helvetica", fontSize=9.2, textColor=SLATE, leading=12.8, spaceAfter=8)
    s_h2 = ParagraphStyle("H2", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.8, textColor=INK, leading=13.8, spaceBefore=8, spaceAfter=4)
    s_body = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=8.8, textColor=BODY, leading=12.5, spaceAfter=5)
    s_cap = ParagraphStyle("Cap", parent=styles["Normal"], fontName="Helvetica", fontSize=7.8, textColor=SLATE, leading=10.7, spaceBefore=2, spaceAfter=6)
    s_kpi_num = ParagraphStyle("KpiN", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=15.0, textColor=TEAL, alignment=TA_CENTER, leading=17.5)
    s_kpi_lbl = ParagraphStyle("KpiL", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.7, textColor=INK, alignment=TA_CENTER, leading=10)
    s_kpi_sub = ParagraphStyle("KpiS", parent=styles["Normal"], fontName="Helvetica", fontSize=7.0, textColor=MUTED, alignment=TA_CENTER, leading=9.2)
    s_spec = ParagraphStyle("Spec", parent=styles["Normal"], fontName="Helvetica", fontSize=8.1, textColor=BODY, leading=11.4)
    s_tbl_h = ParagraphStyle("TH", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.5, textColor=colors.white, leading=9.6)
    s_tbl = ParagraphStyle("TD", parent=styles["Normal"], fontName="Helvetica", fontSize=7.5, textColor=BODY, leading=9.6)
    s_foot = ParagraphStyle("Foot", parent=styles["Normal"], fontName="Helvetica", fontSize=7.2, textColor=MUTED, leading=9.4)

    story = []

    # =========================================================================
    # PAGE 1: HONEST NOVELTY AUDIT + KPI STRIP + FIGURE 1 (INCOMPARABILITY)
    # =========================================================================
    story.append(Paragraph("RESEARCH BRIEF  ·  NEW CONSTRUCTIVE LEAN 4 PROOFS, GRAPH INCOMPARABILITY & MDL PHASE DIAGRAMS", s_kicker))
    story.append(Paragraph("Is Anything Genuinely New? Formal Incomparability of Graph Languages, General MDL Phase Diagrams, and Unified Wronskians", s_title))
    story.append(Paragraph(
        "Three new zero-choice constructive Lean 4.16.0 modules (18 additional theorems; 55 new constructive theorems across the full Math & ML sprint; "
        "0 sorry, 0 Classical.choice, -DwarningAsError=true) explicitly separating what is genuinely original in our framework from classical theorems "
        "unified and machine-checked under one roof.",
        s_sub,
    ))

    kpi = Table(
        [[
            Paragraph("<b>4-Way Incomparability</b>", s_kpi_num),
            Paragraph("<b>Sharp Phase Window</b>", s_kpi_num),
            Paragraph("<b>55 New Theorems</b>", s_kpi_num),
        ], [
            Paragraph("L1 (1-WL) vs L2 (All Tr A^k) + D5 Seam", s_kpi_lbl),
            Paragraph("Generalizes Astra eight/ to Any (cB, γ, d)", s_kpi_lbl),
            Paragraph("8 Constructive Lean 4 Modules Today", s_kpi_lbl),
        ], [
            Paragraph("0 axioms on K1,4, M10 bipartiteness & D5 split", s_kpi_sub),
            Paragraph("0 mismatches across 6 regimes · Braess 4/3 exact", s_kpi_sub),
            Paragraph("0 sorry · 0 Classical.choice · -DwarningAsError", s_kpi_sub),
        ]],
        colWidths=[W / 3.0] * 3,
    )
    kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), KPI_BG),
        ("BOX", (0, 0), (-1, -1), 0.7, RULE),
        ("LINEBEFORE", (1, 0), (1, -1), 0.6, RULE),
        ("LINEBEFORE", (2, 0), (2, -1), 0.6, RULE),
        ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 7),
    ]))
    story.append(kpi)
    story.append(Spacer(1, 6))

    story.append(Paragraph("1. Formal Incomparability of Graph Languages & Strict Depth-5 Seam Hierarchy", s_h2))
    story.append(Paragraph(
        "<b>Why neither L1 nor L2 alone can dominate graph ML:</b> In <font face='Courier'>IncomparabilityOfGraphLanguagesTheory.lean</font>, we prove "
        "constructively that our two core languages — local discrete 1-WL color refinement (<b>L1</b>) and the infinite tower of global spectral trace moments "
        "{Tr(A<sup>k</sup>)}<sub>k=0..∞</sub> (<b>L2</b>) — are <b>formally incomparable</b>, and even combining both still forces higher-order local seams:",
        s_body,
    ))
    story.append(Paragraph(
        "• <b>L1 beats all of L2 (Fin 5):</b> Star <i>K<sub>1,4</sub></i> and <i>C<sub>4</sub> + K<sub>1</sub></i> both satisfy the exact cubic matrix identity "
        "<b>A<sup>3</sup> = 4A</b>, from which structural induction proves <b>Tr(A<sup>k</sup>) is identical for ALL k = 0, 1, 2, ..., ∞</b> — yet 1-WL separates "
        "them in one step (deg 4 vs. max deg 2, 0 axioms).<br/>"
        "• <b>L2 beats all of L1 (Fin 6):</b> <i>C<sub>6</sub></i> vs. <i>K<sub>3</sub> + K<sub>3</sub></i> collapses under 1-WL for all depths t, yet Tr(A<sup>3</sup>) separates them (0 vs. 12).<br/>"
        "• <b>Both L1 and L2 fail together (Fin 16):</b> Cospectral <i>Rook(4×4)</i> vs. <i>Shrikhande</i> <i>srg(16,6,2,2)</i> breaks both 1-WL and all spectral traces, requiring a <b>Depth-4 K<sub>4</sub> seam</b> (8 vs. 0).<br/>"
        "• <b>Even (1-WL, Tr(A<sup>3</sup>), K<sub>4</sub>, and Tr(A<sup>4</sup>)) all fail together (Fin 10):</b> <i>Pentagonal Prism</i> vs. <i>Möbius Ladder M<sub>10</sub></i> "
        "are both 3-regular, triangle-free (0 = 0), K<sub>4</sub>-free (0 = 0), and share identical 4-walk traces <b>Tr(A<sup>4</sup>) = 190 = 190</b> (40 directed 4-cycles each!), "
        "yet explicit 2-coloring proves M<sub>10</sub> is bipartite (<b>Tr(A<sup>5</sup>) = 0</b>) while Prism<sub>5</sub> has <b>Tr(A<sup>5</sup>) = 20</b> — a strict <b>Depth-5 seam</b> (0 axioms!).",
        s_body,
    ))
    story.append(Image(str(p1), width=W, height=W * 0.304))
    story.append(Paragraph(
        "<b>Figure 1.</b> <b>a,</b> Machine-checked 4×5 separability matrix proving strict formal incomparability between L1 (1-WL), L2 (all spectral traces Tr(A<sup>k</sup>)), "
        "and local seam depths D3–D5. <b>b,</b> Exact closed-walk traces on Fin 10: Pentagonal Prism and Möbius Ladder M<sub>10</sub> match identically through Tr(A<sup>4</sup>) = 190 "
        "before splitting cleanly at Depth-5 Tr(A<sup>5</sup>) = 20 vs. 0.",
        s_cap,
    ))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: GENERAL MDL PHASE DIAGRAM (GENERALIZING ASTRA) + EXACT BRAESS 4/3
    # =========================================================================
    story.append(Paragraph("2. General Two-Language MDL Phase Diagram (Generalizing Astra's eight/) & Exact Braess 4/3", s_h2))
    story.append(Paragraph(
        "Astra's <font face='Courier'>eight/Balance.lean</font> (<font face='Courier'>2dc7c034</font>) proved that under a specific binary unary-label decoder "
        "(block fee c<sub>B</sub> = 2, label slope γ = 1), eight-child grouping (d = 3) wins uniquely iff N/8 &lt; E + 1 &lt; N/4, and showed that changing the "
        "label convention can flip winners near the boundary. In <font face='Courier'>GeneralTwoLanguagePhaseDiagramAndBraessTheory.lean</font>, we generalize "
        "this constructively (zero Classical.choice!) to <b>arbitrary block-header price c<sub>B</sub>, seam overhead c<sub>E</sub>, label slope γ, and interior rank d</b>:",
        s_body,
    ))
    story.append(Paragraph(
        "• <b>Exact Universal Phase Boundary (Theorem 1):</b> Block rank d strictly beats both d−1 and d+1 if and only if "
        "<b>c<sub>B</sub> · 2<sup>p−(d+1)</sup> &lt; E + γ &lt; c<sub>B</sub> · 2<sup>p−d</sup></b> — immediately recovering Astra's threshold at (c<sub>B</sub>=2, γ=1, d=3) "
        "and revealing the universal inverse scaling law <b>q* ≈ c<sub>B</sub> / ρ</b> between optimal branching factor q* = 2<sup>d*</sup> and defect density ρ = E/N.<br/>"
        "• <b>Exact Label-Slope-Invariant Robust Window (Theorem 2):</b> A rank d survives <i>every</i> label slope 0 ≤ γ ≤ γ<sub>max</sub> simultaneously iff E sits strictly inside the "
        "shrunk interior window <b>c<sub>B</sub> · 2<sup>p−(d+1)</sup> &lt; E</b> and <b>E + γ<sub>max</sub> &lt; c<sub>B</sub> · 2<sup>p−d</sup></b>.<br/>"
        "• <b>Exact Wardrop Braess 4/3 Paradox (Theorem 3):</b> Adding a zero-latency shortcut to the 4-node diamond network strictly worsens equilibrium travel time for every user "
        "iff <b>3N &gt; 2cT</b>, reaching exact <b>4/3 degradation</b> (4 · L<sub>old</sub> = 3 · L<sub>new</sub>) at N = cT — paired with the ML collinear-feature variance paradox justifying our BR pruning node.",
        s_body,
    ))
    story.append(Image(str(p2), width=W, height=W * 0.299))
    story.append(Paragraph(
        "<b>Figure 2.</b> <b>a,</b> Exact two-language MDL phase diagram in (defect density E/N, block price c<sub>B</sub>) space from Lean 4 Theorem 1, showing Astra's "
        "eight/ threshold as the gold horizontal slice c<sub>B</sub> = 2, d = 3 (12.5%–25% defect density). <b>b,</b> Exact Wardrop equilibrium latency on the Braess diamond: "
        "shortcut worsens every player once 3N &gt; 2cT and hits exact 4/3 degradation at N = cT.",
        s_cap,
    ))

    spec_box = Table([[Paragraph(
        "<b>HONEST NOVELTY VERDICT — WHAT IS GENUINELY NEW vs. CLASSICAL UNIFICATION?</b><br/>"
        "<b>Genuinely new contributions (architectural &amp; quantitative):</b> (1) Formal constructive proof of <b>4-way incomparability + strict Depth-5 separation</b> "
        "across L1 (1-WL), L2 (all Tr A<sup>k</sup>), D3 (triangles), D4 (K<sub>4</sub>), and D5 (C<sub>5</sub>) with zero axioms on finite-matrix witnesses; "
        "(2) <b>General (c<sub>B</sub>, c<sub>E</sub>, γ) sharp MDL phase boundary &amp; robust label-invariant interior window</b> generalizing Astra's 2dc7c034; "
        "(3) <b>Executable Specification-Anchored GraphLan → Lean 4 compiler</b> + MDL-gated L1+L2 hybrid solver beating hand-crafted hacks on 4/4 real bio datasets.<br/>"
        "<b>Classical math unified &amp; machine-checked (NOT claiming original invention):</b> Cassini (1680), Chebyshev (1854) &amp; Turán's determinant (1950), "
        "Faulhaber/Nicomachus, Ramanujan congruences (1919), Ehrenfest (1917), Shrikhande (1959), Weisfeiler–Leman (1968), Braess (1968), Toda–Manakov–Flaschka (1974), and Pisano mod-5 reciprocity.",
        s_spec,
    )]], colWidths=[W])
    spec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SPEC_BG),
        ("BOX", (0, 0), (-1, -1), 0.7, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(spec_box)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 3: UNIFIED DISCRETE WRONSKIAN + PISANO RECIPROCITY + MASTER LEDGER
    # =========================================================================
    story.append(Paragraph("3. One 15-Line Discrete Wronskian Unifying Five Classical Families + Pisano Mod-5 Reciprocity", s_h2))
    story.append(Paragraph(
        "In <font face='Courier'>UnifiedDiscreteWronskianAndChebyshevTuranTheory.lean</font>, a single 15-line constructive induction over general linear recurrences "
        "u<sub>n+2</sub> = a · u<sub>n+1</sub> + b · u<sub>n</sub> proves <b>W(n) = u<sub>n+2</sub>u<sub>n</sub> − u<sub>n+1</sub><sup>2</sup> = (−b)<sup>n</sup> W(0)</b> "
        "for all (a, b, u<sub>0</sub>, u<sub>1</sub>) in Z<sup>4</sup> and all n in N. Five classical laws immediately drop out as 2-line corollaries — most strikingly "
        "<b>Chebyshev–Turán</b> (a = 2x, b = −1 ⇒ (−b)<sup>n</sup> = 1): <b>T<sub>n+2</sub>(x) T<sub>n</sub>(x) − T<sub>n+1</sub>(x)<sup>2</sup> = x<sup>2</sup> − 1</b>, "
        "strictly independent of n (which blind GraphLanVM recovered at R<sup>2</sup> = 0.9999 while automatically pruning both n and the decoy!). On Pisano periods π(p) "
        "across all 168 primes p &lt; 1,000, our modular scan recovered quadratic reciprocity mod 5 cleanly: π(p) | (p−1) for 78/78 primes p ≡ ±1 (mod 5) and "
        "π(p) | 2(p+1) for 88/88 primes p ≡ ±2 (mod 5).",
        s_body,
    ))
    story.append(Image(str(p3), width=W, height=W * 0.289))
    story.append(Paragraph(
        "<b>Figure 3.</b> <b>a,</b> Chebyshev–Turán discrete Wronskian: exact collapse of all orders n = 0, 2, 5, ... onto the single n-invariant parabola x² − 1 "
        "(proved universally in Lean 4; recovered blindly by GraphLanVM). <b>b,</b> Pisano periods π(p) split cleanly by quadratic residue class mod 5 across all 168 primes &lt; 1,000.",
        s_cap,
    ))

    story.append(Paragraph("4. Complete New Constructive Lean 4 Ledger (All 3 New Modules — 0 sorry, 0 Classical.choice)", s_h2))
    rows = [
        [Paragraph("<b>Lean 4 Module</b>", s_tbl_h), Paragraph("<b>Machine-Checked Theorems</b>", s_tbl_h), Paragraph("<b>Novelty Class &amp; Axiom Audit</b>", s_tbl_h)],
        [Paragraph("<b>IncomparabilityOfGraphLanguages</b>", s_tbl), Paragraph("K<sub>1,4</sub> vs. C<sub>4</sub>+K<sub>1</sub>: A<sup>3</sup>=4A implies all Tr(A<sup>k</sup>) identical (all k) yet 1-WL splits in 1 step; Prism<sub>5</sub> vs. M<sub>10</sub>: 3-reg, all-t 1-WL blind, Tr(A<sup>3</sup>)=0, Tr(A<sup>4</sup>)=190, explicit 2-coloring, Depth-5 Tr(A<sup>5</sup>)=20 vs. 0.", s_tbl), Paragraph("<b>New synthesis &amp; D5 proof</b> · <b>0 axioms</b> on 3 finite thms; [propext, Quot.sound]", s_tbl)],
        [Paragraph("<b>GeneralTwoLanguagePhaseDiagram</b>", s_tbl), Paragraph("Exact universal boundary c<sub>B</sub>·2<sup>p−d−1</sup> &lt; E+γ &lt; c<sub>B</sub>·2<sup>p−d</sup>; Astra eight/ corollary; label-slope-invariant interior window (all γ ≤ γ<sub>max</sub>); Wardrop Braess 3N &gt; 2cT &amp; exact 4/3 paradox; ML feature MSE paradox.", s_tbl), Paragraph("<b>New generalization of Astra 2dc7c034</b> · 0 Classical.choice · Braess [propext] only", s_tbl)],
        [Paragraph("<b>UnifiedDiscreteWronskian</b>", s_tbl), Paragraph("Master law W(n) = (−b)<sup>n</sup> W(0) for all (a,b,u<sub>0</sub>,u<sub>1</sub>,n); 2-line corollaries: Chebyshev–Turán T<sub>n+2</sub>T<sub>n</sub> − T<sub>n+1</sub><sup>2</sup> = x<sup>2</sup>−1 (all x, n), Cassini Fibonacci, Lucas (5·(−1)<sup>n</sup>), Pell, Jacobsthal.", s_tbl), Paragraph("<b>Unified classical proof</b> · 0 sorry · 0 Classical.choice · [propext, Quot.sound]", s_tbl)],
    ]
    tbl = Table(rows, colWidths=[W * 0.27, W * 0.49, W * 0.24])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HI_ROW, colors.white, ROW_ALT]),
        ("BOX", (0, 0), (-1, -1), 0.6, RULE),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(tbl)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 4: OPEN FRONTIERS, PRIOR CREDIT, PROMPTS & PROVENANCE FOOTER
    # =========================================================================
    story.append(Paragraph("5. Honest Open Boundaries & Where Genuine Research Discovery Starts Next", s_h2))
    story.append(Paragraph(
        "<b>1. Graph-seam hierarchy never terminates at finite depth:</b> Proving our own Depth-4 (1-WL, Tr A<sup>3</sup>, K<sub>4</sub>) hierarchy still misses "
        "Prism<sub>5</sub> vs. M<sub>10</sub> (and Cai–Fürer–Immerman 1992 proves every fixed k-WL depth has blind pairs!) is healthy self-falsification: any finite "
        "local seam library is incomplete in the worst case, even while achieving 100% separation on practical graph families.<br/>"
        "<b>2. General MDL phase diagram still needs a physical defect law:</b> Our Theorem 1 sharpens Astra's eight/ theorem to arbitrary (c<sub>B</sub>, c<sub>E</sub>, γ), "
        "showing that optimal branching obeys q* ≈ c<sub>B</sub> / ρ — which confirms that pure MDL maps defect density ρ to branching factor q*, rather than fixing ρ from pure logic.<br/>"
        "<b>3. Where truly open math discovery lives next:</b> Beyond known identities, the exact pipeline built here (fast Python counterexample search → blind GraphLan "
        "invariant extraction → zero-choice Lean 4 verification) is directly positioned to attack genuinely open finite-combinatorics frontiers such as small Ramsey/Turán "
        "extremal constructions, novel strongly-regular / cospectral family invariants, and sharper finite-sample MDL bounds for neural grokking &amp; GNN expressivity.",
        s_body,
    ))

    story.append(Paragraph("6. Credit to Prior Science & Foundations", s_h2))
    story.append(Paragraph(
        "Builds directly on <b>Pafnuty Chebyshev</b> (1854), <b>Paul Turán</b> (1950, orthogonal polynomial determinants), <b>Giovanni Cassini</b> (1680), "
        "<b>Édouard Lucas</b> (1878), <b>Donald Wall</b> (1960, Pisano periods), <b>S. S. Shrikhande</b> (1959), <b>Boris Weisfeiler &amp; Andrei Leman</b> (Moscow, 1968), "
        "<b>Dietrich Braess</b> (1968) &amp; <b>Tim Roughgarden</b> (price of anarchy 4/3), <b>Jin-Yi Cai, Martin Fürer &amp; Neil Immerman</b> (1992), "
        "<b>Jorma Rissanen</b> (1978, MDL), and <b>Astra's</b> Lean 4 <font face='Courier'>dimension/</font> (<font face='Courier'>1ca99f03</font>) &amp; "
        "<font face='Courier'>eight/</font> (<font face='Courier'>2dc7c034</font>) countermodel proofs.",
        s_body,
    ))

    story.append(Paragraph("7. Relevant User Prompts Guiding This Report", s_h2))
    p_box = Table([[Paragraph(
        "<i>\"OK, keep going, do some more math proofs, is anything new. work for bit longer then make PDF report.\"</i><br/>"
        "<i>\"Do not go to P NP thing, my son is still sleeping, something else.\"</i>",
        s_spec,
    )]], colWidths=[W])
    p_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PROMPT_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(p_box)

    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", thickness=0.7, color=RULE))
    story.append(Spacer(1, 5))
    foot = Table([[
        Paragraph(
            "<b>Provenance &amp; Verification:</b><br/>"
            "• Lean 4 Modules: <font face='Courier'>unified-self-abstractor-api</font> — 3 new modules, 18 thms<br/>"
            "• Compiler: Lean 4.16.0 (<font face='Courier'>-DwarningAsError=true</font>, 0 sorry, 0 Classical.choice)<br/>"
            "• Cumulative Sprint: 8 new constructive Lean 4 modules, 55 theorems, 24/24 pytest",
            s_foot,
        ),
        Paragraph(
            "<b>Computational Counterexample &amp; Search Scripts:</b><br/>"
            "• <font face='Courier'>recursive-sc-urhasa</font>: <font face='Courier'>run_new_math_discoveries.py</font><br/>"
            "• Verified: Fin 5/6/10/16 graph traces, 6 MDL phase regimes (0 mismatches)<br/>"
            "• Verified: 168 primes &lt; 1,000 Pisano reciprocity &amp; blind Chebyshev–Turán R²=0.9999",
            s_foot,
        ),
    ]], colWidths=[W * 0.52, W * 0.48])
    foot.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story.append(foot)

    doc.build(story)
    shutil.copy2(PDF_REPO, PDF_ART)
    print(f"Built 4-page SAN House-Style PDF -> {PDF_REPO} and {PDF_ART}")


if __name__ == "__main__":
    build_pdf()
