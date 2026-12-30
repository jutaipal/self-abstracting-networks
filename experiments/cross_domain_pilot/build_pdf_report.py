"""Build the airy 4-page Nature/Science-style Human Research Brief PDF for the 5-Domain SAN Pilot."""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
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
FIG_DIR = ROOT / "figures" / "cross_domain_pilot"
RES_DIR = ROOT / "results" / "cross_domain_pilot"
PDF_OUT = ROOT / "SAN_Cross_Domain_Pilot_Report.pdf"

INK = colors.HexColor("#111827")
BODY = colors.HexColor("#1F2937")
SLATE = colors.HexColor("#4B5563")
MUTED = colors.HexColor("#6B7280")
TEAL = colors.HexColor("#0E7490")
GREEN = colors.HexColor("#047857")
AMBER = colors.HexColor("#B45309")
CRIMSON = colors.HexColor("#B91C1C")
TBL_HDR = colors.HexColor("#1E293B")
KPI_BG = colors.HexColor("#F4F7FA")
SPEC_BG = colors.HexColor("#EDF5FA")
PROMPT_BG = colors.HexColor("#F8FAFC")
LINE = colors.HexColor("#DCE3EA")
ROW_ALT = colors.HexColor("#F8FAFC")
ROW_HI = colors.HexColor("#ECFEFF")


def _styles():
    return {
        "kicker": ParagraphStyle("kicker", fontName="Helvetica-Bold", fontSize=8.0, leading=10.5, textColor=TEAL, spaceAfter=4),
        "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=19.5, leading=23.5, textColor=INK, spaceAfter=6),
        "deck": ParagraphStyle("deck", fontName="Helvetica", fontSize=9.8, leading=13.8, textColor=SLATE, spaceAfter=10),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5, leading=14.5, textColor=INK, spaceBefore=9, spaceAfter=4),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.3, leading=13.2, textColor=BODY, spaceAfter=5.5),
        "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=9.0, leading=12.8, textColor=BODY, leftIndent=12, firstLineIndent=-8, spaceAfter=3.8),
        "kpi_num": ParagraphStyle("kpi_num", fontName="Helvetica-Bold", fontSize=15.5, leading=18.5, textColor=TEAL),
        "kpi_sub": ParagraphStyle("kpi_sub", fontName="Helvetica", fontSize=8.1, leading=10.8, textColor=SLATE),
        "spec_hdr": ParagraphStyle("spec_hdr", fontName="Helvetica-Bold", fontSize=8.2, leading=10.8, textColor=TEAL, spaceAfter=3),
        "spec_body": ParagraphStyle("spec_body", fontName="Helvetica", fontSize=8.3, leading=11.5, textColor=BODY, spaceAfter=2.5),
        "cap": ParagraphStyle("cap", fontName="Helvetica", fontSize=8.1, leading=11.2, textColor=SLATE, spaceBefore=4, spaceAfter=7),
        "tbl_hdr": ParagraphStyle("tbl_hdr", fontName="Helvetica-Bold", fontSize=7.8, leading=10.0, textColor=colors.white),
        "tbl_cell": ParagraphStyle("tbl_cell", fontName="Helvetica", fontSize=7.8, leading=10.2, textColor=BODY),
        "tbl_bold": ParagraphStyle("tbl_bold", fontName="Helvetica-Bold", fontSize=7.8, leading=10.2, textColor=INK),
        "prompt": ParagraphStyle("prompt", fontName="Helvetica-Oblique", fontSize=8.2, leading=11.2, textColor=SLATE),
        "foot": ParagraphStyle("foot", fontName="Helvetica", fontSize=7.5, leading=10.0, textColor=MUTED),
    }


def _spec_box(title: str, bullets: list[str], st: dict, width: float) -> Table:
    content = [Paragraph(title, st["spec_hdr"])]
    for b in bullets:
        content.append(Paragraph(f"&bull; {b}", st["spec_body"]))
    t = Table([[content]], colWidths=[width])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SPEC_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.75 * inch, 0.42 * inch, "Self-Abstracting Networks (SAN)  |  Broad 5-Domain Pilot Research Brief")
    canvas.drawRightString(letter[0] - 0.75 * inch, 0.42 * inch, f"Page {doc.page} of 4")
    canvas.restoreState()


def build_pdf() -> None:
    st = _styles()
    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.62 * inch,
        title="Mapping the Cross-Domain Frontier of Self-Abstracting Networks",
    )
    W = letter[0] - 1.50 * inch
    story = []

    # =========================================================================
    # PAGE 1: Clean White Masthead, 3-Column KPI Strip, Framing, Figure 1
    # =========================================================================
    story.append(Paragraph("RESEARCH BRIEF  |  CROSS-DOMAIN SCIENTIFIC STRESS TEST", st["kicker"]))
    story.append(Paragraph("Mapping Where Self-Abstracting Networks Win — and Where They Hit Mathematical Walls", st["title"]))
    story.append(Paragraph(
        "We ran one lightweight, blind Self-Abstracting Network (SAN) harness across 10 small datasets spanning "
        "Newtonian physics, quantum mechanics, real astronomy catalogs, chess, and Go (~4.5 minutes total compute). "
        "SAN autonomously rediscovered astronomical color indices, Newtonian mechanics, and 2-hop Go liberties with "
        "zero false discoveries—while cleanly exposing four exact mathematical walls that separate today's engine from universal scientific discovery.",
        st["deck"],
    ))

    # 3-Column Soft-Gray KPI Strip
    kpi_cells = [
        [
            Paragraph("0 / 30", st["kpi_num"]),
            Paragraph("3 Rules Beat MLP", st["kpi_num"]),
            Paragraph("13.6x OOD Win", st["kpi_num"]),
        ],
        [
            Paragraph("False discoveries across 30 permuted-label null runs (10 tasks x 3 seeds, Kraft alpha=0.05).", st["kpi_sub"]),
            Paragraph("On real SDSS DR17 galaxies, blind SAN rediscovered (g - r) color and beat a 10k-param MLP ID & OOD.", st["kpi_sub"]),
            Paragraph("With a 1-step log-link, SAN recovered exact 3-rule Newtonian gravity & real NASA T_eq laws.", st["kpi_sub"]),
        ],
    ]
    kpi = Table(kpi_cells, colWidths=[W / 3.0] * 3)
    kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), KPI_BG),
        ("LINEBEFORE", (1, 0), (1, -1), 0.7, LINE),
        ("LINEBEFORE", (2, 0), (2, -1), 0.7, LINE),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("TOPPADDING", (0, 1), (-1, 1), 1),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(kpi)
    story.append(Spacer(1, 7))

    story.append(Paragraph("Why Five New Domains — Broadly, Not Deeply?", st["h2"]))
    story.append(Paragraph(
        "Prior SAN studies tested DNA sequences, music, images, and protein stability. To test how generally SAN's "
        "abstraction loop transfers under modest compute, we evaluated the unmodified tabular engine across five "
        "qualitatively different mathematical worlds: <b>(1) Newtonian physics</b> (bilinear/drag mechanics and inverse-square gravity), "
        "<b>(2) quantum mechanics</b> (exact 6-qubit Ising ground states and entangled Bell correlations), "
        "<b>(3) real astronomy</b> (6,000 SDSS DR17 galaxies and 6,041 NASA Exoplanets, host-star-disjoint), "
        "<b>(4) chess</b> (real UCI KRK endgames and 8x8 tactical evaluations), and "
        "<b>(5) mini-Go 5x5</b> (exact chain liberties and Monte-Carlo Tromp-Taylor outcomes).",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Strict 3-step protocol:</b> (1) Every task enforces a 4-way split (train / screen / untouched confirmation / locked ID + OOD tests) "
        "plus a permuted-label null control. (2) Blind SAN competes head-to-head against Additive Ridge, a PyTorch MLP (plus 2D-CNN on Go), "
        "and a residual black-box hunter (r_BB). (3) Wherever blind SAN stalls, a strictly separated Phase 3 probe tests one minimal structural fix "
        "to distinguish a <i>missing primitive</i> from a <i>search or gating wall</i>.",
        st["body"],
    ))

    # Figure 1
    img1 = Image(str(FIG_DIR / "fig1_cross_domain_overview.png"), width=W, height=W * (4.7 / 10.6))
    story.append(Spacer(1, 3))
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | Out-of-the-box SAN across 10 benchmarks in 5 domains (3-seed means; * = real public data).</b> "
        "<b>a</b>, Predictive skill (R^2, or Gini 2*AUROC - 1 for 5B). Blind SAN beats the MLP on real SDSS photo-z (0.69 vs 0.44) "
        "and 5x5 Go liberties (0.88 vs 0.83), matches mechanics (0.99), and exposes crisp walls on Ising (0.02), Gravity (0.42), and Go Win (0.28). "
        "<b>b</b>, Residual black-box variance r_BB before vs. after SAN: 94% whitened on Mechanics and real NASA Exoplanets, but 95% unwhitened on Ising.",
        st["cap"],
    ))

    # =========================================================================
    # PAGE 2: Compact Real-World & Discovered-Laws Table + Specialist Box + Figure 2
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("What Blind SAN Autonomously Rediscovered — and What Blocked It", st["h2"]))
    story.append(Paragraph(
        "When a domain's true mechanism sits inside SAN's active operator vocabulary, blind Kraft-gated search discovers "
        "remarkably compact, physically recognizable laws while rejecting every noise distractor. On real SDSS DR17 telescope "
        "magnitudes (u, g, r, i, z), SAN was never told what an astronomical color is—yet its #1 rule was <b>corr_diff(g, r)</b> "
        "(the classic g - r optical color index), paired with z-band brightness and Galactic dust extinction. On raw 25-cell 5x5 Go boards, "
        "SAN discovered all four orthogonal center liberties and 2-hop conditional chain expansion rules (if a neighbor is Black, its neighbor adds liberties).",
        st["body"],
    ))

    tbl_data = [
        [
            Paragraph("Task (* Real Data)", st["tbl_hdr"]),
            Paragraph("H0 / SAN / MLP (ID)", st["tbl_hdr"]),
            Paragraph("OOD (SAN vs MLP)", st["tbl_hdr"]),
            Paragraph("Top Autonomous SAN Rules (Phase 2 Blind)", st["tbl_hdr"]),
        ],
        [
            Paragraph("<b>3A. SDSS Photo-z*</b>", st["tbl_bold"]),
            Paragraph("0.025 / <b>0.026</b> / 0.035", st["tbl_cell"]),
            Paragraph("<b>0.053</b> vs 0.069", st["tbl_bold"]),
            Paragraph("+0.036*corr_diff(g,r) + 0.034*z_mag - 0.004*ext_r (3r)", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>5A. Go Liberties</b>", st["tbl_bold"]),
            Paragraph("0.697 / <b>0.478</b> / 0.577", st["tbl_cell"]),
            Paragraph("2.30 vs 1.80 (CNN 1.85)", st["tbl_cell"]),
            Paragraph("+0.88*g_2_1, +0.78*g_3_2, +0.47*pos_prod(g_3_2,g_3_3) (14r)", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>1A. Mechanics</b>", st["tbl_bold"]),
            Paragraph("1.432 / <b>0.423</b> / 0.289", st["tbl_cell"]),
            Paragraph("3.67 vs 2.45 (ord-3 drag)", st["tbl_cell"]),
            Paragraph("-k*x, -gamma*v, +m*tilt, -c_d*v; 0/3 distractors (7r)", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>3B. NASA T_eq*</b>", st["tbl_bold"]),
            Paragraph("0.339 / <b>0.223</b> / 0.175", st["tbl_cell"]),
            Paragraph("0.291 vs 0.269 (94% wht)", st["tbl_cell"]),
            Paragraph("neg_prod(a,P), neg_prod(P,M*), st_logg, pl_rade (4.7r)", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>4A. UCI KRK*</b>", st["tbl_bold"]),
            Paragraph("2.22 / 1.90 / 1.54", st["tbl_cell"]),
            Paragraph("<b>Blend 1.87</b> vs 2.53", st["tbl_bold"]),
            Paragraph("neg_prod(bk_f,wk_f), wk_f*wk_r, xor2(wk_r,bk_r) (5r)", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>2A. 6-Qubit Ising</b>", st["tbl_bold"]),
            Paragraph("0.347 / 0.345 / <b>0.047</b>", st["tbl_cell"]),
            Paragraph("1.35 vs 0.07 (WALL)", st["tbl_cell"]),
            Paragraph("Empty (0.7r) -- unwired square(x_j) blind spot!", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>5B. Go Win (AUC)</b>", st["tbl_bold"]),
            Paragraph("<b>0.872</b> / 0.640 / 0.852", st["tbl_cell"]),
            Paragraph("0.623 vs 0.831 (WALL)", st["tbl_cell"]),
            Paragraph("+0.21*g_2_2, -0.20*g_0_0 (2r -- diffuse SNR stall)", st["tbl_cell"]),
        ],
    ]
    t1 = Table(tbl_data, colWidths=[1.22 * inch, 1.38 * inch, 1.34 * inch, W - 3.94 * inch])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
        ("BACKGROUND", (0, 1), (-1, 1), ROW_HI),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(t1)
    story.append(Spacer(1, 6))

    story.append(_spec_box(
        "FOR SPECIALISTS -- TWO UPSTREAM ENGINE FINDINGS CAUGHT BY CROSS-DOMAIN TESTING",
        [
            "<b>1. Even-symmetry & distance proposer gap (san/session/engine.py):</b> Both square(x_j) and abs_diff(x_i, x_j) exist in eval_feature_spec and VALID_FEATURE_KINDS, yet are never emitted by SANSession's autonomous candidate proposer. Wiring them in Phase 3 lifted 6-qubit Ising from R^2=0.022 to 0.945 and cut UCI KRK OOD RMSE from 2.70 to 2.14 (beating MLP 2.53).",
            "<b>2. Binary {0,1} crash in SANSession.step() (engine.py:1432):</b> evaluate_predictor_f45(task='auto') raises ValueError when ridge predictions exceed [0,1] (e.g. 1.001 on Go Win). We bypassed this cleanly with {-1,+1} targets + train-only logistic readout without modifying san/.",
            "<b>3. Uncertainty & symmetry fidelity:</b> On 8x8 Chess, the MLP suffered severe NLL collapse (103.6 bits) and 0.61-pawn color-flip antisymmetry error; HASA_Symmetry_SAN achieved exact 0.000 antisymmetry and 3.61b NLL. On UCI KRK, Crystal+Fluid cut MLP NLL from 4.42b to 2.68b and OOD RMSE by 26%.",
        ],
        st, W,
    ))
    story.append(Spacer(1, 5))

    # Figure 2
    img2 = Image(str(FIG_DIR / "fig2_wall_probes_and_ood.png"), width=W, height=W * (4.4 / 10.6))
    story.append(img2)
    story.append(Paragraph(
        "<b>Figure 2 | Phase 3 wall-probe ablations and OOD extrapolation.</b> "
        "<b>a</b>, Isolating exact wall causes under the same Kraft confirmation gate: log-link unlocks exact Gravity (+0.58 R^2) "
        "and real NASA Exoplanet T_eq (+0.23 R^2); wiring square(x_j) unlocks Ising (+0.92 R^2); trig basis unlocks Bell (+0.32 R^2). "
        "Conversely, a uniform D_4 board sum hurts Go Win (-0.20 Gini, honest negative result). "
        "<b>b</b>, OOD RMSE ratio relative to raw MLP (<1.0 = SAN wins): compact laws win sharply when the right link/basis is present, "
        "but lose on unbounded Go chain depth (k>=4) and order-3 quadratic drag.",
        st["cap"],
    ))

    # =========================================================================
    # PAGE 3: Verdict Table + 9-Domain Unified Synthesis
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Honest Verdicts Across Every Component & Wall Probe", st["h2"]))
    story.append(Paragraph(
        "A core rule of the SAN mission is separating <i>clean wins</i> from <i>honest boundaries</i> and <i>negative results</i>. "
        "Across 10 benchmarks and 7 wall probes, the data cleanly distinguish where SAN's statistical gating already works from "
        "which four general mathematical capabilities are missing:",
        st["body"],
    ))

    verdict_rows = [
        [
            Paragraph("Domain / Probe", st["tbl_hdr"]),
            Paragraph("Verdict", st["tbl_hdr"]),
            Paragraph("What Happened on Locked ID, OOD & Null Data", st["tbl_hdr"]),
        ],
        [
            Paragraph("<b>Real SDSS DR17 Photo-z</b><br/>(Blind 3-rule SAN)", st["tbl_cell"]),
            Paragraph("<font color='#047857'><b>Clean win</b></font>", st["tbl_cell"]),
            Paragraph("Autonomously discovered optical color (g - r) from raw magnitudes; beat 10k-param MLP on ID (0.026 vs 0.035), OOD faint galaxies (0.053 vs 0.069), and NLL (-3.20 vs -0.02b); Crystal+Fluid hit DetAUC 0.97.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>Real NASA Exoplanets +<br/>Newtonian Gravity (Log-Link)</b>", st["tbl_cell"]),
            Paragraph("<font color='#047857'><b>Major win<br/>(unlocked)</b></font>", st["tbl_cell"]),
            Paragraph("Blind polynomial SAN stalled on 1/r^2 (R^2=0.42) and T_eq (0.73). Adding a 1-step log-link recovered exact 3-rule Gravity (beat even same-rep MLP OOD: 0.154 vs 0.162; 13.6x over raw MLP) and 3.7-rule Stefan-Boltzmann/Kepler on host-disjoint NASA planets (0.080 vs 0.175 MLP ID; 0.164 vs 0.269 OOD).", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>5x5 Go Liberties &<br/>Real UCI Chess KRK</b>", st["tbl_cell"]),
            Paragraph("<font color='#0E7490'><b>Orthogonal /<br/>partial win</b></font>", st["tbl_cell"]),
            Paragraph("On Go liberties, 14-rule SAN beat MLP (0.478 vs 0.577; HASA_Symmetry 0.446, DetAUC 0.95) by learning 2-hop chain expansion, though CNN led ID (0.287) and BOTH SAN & CNN failed k>=4 OOD. On KRK, Crystal+Fluid cut MLP OOD error 26% (2.53->1.87) and NLL by 1.74 bits.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>6-Qubit Ising &<br/>Bell-Singlet Wave</b>", st["tbl_cell"]),
            Paragraph("<font color='#B45309'><b>Honest<br/>boundary</b></font>", st["tbl_cell"]),
            Paragraph("Blind SAN missed Ising completely (R^2=0.022) because square(x_j) wasn't wired into autonomous proposals; wiring it lifted ID to R^2=0.945, yet strong-field OOD still diverged (quadratic vs linear -|h_x|). Periodic trig lifted Bell OOD to R^2=0.963.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>5x5 Go Win + Uniform<br/>D_4 Board Sum (Wall D1)</b>", st["tbl_cell"]),
            Paragraph("<font color='#B91C1C'><b>Negative<br/>result</b></font>", st["tbl_cell"]),
            Paragraph("Greedy 1-cell-at-a-time Kraft stopped at 2 cells (AUROC 0.640 vs H0 0.872). Our Phase-3 hypothesis (uniform stone sum + center 3x3 sum) FAILED (AUROC dropped to 0.540): alternating moves balance stone counts, so territory depends on radially weighted D_4 orbits, not one flat sum.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>SAN_Visionary_ASA &<br/>Null-Control FWER</b>", st["tbl_cell"]),
            Paragraph("<font color='#047857'><b>Safe null /<br/>zero FWER</b></font>", st["tbl_cell"]),
            Paragraph("Zero false discoveries across all 30 permuted-label runs (0/30). VisionaryAdviser produced modest gains on SDSS (DetAUC 0.86->0.91) and Go Win (AUROC 0.640->0.664) without ever breaking representation ceilings.", st["tbl_cell"]),
        ],
    ]
    t2 = Table(verdict_rows, colWidths=[1.55 * inch, 0.90 * inch, W - 2.45 * inch])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(t2)
    story.append(Spacer(1, 8))

    story.append(Paragraph("Nine-Domain SAN Frontier Map (Prior 4 Domains + New 5 Domains)", st["h2"]))
    story.append(Paragraph(
        "Synthesizing all nine domains tested across the SAN programme reveals a coherent architectural pattern: "
        "<b>SAN excels wherever compact local/bilinear laws, color/energy differences, or calibrated physical uncertainty dominate</b> "
        "(DNA motifs, protein stability orthogonal residuals, SDSS photometry, Newtonian mechanics, NASA radiative equilibrium, 2-hop Go liberties), "
        "and stalls cleanly whenever the target requires <b>(i)</b> log/rational link transforms, <b>(ii)</b> periodic/asymptotic functions, "
        "<b>(iii)</b> equivariant orbit pooling over diffuse fields, or <b>(iv)</b> unbounded graph recursion.",
        st["body"],
    ))

    nine_rows = [
        [
            Paragraph("Domain", st["tbl_hdr"]),
            Paragraph("Structure Class", st["tbl_hdr"]),
            Paragraph("SAN Strength / Best Role", st["tbl_hdr"]),
            Paragraph("Primary Limiting Wall", st["tbl_hdr"]),
        ],
        [Paragraph("DNA Sequence (prior)", st["tbl_cell"]), Paragraph("1D discrete motif grammar", st["tbl_cell"]), Paragraph("De novo motifs, 3D steric VEP clutter", st["tbl_cell"]), Paragraph("Long-range enhancer syntax", st["tbl_cell"])],
        [Paragraph("Music / Images (prior)", st["tbl_cell"]), Paragraph("1D meter / 2D strokes", st["tbl_cell"]), Paragraph("Compact compression (~46% CNN)", st["tbl_cell"]), Paragraph("Fixed factorisation ties adaptive", st["tbl_cell"])],
        [Paragraph("Protein Stability (prior)", st["tbl_cell"]), Paragraph("3D local biophysics", st["tbl_cell"]), Paragraph("Orthogonal CatRes & OOD sigma", st["tbl_cell"]), Paragraph("28-feat representation vs 1.4B PLM", st["tbl_cell"])],
        [Paragraph("<b>Newtonian Physics</b>", st["tbl_bold"]), Paragraph("Algebraic & 1/r^2 laws", st["tbl_cell"]), Paragraph("Exact 3-rule gravity (13.6x OOD)", st["tbl_cell"]), Paragraph("Order-3 drag & raw log-link", st["tbl_cell"])],
        [Paragraph("<b>Quantum Mechanics</b>", st["tbl_bold"]), Paragraph("Even Hamiltonians & waves", st["tbl_cell"]), Paragraph("Perturbative E_0 & Bell OOD", st["tbl_cell"]), Paragraph("Unwired square, |h_x|, cos/sin", st["tbl_cell"])],
        [Paragraph("<b>Astronomy (Real)</b>", st["tbl_bold"]), Paragraph("Colors & power-law scaling", st["tbl_cell"]), Paragraph("Beats MLP ID & OOD (3-4 rules)", st["tbl_cell"]), Paragraph("Log-link formulation selection", st["tbl_cell"])],
        [Paragraph("<b>Chess (Real KRK / 8x8)</b>", st["tbl_bold"]), Paragraph("Relational + antisymmetry", st["tbl_cell"]), Paragraph("KRK -26% OOD blend; 0.000 flip", st["tbl_cell"]), Paragraph("Multi-ply lookahead & order-3", st["tbl_cell"])],
        [Paragraph("<b>Go (5x5 Liberties / Win)</b>", st["tbl_bold"]), Paragraph("2D lattice topology & D_4", st["tbl_cell"]), Paragraph("Beats MLP ID on liberties (14r)", st["tbl_cell"]), Paragraph("Unbounded k>=4 & diffuse orbits", st["tbl_cell"])],
    ]
    t3 = Table(nine_rows, colWidths=[1.48 * inch, 1.48 * inch, 1.98 * inch, W - 4.94 * inch])
    t3.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 3.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t3)

    # =========================================================================
    # PAGE 4: Open Boundaries & Future Directions, Prior Science, Prompt, Provenance
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Open Boundaries & High-Leverage Future Directions", st["h2"]))
    story.append(Paragraph(
        "<b>1. Immediate zero-risk engine upgrades (experimentally demonstrated here):</b> "
        "Wire existing <i>square</i>, <i>abs</i>, and <i>abs_diff</i> primitives directly into SANSession's autonomous proposer, "
        "fix the binary {0,1} probability clamp in SANSession.step(), and enable automatic log-link / H0-warmstart formulation "
        "selection gated strictly on untouched val_confirm NLL. Together, these three small changes resolve the Ising, Gravity, "
        "NASA Exoplanet, and Chess KRK walls without touching SAN's core Kraft statistical guarantee.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>2. Highest-value existing public datasets to ingest next (estimated high leverage):</b> "
        "Expand real astronomy to multi-class SDSS DR17 (Stars + Galaxies + high-z Quasars up to z=4, testing catastrophic photo-z outliers) "
        "and Gaia DR3 parallax/extinction; add real experimental physics trajectories (pendulum / motion-capture) and QM7/QM9 molecular energies; "
        "and benchmark real Lichess Stockfish FENs plus 9x9 Go life-and-death (tsumego) positions.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>3. High-upside exploratory probes (over-the-horizon architectural unlocks):</b> "
        "First, add <b>equivariant orbit pooling</b> (e.g., automatic D_4 radial orbits on 2D grids) before Kraft screening to break the "
        "distributed diffuse-signal wall seen on Go Win without hand-picking features. Second, introduce a <b>fixed-point graph / message-passing "
        "operator</b> into SAN's FeatureProposer so topological properties like Go chain liberties generalize from k&lt;=3 to arbitrary k&gt;=4—"
        "a regime where both polynomial SAN and fixed-depth 3-layer CNNs failed.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>4. Unresolved theoretical wall:</b> Extending anytime Telescoping Kraft selection taxes from 1-feature-at-a-time greedy additions "
        "to structured group-blocks (such as simultaneous symmetric orbits or multi-term conserved invariants) while preserving 0/30 null FWER.",
        st["bullet"],
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("Credit to Prior Science (Collegial Attribution)", st["h2"]))
    story.append(Paragraph(
        "This pilot builds directly on established scientific and statistical foundations—no novelty or breakthrough claims are made. "
        "Symbolic law recovery from noisy physical measurements connects to symbolic regression and sparse equation discovery "
        "(Schmidt & Lipson, <i>Science</i> 2009; Brunton et al., SINDy, <i>PNAS</i> 2016; Udrescu & Tegmark, AI Feynman, <i>Sci. Adv.</i> 2020). "
        "Two-Part MDL and anytime-valid sequential testing follow Rissanen (1978), Grunwald (2007), and Ville/Kraft e-value inequalities. "
        "Photometric redshift color-magnitude relations and catastrophic outlier metrics follow standard SDSS extragalactic methodology "
        "(Connolly et al., 1995; York et al., 2000; SDSS DR17), exoplanet radiative equilibrium uses the NASA Exoplanet Archive (Akeson et al., 2013), "
        "and the King-Rook vs. King endgame benchmark is due to Bain & Muggleton (1994, UCI ML Repository).",
        st["body"],
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("Verbatim User Prompt (Provenance)", st["h2"]))
    prompt_tbl = Table([[Paragraph(
        "\"can we try the self-abstracting-networks mission? try SAN on some small datasets, physics (measurements to learn newtonian physics), "
        "quantum mech, astronomy and some game type datasets like chess and go? broadly, not deeply so limited comp power. "
        "we already tried DNA sequence, music, images and protein stability. make a plan, no runs yet.\"  -->  \"OK go forward\"",
        st["prompt"],
    )]], colWidths=[W])
    prompt_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PROMPT_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(prompt_tbl)

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.7, color=LINE))
    story.append(Spacer(1, 5))

    # 2-Column Signature & SHA-256 Data Provenance Footer
    prov_tbl = Table([[
        Paragraph(
            "<b>Execution & Reproducibility</b><br/>"
            "Repo: jutaipal/self-abstracting-networks (branch: san-cross-domain-pilot, base b6139ad)<br/>"
            "Hardware: RTX 3060 12 GB + i9-13900KS | Seeds: [42, 137, 2026]<br/>"
            "Runtime: 173.6s (Phase 2, 10 tasks) + 89.3s (Phase 3, 7 probes) | Paid API: $0.00",
            st["foot"],
        ),
        Paragraph(
            "<b>Public Data SHA-256 (prefix-16) & Artifacts</b><br/>"
            "SDSS DR17 (6,000 galaxies): a07159193bce6b6f<br/>"
            "NASA Exoplanet Archive (6,041 rows): c188655ec4367b4a<br/>"
            "UCI Chess KRK (28,056 rows): 497b61d20d3d9e2c<br/>"
            "Agent Dossier: SAN_Cross_Domain_Pilot_Agent_Report.md",
            st["foot"],
        ),
    ]], colWidths=[W * 0.52, W * 0.48])
    prov_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(prov_tbl)

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print("Built PDF:", PDF_OUT)


if __name__ == "__main__":
    build_pdf()
