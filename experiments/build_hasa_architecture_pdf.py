#!/usr/bin/env python3
"""Build the strictly 4-page Nature-style Architecture Review PDF for H-ASA v0.5.1.

Output:
  /home/agy/.gemini/antigravity-cli/scratch/san-unified-api/HASA_Architecture_Review_v051.pdf
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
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

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "figures" / "hasa_architecture_v051"
OUT_PDF = REPO_ROOT / "HASA_Architecture_Review_v051.pdf"

# Register full-Unicode DejaVuSans TTF family (zero missing-glyph squares)
MPL_TTF_DIR = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", str(MPL_TTF_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-Bold", str(MPL_TTF_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-Oblique", str(MPL_TTF_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-BoldOblique", str(MPL_TTF_DIR / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-Mono", str(MPL_TTF_DIR / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily(
    "DV",
    normal="DV",
    bold="DV-Bold",
    italic="DV-Oblique",
    boldItalic="DV-BoldOblique",
)

# Color palette (REPORT_STYLE_GUIDE.md)
C_TEAL = colors.HexColor("#0E7C7B")
C_NAVY = colors.HexColor("#1B365D")
C_CHARCOAL = colors.HexColor("#0F172A")
C_BODY = colors.HexColor("#1E293B")
C_SLATE = colors.HexColor("#475569")
C_MUTED = colors.HexColor("#64748B")
C_KPI_BG = colors.HexColor("#F4F7FA")
C_KPI_BORDER = colors.HexColor("#DCE3EA")
C_SPEC_BG = colors.HexColor("#EEF6FA")
C_TBL_HEAD = colors.HexColor("#1E293B")
C_TBL_RULE = colors.HexColor("#E2E8F0")
C_TBL_ALT = colors.HexColor("#F8FAFC")
C_PROMPT_BG = colors.HexColor("#F4F6F8")
C_WIN = colors.HexColor("#0E7C7B")
C_BOUND = colors.HexColor("#B45309")
C_NEG = colors.HexColor("#B91C1C")


def _styles() -> dict[str, ParagraphStyle]:
    return {
        "kicker": ParagraphStyle(
            "kicker", fontName="DV-Bold", fontSize=7.6, leading=9.5,
            textColor=C_TEAL, spaceAfter=3,
        ),
        "title": ParagraphStyle(
            "title", fontName="DV-Bold", fontSize=16.4, leading=19.5,
            textColor=C_CHARCOAL, spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", fontName="DV", fontSize=8.9, leading=12.4,
            textColor=C_SLATE, spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "h2", fontName="DV-Bold", fontSize=10.4, leading=13.2,
            textColor=C_NAVY, spaceBefore=4, spaceAfter=3.5,
        ),
        "body": ParagraphStyle(
            "body", fontName="DV", fontSize=8.35, leading=11.6,
            textColor=C_BODY, alignment=TA_LEFT, spaceAfter=3.8,
        ),
        "step": ParagraphStyle(
            "step", fontName="DV", fontSize=8.15, leading=11.2,
            textColor=C_BODY, leftIndent=10, firstLineIndent=-10, spaceAfter=2.6,
        ),
        "bullet": ParagraphStyle(
            "bullet", fontName="DV", fontSize=8.3, leading=11.6,
            textColor=C_BODY, leftIndent=10, firstLineIndent=-7, spaceAfter=3.5,
        ),
        "caption": ParagraphStyle(
            "caption", fontName="DV", fontSize=7.35, leading=9.9,
            textColor=C_SLATE, spaceBefore=2.5, spaceAfter=5,
        ),
        "kpi_val": ParagraphStyle(
            "kpi_val", fontName="DV-Bold", fontSize=12.2, leading=14.5,
            textColor=C_TEAL, alignment=TA_CENTER, spaceAfter=1.0,
        ),
        "kpi_sub": ParagraphStyle(
            "kpi_sub", fontName="DV", fontSize=7.1, leading=9.3,
            textColor=C_SLATE, alignment=TA_CENTER,
        ),
        "spec_title": ParagraphStyle(
            "spec_title", fontName="DV-Bold", fontSize=7.5, leading=9.8,
            textColor=C_TEAL, spaceAfter=2.0,
        ),
        "spec_body": ParagraphStyle(
            "spec_body", fontName="DV", fontSize=7.4, leading=10.0,
            textColor=C_BODY, spaceAfter=1.2,
        ),
        "th": ParagraphStyle(
            "th", fontName="DV-Bold", fontSize=7.15, leading=9.1,
            textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "td", fontName="DV", fontSize=6.95, leading=9.0,
            textColor=C_BODY,
        ),
        "prompt": ParagraphStyle(
            "prompt", fontName="DV-Oblique", fontSize=8.1, leading=11.2,
            textColor=C_SLATE,
        ),
        "footer": ParagraphStyle(
            "footer", fontName="DV", fontSize=7.1, leading=9.6,
            textColor=C_MUTED,
        ),
    }


def _specialist_box(title: str, bullets: list[str], st: dict, width: float) -> Table:
    rows = [[Paragraph(title, st["spec_title"])]]
    for b in bullets:
        rows.append([Paragraph(f"•  {b}", st["spec_body"])])
    tbl = Table(rows, colWidths=[width - 2])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_SPEC_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 2.8, C_TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, 0), 4.5),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 4.5),
        ("TOPPADDING", (0, 1), (-1, -1), 1.0),
        ("BOTTOMPADDING", (0, 0), (-1, -2), 1.0),
    ]))
    return tbl


def _on_page(canvas, doc):
    canvas.saveState()
    w, h = letter
    page_num = doc.page
    canvas.setFont("DV", 7.2)
    canvas.setFillColor(C_MUTED)
    if page_num > 1:
        canvas.drawString(0.72 * inch, h - 0.39 * inch,
                          "H-ASA v0.5.1 · Hierarchical Adversarial Self-Abstraction Architecture Review")
        canvas.setStrokeColor(C_TBL_RULE)
        canvas.setLineWidth(0.6)
        canvas.line(0.72 * inch, h - 0.45 * inch, w - 0.72 * inch, h - 0.45 * inch)
    canvas.setStrokeColor(C_TBL_RULE)
    canvas.setLineWidth(0.6)
    canvas.line(0.72 * inch, 0.45 * inch, w - 0.72 * inch, 0.45 * inch)
    canvas.drawString(0.72 * inch, 0.32 * inch,
                      "Self-Abstracting Networks (jutaipal/self-abstracting-networks · branch h-asa-recursive-director)")
    canvas.drawRightString(w - 0.72 * inch, 0.32 * inch, f"Page {page_num} of 4")
    canvas.restoreState()


def _centered_fig(path: Path, width: float, aspect_h_over_w: float) -> Image:
    img = Image(str(path), width=width, height=width * aspect_h_over_w)
    img.hAlign = "CENTER"
    return img


def build_pdf() -> Path:
    st = _styles()
    margin_x = 0.72 * inch
    margin_top = 0.56 * inch
    margin_bot = 0.56 * inch
    content_w = letter[0] - 2 * margin_x  # 7.06 in

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=margin_top,
        bottomMargin=margin_bot,
        title="Hierarchical Adversarial Self-Abstraction (H-ASA) v0.5.1 Architecture Review",
        author="Self-Abstracting Networks Research Thread",
    )

    story = []

    # =========================================================================
    # PAGE 1: EXECUTIVE ARCHITECTURAL OVERVIEW (GRASPABLE IN 90 SECONDS)
    # =========================================================================
    story.append(Paragraph("SELF-ABSTRACTING NETWORKS  ·  ARCHITECTURE REVIEW  ·  H-ASA v0.5.1", st["kicker"]))
    story.append(Paragraph("Hierarchical Adversarial Self-Abstraction (H-ASA)", st["title"]))
    story.append(Paragraph(
        "A four-tier, proof-backed discovery architecture separating strategic search from immutable statistical "
        "acceptance — letting compact physical laws, foundation models, and experimental acquisition compete fairly "
        "while defending against memorization, symmetry violations, and misleading advice.",
        st["subtitle"],
    ))

    # 3-column KPI strip (crisp 1-line headlines)
    kpi_data = [[
        Paragraph("4 Tiers · 16 Modules", st["kpi_val"]),
        Paragraph("42 H-ASA Lean Thms", st["kpi_val"]),
        Paragraph("0.000 Sym · −16.8b", st["kpi_val"]),
    ], [
        Paragraph("External hierarchy outside SANSession<br/>Zero-torch core · 99/99 unit tests pass", st["kpi_sub"]),
        Paragraph("87 total verified proofs (0 sorry)<br/>Runtime guards tied directly to theorems", st["kpi_sub"]),
        Paragraph("Exact state potentials + LTV NLL<br/>−43% MAE on 120 unseen 2×2 tasks", st["kpi_sub"]),
    ]]
    kpi_tbl = Table(kpi_data, colWidths=[content_w / 3.0] * 3)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_KPI_BG),
        ("BOX", (0, 0), (-1, -1), 0.75, C_KPI_BORDER),
        ("LINEBEFORE", (1, 0), (1, -1), 0.75, C_KPI_BORDER),
        ("LINEBEFORE", (2, 0), (2, -1), 0.75, C_KPI_BORDER),
        ("TOPPADDING", (0, 0), (-1, 0), 5.0),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 1.0),
        ("TOPPADDING", (0, 1), (-1, 1), 0.5),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 5.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 5))

    story.append(Paragraph("Why H-ASA Exists — and How It Works in Three Steps", st["h2"]))
    story.append(Paragraph(
        "Autonomous symbolic learners (<b>Crystal</b> models) recover compact physical laws but stall at representation "
        "ceilings when key descriptors are absent. Large pretrained models and human domain tips (<b>Fluid</b> models "
        "and External Knowledge Injection, <b>EKI</b>) leap those ceilings yet memorize assay shortcuts, violate physical "
        "symmetries, or collapse under bad advice. <b>H-ASA</b> applies recursive <i>Auftragstaktik</i> (mission command): "
        "the hierarchy lives strictly <b>outside</b> the inner self-abstracting loop (<font name='DV-Mono' size='7.6'>SANSession</font>), "
        "delegating search downwards while locking statistical acceptance in an immutable Tier 0 courtroom.",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>1. Seal the Gate &amp; Shadow (Tier 0):</b> Locks untouched <font name='DV-Mono' size='7.5'>val_confirm</font> "
        "and test vaults, an anytime Telescoping Kraft MDL budget, and a parallel zero-EKI first-principles shadow. "
        "External priors pay a +2-bit skepticism tax and face worst-subgroup regret vetoes.",
        st["step"],
    ))
    story.append(Paragraph(
        "<b>2. Diagnose &amp; Dispatch Specialists (Tiers 1–2):</b> Tier 1 reads residual critics "
        "(<font name='DV-Mono' size='7.5'>r_BB</font>), overfit/symmetry flags, and a 2D MaturityPolicy to route "
        "blind Tier 2 workers: 2A Crystal discovery, 2B Parallel EKI fusion, 2C Symmetry reformulation, and 2D Visionary escape.",
        st["step"],
    ))
    story.append(Paragraph(
        "<b>3. Consolidate, Audit &amp; Direct Acquisition (Tier 3 → Tier 0):</b> Tier 3 blends orthogonal Crystal and "
        "Fluid pillars via James–Stein damped convex mixing or Red Plenty worst-group Kantorovich optimization, submits "
        "every candidate to Tier 0, and invokes <font name='DV-Mono' size='7.5'>ExperimentalDirectionHead</font> to rank next measurements.",
        st["step"],
    ))

    story.append(Spacer(1, 3))
    story.append(_centered_fig(FIG_DIR / "fig1_architecture_overview.png", content_w * 0.94, 3.35 / 7.1))
    story.append(Paragraph(
        "<b>Figure 1 | H-ASA v0.5.1 architectural blueprint.</b> <b>a,</b> Strict four-tier external loop: Tier 1 directs "
        "blind Tier 2 specialists and Tier 3 consolidation, while every candidate and active-doubt eviction returns "
        "through Tier 0's immutable gates. <b>b,</b> Four core modeling and acquisition layers in "
        "<font name='DV-Mono' size='7.0'>san/hasa/</font> enforcing symmetry, assay transfer, and goal-oriented discovery.",
        st["caption"],
    ))

    story.append(_specialist_box(
        "FOR SPECIALISTS — STRICT EXTERNAL SEPARATION, VALIDATION HYGIENE &amp; ZERO-TORCH CORE",
        [
            "<b>H- sits strictly outside inner ASA:</b> <font name='DV-Mono' size='7.0'>HASAOrchestrator</font> wraps "
            "<font name='DV-Mono' size='7.0'>SANSession</font> as a black-box Tier 2A worker without changing default SAN API behavior.",
            "<b>Anti-leakage split contract:</b> Specialists train on <font name='DV-Mono' size='7.0'>train</font> and "
            "screen on <font name='DV-Mono' size='7.0'>val_screen</font> only; Tier 0 gates untouched "
            "<font name='DV-Mono' size='7.0'>val_confirm</font> under cumulative Telescoping Kraft penalties.",
            "<b>Pure-NumPy boundary:</b> <font name='DV-Mono' size='7.0'>import san.hasa</font> carries zero PyTorch or "
            "SciPy top-level imports (neural state potentials import lazily only when instantiated).",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 2: CORE MECHANISMS, MODELING ABSTRACTIONS & FORMAL GUARANTEES
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Core Mechanisms, Modeling Abstractions &amp; Formal Guarantees", st["h2"]))
    story.append(Paragraph(
        "Blind biophysics audits exposed four concrete failure modes of naive hierarchical wrappers: greedy cold-start "
        "starvation, wild-type-asymmetric mutation memorization, epistemic-only uncertainty blowups, and cross-assay "
        "negative transfer. H-ASA v0.4.0–v0.5.1 solves these through five domain-general mechanisms tied to Lean 4 proofs.",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>Warm-Started Crystal &amp; Native State Potentials:</b> <font name='DV-Mono' size='7.5'>SANSession.warm_start_physical_basis()</font> "
        "permutation-equivariantly screens and block-admits a regularized physical basis under one Kraft gate, eliminating "
        "cold-start starvation. For state-change targets (e.g., mutations A→B), <font name='DV-Mono' size='7.5'>SymbolicStatePotential</font> "
        "(native Tier 2A <font name='DV-Mono' size='7.5'>StatePotentialASAWorker</font> in v0.5.1) and "
        "<font name='DV-Mono' size='7.5'>NeuralStatePotential</font> enforce y(i, A→B) = E(c_i, s(i, B)) − E(c_i, s(i, A)) "
        "with all-pairs augmentation (exact 2σ² mutant-pair variance) and Tobit censoring — yielding exact <b>0.000</b> "
        "self-bias, antisymmetry, and Hess's Law cycle error by construction.",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>Parallel EKI, LTV Uncertainty &amp; Nuisance/Red-Plenty Consolidation:</b> Tier 2B "
        "(<font name='DV-Mono' size='7.5'>ParallelEKIScoutWorker</font>) prunes duplicate echo chambers (Lean F31, "
        "r ≥ 0.995), fuses orthogonal pillars via zero-intercept simplex or contrast-ridge weights, and computes exact "
        "Law-of-Total-Variance σ²_tot = Σ w_k σ²_k + Σ w_k (μ_k − μ̄)² with v0.5.1 sign-symmetric sibling-informed "
        "heteroscedastic proxies when a pillar lacks native σ. Residual hypersphere discovery plus "
        "<font name='DV-Mono' size='7.5'>NuisanceFactorizedModel</font> fits y = f_univ(x) + g_nuis(a) (dropped at test, "
        "guarded by R² ≤ 0.75 collinearity orthogonalization), while Tier 3 unifies James–Stein damping, Red Plenty "
        "worst-group Kantorovich continuous mixing, Novozhilov context partitioning, and reversible drift revision.",
        st["body"],
    ))

    story.append(Spacer(1, 2))
    story.append(_centered_fig(FIG_DIR / "fig2_theory_and_ablations.png", content_w * 0.95, 2.85 / 7.1))
    story.append(Paragraph(
        "<b>Figure 2 | Formal Lean 4 proof coverage and real-data ablations.</b> <b>a,</b> Compiler-verified Lean 4.16.0 "
        "proof suite (<font name='DV-Mono' size='7.0'>0 sorry</font>, standard axioms only): 42 H-ASA-specific theorems "
        "plus 45 core ASA/Meta/Generative theorems govern runtime guards. <b>b,</b> Locked MegaScale "
        "<font name='DV-Mono' size='7.0'>test0</font> (51 unseen proteins, 51,545 mutants): warm Crystal cuts MAE "
        "0.622→0.528, state potentials erase 0.81 kcal/mol antisymmetry error, LTV slashes NLL 18.10→1.34b, and Full "
        "H-ASA beats ParallelEKI alone (p = 0.982, 15% Crystal weight).",
        st["caption"],
    ))

    tbl2_data = [
        [Paragraph("H-ASA Layer / Module", st["th"]),
         Paragraph("Key Primitives", st["th"]),
         Paragraph("Formal / Statistical Guarantee", st["th"]),
         Paragraph("Verified Empirical Effect", st["th"])],
        [Paragraph("<b>Tier 0 Gatekeeper</b><br/><font size='6.2' color='#64748B'>gates.py, types.py</font>", st["td"]),
         Paragraph("Kraft MDL, Overfit/Symmetry Veto, Shadow + Active Doubt", st["td"]),
         Paragraph("Anytime FWER control; +2b EKI skepticism; ≤20% group regret", st["td"]),
         Paragraph("Blocks 3/4 real-protein GIGO traps at +2.6 ms/cycle (0 extra fits)", st["td"])],
        [Paragraph("<b>Tier 1 Director</b><br/><font size='6.2' color='#64748B'>director.py, router.py</font>", st["td"]),
         Paragraph("SelfAbstractingDirector, DirectorCritic, MaturityPolicy", st["td"]),
         Paragraph("HASADirectingTheory (10 Lean thms): finite-budget routing", st["td"]),
         Paragraph("−43% MAE on 120 unseen tasks; +0.360 net utility vs. fixed rules", st["td"])],
        [Paragraph("<b>Tier 2A Crystal / State</b><br/><font size='6.2' color='#64748B'>state_potential.py</font>", st["td"]),
         Paragraph("Warm-start SANSession, StatePotentialASAWorker, Tobit", st["td"]),
         Paragraph("FirstPrinciplesLayer1 (7 thms); exact 0.000 selfBias &amp; antisym", st["td"]),
         Paragraph("Cold→Warm Crystal 0.622→0.528 MAE; earns 15% Tier-3 weight", st["td"])],
        [Paragraph("<b>Tier 2B Parallel EKI</b><br/><font size='6.2' color='#64748B'>orchestrator.py</font>", st["td"]),
         Paragraph("F31 prune, simplex/contrast-ridge, LTV + sibling proxy", st["td"]),
         Paragraph("ParallelEKITheory (15 thms): ambiguity, F31 MDL, no overshoot", st["td"]),
         Paragraph("LTV NLL 18.10→1.34b (test0); sibling proxy −0.072b (blind test)", st["td"])],
        [Paragraph("<b>Tier 3 Red Plenty / NF</b><br/><font size='6.0' color='#64748B'>red_plenty.py, kantorovich_novozhilov.py</font>", st["td"]),
         Paragraph("DampedConvex, KantorovichGroup, NuisanceFactorizedModel", st["td"]),
         Paragraph("James–Stein shrinkage; worst-cluster guard; R²≤0.75 theft guard", st["td"]),
         Paragraph("Domainome transfer 0.363→0.4903 ρ (522 domains, beats ESM-2)", st["td"])],
        [Paragraph("<b>Direction &amp; Exploration</b><br/><font size='6.2' color='#64748B'>experimental_direction.py</font>", st["td"]),
         Paragraph("Oblique EIG, Attia target op., exact DFS, Weitzman index", st["td"]),
         Paragraph("HorizonExploration (10 thms); exact 0.5-bit EIG; 0/400 regret", st["td"]),
         Paragraph("+56% to +97% MSE drop &amp; 0.0% cat. rate across 4 blinded tests", st["td"])],
    ]
    tbl2 = Table(tbl2_data, colWidths=[content_w * 0.21, content_w * 0.26, content_w * 0.27, content_w * 0.26])
    tbl2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TBL_HEAD),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_TBL_ALT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, C_TBL_RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.0),
    ]))
    story.append(tbl2)

    # =========================================================================
    # PAGE 3: RECURSIVE DIRECTION, GIGO DEFENSES, ACQUISITION & HONEST SCORECARD
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Recursive Direction, GIGO Defenses, Acquisition &amp; Honest Scorecard", st["h2"]))

    story.append(Paragraph(
        "<b>Recursive Self-Abstracting Direction:</b> Rather than hardcoding search heuristics, "
        "<font name='DV-Mono' size='7.5'>SelfAbstractingDirector</font> compresses past episodes and human tips into "
        "compact symbolic routing laws (<b>34 bits</b> total across all actions on the 2×2 falsification suite). Across "
        "120 unseen tasks from six unseen families, it matches human-hinted flat accuracy with zero test-time hints "
        "(<b>0.593 vs. 0.595 MAE</b>), beats fixed heuristics by +0.360 utility at 2.6× lower wall time, and resists "
        "deliberately misleading hints (<b>0.615</b> vs. flat collapse to <b>1.189 MAE</b>).",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>Standard GIGO Defenses &amp; Oblique Experimental Direction:</b> Always-on Tier-0 skepticism defaults "
        "(+2b EKI resistance, live zero-EKI shadow, Active Doubt &gt;20% subgroup regret veto and eviction; +2.6 ms/cycle) "
        "reject random projections (−85b), cluster-shift poisons (−19,822b), and subgroup shortcuts (−3,576b) on real "
        "proteins. Downstream, <font name='DV-Mono' size='7.5'>ExperimentalDirectionHead</font> treats existing datasets "
        "as oblique completed experiments — combining Attia target operators, exact finite-menu DFS (0/400 regret), "
        "cross-fitted null calibration (collapsing p=80 null projection R² from 1.000 to 0.00078 at 5% FPR), and Weitzman "
        "Pandora's Box probes to deliver +56%–97% realized MSE drops with <b>0.0% catastrophic error</b> across four blinded suites.",
        st["body"],
    ))

    story.append(Spacer(1, 2))
    story.append(_centered_fig(FIG_DIR / "fig3_director_and_acquisition.png", content_w * 0.94, 2.95 / 7.1))
    story.append(Paragraph(
        "<b>Figure 3 | Learned routing resilience and blinded experimental acquisition.</b> <b>a,</b> 2×2 falsification "
        "benchmark (120 unseen tasks, 6 unseen families): the 34-bit learned director matches human-hinted accuracy without "
        "test hints and resists misleading advice that collapses flat solvers. <b>b,</b> Blinded four-scenario acquisition "
        "benchmark: H-ASA probe-confirm-reconsider tracks the exact oracle closely with 0.0% catastrophic error.",
        st["caption"],
    ))

    def _vtag(label: str, col: colors.Color) -> Paragraph:
        return Paragraph(f"<font color='{col.hexval()}'><b>{label}</b></font>", st["td"])

    v_data = [
        [Paragraph("Component / Audit", st["th"]),
         Paragraph("Verdict", st["th"]),
         Paragraph("Verified Outcome on Real &amp; Synthetic Benchmarks", st["th"])],
        [Paragraph("<b>Warm Crystal, StatePot &amp; Tier 3</b>", st["td"]),
         _vtag("Major win", C_WIN),
         Paragraph("Fixes cold-start starvation (0.622→0.528 MAE); exact 0.000 symmetry; earns 15% Crystal weight on MegaScale test0 and beats ParallelEKI alone (p=0.982).", st["td"])],
        [Paragraph("<b>LTV Uncertainty + Sibling Proxy</b>", st["td"]),
         _vtag("Major win", C_WIN),
         Paragraph("Slashes test0 NLL 18.10→1.34b (DetAUROC 0.655→0.835); v0.5.1 sibling proxy cuts blind test_locked NLL −0.072b (1.448→1.375b) &amp; restores Cov90 (0.900).", st["td"])],
        [Paragraph("<b>Director + Oblique Direction Head</b>", st["td"]),
         _vtag("Major win", C_WIN),
         Paragraph("34-bit director adds +0.360 utility over fixed heuristics &amp; resists bad hints; adaptive acquisition gains +56%–97% MSE drop with 0.0% catastrophic rate.", st["td"])],
        [Paragraph("<b>Nuisance Factorization + Guard</b>", st["td"]),
         _vtag("Clean win", C_WIN),
         Paragraph("Reverses MegaScale→Domainome transfer (−0.126→+0.001 ρ vs. ESM-2 across 522 domains); v0.5.1 R²≤0.75 orthogonalization prevents signal theft.", st["td"])],
        [Paragraph("<b>3D Structure Representation Wall</b>", st["td"]),
         _vtag("Honest boundary", C_BOUND),
         Paragraph("On 4-protein blind overlap, sequence+3D-handcrafted H-ASA trails 3D inverse-folding ThermoStack_Grand (0.465 vs. 0.423 MAE), yet an 85/15 blend reaches 0.413.", st["td"])],
        [Paragraph("<b>Tier-0 GIGO on Subtle Tail Blowup</b>", st["td"]),
         _vtag("Honest boundary", C_BOUND),
         Paragraph("Blocks 3/4 real-protein GIGO traps outright; one unclipped interaction helping val_confirm (+105b) passed until superseded by the clipped physical law (+39b).", st["td"])],
        [Paragraph("<b>Hard Novozhilov Split &amp; Assay Clash</b>", st["td"]),
         _vtag("Negative result", C_NEG),
         Paragraph("Hard natural/de-novo Novozhilov splitting slightly trailed pooled Boltzmann on Domainome (0.4891 vs. 0.4903 ρ); yeast hydrophobic degron clash remains unresolved.", st["td"])],
    ]
    v_tbl = Table(v_data, colWidths=[content_w * 0.285, content_w * 0.145, content_w * 0.570])
    v_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TBL_HEAD),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_TBL_ALT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, C_TBL_RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.7),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.0),
    ]))
    story.append(v_tbl)

    # =========================================================================
    # PAGE 4: OPEN BOUNDARIES, FUTURE DIRECTIONS, CREDIT, PROMPT & PROVENANCE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Open Boundaries &amp; Future Directions", st["h2"]))
    story.append(Paragraph(
        "H-ASA v0.5.1 shows that external hierarchical self-abstraction can improve predictive accuracy, enforce exact "
        "physical symmetries, calibrate ensemble uncertainty, and resist misleading priors — without claiming universal "
        "dominance or breaking representation walls for free. Four concrete directions define the next research frontier:",
        st["body"],
    ))

    story.append(Paragraph(
        "•  <b>(a) Highest-value existing datasets &amp; representations to ingest first:</b> Both blind protein audits "
        "and the live <font name='DV-Mono' size='7.5'>FutureDirectionHead</font> diagnosed an atomic 3D inverse-folding "
        "representation wall (estimated, not yet demonstrated inside H-ASA). Ingesting frozen 3D inverse-folding "
        "embeddings (ProteinMPNN / ThermoMPNN-class geometric features) alongside multi-assay abundance and binding "
        "benchmarks (Domainome 1.0, ProteinGym, BindingGym) as orthogonal Tier 2B pillars is the highest-leverage "
        "zero-wet-lab unlock.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>(b) Highest-marginal-utility new measurements (oblique experimental acquisition):</b> Rather than repeating "
        "collinear single-site destabilizing scans, H-ASA's oblique residual analysis prioritizes (i) matched cross-assay "
        "calibration panels measuring folding ΔΔG and cellular abundance on identical domains to disentangle proteolysis "
        "and hydrophobic degron physics, and (ii) targeted stabilizing and buried-core double mutants where tail errors "
        "and epistasis concentrate.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>(c) Low-probability, high-impact exploratory probes (Weitzman over-the-horizon):</b> Run cheap, "
        "strictly budgeted Weitzman reservation-price probes on (i) cross-domain transfer of a learned "
        "<font name='DV-Mono' size='7.5'>SelfAbstractingDirector</font> from protein biophysics to regulatory genomics "
        "and materials chemistry, (ii) online reversible drift revision (<font name='DV-Mono' size='7.5'>KantorovichNovozhilovAbstractor</font>) "
        "on streaming assays, and (iii) nested macro-invariant escapes (<font name='DV-Mono' size='7.5'>san.visionary</font>) "
        "gated by untouched <font name='DV-Mono' size='7.5'>val_confirm</font>.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>(d) Unresolved modeling &amp; theoretical walls:</b> Extend Lean 4 proofs from linear/Gaussian/convex "
        "regimes to non-convex neural state potentials; build domain-general OOD tail-blowup detectors that catch subtle "
        "unclipped interactions beyond <font name='DV-Mono' size='7.5'>val_confirm</font> support; replace brittle hard "
        "Novozhilov partitions with smooth context-gated mixtures; and benchmark recursive directing across heterogeneous "
        "scientific benchmarks under matched compute.",
        st["bullet"],
    ))

    story.append(Spacer(1, 5))
    story.append(_specialist_box(
        "FOR SPECIALISTS — HOW TO INVOKE &amp; AUDIT H-ASA v0.5.1 REPRODUCIBLY",
        [
            "<b>Drop-in orchestration:</b> Configure <font name='DV-Mono' size='7.0'>MissionSpec</font> (GIGO defaults on) "
            "and run <font name='DV-Mono' size='7.0'>HASAOrchestrator(spec, workers=[StatePotentialASAWorker(...), "
            "ParallelEKIScoutWorker(...)]).run(...)</font> with strict <font name='DV-Mono' size='7.0'>val_screen</font> "
            "vs. <font name='DV-Mono' size='7.0'>val_confirm</font> separation.",
            "<b>Verification suite:</b> Run <font name='DV-Mono' size='7.0'>pytest tests/test_hasa*.py "
            "tests/test_red_plenty*.py tests/test_experimental_direction*.py</font> (99/99 passing, pure CPU) and "
            "re-verify all 87 Lean 4.16.0 proofs via <font name='DV-Mono' size='7.0'>lake build</font>.",
        ],
        st, content_w,
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("Credit to Prior Science", st["h2"]))
    story.append(Paragraph(
        "H-ASA builds directly on foundational theory and open scientific datasets: ensemble ambiguity decomposition "
        "(Krogh &amp; Vedelsby, 1995); Minimum Description Length and Kraft coding (Rissanen, 1978; Barron, Rissanen &amp; "
        "Yu, 1998); James–Stein shrinkage (James &amp; Stein, 1961); censored Tobit regression (Tobin, 1958); Pandora's Box "
        "optimal search (Weitzman, 1979); optimal-planning shadow prices, iterative aggregation-disaggregation, and "
        "proximal steps (Kantorovich, 1939; Novozhilov, 1967; Dudkin &amp; Ershov, 1965; Gol'shtein &amp; Tret'yakov, "
        "1979); goal-oriented experimental design (Attia et al., 2018); protein language modeling (ESM-2, Lin et al., "
        "2023); and the public protein stability and abundance datasets of the Rocklin lab (MegaScale, Tsuboyama et al., "
        "2023; MGnify Stability) and Lehner lab (Domainome 1.0, Beltran et al., 2025). No novelty or breakthrough claims "
        "are made.",
        st["body"],
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("Relevant User Prompt", st["h2"]))
    prompt_tbl = Table(
        [[Paragraph(
            "\"OK. can you review the HASA arcihtecture and write a 4 page pdf about it? "
            "just to describe what it is and what are the key aspects of it\"",
            st["prompt"],
        )]],
        colWidths=[content_w],
    )
    prompt_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_PROMPT_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, C_TBL_RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(prompt_tbl)

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.8, color=C_TBL_RULE, spaceAfter=6))

    prov_left = Paragraph(
        "<b>Codebase &amp; Architecture Provenance</b><br/>"
        "Repository: <font name='DV-Mono' size='6.8'>jutaipal/self-abstracting-networks</font><br/>"
        "Branch / Tag: <font name='DV-Mono' size='6.8'>h-asa-recursive-director</font> · "
        "<font name='DV-Mono' size='6.8'>hasa-v0.5.1</font> (<font name='DV-Mono' size='6.8'>ce018e3</font>)<br/>"
        "Package: 16 modules in <font name='DV-Mono' size='6.8'>san/hasa/</font> (zero-torch top-level import)<br/>"
        "Paid external API cost: $0.00",
        st["footer"],
    )
    prov_right = Paragraph(
        "<b>Verification &amp; Primary Data Artifacts</b><br/>"
        "Unit tests: <b>99/99</b> passing · Formal proofs: <b>87</b> Lean 4.16.0 thms (<b>0 sorry</b>)<br/>"
        "JSON logs: <font name='DV-Mono' size='6.5'>hasa_v050_unified_ablations.json</font>, "
        "<font name='DV-Mono' size='6.5'>hasa_v033_biophysics_audit.json</font>,<br/>"
        "<font name='DV-Mono' size='6.5'>hasa_2x2_synthetic_falsification.json</font>, "
        "<font name='DV-Mono' size='6.5'>direction_head_blinded_benchmark.json</font><br/>"
        "Repro: <font name='DV-Mono' size='6.5'>experiments/generate_hasa_architecture_figures.py</font> &amp; "
        "<font name='DV-Mono' size='6.5'>build_hasa_architecture_pdf.py</font>",
        st["footer"],
    )
    prov_tbl = Table([[prov_left, prov_right]], colWidths=[content_w * 0.48, content_w * 0.52])
    prov_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(prov_tbl)

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return OUT_PDF


if __name__ == "__main__":
    p = build_pdf()
    print("Built PDF:", p)
