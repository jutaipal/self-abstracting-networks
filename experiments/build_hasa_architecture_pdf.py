#!/usr/bin/env python3
"""Build the strictly 5-page generalized Nature-style Architecture Review PDF for H-ASA v0.5.1.

Covers the domain-agnostic architecture across DNA sequences (the original use case),
proteins, text/prose, music, images/handwriting, physics/astronomy/quantum systems, and games.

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

# Register full-Unicode DejaVuSans TTF family (zero missing-glyph boxes)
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
            "title", fontName="DV-Bold", fontSize=16.2, leading=19.2,
            textColor=C_CHARCOAL, spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", fontName="DV", fontSize=8.8, leading=12.2,
            textColor=C_SLATE, spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "h2", fontName="DV-Bold", fontSize=10.3, leading=13.0,
            textColor=C_NAVY, spaceBefore=3.5, spaceAfter=3.2,
        ),
        "body": ParagraphStyle(
            "body", fontName="DV", fontSize=8.25, leading=11.45,
            textColor=C_BODY, alignment=TA_LEFT, spaceAfter=3.5,
        ),
        "step": ParagraphStyle(
            "step", fontName="DV", fontSize=8.05, leading=11.0,
            textColor=C_BODY, leftIndent=10, firstLineIndent=-10, spaceAfter=2.4,
        ),
        "bullet": ParagraphStyle(
            "bullet", fontName="DV", fontSize=8.1, leading=11.2,
            textColor=C_BODY, leftIndent=10, firstLineIndent=-7, spaceAfter=2.8,
        ),
        "caption": ParagraphStyle(
            "caption", fontName="DV", fontSize=7.3, leading=9.7,
            textColor=C_SLATE, spaceBefore=2.2, spaceAfter=4.5,
        ),
        "kpi_val": ParagraphStyle(
            "kpi_val", fontName="DV-Bold", fontSize=12.0, leading=14.3,
            textColor=C_TEAL, alignment=TA_CENTER, spaceAfter=1.0,
        ),
        "kpi_sub": ParagraphStyle(
            "kpi_sub", fontName="DV", fontSize=7.0, leading=9.1,
            textColor=C_SLATE, alignment=TA_CENTER,
        ),
        "spec_title": ParagraphStyle(
            "spec_title", fontName="DV-Bold", fontSize=7.4, leading=9.6,
            textColor=C_TEAL, spaceAfter=1.8,
        ),
        "spec_body": ParagraphStyle(
            "spec_body", fontName="DV", fontSize=7.3, leading=9.8,
            textColor=C_BODY, spaceAfter=1.1,
        ),
        "th": ParagraphStyle(
            "th", fontName="DV-Bold", fontSize=7.0, leading=8.9,
            textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "td", fontName="DV", fontSize=6.8, leading=8.75,
            textColor=C_BODY,
        ),
        "prompt": ParagraphStyle(
            "prompt", fontName="DV-Oblique", fontSize=7.75, leading=10.5,
            textColor=C_SLATE, spaceAfter=2.0,
        ),
        "footer": ParagraphStyle(
            "footer", fontName="DV", fontSize=6.95, leading=9.3,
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
        ("TOPPADDING", (0, 0), (-1, 0), 4.0),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 4.0),
        ("TOPPADDING", (0, 1), (-1, -1), 0.9),
        ("BOTTOMPADDING", (0, 0), (-1, -2), 0.9),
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
                          "H-ASA v0.5.1 · General Architecture Review (DNA, Proteins, Text, Music, Images, Physics & Games)")
        canvas.setStrokeColor(C_TBL_RULE)
        canvas.setLineWidth(0.6)
        canvas.line(0.72 * inch, h - 0.45 * inch, w - 0.72 * inch, h - 0.45 * inch)
    canvas.setStrokeColor(C_TBL_RULE)
    canvas.setLineWidth(0.6)
    canvas.line(0.72 * inch, 0.45 * inch, w - 0.72 * inch, 0.45 * inch)
    canvas.drawString(0.72 * inch, 0.32 * inch,
                      "Self-Abstracting Networks (jutaipal/self-abstracting-networks · branch h-asa-recursive-director)")
    canvas.drawRightString(w - 0.72 * inch, 0.32 * inch, f"Page {page_num} of 5")
    canvas.restoreState()


def _centered_fig(path: Path, width: float, aspect_h_over_w: float) -> Image:
    img = Image(str(path), width=width, height=width * aspect_h_over_w)
    img.hAlign = "CENTER"
    return img


def build_pdf() -> Path:
    st = _styles()
    margin_x = 0.72 * inch
    margin_y = 0.55 * inch
    content_w = letter[0] - 2 * margin_x  # 7.06 in

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=margin_y,
        bottomMargin=margin_y,
        title="Hierarchical Adversarial Self-Abstraction (H-ASA) v0.5.1 General Architecture Review",
        author="Self-Abstracting Networks Research Thread",
    )

    story = []

    # =========================================================================
    # PAGE 1: GENERAL ARCHITECTURE OVERVIEW (FROM DNA TO ANY SCIENTIFIC DOMAIN)
    # =========================================================================
    story.append(Paragraph("SELF-ABSTRACTING NETWORKS  ·  GENERAL ARCHITECTURE REVIEW  ·  H-ASA v0.5.1", st["kicker"]))
    story.append(Paragraph("Hierarchical Adversarial Self-Abstraction (H-ASA)", st["title"]))
    story.append(Paragraph(
        "A domain-agnostic, proof-backed discovery architecture that evolved from DNA regulatory motif analysis into a "
        "general scientific engine spanning proteins, text, music, images, physics, astronomy, quantum systems, and "
        "strategic games — separating strategic search from immutable statistical acceptance.",
        st["subtitle"],
    ))

    kpi_data = [[
        Paragraph("4 Tiers · 16 Modules", st["kpi_val"]),
        Paragraph("7+ Scientific Domains", st["kpi_val"]),
        Paragraph("0 / 42 Null FWER", st["kpi_val"]),
    ], [
        Paragraph("External hierarchy outside SANSession<br/>Zero-torch core · 99/99 unit tests pass", st["kpi_sub"]),
        Paragraph("DNA · Proteins · Text · Music · Images<br/>Physics · Astronomy · Quantum · Games", st["kpi_sub"]),
        Paragraph("Zero false discoveries across cross-domain<br/>null controls · 129 Lean 4 theorems", st["kpi_sub"]),
    ]]
    kpi_tbl = Table(kpi_data, colWidths=[content_w / 3.0] * 3)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_KPI_BG),
        ("BOX", (0, 0), (-1, -1), 0.75, C_KPI_BORDER),
        ("LINEBEFORE", (1, 0), (1, -1), 0.75, C_KPI_BORDER),
        ("LINEBEFORE", (2, 0), (2, -1), 0.75, C_KPI_BORDER),
        ("TOPPADDING", (0, 0), (-1, 0), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 1.0),
        ("TOPPADDING", (0, 1), (-1, 1), 0.5),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 4.5))

    story.append(Paragraph("Why H-ASA Exists — and How It Works Across Modalities", st["h2"]))
    story.append(Paragraph(
        "Self-Abstracting Networks began in <b>DNA sequence genomics</b> (discovering transcription-factor motifs and "
        "regulatory spacing rules from sparse binding data, extending Autoseed), where a universal scientific tension "
        "quickly emerged. Compact first-principles learners (<b>Crystal</b> models) recover transparent laws that "
        "generalize out of distribution, yet stall when decisive variables are absent from the feature table. Conversely, "
        "large pretrained models and external domain hints (<b>Fluid</b> models and External Knowledge Injection, "
        "<b>EKI</b>) leap representation walls yet memorize shortcuts, violate physical symmetries, or collapse under bad "
        "advice. <b>H-ASA</b> applies recursive <i>Auftragstaktik</i> (mission command): the hierarchical director sits "
        "strictly <b>outside</b> the inner self-abstractor (<font name='DV-Mono' size='7.5'>SANSession</font> / "
        "<font name='DV-Mono' size='7.5'>LayerCakeAbstractor</font>), delegating strategy downwards while locking "
        "acceptance in an immutable Tier 0 courtroom.",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>1. Seal the Gate &amp; First-Principles Shadow (Tier 0):</b> Locks untouched "
        "<font name='DV-Mono' size='7.4'>val_confirm</font> and test vaults, an anytime Telescoping Kraft MDL bit budget, "
        "and a live zero-EKI shadow. External priors pay a +2-bit skepticism tax and face worst-subgroup regret vetoes.",
        st["step"],
    ))
    story.append(Paragraph(
        "<b>2. Diagnose &amp; Dispatch Specialists (Tiers 1–2):</b> Tier 1 reads residual critics "
        "(<font name='DV-Mono' size='7.4'>r_BB</font>), overfit/symmetry flags, and a 2D MaturityPolicy to dispatch blind "
        "Tier 2 workers: 2A Crystal discovery (Autoseed/Layer Cake/SAN), 2B Parallel EKI fusion, 2C Symmetry enforcement, "
        "and 2D Visionary Creativity / warp escape.",
        st["step"],
    ))
    story.append(Paragraph(
        "<b>3. Consolidate, Audit &amp; Direct Acquisition (Tier 3 → Tier 0):</b> Tier 3 blends orthogonal Crystal and "
        "Fluid pillars via James–Stein damping or Red Plenty worst-group Kantorovich optimization, returns every candidate "
        "to Tier 0, and invokes <font name='DV-Mono' size='7.4'>ExperimentalDirectionHead</font> to rank next datasets or experiments.",
        st["step"],
    ))

    story.append(Spacer(1, 2))
    story.append(_centered_fig(FIG_DIR / "fig1_architecture_overview.png", content_w * 0.92, 3.25 / 7.1))
    story.append(Paragraph(
        "<b>Figure 1 | Domain-agnostic H-ASA v0.5.1 blueprint.</b> <b>a,</b> External four-tier loop: Tier 1 directs "
        "blind Tier 2 specialists and Tier 3 consolidation, while every candidate and active-doubt eviction loops strictly "
        "through Tier 0. <b>b,</b> Four general representation and direction layers shared across sequence, visual, musical, "
        "physical, and graph domains.",
        st["caption"],
    ))

    story.append(_specialist_box(
        "FOR SPECIALISTS — STRICT EXTERNAL SEPARATION, VALIDATION HYGIENE &amp; ZERO-TORCH CORE",
        [
            "<b>H- sits strictly outside inner ASA:</b> <font name='DV-Mono' size='6.9'>HASAOrchestrator</font> wraps "
            "<font name='DV-Mono' size='6.9'>SANSession</font> and optional <font name='DV-Mono' size='6.9'>san.autoseed</font> "
            "as black-box Tier 2A workers without altering default SAN API behavior.",
            "<b>Anti-leakage split contract:</b> Specialists see <font name='DV-Mono' size='6.9'>train</font> and "
            "<font name='DV-Mono' size='6.9'>val_screen</font> only; Tier 0 gates untouched "
            "<font name='DV-Mono' size='6.9'>val_confirm</font> under cumulative Telescoping Kraft penalties.",
            "<b>Pure-NumPy boundary:</b> <font name='DV-Mono' size='6.9'>import san.hasa</font> carries zero PyTorch/SciPy "
            "top-level imports (neural state potentials and <font name='DV-Mono' size='6.9'>autoseed_graph</font> load lazily).",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 2: CORE MECHANISMS & DOMAIN-GENERAL MODELING ABSTRACTIONS
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Core Mechanisms &amp; Domain-General Modeling Abstractions", st["h2"]))
    story.append(Paragraph(
        "Stress-testing H-ASA across biological sequences, molecular stability, astrophysics, and games isolated five "
        "modality-independent mechanisms — each tied directly to compiler-checked Lean 4 theorems — that replace brittle "
        "one-off heuristics with general statistical primitives.",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>Warm-Started Crystal, Autoseed/Layer Cake &amp; State Potentials:</b> For discrete sequences, grids, and "
        "labelled graphs, <font name='DV-Mono' size='7.4'>san.autoseed</font> exposes Huddinge-1 motif discovery and the "
        "hierarchical <font name='DV-Mono' size='7.4'>LayerCakeAbstractor</font> (CMI residual peeling, backtracking, "
        "confounder subtraction, 1-bit Crystal/Fluid MDL gate). For tabular and physical laws, "
        "<font name='DV-Mono' size='7.4'>SANSession.warm_start_physical_basis()</font> eliminates greedy cold-start "
        "starvation under one Kraft gate, while <font name='DV-Mono' size='7.4'>StatePotentialASAWorker</font> and "
        "<font name='DV-Mono' size='7.4'>NeuralStatePotential</font> enforce exact difference symmetries "
        "y(A→B) = E(c, B) − E(c, A) (exact <b>0.000</b> self-bias, antisymmetry, and path independence) with all-pairs "
        "augmentation and exact Tobit censored likelihood.",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>Parallel EKI, LTV Uncertainty &amp; Nuisance / Optimal-Planning Consolidation:</b> Tier 2B "
        "(<font name='DV-Mono' size='7.4'>ParallelEKIScoutWorker</font>) prunes redundant echo-chamber pillars (r ≥ 0.995), "
        "blends orthogonal pretrained/physics models via zero-intercept simplex or contrast-ridge weights, and propagates "
        "exact Law-of-Total-Variance uncertainty σ²_tot = Σ w_k σ²_k + Σ w_k (μ_k − μ̄)² with v0.5.1 sibling-informed "
        "heteroscedastic proxies when a pillar lacks native σ. Residual hypersphere discovery plus "
        "<font name='DV-Mono' size='7.4'>NuisanceFactorizedModel</font> separates universal laws from training-only assay "
        "or platform confounders (dropped cleanly at inference, guarded by R² ≤ 0.75 signal-theft orthogonalization), "
        "while Tier 3 unifies James–Stein damping, Red Plenty worst-group Kantorovich mixing, Novozhilov feedback-cost "
        "context partitioning, and causal online revision (<font name='DV-Mono' size='7.4'>san.itsa</font>).",
        st["body"],
    ))

    story.append(Spacer(1, 2))
    story.append(_centered_fig(FIG_DIR / "fig2_theory_and_crossdomain.png", content_w * 0.95, 2.82 / 7.1))
    story.append(Paragraph(
        "<b>Figure 2 | Complete Lean 4 verification coverage and cross-domain OOD gains.</b> <b>a,</b> 129 compiler-checked "
        "Lean 4 theorems (<font name='DV-Mono' size='6.9'>0 sorry</font>, standard axioms only) spanning core ASA/Meta/Gen "
        "(45), Autoseed Graph (31), Parallel EKI &amp; Directing (25), Horizon &amp; Layer 1 (17), and Red Plenty / KN (11). "
        "<b>b,</b> Out-of-distribution error reductions over matched black-box MLPs across real planetary orbits, exoplanets, "
        "galaxies, chess, Go, and proteins — with 0/42 false discoveries across all cross-domain null controls.",
        st["caption"],
    ))

    tbl2_data = [
        [Paragraph("H-ASA Layer / Module", st["th"]),
         Paragraph("Domain-General Primitives", st["th"]),
         Paragraph("Formal / Statistical Guarantee", st["th"]),
         Paragraph("Verified Cross-Domain Impact", st["th"])],
        [Paragraph("<b>Tier 0 Gatekeeper</b><br/><font size='6.0' color='#64748B'>gates.py, types.py</font>", st["td"]),
         Paragraph("Kraft MDL, Overfit/Symmetry Veto, Shadow + Active Doubt", st["td"]),
         Paragraph("Anytime FWER; +2b EKI skepticism; ≤20% worst-group regret", st["td"]),
         Paragraph("0/42 null FWER across physics/astro/games; blocks 3/4 protein GIGO traps", st["td"])],
        [Paragraph("<b>Tier 1 Director</b><br/><font size='6.0' color='#64748B'>director.py, router.py</font>", st["td"]),
         Paragraph("SelfAbstractingDirector, DirectorCritic, MaturityPolicy", st["td"]),
         Paragraph("HASADirectingTheory (10 Lean thms): finite-budget V-threshold", st["td"]),
         Paragraph("−43% MAE on 120 unseen tasks; +0.360 net utility over fixed rules", st["td"])],
        [Paragraph("<b>Tier 2A Crystal / Layer1</b><br/><font size='6.0' color='#64748B'>state_potential.py, autoseed</font>", st["td"]),
         Paragraph("Autoseed/Layer Cake, warm SANSession, StatePot + Tobit", st["td"]),
         Paragraph("Autoseed (31) + Layer1 (7); exact 0.000 selfBias &amp; antisym", st["td"]),
         Paragraph("10.7× OOD vs MLP on planets; 0.622→0.528 warm Crystal on proteins", st["td"])],
        [Paragraph("<b>Tier 2B Parallel EKI</b><br/><font size='6.0' color='#64748B'>orchestrator.py</font>", st["td"]),
         Paragraph("F31 prune, simplex/contrast-ridge, LTV + sibling proxy", st["td"]),
         Paragraph("ParallelEKITheory (15 thms): ambiguity, F31 MDL, no overshoot", st["td"]),
         Paragraph("LTV NLL 18.1→1.34b; sibling proxy −0.072b &amp; Cov90 0.900", st["td"])],
        [Paragraph("<b>Tier 3 Red Plenty / NF</b><br/><font size='6.0' color='#64748B'>red_plenty.py, k_n.py</font>", st["td"]),
         Paragraph("DampedConvex, KantorovichGroup, NuisanceFactorizedModel", st["td"]),
         Paragraph("James–Stein shrinkage; worst-cluster guard; R²≤0.75 theft guard", st["td"]),
         Paragraph("Domainome 0.363→0.490 ρ (522 domains); Chess OOD RMSE −26%", st["td"])],
        [Paragraph("<b>Direction &amp; Exploration</b><br/><font size='6.0' color='#64748B'>experimental_direction.py</font>", st["td"]),
         Paragraph("Oblique EIG, Attia target op., exact DFS, Weitzman index", st["td"]),
         Paragraph("HorizonExploration (10 thms); exact 0.5-bit EIG; 0/400 regret", st["td"]),
         Paragraph("+56% to +97% MSE drop &amp; 0.0% cat. error across 4 blinded suites", st["td"])],
    ]
    tbl2 = Table(tbl2_data, colWidths=[content_w * 0.21, content_w * 0.26, content_w * 0.26, content_w * 0.27])
    tbl2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TBL_HEAD),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_TBL_ALT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, C_TBL_RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.8),
    ]))
    story.append(tbl2)

    # =========================================================================
    # PAGE 3: GENERALIZING ACROSS 7 MODALITIES (DNA TO PHYSICS & ARTS)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Generalizing Across Seven Modalities: From DNA Sequences to Physics &amp; Arts", st["h2"]))
    story.append(Paragraph(
        "A core design requirement of SAN and H-ASA is that domain knowledge enters only through thin representation "
        "adapters or explicitly audited EKI pillars — never through hardcoded task logic inside Tier 0–3. Starting from "
        "<b>DNA regulatory sequences</b> (the original Autoseed use case), the identical statistical engine has been "
        "evaluated across <b>proteins, literary &amp; AI text, symbolic music, visual art &amp; handwriting, classical "
        "mechanics, quantum spins, observational astronomy, and board games</b>.",
        st["body"],
    ))

    story.append(Spacer(1, 1))
    story.append(_centered_fig(FIG_DIR / "fig3_modality_map_and_integrity.png", content_w * 0.95, 2.90 / 7.1))
    story.append(Paragraph(
        "<b>Figure 3 | Single shared SAN/H-ASA core across seven modalities and protein ablation deep dive.</b> "
        "<b>a,</b> Thin modality adapters map sequences, structures, text, audio/MIDI, images, physical observables, and "
        "graphs into the exact same Kraft-gated architecture. <b>b,</b> Locked MegaScale protein folding ablations "
        "(51 unseen proteins): every architectural layer contributes monotonically down to 0.493 MAE at exact 0.000 symmetry.",
        st["caption"],
    ))

    dom_data = [
        [Paragraph("Modality &amp; Benchmarks", st["th"]),
         Paragraph("Thin Adapter / Primitives", st["th"]),
         Paragraph("Verified Findings &amp; Honest Domain Boundaries", st["th"])],
        [Paragraph("<b>1. DNA Sequences (Origin)</b><br/><font size='6.0' color='#64748B'>HT-SELEX, PWM500, Sahu, DREAM</font>", st["td"]),
         Paragraph("Autoseed Huddinge-1 seeds, fuzzy PWMs, Layer Cake spacing/orientation, soft TFin3D priors", st["td"]),
         Paragraph("Recovers weak/masked TF motifs &amp; spacing syntax without clustering thresholds; <i>boundary:</i> rare 1-edit shoulders lacking an orthogonal flank or non-separable multi-site epistasis.", st["td"])],
        [Paragraph("<b>2. Proteins (Biophysics)</b><br/><font size='6.0' color='#64748B'>MegaScale, MGnify, Domainome</font>", st["td"]),
         Paragraph("WT-free State Potentials + Tobit, LTV uncertainty, Residual Hypersphere Nuisance Factorization", st["td"]),
         Paragraph("0.493 kcal/mol MAE &amp; exact 0.000 symmetry on MegaScale test0 (15% Crystal weight); beats ESM-2 across 522 Domainome domains (0.490 vs 0.363 naive); <i>boundary:</i> trails 3D inverse-folding ThermoStack (0.465 vs 0.423), though 85/15 blend reaches 0.413.", st["td"])],
        [Paragraph("<b>3. Text &amp; Literary Prose</b><br/><font size='6.0' color='#64748B'>RAID AI-text, Austen→Hemingway</font>", st["td"]),
         Paragraph("Layer Cake syntax/char n-grams, Signed Autoseed 4-axis style shift decomposition", st["td"]),
         Paragraph("RAID AI-text AUROC rises 0.500→0.741 using 4 interpretable syntax rules in 0.05 s; isolates 19th-C→Hemingway prose rupture (+8.0σ taboo inversion); <i>boundary:</i> short ambiguous snippets.", st["td"])],
        [Paragraph("<b>4. Music (Classical &amp; Guitar)</b><br/><font size='6.0' color='#64748B'>Mozart/Haydn quartets, G3 guitar</font>", st["td"]),
         Paragraph("16-symbol interval/tension streams, Level-2 motif_copy, Visionary PMI holes &amp; Anti-Fog", st["td"]),
         Paragraph("ASE closes within 1.2–1.9 bits/phrase of a 570k-bit Transformer at ~1,000× smaller MDL (420–650b; composer ID 0.922); <i>boundary:</i> omits polyphonic bass &amp; explicit tonal key state.", st["td"])],
        [Paragraph("<b>5. Images &amp; Handwriting</b><br/><font size='6.0' color='#64748B'>Omniglot, Anti-Cat, Anti-Vermeer</font>", st["td"]),
         Paragraph("SE(2) fiber-permuted dyadic shells, Ur-Autoseed curvelets, ASE stroke programs", st["td"]),
         Paragraph("Omniglot stroke recovery MAE 1.07→0.963 (36× smaller MDL than ConvVAE); 4.3×–5.4× OOD Anti-Cat/Anti-Vermeer at AntiFog 1.000; <i>boundary:</i> non-peaked natural-photo textures need fine polish.", st["td"])],
        [Paragraph("<b>6. Physics, Quantum &amp; Astro</b><br/><font size='6.0' color='#64748B'>Exoplanets, SDSS, SPARC, Ising</font>", st["td"]),
         Paragraph("Log-lens, square/abs_diff, continuous hinges, Kraft val_confirm (0/42 null FWER)", st["td"]),
         Paragraph("Rediscovers 1/r² (−1.992 log a) &amp; Equivalence Principle (10.7× better than MLP on unseen Solar System planets), SDSS (g−r) photo-z (−23% OOD), SPARC RAR knee (0.991→0.555), 6-qubit Ising (R² 0.02→0.945); <i>boundary:</i> periodic cos(Δφ) &amp; halo/MOND degeneracy.", st["td"])],
        [Paragraph("<b>7. Games &amp; Graphs</b><br/><font size='6.0' color='#64748B'>Chess KRK, 5×5 Go, connectomes</font>", st["td"]),
         Paragraph("abs_diff geometry, pos_part_prod chains, D₄ symmetry, Orbit–Stabilizer graph motifs", st["td"]),
         Paragraph("14-rule SAN beats 11.7k-param MLP on 5×5 Go liberties (0.446 vs 0.577); Crystal+Fluid cuts Chess KRK OOD RMSE 26%; <i>boundary:</i> unbounded k≥4 connectivity &amp; low-SNR Go win prediction (honest negative).", st["td"])],
    ]
    dom_tbl = Table(dom_data, colWidths=[content_w * 0.21, content_w * 0.25, content_w * 0.54])
    dom_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TBL_HEAD),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_TBL_ALT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, C_TBL_RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.6),
    ]))
    story.append(dom_tbl)

    # =========================================================================
    # PAGE 4: RECURSIVE DIRECTION, GIGO, ACQUISITION & ARCHITECTURAL VERDICT
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Recursive Direction, GIGO Defenses, Acquisition &amp; Honest Scorecard", st["h2"]))

    story.append(Paragraph(
        "<b>Recursive Self-Abstracting Direction:</b> Rather than hardcoding search heuristics, "
        "<font name='DV-Mono' size='7.4'>SelfAbstractingDirector</font> compresses past episodes and human tips into "
        "compact symbolic routing laws (<b>34 bits</b> total across all actions on the 2×2 falsification suite). Across "
        "120 unseen tasks from six unseen families, it matches human-hinted flat accuracy with zero test-time hints "
        "(<b>0.593 vs. 0.595 MAE</b>), beats fixed heuristics by +0.360 utility at 2.6× lower wall time, and resists "
        "deliberately misleading advice (<b>0.615</b> vs. flat collapse to <b>1.189 MAE</b>).",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>Standard GIGO Defenses &amp; Oblique Experimental Direction:</b> Always-on Tier-0 skepticism defaults "
        "(+2b EKI resistance, live zero-EKI shadow, Active Doubt &gt;20% subgroup regret veto and eviction; +2.6 ms/cycle) "
        "reject random projections (−85b), cluster-shift poisons (−19,822b), and subgroup shortcuts (−3,576b) on real "
        "benchmarks. Downstream, <font name='DV-Mono' size='7.4'>ExperimentalDirectionHead</font> treats existing datasets "
        "as oblique completed experiments — combining Attia target operators, exact finite-menu DFS (0/400 regret), "
        "cross-fitted null calibration (p=80 null R² collapsed 1.000→0.00078 at 5% FPR), and Weitzman Pandora's Box "
        "probes to deliver +56%–97% realized test MSE drops with <b>0.0% catastrophic error</b> across four blinded suites.",
        st["body"],
    ))

    story.append(Spacer(1, 2))
    story.append(_centered_fig(FIG_DIR / "fig4_director_and_acquisition.png", content_w * 0.94, 2.85 / 7.1))
    story.append(Paragraph(
        "<b>Figure 4 | Learned routing resilience and blinded experimental acquisition.</b> <b>a,</b> 2×2 falsification "
        "benchmark (120 unseen tasks, 6 unseen families): the 34-bit learned director matches human-hinted accuracy without "
        "test hints and resists misleading advice that breaks flat solvers. <b>b,</b> Blinded four-scenario acquisition "
        "benchmark (contrast sensors, enabling pairs, real wine chemistry, narrow-wins): probe-confirm-reconsider tracks "
        "the exact oracle closely with 0.0% catastrophic error.",
        st["caption"],
    ))

    def _vtag(label: str, col: colors.Color) -> Paragraph:
        return Paragraph(f"<font color='{col.hexval()}'><b>{label}</b></font>", st["td"])

    v_data = [
        [Paragraph("Component / Cross-Domain Audit", st["th"]),
         Paragraph("Verdict", st["th"]),
         Paragraph("Verified Outcome Across Real &amp; Synthetic Benchmarks", st["th"])],
        [Paragraph("<b>Cross-Domain OOD Discovery &amp; Null Control</b>", st["td"]),
         _vtag("Major win", C_WIN),
         Paragraph("0/42 null false discoveries; recovers 1/r² (10.7× OOD vs MLP), SDSS (g−r), 6-qubit Ising (R²=0.945), Go liberties (0.446 vs 0.577), and ~1,000× compressed music rules.", st["td"])],
        [Paragraph("<b>Warm Crystal, StatePot &amp; Tier-3 Blend</b>", st["td"]),
         _vtag("Major win", C_WIN),
         Paragraph("Fixes cold-start starvation (0.622→0.528 MAE); exact 0.000 symmetry; earns 15% Crystal weight on MegaScale test0 (beats ParallelEKI alone, p=0.982) &amp; cuts Chess OOD RMSE 26%.", st["td"])],
        [Paragraph("<b>LTV Uncertainty + Sibling Proxy (v0.5.1)</b>", st["td"]),
         _vtag("Major win", C_WIN),
         Paragraph("Slashes test0 NLL 18.10→1.34b (DetAUROC 0.655→0.835); v0.5.1 sibling proxy cuts blind test_locked NLL −0.072b (1.448→1.375b) and restores Cov90 (0.873→0.900).", st["td"])],
        [Paragraph("<b>Director + Oblique Direction + Nuisance NF</b>", st["td"]),
         _vtag("Major win", C_WIN),
         Paragraph("34-bit director adds +0.360 utility &amp; resists bad hints; adaptive acquisition gains +56%–97% MSE drop (0% cat.); NF reverses Domainome transfer (0.363→0.490 ρ) with R²≤0.75 theft guard.", st["td"])],
        [Paragraph("<b>Representation Walls (3D / Periodic / Images)</b>", st["td"]),
         _vtag("Honest boundary", C_BOUND),
         Paragraph("Sequence+3D H-ASA trails 3D inverse-folding ThermoStack (0.465 vs 0.423; 85/15 blend 0.413); periodic cos(Δφ) &amp; natural-photo textures require explicit wave/fine-polish adapters.", st["td"])],
        [Paragraph("<b>Tier-0 GIGO on Subtle Tail Blowup</b>", st["td"]),
         _vtag("Honest boundary", C_BOUND),
         Paragraph("Blocks 3/4 real-protein GIGO traps outright; one unclipped interaction helping val_confirm (+105b) passed until superseded by the clipped physical law (+39b).", st["td"])],
        [Paragraph("<b>Hard Novozhilov Split &amp; Distributed Go Wins</b>", st["td"]),
         _vtag("Negative result", C_NEG),
         Paragraph("Hard natural/de-novo Novozhilov split slightly trailed pooled Boltzmann on Domainome (0.4891 vs 0.4903 ρ); greedy 1-at-a-time Kraft stalled on low-SNR Go win prediction (AUROC 0.640 vs H0 0.872).", st["td"])],
    ]
    v_tbl = Table(v_data, colWidths=[content_w * 0.28, content_w * 0.14, content_w * 0.58])
    v_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TBL_HEAD),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_TBL_ALT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, C_TBL_RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.8),
    ]))
    story.append(v_tbl)

    # =========================================================================
    # PAGE 5: OPEN BOUNDARIES, FUTURE DIRECTIONS, CREDIT, PROMPTS & PROVENANCE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Open Boundaries &amp; Future Directions", st["h2"]))
    story.append(Paragraph(
        "Across seven modalities, H-ASA v0.5.1 shows that separating external strategic directing from an immutable "
        "statistical gate delivers strong OOD generalization, exact physical symmetry, calibrated uncertainty, and GIGO "
        "resilience — while exposing sharp, honest representation and primitive boundaries. Four directions come next:",
        st["body"],
    ))

    story.append(Paragraph(
        "•  <b>(a) Highest-value existing datasets &amp; representations to ingest first:</b> Ingest frozen atomic 3D "
        "inverse-folding embeddings (ProteinMPNN / ThermoMPNN-class) and multi-assay protein benchmarks (Domainome 1.0, "
        "ProteinGym, BindingGym); pair SPARC galaxies with <b>Gaia DR3 wide binaries</b> and galaxy clusters to probe "
        "the a₀ ≈ 10⁻¹⁰ m/s² transition; and add 2-voice polyphonic + harmonic-state tokenization for symbolic music.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>(b) Highest-marginal-utility new measurements (oblique acquisition):</b> Prioritize matched cross-assay "
        "protein calibration panels (folding ΔΔG vs. cellular abundance on identical domains to decouple proteolysis and "
        "degron physics), targeted stabilizing &amp; core double mutants, and confidence-calibrated Shannon human-feedback "
        "queries on visual and musical generation rather than collinear single-site repeats.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>(c) Low-probability, high-impact exploratory probes (Weitzman over-the-horizon):</b> Run cheap, strictly "
        "budgeted Weitzman probes testing (i) cross-domain transfer of a learned "
        "<font name='DV-Mono' size='7.4'>SelfAbstractingDirector</font> across physics, genomics, proteins, and chemistry, "
        "(ii) online reversible drift revision (<font name='DV-Mono' size='7.4'>KantorovichNovozhilovAbstractor</font>) "
        "on streaming experiments, and (iii) nested visionary macro-invariants (<font name='DV-Mono' size='7.4'>san.visionary</font>).",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>(d) Unresolved primitive, modeling &amp; theoretical walls:</b> Wire continuous piecewise-linear hinges "
        "(<font name='DV-Mono' size='7.4'>hinge_linear</font> / softplus knees) and periodic/trigonometric primitives "
        "into <font name='DV-Mono' size='7.4'>SANSession</font>; tackle unbounded topological graph connectivity (k ≥ 4 "
        "chains) and distributed low-SNR spatial regimes; build beyond-support OOD tail-blowup detectors; and replace "
        "hard Novozhilov partitions with smooth context-gated mixtures.",
        st["bullet"],
    ))

    story.append(Spacer(1, 4))
    story.append(_specialist_box(
        "FOR SPECIALISTS — HOW TO INVOKE &amp; AUDIT H-ASA v0.5.1 REPRODUCIBLY",
        [
            "<b>Drop-in orchestration:</b> Wrap any domain's tabular, sequence, or graph features in "
            "<font name='DV-Mono' size='6.9'>MissionSpec</font> (GIGO defaults on) and run "
            "<font name='DV-Mono' size='6.9'>HASAOrchestrator(spec, workers=[StatePotentialASAWorker(...), "
            "ParallelEKIScoutWorker(...)]).run(...)</font>; compose discrete/graph problems via "
            "<font name='DV-Mono' size='6.9'>san.autoseed.LayerCakeAbstractor</font> and online revision via "
            "<font name='DV-Mono' size='6.9'>san.itsa</font>.",
            "<b>Verification suite:</b> Run <font name='DV-Mono' size='6.9'>pytest tests/test_hasa*.py "
            "tests/test_red_plenty*.py tests/test_experimental_direction*.py</font> (99/99 passing, pure CPU) and "
            "re-verify the 129 Lean 4 proofs across <font name='DV-Mono' size='6.9'>adversarial_self_abstractor/proofs/</font>, "
            "<font name='DV-Mono' size='6.9'>autoseed_graph</font>, and <font name='DV-Mono' size='6.9'>RedPlenty/KN</font>.",
        ],
        st, content_w,
    ))

    story.append(Spacer(1, 4))
    story.append(Paragraph("Credit to Prior Science", st["h2"]))
    story.append(Paragraph(
        "SAN and H-ASA stand directly on prior theory and public open-science benchmarks: Autoseed motif discovery "
        "(Nitta et al., 2015, <i>eLife</i>); MDL and Kraft coding (Rissanen, 1978; Barron, Rissanen &amp; Yu, 1998); "
        "ensemble ambiguity (Krogh &amp; Vedelsby, 1995); James–Stein shrinkage (1961); censored Tobit regression "
        "(Tobin, 1958); Pandora's Box optimal search (Weitzman, 1979); optimal-planning shadow prices, IAD, and proximal "
        "steps (Kantorovich, 1939/1959; Novozhilov, 1967; Dudkin &amp; Ershov, 1965; Gol'shtein &amp; Tret'yakov, "
        "1974/1989); goal-oriented experimental design (Attia et al., 2018); and public datasets including HT-SELEX / "
        "DREAM / Sahu DNA benchmarks, Rocklin lab MegaScale &amp; MGnify, Lehner lab Domainome 1.0, ESM-2 (Lin et al., "
        "2023), SDSS DR17, NASA Exoplanet Archive, SPARC galaxies (Lelli, McGaugh &amp; Schombert, 2016), UCI KRK, "
        "Omniglot, RAID, and public-domain classical quartets. No novelty or breakthrough claims are made.",
        st["body"],
    ))

    story.append(Spacer(1, 4))
    story.append(Paragraph("Relevant User Prompts", st["h2"]))
    prompt_tbl = Table(
        [[Paragraph(
            "\"OK. can you review the HASA arcihtecture and write a 4 page pdf about it? just to describe what it is "
            "and what are the key aspects of it\"",
            st["prompt"],
        )], [Paragraph(
            "\"and for the overall description, generalise the use cases from DNA seq (original use case) to proteins, "
            "text, music, images, and the physics etc in the diverse datasets chat. make that also 5 pages if needed\"",
            st["prompt"],
        )]],
        colWidths=[content_w],
    )
    prompt_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_PROMPT_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, C_TBL_RULE),
        ("TOPPADDING", (0, 0), (-1, 0), 4.5),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 4.5),
        ("TOPPADDING", (0, 1), (-1, -1), 1.0),
        ("BOTTOMPADDING", (0, 0), (-1, -2), 1.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(prompt_tbl)

    story.append(Spacer(1, 7))
    story.append(HRFlowable(width="100%", thickness=0.75, color=C_TBL_RULE, spaceAfter=4))

    prov_left = Paragraph(
        "<b>Codebase &amp; Architecture Provenance</b><br/>"
        "Repository: <font name='DV-Mono' size='6.5'>jutaipal/self-abstracting-networks</font><br/>"
        "Branch / Tag: <font name='DV-Mono' size='6.5'>h-asa-recursive-director</font> · "
        "<font name='DV-Mono' size='6.5'>hasa-v0.5.1</font> (<font name='DV-Mono' size='6.5'>ce018e3</font>)<br/>"
        "Companion PDF: <font name='DV-Mono' size='6.5'>HASA_Theoretical_Foundations_v051.pdf</font> · Paid API: $0.00",
        st["footer"],
    )
    prov_right = Paragraph(
        "<b>Verification &amp; Cross-Domain Artifacts</b><br/>"
        "Tests: <b>99/99</b> passing · Proofs: <b>129</b> Lean 4 thms (<b>0 sorry</b>) · Null FWER: <b>0/42</b><br/>"
        "Logs: <font name='DV-Mono' size='6.3'>hasa_v050_unified_ablations.json</font>, "
        "<font name='DV-Mono' size='6.3'>pilot_all_domains_summary.json</font>, "
        "<font name='DV-Mono' size='6.3'>gravity_galaxies_results.json</font>, "
        "<font name='DV-Mono' size='6.3'>layer_cake_text_benchmark.json</font>, "
        "<font name='DV-Mono' size='6.3'>direction_head_blinded_benchmark.json</font>",
        st["footer"],
    )
    prov_tbl = Table([[prov_left, prov_right]], colWidths=[content_w * 0.47, content_w * 0.53])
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
