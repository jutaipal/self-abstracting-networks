#!/usr/bin/env python3
"""Build the revised, restrained, reader-accessible 5-page Architecture Review PDF
for Hierarchical Adversarial Self-Abstraction (H-ASA v0.5.1).

Follows one concrete running example (protein folding stability, ΔΔG) while generalizing
from DNA sequences to proteins, text, music, images, physics, astronomy, and games.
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

MPL_TTF_DIR = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", str(MPL_TTF_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-Bold", str(MPL_TTF_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-Oblique", str(MPL_TTF_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-BoldOblique", str(MPL_TTF_DIR / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-Mono", str(MPL_TTF_DIR / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily(
    "DV", normal="DV", bold="DV-Bold", italic="DV-Oblique", boldItalic="DV-BoldOblique"
)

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
C_SUP = colors.HexColor("#0E7C7B")
C_LIM = colors.HexColor("#B45309")
C_NEG = colors.HexColor("#B91C1C")


def _styles() -> dict[str, ParagraphStyle]:
    return {
        "kicker": ParagraphStyle(
            "kicker", fontName="DV-Bold", fontSize=7.8, leading=10.0,
            textColor=C_TEAL, spaceAfter=3.5,
        ),
        "title": ParagraphStyle(
            "title", fontName="DV-Bold", fontSize=16.5, leading=20.0,
            textColor=C_CHARCOAL, spaceAfter=4.5,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", fontName="DV", fontSize=9.1, leading=12.8,
            textColor=C_SLATE, spaceAfter=7,
        ),
        "h2": ParagraphStyle(
            "h2", fontName="DV-Bold", fontSize=10.8, leading=13.8,
            textColor=C_NAVY, spaceBefore=5, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body", fontName="DV", fontSize=8.9, leading=12.6,
            textColor=C_BODY, alignment=TA_LEFT, spaceAfter=5.0,
        ),
        "step": ParagraphStyle(
            "step", fontName="DV", fontSize=8.65, leading=12.1,
            textColor=C_BODY, leftIndent=11, firstLineIndent=-11, spaceAfter=3.4,
        ),
        "bullet": ParagraphStyle(
            "bullet", fontName="DV", fontSize=8.65, leading=12.2,
            textColor=C_BODY, leftIndent=11, firstLineIndent=-7, spaceAfter=3.8,
        ),
        "caption": ParagraphStyle(
            "caption", fontName="DV", fontSize=7.65, leading=10.4,
            textColor=C_SLATE, spaceBefore=3.0, spaceAfter=5.5,
        ),
        "kpi_val": ParagraphStyle(
            "kpi_val", fontName="DV-Bold", fontSize=12.0, leading=14.6,
            textColor=C_TEAL, alignment=TA_CENTER, spaceAfter=1.2,
        ),
        "kpi_sub": ParagraphStyle(
            "kpi_sub", fontName="DV", fontSize=7.35, leading=9.7,
            textColor=C_SLATE, alignment=TA_CENTER,
        ),
        "spec_title": ParagraphStyle(
            "spec_title", fontName="DV-Bold", fontSize=7.8, leading=10.2,
            textColor=C_TEAL, spaceAfter=2.2,
        ),
        "spec_body": ParagraphStyle(
            "spec_body", fontName="DV", fontSize=7.8, leading=10.7,
            textColor=C_BODY, spaceAfter=1.6,
        ),
        "th": ParagraphStyle(
            "th", fontName="DV-Bold", fontSize=7.45, leading=9.6,
            textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "td", fontName="DV", fontSize=7.35, leading=9.6,
            textColor=C_BODY,
        ),
        "prompt": ParagraphStyle(
            "prompt", fontName="DV-Oblique", fontSize=8.0, leading=11.0,
            textColor=C_SLATE, spaceAfter=2.5,
        ),
        "footer": ParagraphStyle(
            "footer", fontName="DV", fontSize=7.3, leading=9.8,
            textColor=C_MUTED,
        ),
    }


def _note_box(title: str, bullets: list[str], st: dict, width: float) -> Table:
    rows = [[Paragraph(title, st["spec_title"])]]
    for b in bullets:
        rows.append([Paragraph(f"•  {b}", st["spec_body"])])
    tbl = Table(rows, colWidths=[width - 2])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_SPEC_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 2.8, C_TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 8.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7.5),
        ("TOPPADDING", (0, 0), (-1, 0), 4.8),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 4.8),
        ("TOPPADDING", (0, 1), (-1, -1), 1.0),
        ("BOTTOMPADDING", (0, 0), (-1, -2), 1.0),
    ]))
    return tbl


def _on_page(canvas, doc):
    canvas.saveState()
    w, h = letter
    page_num = doc.page
    canvas.setFont("DV", 7.3)
    canvas.setFillColor(C_MUTED)
    if page_num > 1:
        canvas.drawString(0.72 * inch, h - 0.39 * inch,
                          "H-ASA v0.5.1 · Architecture Review for Scientific Discovery Across Modalities")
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
    margin_y = 0.56 * inch
    content_w = letter[0] - 2 * margin_x  # 7.06 in

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=margin_y,
        bottomMargin=margin_y,
        title="Hierarchical Adversarial Self-Abstraction (H-ASA) v0.5.1 Architecture Review",
        author="Self-Abstracting Networks Research Thread",
    )

    story = []

    # =========================================================================
    # PAGE 1: PLAIN-LANGUAGE INTRODUCTION & EXTERNAL FOUR-TIER LOOP
    # =========================================================================
    story.append(Paragraph("SELF-ABSTRACTING NETWORKS  ·  ARCHITECTURE REVIEW  ·  H-ASA v0.5.1", st["kicker"]))
    story.append(Paragraph("Hierarchical Adversarial Self-Abstraction (H-ASA)", st["title"]))
    story.append(Paragraph(
        "An architecture for scientific modeling that separates diagnostic strategy from independent statistical "
        "confirmation. Originating in DNA motif discovery, it has been evaluated across proteins, text, music, images, "
        "physics, astronomy, and board games.",
        st["subtitle"],
    ))

    kpi_data = [[
        Paragraph("4 External Tiers", st["kpi_val"]),
        Paragraph("7 Evaluated Modalities", st["kpi_val"]),
        Paragraph("0 in 42 Null Runs", st["kpi_val"]),
    ], [
        Paragraph("Director sits outside inner model search<br/>Independent held-out confirmation gate", st["kpi_sub"]),
        Paragraph("DNA, proteins, text, music, images,<br/>physics, astronomy, and board games", st["kpi_sub"]),
        Paragraph("Empirical observation across permuted<br/>cross-domain controls (not an error bound)", st["kpi_sub"]),
    ]]
    kpi_tbl = Table(kpi_data, colWidths=[content_w / 3.0] * 3)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_KPI_BG),
        ("BOX", (0, 0), (-1, -1), 0.75, C_KPI_BORDER),
        ("LINEBEFORE", (1, 0), (1, -1), 0.75, C_KPI_BORDER),
        ("LINEBEFORE", (2, 0), (2, -1), 0.75, C_KPI_BORDER),
        ("TOPPADDING", (0, 0), (-1, 0), 4.8),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 1.0),
        ("TOPPADDING", (0, 1), (-1, 1), 0.5),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 4.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 5))

    story.append(Paragraph("The Problem H-ASA Addresses", st["h2"]))
    story.append(Paragraph(
        "A predictive model can fail for three distinct reasons: it has learned the wrong relationships, important "
        "information is missing from its inputs, or it has chosen an unsuitable representation. <b>Hierarchical "
        "Adversarial Self-Abstraction (H-ASA)</b> attempts to distinguish these possibilities and direct further "
        "learning or data collection accordingly. Compact, interpretable models (which we call <b>Crystal</b> models) "
        "often extrapolate cleanly but stall when key descriptors are absent. Large pretrained models (<b>Fluid</b> "
        "models) and external domain hints overcome missing descriptors, yet can memorize shortcuts, break physical "
        "symmetries, or degrade badly when advice is wrong.",
        st["body"],
    ))
    story.append(Paragraph(
        "To track every mechanism concretely, we follow one running example throughout this review: predicting how a "
        "single amino-acid mutation changes protein folding stability (ΔΔG, in kcal/mol) in unseen proteins. Drawing "
        "conceptually on mission-type command (<i>Auftragstaktik</i>), H-ASA places a four-tier control loop strictly "
        "<b>outside</b> the inner model-discovery engine:",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>1. Lock independent confirmation and a baseline shadow (Tier 0):</b> Before fitting begins, Tier 0 seals an "
        "untouched confirmation split and test set, accounts for cumulative search complexity using description length, "
        "and maintains a prior-free first-principles baseline so external models cannot worsen subgroup accuracy unnoticed.",
        st["step"],
    ))
    story.append(Paragraph(
        "<b>2. Diagnose residuals and assign specialists (Tiers 1 and 2):</b> Tier 1 inspects residual structure, "
        "symmetry violations, and calibration to decide whether to refine local Crystal laws, screen external pretrained "
        "models, repair broken symmetries, or run barrier-crossing search. Specialists never see the confirmation split.",
        st["step"],
    ))
    story.append(Paragraph(
        "<b>3. Consolidate models and plan next measurements (Tier 3 to Tier 0):</b> Tier 3 combines complementary "
        "Crystal and Fluid models while preserving symmetry and propagating uncertainty. Every candidate returns to "
        "Tier 0 for acceptance or rejection, after which an experimental planner ranks what data to gather next.",
        st["step"],
    ))

    story.append(Spacer(1, 2))
    story.append(_centered_fig(FIG_DIR / "fig1_architecture_overview.png", content_w * 0.94, 3.10 / 7.1))
    story.append(Paragraph(
        "<b>Figure 1 | External control loop and running example.</b> <b>a,</b> Tier 1 directs blind Tier 2 specialists "
        "and Tier 3 consolidation, while every proposed model and eviction passes through Tier 0. <b>b,</b> Tracing the "
        "protein folding stability example through four distinct failure modes and the corresponding architectural responses.",
        st["caption"],
    ))

    # =========================================================================
    # PAGE 2: PROBLEM FIRST, MECHANISM SECOND (CORE MODELING IDEAS)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("How Each Mechanism Answers a Specific Failure Mode", st["h2"]))
    story.append(Paragraph(
        "Early evaluations on protein stability and physical benchmarks showed that simply wrapping a symbolic learner "
        "inside a scheduler was insufficient. Each mechanism in H-ASA was introduced to solve a concrete observed failure.",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>When greedy search starves or breaks physical symmetry (Warm Crystal and State Potentials):</b> Growing "
        "symbolic expressions one term at a time from a constant mean stalled early on correlated physical features "
        "(0.622 kcal/mol MAE on unseen MegaScale proteins). Admitting a regularized physical basis under a single "
        "description-length gate lowered Crystal error to 0.528 kcal/mol. Separately, standard regressors trained on flat "
        "mutation rows violated basic thermodynamics, predicting nonzero change for identity mutations and failing "
        "antisymmetry (0.81 kcal/mol error). Formulating both symbolic and neural models as differences of a single "
        "wild-type-free state function, y(A → B) = E(c, B) − E(c, A), trained with all-pairs site permutations and "
        "censored Tobit likelihood, guarantees exact 0.000 self-bias, antisymmetry, and cycle closure by construction.",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>When local features hit a ceiling and ensemble uncertainty miscalibrates (External Fusion and Total "
        "Variance):</b> Even a clean local Crystal model cannot recover evolutionary or structural constraints absent "
        "from its table. Screening external pretrained models in parallel, pruning near-duplicates, and blending "
        "orthogonal predictors lowered protein error to 0.493 kcal/mol (with Crystal retaining 15% weight). Early "
        "ensembles estimated uncertainty only from disagreement across members, which collapsed probabilistic calibration "
        "(18.10 bits NLL). Replacing spread with the exact Law of Total Variance — plus a sign-symmetric variance proxy "
        "when an external predictor supplies no native error bar — reduced NLL to 1.34 bits on MegaScale.",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>When platform artifacts corrupt transfer across datasets (Hypersphere Subtraction, Nuisance Factorization, "
        "and Red Plenty Mixing):</b> Models trained on MegaScale proteolysis stability transferred poorly to Domainome "
        "abundance (0.363 Spearman ρ vs. 0.490 for zero-shot ESM-2). Subtracting the isotropic noise hypersphere in "
        "count space to isolate structured residual artifacts and fitting a training-only nuisance head dropped at "
        "inference — guarded against stealing universal physical signal — restored Domainome transfer to 0.490 ρ across "
        "522 domains. Across heterogeneous groups, Tier 3 also evaluates shrinkage-damped blending and worst-group-robust "
        "mixing inspired by optimal planning (the <b>Red Plenty</b> layer).",
        st["body"],
    ))

    story.append(Spacer(1, 0.5))
    story.append(_centered_fig(FIG_DIR / "fig2_theory_and_crossdomain.png", content_w * 0.90, 2.85 / 7.1))
    story.append(Paragraph(
        "<b>Figure 2 | Empirical comparisons across domains and on the running example.</b> <b>a,</b> Relative RMSE "
        "change compared with matched black-box MLPs across seven benchmarks, including both short-chain gains (−22.7%) "
        "and unfamiliar long-chain degradation (+26.1% worse) in 5×5 Go. <b>b,</b> Stepwise ablation on 51 unseen "
        "MegaScale proteins showing how warm initialization, state potentials, external blending, and total-variance "
        "uncertainty each contribute.",
        st["caption"],
    ))

    story.append(_note_box(
        "EPISTEMIC BOUNDARY — WHAT IS PROVED VERSUS OBSERVED",
        [
            "<b>Established mathematics &amp; proved finite-case propositions:</b> Exact state-potential symmetry, "
            "Krogh–Vedelsby ambiguity bounds, Law of Total Variance decomposition, and finite-sample description-length "
            "selection penalties (formalized in Lean 4 inside the repository).",
            "<b>Empirical observations:</b> Cross-domain accuracy gains, Domainome transfer recovery, and the observation "
            "of zero false discoveries across 42 permuted null runs. Observed behavior does not guarantee universal error control.",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 3: GENERALIZING ACROSS SEVEN MODALITIES (DNA TO PHYSICS & GAMES)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("From DNA Sequences to Seven Scientific and Creative Modalities", st["h2"]))
    story.append(Paragraph(
        "The project began in <b>DNA sequence genomics</b>, extending Autoseed motif discovery to find transcription-factor "
        "binding rules and spacing syntax from sparse binding measurements. Because the confirmation gate, residual "
        "diagnostics, and blending rules are domain-agnostic, the same core architecture was tested across six additional "
        "modalities through thin representation adapters — revealing both where compact abstractions excel and where they "
        "fail.",
        st["body"],
    ))

    story.append(Spacer(1, 1))
    story.append(_centered_fig(FIG_DIR / "fig3_modality_map_and_integrity.png", content_w * 0.96, 2.75 / 7.1))
    story.append(Paragraph(
        "<b>Figure 3 | Modality adapters and observed model compactness.</b> <b>a,</b> Thin domain adapters map "
        "sequences, structures, text, music, images, physical observables, and board states into one shared core. "
        "<b>b,</b> Parameter or bit counts (*Mozart quartets in model bits) compared with black-box baselines; across "
        "42 permuted null runs in physics, astronomy, and games, zero spurious rules were accepted.",
        st["caption"],
    ))

    dom_data = [
        [Paragraph("Modality &amp; Datasets", st["th"]),
         Paragraph("Representation Adapter", st["th"]),
         Paragraph("Observed Outcomes and Limitations", st["th"])],
        [Paragraph("<b>1. DNA sequences (origin)</b><br/><font size='6.4' color='#64748B'>HT-SELEX, PWM500, Sahu, DREAM</font>", st["td"]),
         Paragraph("Autoseed local-maxima seeds, fuzzy PWMs, Layer Cake spacing rules", st["td"]),
         Paragraph("Recovers masked binding motifs and spacing syntax without clustering thresholds. <i>Limitation:</i> rare 1-edit motifs lacking an orthogonal flank remain indistinguishable.", st["td"])],
        [Paragraph("<b>2. Proteins (running example)</b><br/><font size='6.4' color='#64748B'>MegaScale, MGnify, Domainome</font>", st["td"]),
         Paragraph("State potentials, censored likelihood, nuisance factorization", st["td"]),
         Paragraph("0.493 kcal/mol MAE and 0.000 symmetry error on MegaScale; 0.490 ρ on 522 Domainome domains. <i>Limitation:</i> trails 3D inverse-folding ThermoStack on unseen overlap (0.465 vs. 0.423), though an 85/15 blend reaches 0.413.", st["td"])],
        [Paragraph("<b>3. Text and literary prose</b><br/><font size='6.4' color='#64748B'>RAID AI-text, Austen to Hemingway</font>", st["td"]),
         Paragraph("Layer Cake syntax and n-grams, signed style decomposition", st["td"]),
         Paragraph("Raises RAID AI-text AUROC from 0.500 to 0.741 using four readable syntax rules; separates 19th-century prose from Hemingway via taboo inversion. <i>Limitation:</i> weak on short snippets.", st["td"])],
        [Paragraph("<b>4. Symbolic music</b><br/><font size='6.4' color='#64748B'>Mozart and Haydn quartets, guitar</font>", st["td"]),
         Paragraph("16-symbol interval streams, motif-return rules, depleted-pair search", st["td"]),
         Paragraph("Adversarial extraction reaches within 1.2–1.9 bits/phrase of a 570k-bit Transformer using ~500 model bits (composer ID 0.922). <i>Limitation:</i> lacks independent bass voice and tonal key state.", st["td"])],
        [Paragraph("<b>5. Images and handwriting</b><br/><font size='6.4' color='#64748B'>Omniglot, Anti-Cat, Anti-Vermeer</font>", st["td"]),
         Paragraph("Oriented dyadic shells, curvelet geometry, stroke programs", st["td"]),
         Paragraph("Improves Omniglot stroke recovery (MAE 1.07 to 0.963) at 36× smaller description length than a ConvVAE; generates coherent OOD silhouettes. <i>Limitation:</i> flat natural-photo textures require fine polish.", st["td"])],
        [Paragraph("<b>6. Physics and astronomy</b><br/><font size='6.4' color='#64748B'>Exoplanets, SDSS, SPARC, Ising</font>", st["td"]),
         Paragraph("Log-space terms, quadratic and hinge primitives", st["td"]),
         Paragraph("Recovers 1/r² (−1.992 log a) and mass independence (10.7× lower error than MLP on unseen Solar System planets), SDSS color photo-z (−23% OOD), SPARC acceleration knee, and 6-qubit Ising (R² 0.945). <i>Limitation:</i> periodic waves and halo/MOND degeneracy.", st["td"])],
        [Paragraph("<b>7. Board games and graphs</b><br/><font size='6.4' color='#64748B'>Chess KRK, 5×5 Go, connectomes</font>", st["td"]),
         Paragraph("Distance differences, short chains, D₄ symmetry, graph motifs", st["td"]),
         Paragraph("Improves Chess KRK OOD error by 26% (Crystal+Fluid) and beats MLP on short 5×5 Go chains (0.446 vs. 0.577). <i>Failure:</i> 26.1% worse than MLP on unfamiliar long Go chains (2.269 vs. 1.799) and stalls on low-SNR Go wins.", st["td"])],
    ]
    dom_tbl = Table(dom_data, colWidths=[content_w * 0.22, content_w * 0.23, content_w * 0.55])
    dom_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TBL_HEAD),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_TBL_ALT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, C_TBL_RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.8),
    ]))
    story.append(dom_tbl)

    # =========================================================================
    # PAGE 4: LEARNED DIRECTION, BAD ADVICE, EXPERIMENTAL PLANNING & SUMMARY
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Learning How to Direct Search, Resisting Bad Advice, and Planning Experiments", st["h2"]))

    story.append(Paragraph(
        "<b>Learning routing rules across tasks:</b> Hardcoded heuristics fail when task regimes shift. H-ASA can apply "
        "self-abstraction one level higher, compressing past episodes and human hints into compact symbolic routing rules "
        "(34 bits total in a controlled 2×2 synthetic benchmark). Across 120 unseen tasks from six unseen families, the "
        "learned director matched a human-hinted flat solver without receiving hints at test time (0.593 versus 0.595 "
        "MAE) and degraded only modestly under deliberately misleading advice (0.615 versus 1.189 MAE for a flat solver).",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>Defending against misleading priors and choosing what to measure next:</b> Because external models can "
        "inject plausible-looking errors, Tier 0 imposes a small complexity surcharge on unverified priors, compares "
        "every candidate against a prior-free baseline shadow, and rejects models that sharply worsen any subgroup. "
        "When remaining residuals point to missing information rather than modeling error, the experimental planner "
        "treats existing datasets as completed measurements projecting obliquely onto the target objective, using "
        "cross-fitted null calibration and sequential probe-and-confirm cycles to avoid greedy overfitting.",
        st["body"],
    ))

    story.append(Spacer(1, 1))
    story.append(_centered_fig(FIG_DIR / "fig4_director_and_acquisition.png", content_w * 0.95, 2.75 / 7.1))
    story.append(Paragraph(
        "<b>Figure 4 | Learned routing under misleading hints and blinded acquisition benchmarks.</b> <b>a,</b> On 120 "
        "unseen synthetic tasks, the learned director resists shuffled advice that severely degrades a flat solver. "
        "<b>b,</b> Across four blinded acquisition scenarios (including real wine chemistry), adaptive probe-and-confirm "
        "tracks the exact finite oracle with zero observed catastrophic errors, whereas naive greedy degrades test MSE.",
        st["caption"],
    ))

    def _stag(label: str, col: colors.Color) -> Paragraph:
        return Paragraph(f"<font color='{col.hexval()}'><b>{label}</b></font>", st["td"])

    v_data = [
        [Paragraph("Capability or Audit", st["th"]),
         Paragraph("Status", st["th"]),
         Paragraph("Empirical Evidence and Observed Scope", st["th"])],
        [Paragraph("<b>Cross-domain OOD laws &amp; null checks</b>", st["td"]),
         _stag("Supported", C_SUP),
         Paragraph("Recovers 1/r² (10.7× OOD vs. MLP), SDSS color photo-z, 6-qubit Ising (R² 0.945), and ~500-bit music rules; 0 false discoveries observed in 42 null runs.", st["td"])],
        [Paragraph("<b>State potentials &amp; Crystal–Fluid blend</b>", st["td"]),
         _stag("Supported", C_SUP),
         Paragraph("Eliminates mutation antisymmetry error (0.000 vs. 0.81 kcal/mol), raises Crystal weight to 15% on MegaScale (p = 0.982 over external blend alone), and cuts Chess OOD error 26%.", st["td"])],
        [Paragraph("<b>Total-variance uncertainty &amp; nuisance removal</b>", st["td"]),
         _stag("Supported", C_SUP),
         Paragraph("Reduces MegaScale NLL from 18.10 to 1.34 bits; sibling variance proxy improves blind test NLL by 0.072 bits; nuisance factorization lifts Domainome transfer from 0.363 to 0.490 ρ.", st["td"])],
        [Paragraph("<b>Learned director &amp; oblique acquisition</b>", st["td"]),
         _stag("Supported", C_SUP),
         Paragraph("34-bit director resists misleading hints (0.615 vs. 1.189 MAE); blinded acquisition reduces test MSE by 56%–97% with 0% catastrophic rate across four scenarios.", st["td"])],
        [Paragraph("<b>Go chain connectivity (short vs. long)</b>", st["td"]),
         _stag("Mixed", C_LIM),
         Paragraph("Improves familiar short chains (−22.7% vs. MLP) but performs 26.1% worse on unfamiliar long chains (2.269 vs. 1.799 RMSE), motivating explicit graph-connectivity work.", st["td"])],
        [Paragraph("<b>3D structure ceiling &amp; subtle tail blowup</b>", st["td"]),
         _stag("Observed limitation", C_LIM),
         Paragraph("Sequence-plus-3D H-ASA trails 3D inverse-folding ThermoStack on unseen overlap (0.465 vs. 0.423 MAE); 3 of 4 real-protein GIGO traps blocked, while one unclipped interaction passed until superseded.", st["td"])],
        [Paragraph("<b>Hard context splitting &amp; low-SNR Go wins</b>", st["td"]),
         _stag("Negative result", C_NEG),
         Paragraph("Hard natural/de-novo splitting slightly trailed pooled transfer on Domainome (0.489 vs. 0.490 ρ); greedy one-term search stalled on distributed Go win prediction (AUROC 0.640 vs. 0.872).", st["td"])],
    ]
    v_tbl = Table(v_data, colWidths=[content_w * 0.27, content_w * 0.145, content_w * 0.585])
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
    # PAGE 5: FUTURE DIRECTIONS, ATTRIBUTION, PROMPTS & REPOSITORY POINTER
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Open Boundaries and Future Directions", st["h2"]))
    story.append(Paragraph(
        "The empirical results clarify both the usefulness and the limits of H-ASA. The system does not overcome missing "
        "representations without new descriptors, and fixed-horizon local features fail on unbounded topological chains. "
        "Four concrete next steps follow directly from these findings:",
        st["body"],
    ))

    story.append(Paragraph(
        "•  <b>Highest-value existing datasets to ingest first:</b> Incorporate frozen atomic 3D inverse-folding "
        "representations and multi-assay stability/binding repositories (Domainome, ProteinGym, BindingGym) for proteins; "
        "pair SPARC rotation curves with Gaia DR3 wide binaries and galaxy clusters; and add multi-voice harmonic state "
        "representations for symbolic music.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>Highest-utility new measurements (oblique acquisition):</b> Prioritize matched cross-assay protein "
        "calibration panels (measuring folding stability and cellular abundance on identical domains to decouple "
        "proteolysis from folding), targeted stabilizing double mutants, and entropy-calibrated human evaluation loops.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>Low-probability, high-impact exploratory probes:</b> Test cross-domain transfer of a learned routing "
        "director across genuinely different scientific disciplines, evaluate reversible online drift revision on "
        "streaming experimental data, and audit nested visionary proposals under independent confirmation.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>Unresolved modeling and theoretical walls:</b> Add continuous piecewise-linear hinges and periodic "
        "primitives to inner symbolic search, develop recursive graph-connectivity abstractions that handle long Go "
        "chains without memorization, build out-of-support tail detectors, and replace hard context partitions with "
        "smooth context-gated mixtures.",
        st["bullet"],
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("Intellectual Antecedents and Public Data Sources", st["h2"]))
    story.append(Paragraph(
        "This architecture builds on established science rather than claiming standalone novelty. Key mathematical and "
        "scientific antecedents include Autoseed motif discovery (Nitta et al., 2015), Minimum Description Length and "
        "Kraft coding (Rissanen, 1978; Barron, Rissanen &amp; Yu, 1998), ensemble ambiguity (Krogh &amp; Vedelsby, "
        "1995), James–Stein shrinkage (1961), Tobit censored regression (Tobin, 1958), sequential search economics "
        "(Weitzman, 1979), goal-oriented experimental design (Attia, Alexanderian &amp; Saibaba, 2018), optimal-planning "
        "duality (Kantorovich, 1939, 1959; Dudkin &amp; Ershov, 1965; Novozhilov, 1967; Gol'shtein &amp; Tret'yakov, "
        "1989/1996), and the mission-command doctrine of Clausewitz (1832) and Moltke the Elder (1869). Empirical "
        "evaluations rely on public benchmarks from HT-SELEX/DREAM, the Rocklin and Lehner laboratories, ESM-2, SDSS "
        "DR17, the NASA Exoplanet Archive, SPARC (Lelli, McGaugh &amp; Schombert, 2016), UCI KRK, Omniglot, RAID, and "
        "public-domain string quartets.",
        st["body"],
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("Original User Prompts", st["h2"]))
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
        ("TOPPADDING", (0, 0), (-1, 0), 5.0),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 5.0),
        ("TOPPADDING", (0, 1), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -2), 1.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(prompt_tbl)

    story.append(Spacer(1, 9))
    story.append(HRFlowable(width="100%", thickness=0.75, color=C_TBL_RULE, spaceAfter=5))

    prov_left = Paragraph(
        "<b>Implementation and Reproduction</b><br/>"
        "Code, API guides, unit tests (99 passing), and Lean 4 formalizations are maintained in "
        "<font name='DV-Mono' size='6.8'>jutaipal/self-abstracting-networks</font> (branch "
        "<font name='DV-Mono' size='6.8'>h-asa-recursive-director</font>, tag "
        "<font name='DV-Mono' size='6.8'>hasa-v0.5.1</font>). Core orchestration imports require NumPy only; neural "
        "and graph bridges load lazily.",
        st["footer"],
    )
    prov_right = Paragraph(
        "<b>Companion Document and Data Logs</b><br/>"
        "Companion theoretical brief: <font name='DV-Mono' size='6.8'>HASA_Theoretical_Foundations_v051.pdf</font>.<br/>"
        "Primary benchmark logs (MegaScale/Domainome ablations, 5-domain pilot, gravity/galaxies, text Layer Cake, and "
        "blinded acquisition) are archived as immutable JSON files under <font name='DV-Mono' size='6.8'>results/</font>. "
        "External paid API cost: $0.00.",
        st["footer"],
    )
    prov_tbl = Table([[prov_left, prov_right]], colWidths=[content_w * 0.49, content_w * 0.51])
    prov_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(prov_tbl)

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return OUT_PDF


if __name__ == "__main__":
    print("Built PDF:", build_pdf())
