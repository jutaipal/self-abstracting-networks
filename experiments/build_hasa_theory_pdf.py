#!/usr/bin/env python3
"""Build the strictly 5-page Nature-style Theoretical Foundations PDF for SAN, Autoseed,
Layer Cake, Visionary Creativity & H-ASA v0.5.1.

Conceptual, plain-language prose naming each theoretical idea, explaining its intuition,
citing primary literature (including Nitta et al., 2015, eLife), and preserving key
catalyzing user prompts from the genomics, music, picture, and H-ASA threads.

Output:
  /home/agy/.gemini/antigravity-cli/scratch/san-unified-api/HASA_Theoretical_Foundations_v051.pdf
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
FIG_DIR = REPO_ROOT / "figures" / "hasa_theory_v051"
OUT_PDF = REPO_ROOT / "HASA_Theoretical_Foundations_v051.pdf"

# Register full-Unicode DejaVuSans TTF family (zero missing-glyph squares, full Greek + Cyrillic)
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
C_PROMPT_BG = colors.HexColor("#F5F3FA")
C_PROMPT_BAR = colors.HexColor("#6D4C9E")
C_TBL_HEAD = colors.HexColor("#1E293B")
C_TBL_RULE = colors.HexColor("#E2E8F0")
C_TBL_ALT = colors.HexColor("#F8FAFC")


def _styles() -> dict[str, ParagraphStyle]:
    return {
        "kicker": ParagraphStyle(
            "kicker", fontName="DV-Bold", fontSize=7.6, leading=9.5,
            textColor=C_TEAL, spaceAfter=3,
        ),
        "title": ParagraphStyle(
            "title", fontName="DV-Bold", fontSize=14.9, leading=18.0,
            textColor=C_CHARCOAL, spaceAfter=3.5,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", fontName="DV", fontSize=8.75, leading=12.0,
            textColor=C_SLATE, spaceAfter=5.5,
        ),
        "h2": ParagraphStyle(
            "h2", fontName="DV-Bold", fontSize=10.1, leading=12.8,
            textColor=C_NAVY, spaceBefore=3.5, spaceAfter=3.0,
        ),
        "body": ParagraphStyle(
            "body", fontName="DV", fontSize=8.2, leading=11.35,
            textColor=C_BODY, alignment=TA_LEFT, spaceAfter=3.4,
        ),
        "bullet": ParagraphStyle(
            "bullet", fontName="DV", fontSize=8.0, leading=11.0,
            textColor=C_BODY, leftIndent=10, firstLineIndent=-7, spaceAfter=2.4,
        ),
        "caption": ParagraphStyle(
            "caption", fontName="DV", fontSize=7.25, leading=9.6,
            textColor=C_SLATE, spaceBefore=2.2, spaceAfter=4.0,
        ),
        "kpi_val": ParagraphStyle(
            "kpi_val", fontName="DV-Bold", fontSize=11.8, leading=14.0,
            textColor=C_TEAL, alignment=TA_CENTER, spaceAfter=1.0,
        ),
        "kpi_sub": ParagraphStyle(
            "kpi_sub", fontName="DV", fontSize=7.0, leading=9.1,
            textColor=C_SLATE, alignment=TA_CENTER,
        ),
        "pbox_title": ParagraphStyle(
            "pbox_title", fontName="DV-Bold", fontSize=7.2, leading=9.3,
            textColor=C_PROMPT_BAR, spaceAfter=1.6,
        ),
        "pbox_body": ParagraphStyle(
            "pbox_body", fontName="DV-Oblique", fontSize=7.4, leading=9.85,
            textColor=C_SLATE, spaceAfter=1.2,
        ),
        "th": ParagraphStyle(
            "th", fontName="DV-Bold", fontSize=7.0, leading=8.9,
            textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "td", fontName="DV", fontSize=6.8, leading=8.75,
            textColor=C_BODY,
        ),
        "ref": ParagraphStyle(
            "ref", fontName="DV", fontSize=6.45, leading=8.2,
            textColor=C_SLATE, spaceAfter=1.2,
        ),
        "footer": ParagraphStyle(
            "footer", fontName="DV", fontSize=6.9, leading=9.2,
            textColor=C_MUTED,
        ),
    }


def _prompt_box(title: str, quotes: list[str], st: dict, width: float) -> Table:
    rows = [[Paragraph(title, st["pbox_title"])]]
    for q in quotes:
        rows.append([Paragraph(q, st["pbox_body"])])
    tbl = Table(rows, colWidths=[width - 2])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_PROMPT_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 2.8, C_PROMPT_BAR),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, 0), 3.8),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 3.8),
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
                          "H-ASA v0.5.1 · Theoretical Foundations: First Principles, Layer Cake & Hierarchical Abstraction")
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
        title="Theoretical Foundations of Self-Abstracting Networks (Autoseed, Layer Cake & H-ASA)",
        author="Self-Abstracting Networks Research Thread",
    )

    story = []

    # =========================================================================
    # PAGE 1: FIRST PRINCIPLES — AUTOSEED, SPARSE DECONVOLUTION & PRIMITIVES
    # =========================================================================
    story.append(Paragraph("SELF-ABSTRACTING NETWORKS  ·  THEORETICAL FOUNDATIONS  ·  H-ASA v0.5.1", st["kicker"]))
    story.append(Paragraph("Theoretical Foundations: Autoseed First Principles to H-ASA", st["title"]))
    story.append(Paragraph(
        "A conceptual map of the three-story scientific discovery stack — from Autoseed sparse deconvolution and "
        "structural primitives, through the Hierarchical Layer Cake and Feature-Injection Wormholes, up to Parallel "
        "Knowledge Fusion, Visionary Creativity Vectors, and Optimal-Planning Economics.",
        st["subtitle"],
    ))

    kpi_data = [[
        Paragraph("129 Lean 4 Thms", st["kpi_val"]),
        Paragraph("3-Story Stack", st["kpi_val"]),
        Paragraph("2-Sided Laws", st["kpi_val"]),
    ], [
        Paragraph("87 SAN/H-ASA + 31 Autoseed + 11 KN<br/>Compiler-checked Lean 4 (0 sorry)", st["kpi_sub"]),
        Paragraph("Autoseed &amp; Layer Cake → Inner ASA/ITSA<br/>→ External H-ASA Director", st["kpi_sub"]),
        Paragraph("Proves BOTH when each layer wins<br/>AND exact walls where it must fail", st["kpi_sub"]),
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

    story.append(Paragraph("1. First Principles: Autoseed &amp; Sparse Deconvolution (Nitta et al., 2015)", st["h2"]))
    story.append(Paragraph(
        "The base layer of Self-Abstracting Networks starts from <b>Autoseed</b> (Nitta et al., 2015, <i>eLife</i>; "
        "from principled string algorithms with Esko Ukkonen). Any true motif generates a <b>point-spread function "
        "(PSF)</b> of collateral 1-step shifts and 1-edit mutants with zero causal effect. Autoseed deconvolves this PSF "
        "in one pass without clustering thresholds by keeping only <b>strict local maxima in Huddinge distance 1</b> "
        "(1 edit or 1 shift) measured in <b>background-corrected excess counts</b> — never enrichment ratios, which "
        "invert on rare flanks.",
        st["body"],
    ))
    story.append(Paragraph(
        "Generalizing Autoseed beyond 1D DNA (31 Lean 4 proofs in <i>autoseed_graph</i>) introduces four domain-general "
        "first principles: (i) <b>Symmetry-Quotiented Grid &amp; Graph Motifs</b> extending Huddinge-1 neighborhoods to "
        "d-dimensional patches and labelled subgraphs with Orbit–Stabilizer correction; (ii) <b>Calibrated Shoulders</b> "
        "recovering rare motifs 1–2 edits off an abundant peak above its multiplicative parallel-slope skirt; "
        "(iii) <b>Isometric Dyadic Shells &amp; SE(d) Fiber-Permutation Exchangeability</b> preserving null calibration "
        "and chiral orientation across music, 2D images, and 3D proteins; and (iv) <b>Signed Autoseed</b> mining both "
        "enriched peaks and depleted negative \"holes\" via exact signed Poisson deviance.",
        st["body"],
    ))

    story.append(Paragraph("2. The Primitive Spectrum: Sparse Shards vs. Fuzzy PWMs &amp; Layer-1 Duality", st["h2"]))
    story.append(Paragraph(
        "Across genomics, music, and vision, a sharp primitive tradeoff emerges: <b>exact discrete k-mers / shards</b> "
        "stay sparse and preserve fine long-range correlations, while <b>fuzzy continuous PWMs / Graph-PWMs</b> rescue "
        "degenerate motifs under continuous warps — yet early PWM over-abstraction can mask subtle downstream "
        "correlations. <b>Conformal Hypersphere Subtraction</b> (\"pushing out noise\" in 1-edit count space) strips "
        "clutter first, while <b>Layer-1 Crystal + Fluid Duality</b> proves local discrete counts miss global periodicity "
        "and radial distances miss chiral SE(2) sign — so Layer 1 pairs discrete <b>Crystal</b> primitives (Autoseed "
        "seeds, PWMs, log-lenses, graph walks) with continuous <b>Fluid</b> geometry.",
        st["body"],
    ))

    story.append(Spacer(1, 0.5))
    story.append(_centered_fig(FIG_DIR / "fig1_autoseed_and_primitives.png", content_w * 0.84, 2.75 / 7.1))
    story.append(Paragraph(
        "<b>Figure 1 | First-principles Autoseed deconvolution and Layer-1 representational duality.</b> <b>a,</b> Keeping "
        "strict Huddinge-1 local maxima in excess counts removes 1-shift collateral shadows, while calibrated multiplicative "
        "skirts still recover genuine rare motifs sitting on the 1-edit shoulder. <b>b,</b> Exact Lean counterexamples "
        "proving local discrete counts miss global periodicity and radial distances miss chiral SE(2) orientation.",
        st["caption"],
    ))

    story.append(_prompt_box(
        "KEY CATALYZING PROMPTS — AUTOSEED FIRST PRINCIPLES &amp; SPARSE SHARDS VS. PWMs (MUSIC &amp; PICTURE THREADS)",
        [
            "\"My intuition is that autoseed is principled string algorithm (from our work with Esko Ukkonen), and "
            "therefore its extensions also, if done in a principled way...\"  |  \"remember that first layer of ASA "
            "should be the first principle one. And in theory, is autoseed first principle detector?\"",
            "\"can you go back to the pwm approach, does it help now? one assumes that the kmers are not lonely\"  |  "
            "\"in principle, pwm will match multiple sequences, masking what was represented from other pwm features "
            "later, so it abstracts at a low layer, this is my worry, the kmers are more sparse, but retain that information\"",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 2: LAYER CAKE, BIDIRECTIONAL ASA & FEATURE-INJECTION WORMHOLES
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("3. The Hierarchical Layer Cake &amp; Residual Unmasking", st["h2"]))
    story.append(Paragraph(
        "Running discovery inside one fixed discrete alphabet stalls whenever degenerate motifs fragment below the "
        "sampling floor or higher-order interactions sit buried beneath strong main effects. The <b>Hierarchical Layer "
        "Cake</b> solves this by alternating four steps across layers: (i) <b>representation lifting</b> from discrete "
        "Autoseed shards to continuous fuzzy abstractions M_d; (ii) <b>model subtraction</b> to expose residuals "
        "r^(d) = y − M_(1..d); (iii) <b>higher-level oriented dyadic graph discovery</b> on those residuals (with "
        "<b>confounder subtraction</b> fitted during discovery and optionally dropped at prediction); and (iv) <b>joint "
        "multi-level back-solving / backtracking</b> paired with a <b>1-bit Crystal/Fluid MDL gate</b> that hands off "
        "to continuous shrinkage exactly at the sparse-to-dense phase boundary.",
        st["body"],
    ))
    story.append(Paragraph(
        "Three formal theorems govern the Layer Cake: <b>Residual Unmasking SNR Boost</b> proves that subtracting an "
        "abstracted Layer-1 model strictly multiplies the signal-to-noise ratio of orthogonal Layer-2 structure by "
        "(1 − R₁²)⁻¹; <b>Main-Effect Bleed Annihilation</b> proves that projecting onto orthogonal residuals kills "
        "monomer echoes identically, isolating genuine epistasis; and the <b>Two-Regime Epistasis Dichotomy</b> "
        "separates Type I cooperative interactions between active monomers (unmasked on Layer 2) from Type II "
        "zero-marginal XOR interactions (requiring direct pair discovery).",
        st["body"],
    ))

    story.append(Paragraph("4. Bidirectional MDL, Feature-Injection Wormholes &amp; Generative Residuals", st["h2"]))
    story.append(Paragraph(
        "Classical <b>Minimum Description Length (MDL)</b> (Rissanen, 1978; Barron, Rissanen &amp; Yu, 1998) balances "
        "model bits against residual bits, while <b>pigeonhole incompressibility</b> (Li &amp; Vitányi, 2008) shows "
        "compressibility is a physical law of structured worlds rather than a tautology. Formalizing <b>Adversarial "
        "Self-Abstraction (ASA)</b> reveals three exact failure walls of one-way compression: <i>Additive Bloat</i> "
        "(zero residual does not mean minimal code length; abstraction must run bidirectionally via <b>Expand → Rewrite → "
        "Contract</b>), <i>Adversary Blindness</i> (weak critics see zero correlation on XOR residuals), and <i>Greedy "
        "Reachability Traps</i> (Kolmogorov local minima in the multi-objective model-size landscape).",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Feature Injection as an Information-Theoretic Wormhole:</b> Injecting a discovered first-principles feature "
        "(such as an Autoseed or Layer-Cake motif) into an opaque neural network carries an unavoidable information "
        "overhead — modifying a representation we do not fully understand. Yet across the model-size landscape, injection "
        "acts as a <b>wormhole</b> tunneling straight through stiff MDL local minima: it wins precisely when the "
        "barrier-crossing gain exceeds the injection cost. In generative domains (music, images, biomolecules), the "
        "<b>Two-Triangle Log-Density-Ratio Identity</b> (extending Gutmann &amp; Hyvärinen, 2010) and <b>global "
        "partition-function recoil</b> further prove why generative abstraction requires two-sided signed critics "
        "(attracting real modes while repelling hallucinations) gated directly against real data.",
        st["body"],
    ))

    story.append(Spacer(1, 1))
    story.append(_centered_fig(FIG_DIR / "fig2_layercake_and_wormhole.png", content_w * 0.94, 2.78 / 7.1))
    story.append(Paragraph(
        "<b>Figure 2 | Hierarchical Layer Cake unmasking and MDL wormhole escape.</b> <b>a,</b> Alternating Autoseed "
        "lifting, residual subtraction (boosting orthogonal SNR and annihilating main-effect bleed), backtracking, and "
        "Crystal/Fluid MDL gating. <b>b,</b> Feature-injection wormholes and warp homotopy cross stiff complexity barriers "
        "where strict greedy descent stalls permanently.",
        st["caption"],
    ))

    story.append(_prompt_box(
        "KEY CATALYZING PROMPTS — LAYER CAKE &amp; FEATURE-INJECTION WORMHOLES",
        [
            "\"the bend is wrong and atonal, can you review the new layer cake version of urautoseed and see if it works "
            "better?\"  |  \"can we frame some kind of loop for self-abstraction?... ping-pong learning of sorts\"",
            "\"also, can you try to solve the feature injection overhead from information theoretical perspective. We are "
            "modifying something we do not understand. this must come at a cost\"",
            "\"OK, and can this also tell us when feature injection works, when the benefit exceeds the cost as it creates "
            "a wormhole through such local minima?\"",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 3: PARALLEL KNOWLEDGE FUSION, EXTERNAL HIERARCHY & VALUE OF DIRECTING
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("5. Why H-ASA Sits Outside the Loop: Parallel EKI vs. Sequential Peeling", st["h2"]))
    story.append(Paragraph(
        "Even with Autoseed, Layer Cake, and bidirectional ASA working cleanly, empirical studies uncovered a deeper "
        "phenomenon: a brief human prompt suggesting external pretrained models or physics repositories (<b>External "
        "Knowledge Injection, EKI</b>) leaped over representation ceilings that local autonomous search could not cross. "
        "Formalizing <b>Parallel EKI</b> against <b>Sequential Residual Peeling</b> exposes a sharp symmetry rather than "
        "a universal winner.",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Ensemble Ambiguity &amp; Sub-Min Dominance:</b> Grounded in the Krogh–Vedelsby ambiguity decomposition "
        "(Krogh &amp; Vedelsby, 1995), the squared error of a convex blend of external pillars equals their weighted "
        "average error minus their mutual disagreement. Whenever two pillars carry genuine orthogonal residual signal "
        "(neither subsumes the other), their optimal convex blend lies strictly closer to truth than <i>both</i> "
        "individual pillars simultaneously. On <b>correlated contrast</b> problems — where two noisy predictors look weak "
        "alone yet their difference cancels shared noise — parallel joint fusion succeeds immediately where greedy "
        "sequential peeling stalls.",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Three Failure Walls of Naive Parallelism:</b> First, combining near-duplicate pillars creates an <b>echo "
        "chamber</b> that pays extra description bits for zero diversity gain. Second, unnormalized parallel sums suffer "
        "<b>common-mode overshoot</b> by double-counting shared signal. Third, on <b>masked sequential chains</b> (where "
        "a dominant first-order law hides a subtle second-order signal underneath), Layer-Cake / sequential residual "
        "peeling strictly beats independent parallel screening. Meanwhile, testing many parallel candidates inflates "
        "false discoveries unless every test pays a <b>Telescoping Kraft multiplicity tax</b> (Barron, Rissanen &amp; "
        "Yu, 1998). Placing <b>H-ASA strictly outside</b> the inner Autoseed/Layer-Cake/ASA loop lets both paradigms "
        "compose without corrupting statistical acceptance.",
        st["body"],
    ))

    story.append(Paragraph("6. The Finite-Resource Value of Directing &amp; Two-World Impossibility", st["h2"]))
    story.append(Paragraph(
        "Hierarchy only pays off under finite compute if directing search outweighs its own coordination cost. Extending "
        "decision-theoretic Value of Information (Howard, 1966), H-ASA proves an exact necessary-and-sufficient law: a "
        "director with routing regret ε(π) and overhead c_dir beats the best fixed strategy <b>if and only if</b> "
        "c_dir + ε(π) &lt; V, where V is the ideal <b>Value of Directing</b> across heterogeneous regimes. When one "
        "strategy dominates everywhere (V = 0), hierarchy is strictly worse. Furthermore, a <b>Two-World Impossibility "
        "Theorem</b> proves that a world driven by an unobserved external variable Z and a world of pure noise share "
        "identical observed (X, Y) marginals — so no critic inspecting only the current feature table can distinguish a "
        "representation wall from irreducible noise without probing external signals or matched decoys.",
        st["body"],
    ))

    story.append(Spacer(1, 2))
    story.append(_centered_fig(FIG_DIR / "fig3_eki_and_directing.png", content_w * 0.95, 2.75 / 7.1))
    story.append(Paragraph(
        "<b>Figure 3 | Geometry of Parallel EKI and the finite-resource boundary of hierarchy.</b> <b>a,</b> In residual "
        "space, diverse pillars produce a convex blend strictly inside the minimum-error circle of both parents; collinear "
        "echo chambers collapse the chord to zero. <b>b,</b> Directing phase diagram: external hierarchy wins strictly "
        "below the diagonal (heterogeneous tasks) and loses strictly above it (homogeneous tasks or high overhead).",
        st["caption"],
    ))

    story.append(_prompt_box(
        "KEY CATALYZING PROMPTS — PARALLEL EKI &amp; EXTERNAL H-ASA",
        [
            "\"first, the one we used to learn is 'parallel EKI' approach, check if it is theoretically better and when, "
            "prove in lean4. commit if you find something, then do the H-ASA, call it H-ASA so that the hierarchical is "
            "separate, that is outside of the self-abstraction loop\"",
            "\"Can the model recognise that its current abstraction is inadequate before observing the correct answer?\"",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 4: VISIONARY CREATIVITY VECTORS, HORIZON SEARCH & OPTIMAL PLANNING
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("7. The Visionary Creativity Vector, Anti-Fog Frontier &amp; Weitzman Search", st["h2"]))
    story.append(Paragraph(
        "Experiments on classical string quartets, guitar solos, and image generation (the \"Anti-Cat\" and \"Anti-Vermeer\" "
        "studies) posed a subtle question: how does genuine creative or out-of-distribution generalization differ from "
        "blurry average interpolation (\"muddy fog\") or rote copying? The <b>Visionary Creativity Vector</b> formalizes "
        "this via Signed Autoseed: rather than blending dominant modes, visionary search mines <b>statistically depleted "
        "combinatorial holes</b> (motifs that are valid individually yet have negative pointwise mutual information "
        "together), <b>orthogonal low-frequency residual motifs</b>, and <b>cross-layer peak/residual splits</b> — audited "
        "on an <b>Open-World Anti-Fog Frontier</b> and checked for domain saturation via <b>Heaps' law</b> (Heaps, 1978).",
        st["body"],
    ))
    story.append(Paragraph(
        "In optimization terms, crossing out of a familiar compression basin mirrors classical <b>continuation / warp "
        "homotopy</b> (Allgower &amp; Georg, 1990): temporarily softening complexity flattens the barrier while an "
        "unwarped confirmation gate protects soundness. Because failed hypotheses are rejected reversibly (a convex "
        "payoff, max(0, gain)), higher uncertainty <b>strictly increases option value</b> by Jensen's inequality. "
        "Applying <b>Weitzman's Pandora's Box theorem</b> (Weitzman, 1979) yields an exact phase boundary: optimal "
        "sequential search orders hypotheses by <b>reservation price</b> (value minus probe cost divided by success "
        "probability), proving that a scientist should often probe an unlikely, transformative long shot <i>before</i> a "
        "safer incremental hypothesis even when the long shot has strictly lower standalone expected value.",
        st["body"],
    ))

    story.append(Paragraph("8. Oblique Information, GIGO Skepticism &amp; Optimal-Planning Economics", st["h2"]))
    story.append(Paragraph(
        "<b>Goal-Oriented Oblique Information &amp; Soft Priors (GIGO Respect):</b> Ingesting an existing dataset is "
        "mathematically equivalent to completing an experiment whose measurements project <i>obliquely</i> across latent "
        "physical axes. Extending Bayesian experimental design (Lindley, 1956; Chaloner &amp; Verdinelli, 1995) with "
        "linear <b>goal-oriented target operators</b> (Attia, Alexanderian &amp; Saibaba, 2018) proves that non-orthogonal "
        "auxiliary datasets carry decisive marginal value whenever they project onto the target subspace, while collinear "
        "repeats saturate rapidly. To respect Garbage-In, Garbage-Out (GIGO), meta-learning theorems contrast <b>rigid "
        "priors</b> (unbounded catastrophe when wrong) against <b>soft, skepticism-taxed priors</b> anchored to a "
        "prior-independent shadow (strictly beating blank-slate learning when valid while capping regret when misled).",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Kantorovich–Novozhilov Optimal Planning:</b> Finite-sample abstraction obeys the same duality as mathematical "
        "economic planning under shadow prices (Kantorovich, 1939, 1959; Novozhilov, 1967; Dudkin &amp; Ershov, 1965; "
        "Gol'shtein &amp; Tret'yakov, 1974). <b>Kantorovich variance–bias mixing</b> adds inverse variance and inverse "
        "bias precision so combined risk strictly beats both extremes (echoing James &amp; Stein, 1961), while active "
        "laws earn a live <b>capacity rental price</b>. <b>Dudkin–Ershov Iterative Aggregation–Disaggregation (IAD)</b> "
        "prevents irreversible \"8.888... = 9\" over-abstraction by splitting clusters whose fine discrepancies fail to "
        "contract; <b>Novozhilov feedback costs</b> price inter-context interference; and <b>Gol'shtein–Tret'yakov "
        "proximal steps</b> stabilize flat plateaus without oscillation.",
        st["body"],
    ))

    story.append(Spacer(1, 1))
    story.append(_centered_fig(FIG_DIR / "fig4_weitzman_and_kantorovich.png", content_w * 0.94, 2.75 / 7.1))
    story.append(Paragraph(
        "<b>Figure 4 | Search economics of rare visionary probes and variance–bias allocation.</b> <b>a,</b> Weitzman's "
        "Pandora's Box boundary: inside the amber wedge, a rare visionary probe has lower standalone expected value yet "
        "higher reservation price and must be tested first. <b>b,</b> Kantorovich optimal mixing strictly beats both pure "
        "data and pure prior via additive Fisher precision.",
        st["caption"],
    ))

    story.append(_prompt_box(
        "KEY CATALYZING PROMPTS — VISIONARY VECTOR, OBLIQUE DATA &amp; GIGO (MUSIC, PICTURE &amp; H-ASA THREADS)",
        [
            "\"would real musicians find Autoseed &amp; adversarial self abstractors offensive?... can we do anti-cat "
            "thing to see if the style remains in the non-optima or non-shoulders\"  |  \"yes, and use the visionary creativity vector\"",
            "\"consider also that loading datasets has the same effect as doing experiments... often bit non-orthogonal "
            "data will work, if it projects to the dimension needed\"  |  \"so prior resistance is respect for garbage in garbage out?\"",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 5: COMPLETE 3-STORY SYNTHESIS, OPEN WALLS & PRIMARY LITERATURE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("9. Synthesis Across the Three-Story Stack, Open Walls &amp; References", st["h2"]))

    syn_data = [
        [Paragraph("Named Concept / Layer", st["th"]),
         Paragraph("Core Conceptual Insight (in Words)", st["th"]),
         Paragraph("Primary Literature &amp; Lean Suite", st["th"])],
        [Paragraph("<b>Autoseed &amp; Sparse PSF Deconvolution</b>", st["td"]),
         Paragraph("Huddinge-1 local maxima in excess counts strip collateral shifts; calibrated multiplicative skirts recover rare 1-edit shoulders across strings, grids &amp; graphs.", st["td"]),
         Paragraph("Nitta et al. (2015, <i>eLife</i>) · <i>autoseed_graph</i> (31 Lean thms)", st["td"])],
        [Paragraph("<b>Primitives, Hypersphere &amp; Layer-1 Duality</b>", st["td"]),
         Paragraph("Sparse shards preserve fine correlations while fuzzy PWMs handle warps; hyperspheres push out noise; local counts need global spectral &amp; chiral SE(2) Fluid partners.", st["td"]),
         Paragraph("Nitta et al. (2015) · <i>FirstPrinciplesLayer1</i> (7 thms)", st["td"])],
        [Paragraph("<b>Hierarchical Layer Cake &amp; Unmasking</b>", st["td"]),
         Paragraph("Alternating Autoseed lifting, residual subtraction (SNR × (1−R₁²)⁻¹, zero bleed), confounder removal, backtracking &amp; 1-bit Crystal/Fluid MDL gating.", st["td"]),
         Paragraph("<i>WormholeTheory</i> &amp; <i>autoseed_graph/THEORY.md</i>", st["td"])],
        [Paragraph("<b>Bidirectional MDL, Wormholes &amp; Gen. Residuals</b>", st["td"]),
         Paragraph("Expand→Rewrite→Contract escapes bloat &amp; local basins; feature injection tunnels through stiff MDL minima; generative critics require two-sided signed real-data gates.", st["td"]),
         Paragraph("Rissanen (1978); Barron et al. (1998); Gutmann &amp; Hyvärinen (2010) · <i>ASA/Gen</i> (27)", st["td"])],
        [Paragraph("<b>Parallel EKI Ambiguity &amp; Value of Directing</b>", st["td"]),
         Paragraph("Diverse pillars beat both parents and solve contrasts; hierarchy wins iff heterogeneity V &gt; c_dir + ε(π); X-only critics cannot separate missing Z from noise.", st["td"]),
         Paragraph("Krogh &amp; Vedelsby (1995); Howard (1966) · <i>ParallelEKI/Directing</i> (25)", st["td"])],
        [Paragraph("<b>Visionary Vector, Warp &amp; Weitzman Search</b>", st["td"]),
         Paragraph("Signed holes &amp; PMI-negative combinations avoid muddy fog; warp homotopy flattens barriers; reversible option value &amp; reservation prices justify rare long shots.", st["td"]),
         Paragraph("Weitzman (1979); Allgower &amp; Georg (1990); Heaps (1978) · <i>Horizon</i> (10)", st["td"])],
        [Paragraph("<b>Oblique EIG, GIGO Priors &amp; Optimal Planning</b>", st["td"]),
         Paragraph("Non-orthogonal data adds target precision; soft priors cap GIGO loss; Kantorovich rental prices, Dudkin–Ershov IAD &amp; Novozhilov feedback costs govern finite-sample allocation.", st["td"]),
         Paragraph("Attia et al. (2018); Kantorovich (1959); Novozhilov (1967); Dudkin &amp; Ershov (1965) · <i>Meta/KN</i> (29)", st["td"])],
    ]
    syn_tbl = Table(syn_data, colWidths=[content_w * 0.25, content_w * 0.45, content_w * 0.30])
    syn_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TBL_HEAD),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_TBL_ALT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, C_TBL_RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.9),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.6),
    ]))
    story.append(syn_tbl)
    story.append(Spacer(1, 3))

    story.append(Paragraph("Open Theoretical Walls (Honest Boundaries of What Is Proven)", st["h2"]))
    story.append(Paragraph(
        "•  <b>Autoseed Shoulder Limits &amp; Continuous Domains:</b> Rare 1-edit motifs lacking an orthogonal flank (or "
        "exact affinity plateaus and flat non-peaked natural-image fields) remain exact structural boundaries of local "
        "Autoseed deconvolution.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>Non-Convex Neural Abstraction &amp; Beyond-Support Tails:</b> Current Lean proofs govern discrete/finite-data "
        "MDL, quadratic ambiguity, and Gaussian oblique updates; sharp compression bounds for deep non-convex state "
        "potentials and out-of-support OOD tail certification remain open.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>Smooth Feedback Pricing &amp; Cross-Domain Director Transfer:</b> Extending discrete Novozhilov context "
        "partitions to overlapping continuous regimes — and bounding sample complexity for transferring a learned "
        "research director across distinct scientific disciplines — remain unresolved.",
        st["bullet"],
    ))

    story.append(Spacer(1, 3))
    story.append(Paragraph("Primary Literature Cited", st["h2"]))
    refs = [
        "Allgower, E. L. &amp; Georg, K. (1990). <i>Numerical Continuation Methods: An Introduction.</i> Springer.",
        "Attia, A., Alexanderian, A. &amp; Saibaba, A. K. (2018). Goal-oriented optimal design of experiments for large-scale Bayesian linear inverse problems. <i>SIAM J. Sci. Comput.</i> 40(4), A2096–A2122.",
        "Barron, A., Rissanen, J. &amp; Yu, B. (1998). The Minimum Description Length principle in coding and modeling. <i>IEEE Trans. Inf. Theory</i> 44(6), 2743–2760.",
        "Chaloner, K. &amp; Verdinelli, I. (1995). Bayesian experimental design: A review. <i>Statist. Sci.</i> 10(3), 273–304.",
        "Dudkin, L. M. &amp; Ershov, E. B. (1965). Interindustry balance and material balances of individual products (Iterative Aggregation–Disaggregation). <i>Planovoe Khozyaistvo</i> 5, 59–64.",
        "Gol'shtein, E. G. &amp; Tret'yakov, N. V. (1974/1989). <i>Modified Lagrangians and Monotone Maps in Optimization.</i> Nauka / Wiley.",
        "Gutmann, M. &amp; Hyvärinen, A. (2010). Noise-contrastive estimation: A new estimation principle for unnormalized statistical models. <i>AISTATS</i>, 297–304.",
        "Heaps, H. S. (1978). <i>Information Retrieval: Computational and Theoretical Aspects.</i> Academic Press.",
        "Howard, R. A. (1966). Information value theory. <i>IEEE Trans. Syst. Sci. Cybern.</i> 2(1), 22–26.",
        "James, W. &amp; Stein, C. (1961). Estimation with quadratic loss. <i>Proc. 4th Berkeley Symp. Math. Statist. Probab.</i> 1, 361–379.",
        "Kantorovich, L. V. (1939/1959). <i>Mathematical Methods of Organizing and Planning Production</i>; <i>The Best Use of Economic Resources.</i> USSR Acad. Sci. / Pergamon.",
        "Krogh, A. &amp; Vedelsby, J. (1995). Neural network ensembles, cross validation, and active learning. <i>NeurIPS</i> 7, 231–238.",
        "Li, M. &amp; Vitányi, P. (2008). <i>An Introduction to Kolmogorov Complexity and Its Applications</i> (3rd ed.). Springer.",
        "Lindley, D. V. (1956). On a measure of the information provided by an experiment. <i>Ann. Math. Statist.</i> 27(4), 986–1005.",
        "Nitta, K. R., Jolma, A., Yin, Y., Morgunova, E., Kivioja, T., ... &amp; Taipale, J. (2015). Conservation of transcription factor binding specificities across 600 million years of bilateria evolution (Autoseed). <i>eLife</i> 4, e04837.",
        "Novozhilov, V. V. (1967). <i>Problems of Measuring Outlays and Results under Optimal Planning (Затраты обратной связи).</i> Ekonomika.",
        "Rissanen, J. (1978). Modeling by shortest data description. <i>Automatica</i> 14(5), 465–471.",
        "Weitzman, M. L. (1979). Optimal search for the best alternative (Pandora's Box). <i>Econometrica</i> 47(3), 641–654.",
    ]
    half = (len(refs) + 1) // 2
    ref_left = [Paragraph(r, st["ref"]) for r in refs[:half]]
    ref_right = [Paragraph(r, st["ref"]) for r in refs[half:]]
    ref_tbl = Table([[ref_left, ref_right]], colWidths=[content_w * 0.49, content_w * 0.51])
    ref_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (0, -1), 7),
        ("RIGHTPADDING", (1, 0), (1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(ref_tbl)

    story.append(Spacer(1, 4))
    story.append(_prompt_box(
        "RELEVANT USER PROMPTS (THIS REPORT)",
        [
            "\"write another one on theoretical foundations, and include key prompts if relevant. not very deep into "
            "practical, name the ideas and describe in words, cite relevant articles. add images where needed\"",
            "\"can you explain these, and refer to Nitta? and spend bit more time on the primitives also, so the 'first "
            "principles bit' use 5 pages if needed. for prompts, layer cake, feature injection and visionary vector, "
            "check the music and picture threads\"",
        ],
        st, content_w,
    ))

    story.append(Spacer(1, 5))
    story.append(HRFlowable(width="100%", thickness=0.75, color=C_TBL_RULE, spaceAfter=3.5))
    prov_left = Paragraph(
        "<b>Formal Verification Provenance</b><br/>"
        "Repository: <font name='DV-Mono' size='6.5'>jutaipal/self-abstracting-networks</font> · "
        "<font name='DV-Mono' size='6.5'>h-asa-recursive-director</font><br/>"
        "Scope notice: Builds on cited prior art; no novelty or breakthrough claims are made.",
        st["footer"],
    )
    prov_right = Paragraph(
        "<b>Lean 4 Proof Suites (129 theorems, 0 sorry, standard axioms)</b><br/>"
        "<font name='DV-Mono' size='6.3'>adversarial_self_abstractor/proofs/*.lean</font> (87) + "
        "<font name='DV-Mono' size='6.3'>autoseed_graph</font> (31) + <font name='DV-Mono' size='6.3'>RedPlenty/KN</font> (11)<br/>"
        "Companion PDF: <font name='DV-Mono' size='6.3'>HASA_Architecture_Review_v051.pdf</font> · Paid API cost: $0.00",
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
