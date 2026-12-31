#!/usr/bin/env python3
"""Build the strictly 4-page Nature-style Theoretical Foundations PDF for SAN & H-ASA v0.5.1.

Conceptual, accessible prose naming the core theoretical ideas, explaining them in words,
citing primary literature, and preserving the key user prompts that catalyzed each pillar.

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
C_PROMPT_BG = colors.HexColor("#F5F3FA")
C_PROMPT_BAR = colors.HexColor("#6D4C9E")
C_SPEC_BG = colors.HexColor("#EEF6FA")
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
            "title", fontName="DV-Bold", fontSize=16.0, leading=19.2,
            textColor=C_CHARCOAL, spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", fontName="DV", fontSize=8.85, leading=12.2,
            textColor=C_SLATE, spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "h2", fontName="DV-Bold", fontSize=10.2, leading=13.0,
            textColor=C_NAVY, spaceBefore=4, spaceAfter=3.2,
        ),
        "body": ParagraphStyle(
            "body", fontName="DV", fontSize=8.3, leading=11.5,
            textColor=C_BODY, alignment=TA_LEFT, spaceAfter=3.6,
        ),
        "bullet": ParagraphStyle(
            "bullet", fontName="DV", fontSize=8.1, leading=11.2,
            textColor=C_BODY, leftIndent=10, firstLineIndent=-7, spaceAfter=2.8,
        ),
        "caption": ParagraphStyle(
            "caption", fontName="DV", fontSize=7.3, leading=9.8,
            textColor=C_SLATE, spaceBefore=2.5, spaceAfter=4.5,
        ),
        "kpi_val": ParagraphStyle(
            "kpi_val", fontName="DV-Bold", fontSize=12.0, leading=14.3,
            textColor=C_TEAL, alignment=TA_CENTER, spaceAfter=1.0,
        ),
        "kpi_sub": ParagraphStyle(
            "kpi_sub", fontName="DV", fontSize=7.05, leading=9.2,
            textColor=C_SLATE, alignment=TA_CENTER,
        ),
        "pbox_title": ParagraphStyle(
            "pbox_title", fontName="DV-Bold", fontSize=7.3, leading=9.5,
            textColor=C_PROMPT_BAR, spaceAfter=1.8,
        ),
        "pbox_body": ParagraphStyle(
            "pbox_body", fontName="DV-Oblique", fontSize=7.55, leading=10.1,
            textColor=C_SLATE, spaceAfter=1.2,
        ),
        "th": ParagraphStyle(
            "th", fontName="DV-Bold", fontSize=7.1, leading=9.0,
            textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "td", fontName="DV", fontSize=6.9, leading=8.9,
            textColor=C_BODY,
        ),
        "ref": ParagraphStyle(
            "ref", fontName="DV", fontSize=6.95, leading=9.3,
            textColor=C_SLATE, spaceAfter=1.8,
        ),
        "footer": ParagraphStyle(
            "footer", fontName="DV", fontSize=7.0, leading=9.4,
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
        ("TOPPADDING", (0, 0), (-1, 0), 4.0),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 4.0),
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
                          "H-ASA v0.5.1 · Theoretical Foundations of Hierarchical Adversarial Self-Abstraction")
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
        title="Theoretical Foundations of Hierarchical Adversarial Self-Abstraction (H-ASA)",
        author="Self-Abstracting Networks Research Thread",
    )

    story = []

    # =========================================================================
    # PAGE 1: COMPRESSION, ADVERSARIAL COMPLETENESS & LAYER-1 DUALITY
    # =========================================================================
    story.append(Paragraph("SELF-ABSTRACTING NETWORKS  ·  THEORETICAL FOUNDATIONS  ·  H-ASA v0.5.1", st["kicker"]))
    story.append(Paragraph("Theoretical Foundations of Self-Abstracting Networks", st["title"]))
    story.append(Paragraph(
        "Why naive compression stalls, why single-pass discovery is provably blind, and how information theory, "
        "ensemble geometry, search economics, and optimal planning unify into a two-sided theory of scientific abstraction.",
        st["subtitle"],
    ))

    # 3-column KPI strip
    kpi_data = [[
        Paragraph("87 + 11 Lean Thms", st["kpi_val"]),
        Paragraph("5 Classical Pillars", st["kpi_val"]),
        Paragraph("2-Sided Laws", st["kpi_val"]),
    ], [
        Paragraph("87 core SAN/H-ASA + 11 Red Plenty/KN<br/>Compiler-checked Lean 4 (0 sorry)", st["kpi_sub"]),
        Paragraph("MDL/Kraft · Ambiguity · Directing<br/>Horizon Search · Optimal Planning", st["kpi_sub"]),
        Paragraph("Proves BOTH when abstraction wins<br/>AND exact walls where it must fail", st["kpi_sub"]),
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

    story.append(Paragraph("1. Compression Is Necessary — Yet Naive Abstraction Fails in Three Ways", st["h2"]))
    story.append(Paragraph(
        "Scientific discovery seeks the shortest description leaving only unpredictable noise: <b>Minimum Description "
        "Length (MDL)</b> (Rissanen, 1978; Barron, Rissanen &amp; Yu, 1998) balances theory bit length against unexplained "
        "residual bits, while <b>pigeonhole incompressibility</b> (Li &amp; Vitányi, 2008) shows compressibility is a real "
        "physical regularity, never a free lunch. Formalizing <b>Adversarial Self-Abstraction (ASA)</b> exposes three "
        "exact counterexamples where naive one-way compression fails:",
        st["body"],
    ))

    story.append(Paragraph(
        "•  <b>Additive Bloat &amp; Bidirectional Irreducibility:</b> Driving residuals to zero does not guarantee a "
        "minimal theory. A redundant sum of rules looks complete until abstraction runs <i>bidirectionally</i> "
        "(Expand → Rewrite → Contract) to collapse repeated structure into a shorter quotient law.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>Adversary Blindness:</b> Any capacity-limited critic (such as an affine or marginal residual detector) sees "
        "exact zero correlation on a pure higher-order interaction (e.g., XOR parity) and falsely certifies that nothing "
        "remains to learn. Escalating critic capacity or switching representation is irreducible.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>Greedy Reachability Traps (Kolmogorov Local Minima):</b> Strict one-step monotone descent halts forever "
        "in suboptimal compression basins whenever the shorter global theory can only be reached by temporarily adding "
        "complexity before rewriting and contracting.",
        st["bullet"],
    ))

    story.append(Paragraph(
        "<b>Layer-1 Crystal + Fluid Duality &amp; Generative Residuals:</b> Even the very first layer of perception cannot "
        "rely on a single detector family. Local discrete pattern counters (such as <i>Autoseed</i> k-mers) are provably "
        "blind to global periodicity, and pairwise radial distances are blind to chiral mirror orientation — proving that "
        "a complete first-principles Layer 1 requires both <b>Crystal</b> (local discrete motifs) and <b>Fluid</b> "
        "(global spectral and oriented geometry). In generative modeling, a <b>Two-Triangle Log-Density-Ratio Identity</b> "
        "(extending Gutmann &amp; Hyvärinen, 2010) and <b>global partition-function recoil</b> further prove that "
        "generative residuals require two-sided signed critics (attracting real modes while repelling hallucinations) "
        "gated against real data rather than a surrogate generator alone.",
        st["body"],
    ))

    story.append(Spacer(1, 1))
    story.append(_centered_fig(FIG_DIR / "fig1_mdl_and_layer1.png", content_w * 0.89, 2.75 / 7.1))
    story.append(Paragraph(
        "<b>Figure 1 | Compression barriers and Layer-1 representational duality.</b> <b>a,</b> An unwarped MDL barrier "
        "traps greedy one-step learners in a local basin, whereas temporarily relaxing complexity (warp homotopy) flattens "
        "the barrier so Expand → Rewrite → Contract reaches the global optimum. <b>b,</b> Exact Lean-verified counterexamples "
        "proving why local discrete counts and radial distances must be paired with global spectral and chiral geometry.",
        st["caption"],
    ))

    story.append(_prompt_box(
        "KEY CATALYZING USER PROMPTS — BIDIRECTIONAL LOOPS &amp; FIRST-PRINCIPLES LAYER 1",
        [
            "\"can we frame some kind of loop for self-abstraction?... interleaving of course could be better, often we ask "
            "the same D back (ping-pong learning of sorts), think theoretically first\"",
            "\"remember that first layer of ASA should be the first principle one. And in theory, is autoseed first principle detector?\"",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 2: PARALLEL KNOWLEDGE FUSION, EXTERNAL HIERARCHY & VALUE OF DIRECTING
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("2. Parallel Knowledge Fusion &amp; The Exact Value of Directing", st["h2"]))
    story.append(Paragraph(
        "A central empirical mystery motivated the jump from flat ASA to <b>Hierarchical ASA (H-ASA)</b>: why did a "
        "short human suggestion to consult external models (<b>External Knowledge Injection, EKI</b>) outperform long "
        "autonomous symbolic search? Formalizing <b>Parallel EKI</b> versus <b>Sequential Residual Peeling</b> reveals a "
        "sharp, symmetric duality rather than a universal winner.",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>Ensemble Ambiguity &amp; Sub-Min Dominance:</b> Building on the Krogh–Vedelsby ambiguity decomposition "
        "(Krogh &amp; Vedelsby, 1995), the squared error of a convex blend of external pillars equals their weighted "
        "average error minus their mutual disagreement. Geometrically, whenever two pillars make genuinely diverse errors "
        "(neither pillar subsumes the other's residual), their optimal convex blend lies strictly inside the error circle "
        "of <i>both</i> individual pillars simultaneously. On <b>correlated contrast</b> problems — where two noisy "
        "signals individually look weak yet their difference cancels shared noise — parallel joint discovery succeeds "
        "immediately where greedy sequential peeling stalls.",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>Three Failure Walls of Naive Parallelism — and Why Hierarchy Sits Outside ASA:</b> Parallel fusion is not a "
        "panacea. First, combining near-identical pillars creates an <b>echo chamber</b> that pays extra description bits "
        "for zero diversity gain. Second, unnormalized parallel sums suffer <b>common-mode overshoot</b> by double-counting "
        "shared signal. Third, on <b>masked sequential chains</b> (where a dominant first-order law hides a subtle "
        "second-order mechanism beneath it), sequential residual peeling strictly beats independent parallel screening. "
        "Meanwhile, testing many parallel candidates inflates false discoveries unless guarded by a <b>Telescoping Kraft "
        "multiplicity tax</b> (Barron, Rissanen &amp; Yu, 1998). Keeping the hierarchical director strictly <b>outside</b> "
        "the inner self-abstractor allows both regimes to compose without corrupting statistical acceptance.",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>The Finite-Resource Value of Directing &amp; Hidden-World Impossibility:</b> Having more strategies in a "
        "toolbox only helps under finite compute if choosing among them pays for itself. Borrowing the logic of "
        "decision-theoretic Value of Information (Howard, 1966), H-ASA proves an exact necessary-and-sufficient threshold: "
        "a director with routing regret ε(π) and coordination overhead c_dir beats the best fixed strategy <b>if and only "
        "if</b> c_dir + ε(π) &lt; V, where V is the ideal <b>Value of Directing</b> across heterogeneous tasks. On "
        "homogeneous tasks (V = 0), any directing overhead makes hierarchy strictly worse. Even deeper, a <b>Two-World "
        "Impossibility Theorem</b> proves that a world driven by an unobserved external variable and a world of pure "
        "noise can share identical observed distributions — so no critic looking only at the current feature table can "
        "ever distinguish a representation wall from irreducible noise without probing external signals or matched decoys.",
        st["body"],
    ))

    story.append(Spacer(1, 2))
    story.append(_centered_fig(FIG_DIR / "fig2_eki_and_directing.png", content_w * 0.96, 2.75 / 7.1))
    story.append(Paragraph(
        "<b>Figure 2 | Geometry of Parallel EKI and the finite-resource boundary of hierarchy.</b> <b>a,</b> In residual "
        "space, diversity between two pillars places their optimal convex blend strictly closer to truth than either pillar "
        "alone; collinear echo chambers collapse the chord to zero. <b>b,</b> Exact directing phase diagram: hierarchy wins "
        "strictly below the diagonal (heterogeneous regimes) and loses strictly above it (homogeneous tasks or high overhead).",
        st["caption"],
    ))

    story.append(_prompt_box(
        "KEY CATALYZING USER PROMPTS — PARALLEL EKI &amp; EXTERNAL HIERARCHY",
        [
            "\"first, the one we used to learn is 'parallel EKI' approach, check if it is theoretically better and when, "
            "prove in lean4. commit if you find something, then do the H-ASA, call it H-ASA so that the hierarchical is "
            "separate, that is outside of the self-abstraction loop\"",
            "\"Can the model recognise that its current abstraction is inadequate before observing the correct answer?\"",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 3: HORIZON SEARCH, OBLIQUE INFORMATION & OPTIMAL-PLANNING ECONOMICS
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("3. Over-the-Horizon Search, Oblique Information &amp; Economic Planning", st["h2"]))

    story.append(Paragraph(
        "<b>Warp Homotopy, Reversible Option Value &amp; Weitzman's Pandora's Box:</b> Escaping local MDL basins connects "
        "directly to classical <b>continuation / homotopy methods</b> (Allgower &amp; Georg, 1990): temporarily softening "
        "the complexity penalty flattens a barrier to zero while an unwarped confirmation gate preserves global MDL "
        "soundness. That same reversible gate flips how we should treat uncertainty. Off the Pareto frontier, stronger "
        "priors and broader exploration improve together; on the frontier, they trade off genuinely. Because bad "
        "hypotheses can be discarded at confirmation (a convex payoff, max(0, gain)), higher uncertainty <b>strictly "
        "increases option value</b> by Jensen's inequality. Extending <b>Weitzman's Pandora's Box theorem</b> (Weitzman, "
        "1979) to scientific discovery establishes an exact phase boundary: optimal sequential search ranks hypotheses by "
        "<b>reservation price</b> (payoff minus probe cost divided by success probability). Consequently, a scientist "
        "should often probe an unlikely, transformative long shot <i>before</i> a likely incremental improvement — even "
        "when the long shot has a strictly lower standalone expected value!",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>Goal-Oriented Oblique Information &amp; Skeptical Soft Priors (GIGO Respect):</b> Loading an existing dataset "
        "is mathematically equivalent to running a completed experiment whose measurements point <i>obliquely</i> across "
        "latent physical dimensions. Building on Bayesian optimal experimental design (Lindley, 1956; Chaloner &amp; "
        "Verdinelli, 1995) and linear <b>goal-oriented target operators</b> (Attia, Alexanderian &amp; Saibaba, 2018), "
        "non-orthogonal auxiliary data still delivers high marginal utility whenever it projects onto the specific target "
        "subspace of interest — whereas repeated collinear measurements saturate quickly. To guard against false theorems "
        "or Garbage-In, Garbage-Out (GIGO), our meta-learning theorems contrast <b>rigid priors</b> (which suffer "
        "unbounded catastrophe when wrong) with <b>soft, skepticism-taxed priors</b> anchored to a prior-independent "
        "shadow (which beat blank-slate learning when valid while capping worst-case regret when misled).",
        st["body"],
    ))

    story.append(Paragraph(
        "<b>Optimal-Planning Economics (Kantorovich, Novozhilov &amp; Iterative Disaggregation):</b> Surprisingly, finite-sample "
        "abstraction obeys the same mathematics as 20th-century mathematical economics for allocating scarce resources under "
        "shadow prices (Kantorovich, 1939, 1959; Novozhilov, 1967; Dudkin &amp; Ershov, 1965; Gol'shtein &amp; Tret'yakov, "
        "1974). First, <b>Kantorovich variance–bias mixing</b> yields an exact weight balancing data variance against prior "
        "bias so Fisher precisions add directly and combined risk strictly beats both extremes (echoing James &amp; Stein, "
        "1961), while active laws carry a live <b>capacity rental price</b> that challengers must beat. Second, "
        "<b>Dudkin–Ershov Iterative Aggregation–Disaggregation (IAD)</b> prevents irreversible \"8.888... = 9\" "
        "over-abstraction by splitting coarse clusters whenever fine-grained discrepancies fail to shrink. Third, "
        "<b>Novozhilov feedback costs</b> price every shared abstraction by the interference it imposes on other contexts, "
        "while <b>Gol'shtein–Tret'yakov proximal steps</b> stabilize flat plateaus without oscillation.",
        st["body"],
    ))

    story.append(Spacer(1, 2))
    story.append(_centered_fig(FIG_DIR / "fig3_weitzman_and_oblique.png", content_w * 0.96, 2.75 / 7.1))
    story.append(Paragraph(
        "<b>Figure 3 | Economics of rare discovery and variance–bias allocation.</b> <b>a,</b> Weitzman's Pandora's Box "
        "phase diagram: inside the amber paradox wedge, an unlikely high-impact probe has lower standalone expected value "
        "yet higher reservation index and must be tested before a safe incremental option. <b>b,</b> Kantorovich optimal "
        "mixing adds inverse variance and inverse bias precision so blended risk strictly beats both blank slate and prior.",
        st["caption"],
    ))

    story.append(_prompt_box(
        "KEY CATALYZING USER PROMPTS — OBLIQUE DATA, HORIZON TRADEOFFS &amp; GIGO",
        [
            "\"consider also that loading datasets has the same effect as doing experiments... often bit non-orthogonal data "
            "will work, if it projects to the dimension needed\"",
            "\"consider the Kolmogorov thing with optimal compression local minima, so the over the horizon jump and warp "
            "stuff... less likely discovery of higher importance, is there theory, can you prove?\"",
            "\"so prior resistance is respect for garbage in garbage out? model needs to also be tested for respect to GiGo\"",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 4: SYNTHESIS TABLE, OPEN THEORETICAL WALLS, REFERENCES & PROVENANCE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("4. Theoretical Synthesis, Open Walls &amp; Primary Literature", st["h2"]))

    syn_data = [
        [Paragraph("Named Concept / Principle", st["th"]),
         Paragraph("Core Conceptual Insight (in Words)", st["th"]),
         Paragraph("Primary Literature &amp; Formal Suite", st["th"])],
        [Paragraph("<b>Bidirectional MDL &amp; Adversarial Completeness</b>", st["td"]),
         Paragraph("Zero residual ≠ shortest theory; escaping bloat, critic blindness, and local basins requires Expand→Rewrite→Contract plus escalated critics.", st["td"]),
         Paragraph("Rissanen (1978); Barron et al. (1998); Li &amp; Vitányi (2008) · <i>AdversarialSelfAbstractor</i> (20 thms)", st["td"])],
        [Paragraph("<b>Layer-1 Crystal+Fluid &amp; Generative Residuals</b>", st["td"]),
         Paragraph("Local motifs miss global periodicity and chirality; generative critics need two-sided signed weights and real-data gates to counter partition recoil.", st["td"]),
         Paragraph("Gutmann &amp; Hyvärinen (2010) · <i>FirstPrinciplesLayer1</i> (7) &amp; <i>GenerativeResiduals</i> (7)", st["td"])],
        [Paragraph("<b>Parallel EKI Ambiguity &amp; Telescoping Kraft</b>", st["td"]),
         Paragraph("Diverse pillars strictly beat both parents and solve correlated contrasts, whereas echo chambers lose MDL and masked chains favor sequential peeling.", st["td"]),
         Paragraph("Krogh &amp; Vedelsby (1995); Barron et al. (1998) · <i>ParallelEKITheory</i> (15 thms)", st["td"])],
        [Paragraph("<b>Value of Directing &amp; Two-World Impossibility</b>", st["td"]),
         Paragraph("Hierarchy beats fixed search iff heterogeneity V exceeds directing cost + regret; X-only critics can never tell missing Z apart from pure noise.", st["td"]),
         Paragraph("Howard (1966) · <i>HASADirectingTheory</i> (10 thms)", st["td"])],
        [Paragraph("<b>Warp Homotopy, Oblique EIG &amp; Weitzman Search</b>", st["td"]),
         Paragraph("Temporary complexity relaxation crosses MDL barriers; reversible gates turn uncertainty into option value; reservation indices justify rare transformative probes.", st["td"]),
         Paragraph("Weitzman (1979); Allgower &amp; Georg (1990); Attia et al. (2018) · <i>HorizonExploration</i> (10)", st["td"])],
        [Paragraph("<b>Kantorovich–Novozhilov Optimal Planning &amp; Soft Priors</b>", st["td"]),
         Paragraph("Shadow prices, rental slots, feedback-cost context separation, and IAD reversible disaggregation balance prior trust against GIGO catastrophe.", st["td"]),
         Paragraph("Kantorovich (1959); Novozhilov (1967); Dudkin &amp; Ershov (1965); James &amp; Stein (1961) · <i>Meta/RedPlenty/KN</i> (29)", st["td"])],
    ]
    syn_tbl = Table(syn_data, colWidths=[content_w * 0.25, content_w * 0.44, content_w * 0.31])
    syn_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TBL_HEAD),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_TBL_ALT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, C_TBL_RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.0),
    ]))
    story.append(syn_tbl)
    story.append(Spacer(1, 5))

    story.append(Paragraph("Open Theoretical Walls (What Is Not Yet Proven)", st["h2"]))
    story.append(Paragraph(
        "•  <b>Non-Convex Neural Abstraction &amp; Symmetry Bounds:</b> Existing Lean proofs cover finite-dataset MDL, "
        "quadratic ambiguity, Gaussian oblique updates, and discrete search; sharp finite-sample compression guarantees "
        "for deep non-convex state potentials remain open.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>Beyond-Support Tail Certification:</b> No held-out confirmation set can certify extrapolation far outside "
        "its geometric support without structural Lipschitz or physical-conservation constraints.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "•  <b>Smooth Feedback-Cost Pricing &amp; Cross-Domain Director Transfer:</b> Generalizing discrete Novozhilov "
        "context partitions to continuous overlapping regimes — and bounding sample complexity for transferring learned "
        "research directors across distinct scientific fields — remain open problems.",
        st["bullet"],
    ))

    story.append(Spacer(1, 4))
    story.append(Paragraph("Primary Literature Cited", st["h2"]))
    refs = [
        "Allgower, E. L. &amp; Georg, K. (1990). <i>Numerical Continuation Methods: An Introduction.</i> Springer.",
        "Attia, A., Alexanderian, A. &amp; Saibaba, A. K. (2018). Goal-oriented optimal design of experiments for large-scale Bayesian linear inverse problems. <i>SIAM J. Sci. Comput.</i> 40(4), A2096–A2122.",
        "Barron, A., Rissanen, J. &amp; Yu, B. (1998). The Minimum Description Length principle in coding and modeling. <i>IEEE Trans. Inf. Theory</i> 44(6), 2743–2760.",
        "Chaloner, K. &amp; Verdinelli, I. (1995). Bayesian experimental design: A review. <i>Statist. Sci.</i> 10(3), 273–304.",
        "Dudkin, L. M. &amp; Ershov, E. B. (1965). Interindustry balance and material balances of individual products (Iterative Aggregation–Disaggregation). <i>Planovoe Khozyaistvo</i> 5, 59–64.",
        "Gol'shtein, E. G. &amp; Tret'yakov, N. V. (1974/1989). <i>Modified Lagrangians and Monotone Maps in Optimization.</i> Nauka / Wiley.",
        "Gutmann, M. &amp; Hyvärinen, A. (2010). Noise-contrastive estimation: A new estimation principle for unnormalized statistical models. <i>AISTATS</i>, 297–304.",
        "Howard, R. A. (1966). Information value theory. <i>IEEE Trans. Syst. Sci. Cybern.</i> 2(1), 22–26.",
        "James, W. &amp; Stein, C. (1961). Estimation with quadratic loss. <i>Proc. 4th Berkeley Symp. Math. Statist. Probab.</i> 1, 361–379.",
        "Kantorovich, L. V. (1939/1959). <i>Mathematical Methods of Organizing and Planning Production</i>; <i>The Best Use of Economic Resources.</i> USSR Academy of Sciences / Pergamon.",
        "Krogh, A. &amp; Vedelsby, J. (1995). Neural network ensembles, cross validation, and active learning. <i>NeurIPS</i> 7, 231–238.",
        "Li, M. &amp; Vitányi, P. (2008). <i>An Introduction to Kolmogorov Complexity and Its Applications</i> (3rd ed.). Springer.",
        "Lindley, D. V. (1956). On a measure of the information provided by an experiment. <i>Ann. Math. Statist.</i> 27(4), 986–1005.",
        "Novozhilov, V. V. (1967). <i>Problems of Measuring Outlays and Results under Optimal Planning (Затраты обратной связи).</i> Ekonomika.",
        "Rissanen, J. (1978). Modeling by shortest data description. <i>Automatica</i> 14(5), 465–471.",
        "Weitzman, M. L. (1979). Optimal search for the best alternative (Pandora's Box). <i>Econometrica</i> 47(3), 641–654.",
    ]
    # Compact 2-column reference block so all 16 citations fit crisply with breathing room
    half = (len(refs) + 1) // 2
    ref_left = [Paragraph(r, st["ref"]) for r in refs[:half]]
    ref_right = [Paragraph(r, st["ref"]) for r in refs[half:]]
    ref_tbl = Table([[ref_left, ref_right]], colWidths=[content_w * 0.495, content_w * 0.505])
    ref_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (0, -1), 8),
        ("RIGHTPADDING", (1, 0), (1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(ref_tbl)

    story.append(Spacer(1, 5))
    story.append(_prompt_box(
        "RELEVANT USER PROMPT (THIS REPORT)",
        [
            "\"OK, thanks, commit the pdf also, and write another one on theoretical foundations, and include key prompts "
            "if relevant. not very deep into practical, name the ideas and describe in words, cite relevant articles. add images where needed\"",
        ],
        st, content_w,
    ))

    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.75, color=C_TBL_RULE, spaceAfter=4))
    prov_left = Paragraph(
        "<b>Formal Verification Provenance</b><br/>"
        "Repository: <font name='DV-Mono' size='6.6'>jutaipal/self-abstracting-networks</font> · "
        "<font name='DV-Mono' size='6.6'>h-asa-recursive-director</font><br/>"
        "Scope notice: All underlying theorems build on cited prior art; no novelty claims are made.",
        st["footer"],
    )
    prov_right = Paragraph(
        "<b>Lean 4 Proof Suites (0 sorry, standard axioms)</b><br/>"
        "<font name='DV-Mono' size='6.4'>adversarial_self_abstractor/proofs/*.lean</font> (87 thms) + "
        "<font name='DV-Mono' size='6.4'>RedPlenty/KN</font> (11 thms)<br/>"
        "Companion PDF: <font name='DV-Mono' size='6.4'>HASA_Architecture_Review_v051.pdf</font> · Paid API cost: $0.00",
        st["footer"],
    )
    prov_tbl = Table([[prov_left, prov_right]], colWidths=[content_w * 0.49, content_w * 0.51])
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
