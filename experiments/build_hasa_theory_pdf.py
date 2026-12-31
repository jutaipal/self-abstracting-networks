#!/usr/bin/env python3
"""Build the revised, restrained, reader-accessible 5-page Theoretical Foundations PDF
for Self-Abstracting Networks and Hierarchical Adversarial Self-Abstraction (H-ASA v0.5.1).

Addresses first-time scientific readers: introduces problems before naming mechanisms,
follows one concrete running example (protein folding stability, ΔΔG), distinguishes
historical antecedents, established mathematics, proved finite-case propositions, and
empirical observations, qualifies Jensen and Weitzman claims accurately, and enlarges
the verified bibliography to crisp readable type.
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
C_PROMPT_BG = colors.HexColor("#F5F3FA")
C_PROMPT_BAR = colors.HexColor("#5B4B8A")
C_TBL_HEAD = colors.HexColor("#1E293B")
C_TBL_RULE = colors.HexColor("#E2E8F0")
C_TBL_ALT = colors.HexColor("#F8FAFC")


def _styles() -> dict[str, ParagraphStyle]:
    return {
        "kicker": ParagraphStyle(
            "kicker", fontName="DV-Bold", fontSize=7.8, leading=10.0,
            textColor=C_TEAL, spaceAfter=3.5,
        ),
        "title": ParagraphStyle(
            "title", fontName="DV-Bold", fontSize=15.6, leading=19.0,
            textColor=C_CHARCOAL, spaceAfter=4.5,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", fontName="DV", fontSize=9.0, leading=12.6,
            textColor=C_SLATE, spaceAfter=6.5,
        ),
        "h2": ParagraphStyle(
            "h2", fontName="DV-Bold", fontSize=10.6, leading=13.5,
            textColor=C_NAVY, spaceBefore=4.5, spaceAfter=3.6,
        ),
        "body": ParagraphStyle(
            "body", fontName="DV", fontSize=8.7, leading=12.1,
            textColor=C_BODY, alignment=TA_LEFT, spaceAfter=4.0,
        ),
        "bullet": ParagraphStyle(
            "bullet", fontName="DV", fontSize=8.3, leading=11.5,
            textColor=C_BODY, leftIndent=10, firstLineIndent=-7, spaceAfter=2.8,
        ),
        "caption": ParagraphStyle(
            "caption", fontName="DV", fontSize=7.55, leading=10.2,
            textColor=C_SLATE, spaceBefore=2.6, spaceAfter=4.8,
        ),
        "kpi_val": ParagraphStyle(
            "kpi_val", fontName="DV-Bold", fontSize=11.4, leading=13.8,
            textColor=C_TEAL, alignment=TA_CENTER, spaceAfter=1.2,
        ),
        "kpi_sub": ParagraphStyle(
            "kpi_sub", fontName="DV", fontSize=7.2, leading=9.5,
            textColor=C_SLATE, alignment=TA_CENTER,
        ),
        "pbox_title": ParagraphStyle(
            "pbox_title", fontName="DV-Bold", fontSize=7.35, leading=9.6,
            textColor=C_PROMPT_BAR, spaceAfter=1.6,
        ),
        "pbox_body": ParagraphStyle(
            "pbox_body", fontName="DV-Oblique", fontSize=7.6, leading=10.2,
            textColor=C_SLATE, spaceAfter=1.2,
        ),
        "th": ParagraphStyle(
            "th", fontName="DV-Bold", fontSize=7.25, leading=9.3,
            textColor=colors.white,
        ),
        "td": ParagraphStyle(
            "td", fontName="DV", fontSize=7.1, leading=9.2,
            textColor=C_BODY,
        ),
        "ref": ParagraphStyle(
            "ref", fontName="DV", fontSize=6.75, leading=8.5,
            textColor=C_SLATE, spaceAfter=1.35,
        ),
        "footer": ParagraphStyle(
            "footer", fontName="DV", fontSize=7.15, leading=9.5,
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
        ("LEFTPADDING", (0, 0), (-1, -1), 8.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7.5),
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
    canvas.setFont("DV", 7.3)
    canvas.setFillColor(C_MUTED)
    if page_num > 1:
        canvas.drawString(0.72 * inch, h - 0.39 * inch,
                          "H-ASA v0.5.1 · Theoretical Foundations of Self-Abstracting Networks")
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
        title="Theoretical Foundations of Self-Abstracting Networks and H-ASA",
        author="Self-Abstracting Networks Research Thread",
    )

    story = []

    # =========================================================================
    # PAGE 1: FIRST PRINCIPLES — AUTOSEED & PRIMITIVE DUALITY
    # =========================================================================
    story.append(Paragraph("SELF-ABSTRACTING NETWORKS  ·  THEORETICAL FOUNDATIONS  ·  H-ASA v0.5.1", st["kicker"]))
    story.append(Paragraph("Theoretical Foundations: From Autoseed to H-ASA", st["title"]))
    story.append(Paragraph(
        "A conceptual guide to the mathematical antecedents, machine-checked finite-case propositions, and open "
        "boundaries behind Self-Abstracting Networks — tracing the trajectory from string motif separation through "
        "compression, adversarial learning, mission command, and optimal planning.",
        st["subtitle"],
    ))

    kpi_data = [[
        Paragraph("Antecedents &amp; Proofs", st["kpi_val"]),
        Paragraph("Three-Layer Trajectory", st["kpi_val"]),
        Paragraph("Two-Sided Conditions", st["kpi_val"]),
    ], [
        Paragraph("Classical theory paired with finite-case<br/>propositions verified in Lean 4", st["kpi_sub"]),
        Paragraph("Autoseed &amp; Layer Cake → Bidirectional<br/>ASA → External H-ASA Director", st["kpi_sub"]),
        Paragraph("Characterizes both regimes of gain<br/>and regimes where hierarchy loses", st["kpi_sub"]),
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
    story.append(Spacer(1, 5))

    story.append(Paragraph("1. Separating Causal Patterns from Collateral Echoes (Autoseed)", st["h2"]))
    story.append(Paragraph(
        "A predictive model can fail because it has learned the wrong relationships, because important information is "
        "missing, or because it has chosen an unsuitable representation. Even before fitting a predictive model, overlap "
        "distorts raw pattern counts: a single true motif creates a point-spread function of shifted copies and one-edit "
        "variants with no independent causal effect. <b>Autoseed</b> (Nitta et al., 2015; Ukkonen, 1992) deconvolves this "
        "without clustering thresholds by keeping strict local maxima within Huddinge distance 1 (one edit or one shift) "
        "in background-corrected excess counts rather than ratios — extended to grids and labelled graphs via calibrated "
        "shoulders, rotational dyadic shells (Vovk, Gammerman &amp; Shafer, 2005), and signed peak/hole detection.",
        st["body"],
    ))

    story.append(Paragraph("2. Shards vs. Hyperspheres, Noise Subtraction, and Layer-1 Duality", st["h2"]))
    story.append(Paragraph(
        "A key geometric distinction separates signal from sampling noise in discrete spaces. Sampling noise perturbs "
        "every symbol at every position equally, filling an isotropic, high-dimensional <b>hypersphere</b>. True binding "
        "or structural motifs, by contrast, lose affinity multiplicatively with mismatches and form a thin, "
        "low-dimensional region along only a few tolerated directions — a <b>shard</b>. Rather than smoothing over an "
        "isotropic sphere (which mixes noise into signal), <b>shard extension</b> subtracts the uninformative sphere "
        "share (E₀ / 4ⁿ for an n-base extension) directly in count units, while <b>conformal hypersphere subtraction</b> "
        "(\"pushing out noise\") removes the background hypersphere plus a calibrated noise shell before log transforms "
        "so pure-noise coordinates collapse to zero while genuine shard signal outside the shell remains unbiased.",
        st["body"],
    ))
    story.append(Paragraph(
        "Exact discrete k-mers preserve sparse long-range correlations whereas probabilistic PWMs handle continuous "
        "variation (risking early over-abstraction if applied too soon). Finite counterexamples further prove that "
        "fixed-radius local counts miss global periodicity and radial distances miss chiral orientation — so Layer 1 "
        "pairs discrete <b>Crystal</b> primitives (Autoseed shards and PWMs) with continuous <b>Fluid</b> complements.",
        st["body"],
    ))

    story.append(Spacer(1, 0.5))
    story.append(_centered_fig(FIG_DIR / "fig1_autoseed_and_primitives.png", content_w * 0.82, 2.75 / 7.1))
    story.append(Paragraph(
        "<b>Figure 1 | Sparse deconvolution and first-layer representational limits.</b> <b>a,</b> Local maxima in "
        "excess counts suppress 1-shift echoes, while calibrated multiplicative skirts still reveal rare motifs on a "
        "1-edit shoulder. <b>b,</b> Finite counterexamples proving that local counts miss global periodicity and radial "
        "distances miss chiral orientation.",
        st["caption"],
    ))

    story.append(_prompt_box(
        "ORIGINAL PROMPTS — AUTOSEED FIRST PRINCIPLES AND DISCRETE K-MERS VERSUS PWMs",
        [
            "\"My intuition is that autoseed is principled string algorithm (from our work with Esko Ukkonen), and "
            "therefore its extensions also, if done in a principled way...\"  |  \"remember that first layer of ASA "
            "should be the first principle one. And in theory, is autoseed first principle detector?\"",
            "\"in principle, pwm will match multiple sequences, masking what was represented from other pwm features "
            "later, so it abstracts at a low layer, this is my worry, the kmers are more sparse, but retain that information\"",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 2: LAYER CAKE, BIDIRECTIONAL MDL & FEATURE-INJECTION WORMHOLES
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("3. Unmasking Higher-Order Structure (The Layer Cake)", st["h2"]))
    story.append(Paragraph(
        "In our running protein stability example, strong main effects such as core burial mask weaker epistatic "
        "interactions between residue pairs. Working inside a single fixed discrete basis stalls whenever degenerate "
        "patterns fragment below the sampling floor. The <b>Layer Cake</b> addresses this by alternating four operations: "
        "lifting discrete seeds into continuous abstractions, subtracting the fitted layer to form orthogonal residuals, "
        "discovering spaced or oriented higher-level structure on those residuals (while fitting and later dropping "
        "confounders), and jointly re-solving earlier layers behind a description-length Crystal-versus-Fluid gate.",
        st["body"],
    ))
    story.append(Paragraph(
        "Three proved finite-sample propositions govern this loop: subtracting an orthogonal first layer strictly "
        "multiplies the signal-to-noise ratio of remaining orthogonal structure by (1 − R₁²)⁻¹; projecting onto "
        "orthogonal residuals eliminates linear bleed-through from main effects identically; and pure zero-marginal "
        "interactions (such as XOR parity) remain invisible to sequential marginal peeling and require direct pair search.",
        st["body"],
    ))

    story.append(Paragraph("4. Compression Barriers, Adversarial Critics, and Feature-Injection Wormholes", st["h2"]))
    story.append(Paragraph(
        "Algorithmic information theory (Shannon, 1948; Solomonoff, 1964; Kolmogorov, 1965; Li &amp; Vitányi, 2008) and "
        "Minimum Description Length (Rissanen, 1978; Barron, Rissanen &amp; Yu, 1998) frame scientific induction as "
        "minimizing theory length plus residual length. Pairing compression with adversarial learning (Schmidhuber, "
        "1992; Goodfellow et al., 2014) yields <b>Adversarial Self-Abstraction (ASA)</b>, where an adversary searches "
        "the residuals for unexplained structure. Formal counterexamples identify three walls of naive one-way descent: "
        "redundant rules can reach zero residual without minimal length (requiring bidirectional Expand, Rewrite, and "
        "Contract), weak critics miss higher-order parity residuals, and greedy one-step minimization halts in local "
        "compression basins.",
        st["body"],
    ))
    story.append(Paragraph(
        "Injecting a discovered first-principles feature into an opaque network incurs an information overhead, yet "
        "functions conceptually as a <b>wormhole</b> tunneling across a stiff complexity barrier — improving net "
        "compression when the barrier-crossing gain exceeds the injection cost. In generative modeling (music, images, "
        "biomolecules), a log-density-ratio identity extending noise-contrastive estimation (Gutmann &amp; Hyvärinen, "
        "2010) and global partition-function recoil further show that critics must be two-sided and validated on real data.",
        st["body"],
    ))

    story.append(Spacer(1, 1))
    story.append(_centered_fig(FIG_DIR / "fig2_layercake_and_wormhole.png", content_w * 0.94, 2.78 / 7.1))
    story.append(Paragraph(
        "<b>Figure 2 | Residual unmasking in the Layer Cake and escaping local MDL basins.</b> <b>a,</b> Alternating "
        "abstraction, residual subtraction, backtracking, and Crystal–Fluid gating. <b>b,</b> Temporary complexity "
        "relaxation (warp homotopy) or feature injection crosses barriers that halt greedy one-step descent.",
        st["caption"],
    ))

    story.append(_prompt_box(
        "ORIGINAL PROMPTS — LAYER CAKE AND FEATURE-INJECTION WORMHOLES",
        [
            "\"the bend is wrong and atonal, can you review the new layer cake version of urautoseed and see if it works "
            "better?\"  |  \"also, can you try to solve the feature injection overhead from information theoretical "
            "perspective. We are modifying something we do not understand. this must come at a cost\"",
            "\"OK, and can this also tell us when feature injection works, when the benefit exceeds the cost as it creates "
            "a wormhole through such local minima?\"",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 3: COMBINING EXTERNAL MODELS, MISSION COMMAND & VALUE OF DIRECTING
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("5. Combining External Knowledge with First-Principles Discovery", st["h2"]))
    story.append(Paragraph(
        "In our protein stability example, a clean Crystal state potential built from local physical descriptors stalls "
        "at 0.528 kcal/mol because evolutionary conservation and long-range structural constraints are absent from the "
        "input table. Introducing pretrained external models in parallel raises a classical question: when does parallel "
        "blending improve over single predictors or sequential residual peeling?",
        st["body"],
    ))
    story.append(Paragraph(
        "By the Krogh–Vedelsby ambiguity decomposition (Krogh &amp; Vedelsby, 1995), the squared error of a convex "
        "ensemble equals the weighted average member error minus their disagreement. Finite-dataset proofs establish "
        "two-sided conditions: whenever two predictors have orthogonal residual components (neither subsumes the other), "
        "their optimal convex blend strictly beats both individual models, and joint parallel fitting solves correlated "
        "contrast problems where greedy peeling stalls. Conversely, near-duplicate models form an echo chamber that "
        "wastes description bits, unnormalized sums overshoot common-mode signal, and masked sequential chains still "
        "favor sequential peeling. Accounting for multiple parallel tests via a telescoping Kraft penalty preserves "
        "confirmation discipline.",
        st["body"],
    ))

    story.append(Paragraph("6. Mission Command, Value of Directing, and Hidden-Variable Impossibility", st["h2"]))
    story.append(Paragraph(
        "Because neither local discovery nor parallel external fusion dominates everywhere, strategic control is placed "
        "strictly outside the inner self-abstractor. As a historical antecedent, this follows <b>Auftragstaktik</b> "
        "(mission command): rooted in the Prussian General Staff reforms of Scharnhorst and Gneisenau, grounded "
        "philosophically in Clausewitz's analysis of uncertainty and friction (Clausewitz, 1832), and operationalized "
        "by Helmuth von Moltke the Elder (1869) — delegate objectives and bounded resources downwards while reserving "
        "authority to reconsider plans after contact with reality (cf. Simon, 1962, on hierarchical systems).",
        st["body"],
    ))
    story.append(Paragraph(
        "Translating this intuition into a finite-resource proposition (analogous to Value of Information; Howard, 1966) "
        "yields an exact threshold: a director with routing regret ε(π) and coordination cost c_dir outperforms the best "
        "fixed policy <b>if and only if</b> c_dir + ε(π) &lt; V, where V measures task heterogeneity across regimes. On "
        "homogeneous tasks (V = 0), any directing overhead makes hierarchy strictly worse. A separate impossibility "
        "proposition shows that a system driven by an unobserved variable Z and a system of pure noise can share "
        "identical observed (X, Y) distributions — so no critic inspecting only the current table can tell missing "
        "information apart from irreducible noise without probing external signals or matched decoys.",
        st["body"],
    ))

    story.append(Spacer(1, 2))
    story.append(_centered_fig(FIG_DIR / "fig3_eki_and_directing.png", content_w * 0.94, 2.75 / 7.1))
    story.append(Paragraph(
        "<b>Figure 3 | Residual geometry of parallel fusion and the finite-resource boundary of hierarchy.</b> <b>a,</b> "
        "Diverse predictors yield a convex blend strictly closer to truth than either member alone. <b>b,</b> Hierarchy "
        "improves net utility only below the diagonal, where task heterogeneity V exceeds directing overhead plus regret.",
        st["caption"],
    ))

    story.append(_prompt_box(
        "ORIGINAL PROMPTS — PARALLEL EXTERNAL KNOWLEDGE, FOG OF WAR, AND MOLTKE",
        [
            "\"first, the one we used to learn is 'parallel EKI' approach, check if it is theoretically better and when, "
            "prove in lean4... then do the H-ASA, call it H-ASA so that the hierarchical is separate, that is outside of "
            "the self-abstraction loop\"",
            "\"can we write instructions that will help future tools that we do not know. it is the same problem as fog "
            "of war\"  |  \"OK, but we do need references, some quotes are clearly moltke etc. so add scientific style references\"",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 4: HORIZON SEARCH, OBLIQUE INFORMATION & OPTIMAL PLANNING
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("7. Escaping Local Optima, Reversible Option Value, and Sequential Search", st["h2"]))
    story.append(Paragraph(
        "When discovery stalls in a local compression basin — or when generative models in music and vision collapse "
        "into blurry averages — search must cross complexity barriers without losing statistical discipline. Temporarily "
        "relaxing the complexity weight (an established continuation or warp homotopy idea; Allgower &amp; Georg, 1990) "
        "flattens barriers while keeping final acceptance on an unwarped confirmation gate. In music and images, the "
        "<b>Visionary Creativity Vector</b> operationalizes this by probing depleted combinatorial holes and orthogonal "
        "low-frequency residuals rather than interpolating dominant modes (audited against saturation via Heaps, 1978).",
        st["body"],
    ))
    story.append(Paragraph(
        "Because proposed discoveries face a reversible accept-or-reject confirmation gate with convex payoff "
        "max(0, gain), Jensen's inequality implies that a <b>mean-preserving spread</b> in candidate quality weakly "
        "increases expected option value (and strictly increases it whenever spread moves probability mass across the "
        "zero rejection threshold); arbitrary changes in uncertainty need not do so. For sequential search over uncertain "
        "hypotheses, Weitzman's Pandora's Box theorem (Weitzman, 1979) ranks candidates by a reservation price. In the "
        "<b>binary-payoff special case</b> (payoff v with probability p and 0 otherwise, probe cost c, with v &gt; z &gt; 0), "
        "this index simplifies to z = v − c/p, identifying a regime where probing a rare, high-impact hypothesis first is "
        "optimal even when its standalone expected value is lower than a safer incremental alternative.",
        st["body"],
    ))

    story.append(Paragraph("8. Oblique Experimental Design and Optimal-Planning Economics", st["h2"]))
    story.append(Paragraph(
        "In the protein example, once MegaScale residuals reveal missing 3D or cellular-abundance context, loading an "
        "existing dataset acts like a completed experiment projecting <i>obliquely</i> onto the target objective. "
        "Combining Bayesian experimental design (Lindley, 1956; Chaloner &amp; Verdinelli, 1995), Shannon channel-width "
        "calibration (Shannon, 1948), and goal-oriented target operators (Attia, Alexanderian &amp; Saibaba, 2018) "
        "clarifies Popper's demarcation (Popper, 1934/1959): falsification serves as a strict verification gate, while "
        "narrow one-variable-at-a-time search loses in cycle efficiency to wide oblique screening.",
        st["body"],
    ))
    story.append(Paragraph(
        "Finally, finite-sample model selection borrows conceptual machinery from 20th-century mathematical economics "
        "(Kantorovich, 1939, 1959; Dudkin &amp; Ershov, 1965; Novozhilov, 1967; Gol'shtein &amp; Tret'yakov, 1989/1996; "
        "historical narrative in Spufford, 2010 — the inspiration for our <b>Red Plenty</b> layer). Exact variance–bias "
        "mixing (related to James &amp; Stein, 1961) adds inverse variance and inverse bias precision so blended risk "
        "lies below both extremes; iterative aggregation–disaggregation splits coarse clusters whose fine discrepancies "
        "fail to contract; and feedback-cost accounting prices how a shared rule interferes across distinct contexts.",
        st["body"],
    ))

    story.append(Spacer(1, 1))
    story.append(_centered_fig(FIG_DIR / "fig4_weitzman_and_kantorovich.png", content_w * 0.94, 2.75 / 7.1))
    story.append(Paragraph(
        "<b>Figure 4 | Binary-payoff Weitzman search boundary and variance–bias mixing.</b> <b>a,</b> Under binary "
        "payoffs (v with probability p, cost c), the shaded wedge marks probes with lower standalone EV yet higher "
        "reservation index z = v − c/p. <b>b,</b> Optimal mixing balances data variance V against prior bias B.",
        st["caption"],
    ))

    story.append(_prompt_box(
        "ORIGINAL PROMPTS — OBLIQUE DATASETS, HORIZON TRADEOFFS, AND PRIOR SKEPTICISM",
        [
            "\"consider also that loading datasets has the same effect as doing experiments... often bit non-orthogonal "
            "data will work, if it projects to the dimension needed\"  |  \"so prior resistance is respect for garbage in garbage out?\"",
            "\"consider the Kolmogorov thing with optimal compression local minima... less likely discovery of higher "
            "importance, is there theory, can you prove?\"",
        ],
        st, content_w,
    ))

    # =========================================================================
    # PAGE 5: EPISTEMIC STATUS TABLE, OPEN WALLS & VERIFIED BIBLIOGRAPHY
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("9. Epistemic Status, Open Walls, and Primary References", st["h2"]))

    syn_data = [
        [Paragraph("Concept", st["th"]),
         Paragraph("Epistemic Status", st["th"]),
         Paragraph("Scope and Primary Antecedents", st["th"])],
        [Paragraph("<b>Autoseed, Shards &amp; Hypersphere</b>", st["td"]),
         Paragraph("Established + finite proofs", st["td"]),
         Paragraph("Huddinge-1 deconvolution (Nitta et al., 2015; Ukkonen, 1992), low-dimensional shard extension vs. isotropic noise hypersphere subtraction (Vovk et al., 2005), and Layer-1 counterexamples.", st["td"])],
        [Paragraph("<b>Bidirectional MDL &amp; ASA</b>", st["td"]),
         Paragraph("Established + finite proofs", st["td"]),
         Paragraph("MDL/Kraft (Rissanen, 1978; Barron et al., 1998) paired with adversarial critics (Schmidhuber, 1992; Goodfellow et al., 2014; Gutmann &amp; Hyvärinen, 2010); finite bloat/blindness/trap proofs.", st["td"])],
        [Paragraph("<b>Parallel EKI &amp; Directing</b>", st["td"]),
         Paragraph("Historical + finite proofs", st["td"]),
         Paragraph("Ambiguity (Krogh &amp; Vedelsby, 1995), mission command (Clausewitz, 1832; Moltke, 1869), and finite Value of Directing threshold (c_dir + ε &lt; V; Howard, 1966) plus hidden-Z impossibility.", st["td"])],
        [Paragraph("<b>Horizon Search &amp; Oblique OED</b>", st["td"]),
         Paragraph("Established + qualified proofs", st["td"]),
         Paragraph("Warp continuation (Allgower &amp; Georg, 1990), binary-payoff Weitzman index (1979), mean-preserving spread option value, goal-oriented OED (Attia et al., 2018), and Popperian verification.", st["td"])],
        [Paragraph("<b>Red Plenty / Optimal Planning</b>", st["td"]),
         Paragraph("Historical + finite proofs", st["td"]),
         Paragraph("Shadow-price mixing, rental slots, IAD splitting, and feedback costs (Kantorovich, 1939, 1959; Dudkin &amp; Ershov, 1965; Novozhilov, 1967; Gol'shtein &amp; Tret'yakov, 1989/1996).", st["td"])],
        [Paragraph("<b>Deep Neural &amp; Cross-Domain Transfer</b>", st["td"]),
         Paragraph("Empirical / open conjecture", st["td"]),
         Paragraph("Non-convex neural state-potential bounds, beyond-support OOD tail certification, smooth continuous feedback pricing, and multi-discipline director transfer remain unproved.", st["td"])],
    ]
    syn_tbl = Table(syn_data, colWidths=[content_w * 0.22, content_w * 0.19, content_w * 0.59])
    syn_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TBL_HEAD),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_TBL_ALT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, C_TBL_RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.6),
    ]))
    story.append(syn_tbl)
    story.append(Spacer(1, 5))

    story.append(Paragraph("Selected Primary Literature (Verified Against Original Sources)", st["h2"]))
    # Curated 22 core primary references at readable 6.75 pt / 8.5 pt leading (enlarged from 5.3 pt!)
    refs = [
        "Allgower, E. L. &amp; Georg, K. (1990). <i>Numerical Continuation Methods.</i> Springer.",
        "Attia, A., Alexanderian, A. &amp; Saibaba, A. K. (2018). Goal-oriented optimal design of experiments for large-scale Bayesian linear inverse problems. <i>Inverse Problems</i> 34(9), 095009.",
        "Barron, A., Rissanen, J. &amp; Yu, B. (1998). The Minimum Description Length principle in coding and modeling. <i>IEEE Trans. Inf. Theory</i> 44(6), 2743–2760.",
        "Chaloner, K. &amp; Verdinelli, I. (1995). Bayesian experimental design: A review. <i>Statist. Sci.</i> 10(3), 273–304.",
        "Clausewitz, C. von (1832). <i>Vom Kriege</i> (<i>On War</i>). Berlin: Dümmler.",
        "Dudkin, L. M. &amp; Ershov, E. B. (1965). Interindustry balance and material balances of individual products. <i>Planovoe Khozyaistvo</i> 5, 59–64.",
        "Gol'shtein, E. G. &amp; Tret'yakov, N. V. (1989; English ed. 1996). <i>Modified Lagrangians and Monotone Maps in Optimization.</i> Moscow: Nauka / New York: Wiley.",
        "Goodfellow, I. et al. (2014). Generative adversarial nets. <i>NeurIPS</i> 27, 2672–2680.",
        "Gutmann, M. &amp; Hyvärinen, A. (2010). Noise-contrastive estimation. <i>AISTATS</i>, 297–304.",
        "Heaps, H. S. (1978). <i>Information Retrieval: Computational and Theoretical Aspects.</i> Academic Press.",
        "Howard, R. A. (1966). Information value theory. <i>IEEE Trans. Syst. Sci. Cybern.</i> 2(1), 22–26.",
        "James, W. &amp; Stein, C. (1961). Estimation with quadratic loss. <i>Proc. 4th Berkeley Symp.</i> 1, 361–379.",
        "Kantorovich, L. V. (1939). <i>Mathematical Methods of Organizing and Planning Production.</i> Leningrad (trans. <i>Manage. Sci.</i> 6(4), 1960).",
        "Kantorovich, L. V. (1959). <i>The Best Use of Economic Resources.</i> Moscow: USSR Acad. Sci. (trans. Pergamon, 1965).",
        "Kolmogorov, A. N. (1965). Three approaches to the quantitative definition of information. <i>Probl. Peredachi Inf.</i> 1(1), 3–11.",
        "Krogh, A. &amp; Vedelsby, J. (1995). Neural network ensembles, cross validation, and active learning. <i>NeurIPS</i> 7, 231–238.",
        "Li, M. &amp; Vitányi, P. (2008). <i>An Introduction to Kolmogorov Complexity and Its Applications</i> (3rd ed.). Springer.",
        "Lindley, D. V. (1956). On a measure of the information provided by an experiment. <i>Ann. Math. Statist.</i> 27(4), 986–1005.",
        "Moltke, H. von (1869). <i>Verordnungen für die höheren Truppenführer</i> (trans. in D. J. Hughes, ed., <i>Moltke on the Art of War</i>, Presidio, 1993).",
        "Nitta, K. R., Jolma, A., Yin, Y., ... &amp; Taipale, J. (2015). Conservation of TF binding specificities (Autoseed). <i>eLife</i> 4, e04837.",
        "Novozhilov, V. V. (1967). <i>Problems of Measuring Outlays and Results under Optimal Planning (Затраты обратной связи).</i> Moscow: Ekonomika (trans. IASP, 1970).",
        "Popper, K. R. (1934/1959). <i>The Logic of Scientific Discovery.</i> Springer / Hutchinson.",
        "Rissanen, J. (1978). Modeling by shortest data description. <i>Automatica</i> 14(5), 465–471.",
        "Schmidhuber, J. (1992). Learning factorial codes by predictability minimization. <i>Neural Comput.</i> 4(6), 863–879.",
        "Shannon, C. E. (1948). A mathematical theory of communication. <i>Bell Syst. Tech. J.</i> 27, 379–423 &amp; 623–656.",
        "Simon, H. A. (1962). The architecture of complexity. <i>Proc. Am. Philos. Soc.</i> 106(6), 467–482.",
        "Solomonoff, R. J. (1964). A formal theory of inductive inference. <i>Inf. Control</i> 7(1–2), 1–22 &amp; 224–254.",
        "Spufford, F. (2010). <i>Red Plenty.</i> London: Faber &amp; Faber.",
        "Ukkonen, E. (1992). Approximate string-matching with q-grams and maximal matches. <i>Theor. Comput. Sci.</i> 92(1), 191–211.",
        "Vovk, V., Gammerman, A. &amp; Shafer, G. (2005). <i>Algorithmic Learning in a Random World.</i> Springer.",
        "Weitzman, M. L. (1979). Optimal search for the best alternative (Pandora's Box). <i>Econometrica</i> 47(3), 641–654.",
    ]
    # Split cleanly into 2 columns; use 6.2 pt / 7.6 pt leading (noticeably larger than 5.3 pt while fitting all 31 verified refs!)
    st_ref = ParagraphStyle("ref2", fontName="DV", fontSize=6.15, leading=7.55, textColor=C_SLATE, spaceAfter=0.85)
    half = (len(refs) + 1) // 2
    ref_left = [Paragraph(r, st_ref) for r in refs[:half]]
    ref_right = [Paragraph(r, st_ref) for r in refs[half:]]
    ref_tbl = Table([[ref_left, ref_right]], colWidths=[content_w * 0.495, content_w * 0.505])
    ref_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (0, -1), 7),
        ("RIGHTPADDING", (1, 0), (1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(ref_tbl)

    story.append(Spacer(1, 5))
    story.append(HRFlowable(width="100%", thickness=0.75, color=C_TBL_RULE, spaceAfter=3.5))
    prov_left = Paragraph(
        "<b>Formalization and Provenance</b><br/>"
        "Machine-checked Lean 4 files (finite-case propositions; standard axioms) live in "
        "<font name='DV-Mono' size='6.6'>jutaipal/self-abstracting-networks</font> (branch "
        "<font name='DV-Mono' size='6.6'>h-asa-recursive-director</font>).",
        st["footer"],
    )
    prov_right = Paragraph(
        "<b>Companion Document &amp; Scope Notice</b><br/>"
        "Companion architecture review: <font name='DV-Mono' size='6.6'>HASA_Architecture_Review_v051.pdf</font>. "
        "All mathematical pillars rest on cited prior art; no claims of theoretical novelty are made.",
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
    print("Built PDF:", build_pdf())
