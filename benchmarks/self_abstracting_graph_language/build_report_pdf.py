#!/usr/bin/env python3
"""Build airy 4-page Nature-style Human Research Brief PDF for Self-Abstracting Recursive Graph Language."""
from __future__ import annotations

import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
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
RES_DIR = THIS_DIR / "results"
FIG_DIR = THIS_DIR / "figures"
PDF_PATH = THIS_DIR / "Self_Abstracting_Graph_Language_Report.pdf"

TEAL = colors.HexColor("#0F766E")
CHARCOAL = colors.HexColor("#1E293B")
SLATE = colors.HexColor("#475569")
MUTED = colors.HexColor("#64748B")
SOFT_GRAY = colors.HexColor("#F1F5F9")
SOFT_BLUE = colors.HexColor("#EFF6FF")
BORDER_BLUE = colors.HexColor("#93C5FD")
BORDER_GRAY = colors.HexColor("#CBD5E1")
WIN_BG = colors.HexColor("#ECFDF5")
WIN_FG = colors.HexColor("#065F46")
BOUND_BG = colors.HexColor("#FEF3C7")
BOUND_FG = colors.HexColor("#92400E")
WALL_BG = colors.HexColor("#FEF2F2")
WALL_FG = colors.HexColor("#991B1B")


def _styles():
    return {
        "kicker": ParagraphStyle("kicker", fontName="Helvetica-Bold", fontSize=7.8, leading=10, textColor=TEAL, spaceAfter=4),
        "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=18.8, leading=22.2, textColor=CHARCOAL, spaceAfter=6),
        "deck": ParagraphStyle("deck", fontName="Helvetica", fontSize=9.6, leading=13.3, textColor=SLATE, spaceAfter=9),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.4, leading=14.4, textColor=CHARCOAL, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.2, leading=13.1, textColor=CHARCOAL, spaceAfter=6),
        "caption": ParagraphStyle("caption", fontName="Helvetica", fontSize=8.0, leading=10.8, textColor=SLATE, spaceBefore=3, spaceAfter=7),
        "kpi_val": ParagraphStyle("kpi_val", fontName="Helvetica-Bold", fontSize=13.8, leading=16.2, textColor=TEAL),
        "kpi_lbl": ParagraphStyle("kpi_lbl", fontName="Helvetica", fontSize=7.7, leading=10.1, textColor=SLATE),
        "spec_hdr": ParagraphStyle("spec_hdr", fontName="Helvetica-Bold", fontSize=8.0, leading=10.5, textColor=colors.HexColor("#1D4ED8"), spaceAfter=3),
        "spec_body": ParagraphStyle("spec_body", fontName="Helvetica", fontSize=8.2, leading=11.3, textColor=CHARCOAL),
        "th": ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=7.5, leading=9.5, textColor=CHARCOAL),
        "td": ParagraphStyle("td", fontName="Helvetica", fontSize=7.4, leading=9.5, textColor=CHARCOAL),
        "td_b": ParagraphStyle("td_b", fontName="Helvetica-Bold", fontSize=7.4, leading=9.5, textColor=CHARCOAL),
        "foot": ParagraphStyle("foot", fontName="Helvetica", fontSize=7.4, leading=9.8, textColor=MUTED),
    }


def _callout(title: str, body_html: str, st: dict, width: float) -> Table:
    tbl = Table([[[Paragraph(title, st["spec_hdr"]), Paragraph(body_html, st["spec_body"])]]], colWidths=[width])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SOFT_BLUE),
        ("LINEBEFORE", (0, 0), (0, -1), 2.5, colors.HexColor("#2563EB")),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER_BLUE),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return tbl


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(BORDER_GRAY)
    canvas.setLineWidth(0.5)
    canvas.line(0.72 * inch, 0.52 * inch, letter[0] - 0.72 * inch, 0.52 * inch)
    canvas.setFont("Helvetica", 7.4)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.72 * inch, 0.37 * inch, "H-ASA · Self-Abstracting Recursive Graph Programming Language · Branch: self-abstracting-graph-language")
    canvas.drawRightString(letter[0] - 0.72 * inch, 0.37 * inch, f"Page {doc.page} of 4")
    canvas.restoreState()


def build_pdf() -> None:
    st = _styles()
    data = json.loads((RES_DIR / "benchmark_results.json").read_text(encoding="utf-8"))
    summ = data["summary"]
    tp = data["meta"]["throughput_gpu_vs_cpu"]
    aud0 = data["curriculum_audits"][0]["with_hypersphere"]

    W = letter[0] - 1.44 * inch
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=0.72 * inch,
        rightMargin=0.72 * inch,
        topMargin=0.66 * inch,
        bottomMargin=0.64 * inch,
        title="Self-Abstracting Recursive Graph Programming Language",
    )
    story = []

    # ==========================================================================
    # PAGE 1: Masthead, KPI Strip, Concept & Figure 1
    # ==========================================================================
    story.append(Paragraph("RESEARCH BRIEF · SELF-ABSTRACTING NETWORKS · GPU GRAPH LANGUAGE", st["kicker"]))
    story.append(Paragraph("A Recursively Self-Abstracting Graph Programming Language", st["title"]))
    story.append(Paragraph(
        "Computational graphs are recursively and reversibly promoted into first-class primitives of an evolving "
        "graph programming language (Level 0 → 1 → 2 → 3). Evaluated via GPU-parallel subroutine trial-and-error "
        "with exact graph hypersphere subtraction, we cleanly separate the contributions of learning the language, "
        "learning the search strategy, and scaling compute 6× on genuinely unseen transfer tasks.",
        st["deck"],
    ))

    kpi_tbl = Table([[
        [Paragraph("24× fewer evals", st["kpi_val"]), Paragraph("U1 unseen 4-hop Go: 0.200 RMSE (0% cat, 5/5) vs 0.741 for 6× compute", st["kpi_lbl"])],
        [Paragraph(f"{tp['gpu_speedup']:.1f}× GPU speedup", st["kpi_val"]), Paragraph(f"{tp['cuda_progs_per_sec']:,.0f} subroutines/s on RTX 3060 vs {tp['cpu_progs_per_sec']:,.0f}/s CPU", st["kpi_lbl"])],
        [Paragraph("100% null strip", st["kpi_val"]), Paragraph("Graph hypersphere zeroes 100% of U5 noise trials; 0.00e+00 reversibility", st["kpi_lbl"])],
    ]], colWidths=[W / 3.0 - 4] * 3, hAlign="LEFT")
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SOFT_GRAY),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.white),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("Learning the language vs. search strategy vs. compute", st["h2"]))
    story.append(Paragraph(
        "Standard program synthesis searches over a fixed vocabulary of elementary operators. When a problem "
        "requires deep multi-hop composition—such as 4-hop Go-style masked stone reachability (16 Level-0 ops) or "
        "damped biharmonic PDEs—brute-force compute hits an exponential wall. Here H-ASA learns <b>both</b> a "
        "self-abstracting language (promoting recurring subgraphs across preserved alternative solutions into "
        "reusable Level-1, Level-2, and Level-3 primitives) <b>and</b> a conditional search policy mapping graph "
        "diagnostics to primitive priorities. We run a <b>5-seed controlled factorial experiment</b> (6 arms × 6 "
        "genuinely unseen tasks on larger topologies V=48–64) isolating language, search policy, 6× compute, and "
        "graph hypersphere subtraction.",
        st["body"],
    ))

    img1 = Image(str(FIG_DIR / "fig1_language_vs_search_vs_compute.png"), width=W, height=W * (4.35 / 10.4))
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | Disentangling learned language, learned search strategy, and 6× compute across six unseen tasks (5 seeds).</b> "
        "<b>a,</b> Unseen test RMSE across U1–U6. On deep recursive transfer (U1 4-hop Go, U2 64-node biharmonic PDE), "
        "learning the language yields dramatic accuracy gains that neither learned search over Level-0 ops nor 6× compute "
        "reaches, while negative control U4 (purely pointwise) avoids graph recursion completely (0.204 RMSE) and pure "
        "null U5 stays at 0% false discovery. U3 and U6 mark honest boundaries (Walls 1–2). "
        "<b>b,</b> Compute-efficiency frontier on U1: the self-abstracted language hits the exact 0.200 noise floor in "
        "256 GPU evaluations (18.7 bits) vs. 0.741 RMSE after 6,144 evaluations (77.7 bits) for 6× compute.",
        st["caption"],
    ))

    story.append(PageBreak())

    # ==========================================================================
    # PAGE 2: Recursive Self-Abstraction, GPU Execution & Hypersphere Subtraction
    # ==========================================================================
    story.append(Paragraph("Recursive language hierarchy, GPU parallelism & hypersphere subtraction", st["h2"]))
    story.append(Paragraph(
        "Starting from 13 domain-independent Level-0 ops (NBR_SUM, NBR_MEAN, NBR_MAX, ADD, SUB, MUL, MASK, ABS, "
        "SQ, NEG, RELU, STEP, TANH), H-ASA trains across a 2-stage curriculum (T1–T3 → Stage 1; T4–T6 → Stage 2) "
        "with realistic observation noise (σ = 0.20). Across all 5 seeds, the language autonomously discovers and "
        "recursively promotes a 3-level hierarchy (|L| = 6 primitives, L_max = 3) with exact bit-for-bit "
        "reversibility (inline_expand and demote max|diff| = 0.00e+00):",
        st["body"],
    ))

    # Show actual autonomously discovered hierarchy from Seed 42!
    prim_rows = [[
        Paragraph("Primitive", st["th"]),
        Paragraph("Level", st["th"]),
        Paragraph("Recursive Definition (Graph Body)", st["th"]),
        Paragraph("Equivalent Level-0 Expansion &amp; Role", st["th"]),
    ]]
    for p in (aud0["promoted_stage1"] + aud0["promoted_stage2"]):
        prim_rows.append([
            Paragraph(f"<b>{p['name']}</b>", st["td"]),
            Paragraph(f"L{p['level']} (ar={p['arity']})", st["td"]),
            Paragraph(f"<font face='Courier' size='6.9'>{p['body_expr']}</font>", st["td"]),
            Paragraph(f"Origin: {', '.join(p['origin_tasks'])}; def={p['definition_bits']:.1f} bits", st["td"]),
        ])
    ptbl = Table(prim_rows, colWidths=[0.78*inch, 0.72*inch, 3.06*inch, 2.50*inch], repeatRows=1)
    ptbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SOFT_GRAY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.9, CHARCOAL),
        ("LINEBELOW", (0, -1), (-1, -1), 0.7, CHARCOAL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(ptbl)
    story.append(Spacer(1, 6))

    story.append(_callout(
        "FOR SPECIALISTS · WAVE-BATCHED CUDA EXECUTION & GRAPH HYPERSPHERE SUBTRACTION",
        "<b>1. Global CSE + Wave-Batched CUDA Execution:</b> All B candidate subroutines in a round are expanded "
        "to canonical Level-0 DAGs, deduplicated globally across the batch, and grouped by (topological depth, op) "
        "into single batched CUDA tensor calls (B_op, N_graphs, V). On an NVIDIA RTX 3060, 512 subroutines on "
        "24×49 Go boards evaluate in 0.064 s (<b>7,985 subr/s, 20.7× faster than CPU</b>).<br/>"
        "<b>2. Exact Graph Hypersphere Subtraction:</b> After batched QR orthogonalization of all B candidates "
        "against active terms Q on GPU, sampling noise maps isotropically into each unit-norm projection c_b = "
        "&lt;u_b, r&gt; ~ N(0, σ²). Stripping the joint sampling-noise + parallel-trial multiplicity shell "
        "<b>τ_graph = γ·σ·sqrt(1 + 2·ln(B_tot / δ))</b> via c_clean = max(0, 1 − τ_graph/|c_b|)·c_b collapses "
        "<b>100% of pure-noise candidates</b> to exact zero on GPU before val_screen or untouched val_confirm "
        "Kraft–MDL confirmation.<br/>"
        "<b>3. Generalizing to ANNs (Tested on companion branch bidirectional-neural-hasa):</b> Naive weight-space "
        "hypersphere subtraction fails under layer rescaling symmetry; scale-invariant generalizations—orthonormal "
        "representation-space hypersphere subtraction and Marchenko–Pastur SVD bulk thresholding—map cleanly to "
        "Two-Part MacKay-DOF MDL.",
        st, W,
    ))
    story.append(Spacer(1, 6))

    img2 = Image(str(FIG_DIR / "fig2_recursive_hierarchy_and_gpu.png"), width=W, height=W * (3.85 / 10.4))
    story.append(img2)
    story.append(Paragraph(
        "<b>Figure 2 | Program compression, GPU throughput, and graph hypersphere noise stripping.</b> "
        "<b>a,</b> Confirmed program code length (bits) on U1, U2, and U4. Recursive primitives compress U1 from "
        "77.7 bits (Fixed 6×) to 18.7 bits while keeping U4 pointwise identical to Level-0 (33.5 vs 32.7 bits). "
        "<b>b,</b> Fraction of GPU candidate subroutines collapsed to exact zero inside the sampling-noise "
        "hypersphere (100% on U5 null, 51–99% across tasks vs. 0.1% without hypersphere).",
        st["caption"],
    ))

    story.append(PageBreak())

    # ==========================================================================
    # PAGE 3: Complete Unseen Transfer Scoreboard & Mechanism Analysis
    # ==========================================================================
    story.append(Paragraph("Controlled unseen-transfer scoreboard (5 seeds, V = 48–64)", st["h2"]))

    rows = [[
        Paragraph("Unseen Task", st["th"]),
        Paragraph("Fixed 1×<br/>RMSE", st["th"]),
        Paragraph("Fixed 6×<br/>RMSE", st["th"]),
        Paragraph("Fixed+Pol<br/>RMSE", st["th"]),
        Paragraph("Lang+Unif<br/>RMSE", st["th"]),
        Paragraph("HASA Full<br/>RMSE (R²)", st["th"]),
        Paragraph("Cat%<br/>F6× → Full", st["th"]),
        Paragraph("Evals /<br/>MaxL", st["th"]),
        Paragraph("Verdict", st["th"]),
    ]]
    meta = [
        ("U1_unseen_4hop_go_reach", "U1 4-Hop Go (7×7)", "Clean win", WIN_BG, WIN_FG),
        ("U2_unseen_damped_biharmonic", "U2 Biharm. PDE (V=64)", "Clean win", WIN_BG, WIN_FG),
        ("U3_unseen_masked_wave_cross", "U3 Cross Wave", "Wall", WALL_BG, WALL_FG),
        ("U4_unseen_pointwise_nonrec", "U4 Pointwise Ctrl", "Clean win", WIN_BG, WIN_FG),
        ("U5_pure_noise_null", "U5 Pure Null", "Clean win", WIN_BG, WIN_FG),
        ("U6_unseen_alien_max_spread", "U6 Alien Max", "Boundary", BOUND_BG, BOUND_FG),
    ]
    vstyles = []
    for ri, (tk, lbl, vt, vbg, vfg) in enumerate(meta, start=1):
        s = summ[tk]
        hf = s["HASA_Full_LangAndSearch_1x"]
        f6 = s["FixedLang_HighCompute_6x"]
        rows.append([
            Paragraph(lbl, st["td_b"]),
            Paragraph(f"{s['FixedLang_Uniform_1x']['test_rmse_mean']:.3f}", st["td"]),
            Paragraph(f"{f6['test_rmse_mean']:.3f}", st["td"]),
            Paragraph(f"{s['FixedLang_LearnedSearch_1x']['test_rmse_mean']:.3f}", st["td"]),
            Paragraph(f"{s['LearnedLang_Uniform_1x']['test_rmse_mean']:.3f}", st["td"]),
            Paragraph(f"<b>{hf['test_rmse_mean']:.3f}</b> ({hf['test_r2_mean']:.2f})", st["td"]),
            Paragraph(f"{f6['test_cat_pct']:.1f} → <b>{hf['test_cat_pct']:.1f}</b>", st["td"]),
            Paragraph(f"{hf['gpu_evals_mean']:.0f} / L{hf['max_level_used']:.1f}", st["td"]),
            Paragraph(f"<font color='{vfg.hexval()}'><b>{vt}</b></font>", st["td"]),
        ])
        vstyles.append(("BACKGROUND", (8, ri), (8, ri), vbg))

    cw = [1.26*inch, 0.62*inch, 0.62*inch, 0.64*inch, 0.64*inch, 0.92*inch, 0.80*inch, 0.78*inch, 0.78*inch]
    tbl = Table(rows, colWidths=cw, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SOFT_GRAY),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, CHARCOAL),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, CHARCOAL),
        ("ROWBACKGROUNDS", (0, 1), (7, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ] + vstyles))
    story.append(tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("What each factor actually contributed", st["h2"]))
    story.append(Paragraph(
        "<b>1. Learning the Language (Dominant Factor on Deep Compositional Transfer):</b> Comparing "
        "<i>FixedLang_Uniform_1x</i> vs. <i>LearnedLang_Uniform_1x</i> at identical uniform search and 1× budget "
        "cuts unseen RMSE <b>4.0× on U1</b> (0.807 → 0.200, 0.0% cat) and <b>2.2× on U2</b> (0.575 → 0.264), "
        "converting a 16-op Level-0 search barrier into a single depth-2 expression <b>P2(P2(x0, x2), x2)</b> "
        "found in 1 GPU batch (256 evals).<br/>"
        "<b>2. Simply Increasing Compute 6× (Insufficient for Depth Barriers):</b> <i>FixedLang_HighCompute_6x</i> "
        "(6,144 evals) improves U2 (0.575 → 0.358) and U3 (0.830 → 0.755), but still fails U1 (0.741 RMSE, 20.7% "
        "cat) and slightly inflates U4 program length (32.7 → 66.4 bits) via wider search.<br/>"
        "<b>3. Learning the Search Strategy (Synergistic With Learned Language, Weak Alone):</b> On Level-0 alone, "
        "<i>FixedLang_LearnedSearch_1x</i> fails to cross U1 (0.802) and slightly hurts U2 (0.630) by biasing "
        "toward mask/sum ops. Paired with the learned language (<i>HASA_Full</i>), it improves U2 further to "
        "<b>0.252 ± 0.069</b> (0.2% cat, #1 overall) and suppresses graph primitives on pointwise control U4.<br/>"
        "<b>4. Graph Hypersphere Subtraction (Noise &amp; Multiplicity Filter):</b> Strips 100% of pure-noise GPU "
        "candidates on U5 and 51–99% of distractor candidates across U1–U6 directly on CUDA before val_screen "
        "ridge fitting, preventing noisy candidates from consuming screening compute or leaking into val_confirm.",
        st["body"],
    ))

    story.append(PageBreak())

    # ==========================================================================
    # PAGE 4: Honest Boundaries, Open Walls, Prior Art & Verbatim Prompt
    # ==========================================================================
    story.append(Paragraph("Honest boundaries, negative results & open walls", st["h2"]))

    wrows = [[
        Paragraph("Wall / Boundary", st["th"]),
        Paragraph("Empirical Observation", st["th"]),
        Paragraph("Root Mechanism &amp; Likely Unlock", st["th"]),
    ], [
        Paragraph("<b>1. Cross-Domain Multiplicative Dark Valley</b><br/>(U3 Cross Wave)", st["td"]),
        Paragraph("HASA Full scores 0.810 RMSE (vs 0.755 Fixed 6×); misses exact MUL(P2_REACH2(x0,x2), P1_LAPLACIAN(x1)).", st["td"]),
        Paragraph("Product of zero-mean Laplacian(x1) with binary Reach2(x0,x2) has low marginal correlation and non-default channel bindings truncated by cross_pool[:24]. <b>Unlock:</b> Hessian-guided Neural Pioneer cross-primitive pairing.", st["td"]),
    ], [
        Paragraph("<b>2. Alien-Domain Vocabulary Tax</b><br/>(U6 Alien Max Spread)", st["td"]),
        Paragraph("HASA Full scores 1.626 RMSE vs. 1.561 Fixed 1× (+4% tax) on unseen 2-hop NBR_MAX.", st["td"]),
        Paragraph("When promoted primitives do not fit an alien operator family, testing them uses ~40% of the fixed 256-slot batch. <b>Unlock:</b> automatic reversible fallback to Level-0 if Round-1 promoted macros yield 0 hypersphere survivors.", st["td"]),
    ], [
        Paragraph("<b>3. Discrete vs. Continuous Leash Parameters</b><br/>(Current IR)", st["td"]),
        Paragraph("Trainable parameters sit at the linear readout layer; internal op thresholds (STEP at 0.5) are fixed.", st["td"]),
        Paragraph("Problems requiring learned internal thresholds/decay constants inside recursive macros need differentiable relaxations. <b>Unlock:</b> batched GPU Adam/Gauss–Newton optimization of internal scalar leashes inside promoted macros.", st["td"]),
    ]]
    wtbl = Table(wrows, colWidths=[1.52*inch, 2.38*inch, 3.16*inch], repeatRows=1)
    wtbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SOFT_GRAY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.9, CHARCOAL),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, CHARCOAL),
        ("INNERGRID", (0, 1), (-1, -1), 0.35, BORDER_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(wtbl)
    story.append(Spacer(1, 7))

    story.append(Paragraph("Relation to prior literature & existing SAN work", st["h2"]))
    story.append(Paragraph(
        "This work extends SAN's graph-writing rules (<i>learn-graph-writing-rules</i>), dark-valley granularity "
        "abstraction (<i>learn-abstraction-granularity</i>), count/feature-space hypersphere subtraction "
        "(<i>san.hasa.state_potential</i>), and bidirectional MDL residual abstraction (<i>bidirectional-neural-hasa</i>). "
        "Conceptually it connects to wake–sleep library learning (DreamCoder; Ellis et al., 2021), anti-unification / "
        "E-graph compression (Bowers et al., 2023), James–Stein shrinkage (1961), and Laurent–Massart Gaussian "
        "concentration bounds. No novelty or breakthrough claims are made; all artifacts are submitted for independent evaluation.",
        st["body"],
    ))

    story.append(_callout(
        "VERBATIM CLARIFICATION PROMPT (ARCHIVED ON PROMPTS BRANCH)",
        "Clarification of intent. The programming language itself should be self-abstracting. A graph can become a "
        "primitive in a higher-level graph, recursively and reversibly. HASA should learn both the language and how "
        "to program in it. The objective is to discover a language in which particular problems become easy to "
        "express and solve. Consider parallel execution and inexpensive trial-and-error testing of candidate "
        "subroutines on GPUs. Distinguish the benefits of learning the language from learning the search strategy "
        "and simply increasing compute. Preserve alternative solutions and test transfer to genuinely unseen "
        "problems. Choose your own implementation and experiments. Prioritise rapid discovery and falsification. "
        "do not forget hypersphere subtraction to remove sampling noise. Can we also generalise this to the graph, "
        "can you strip ANN from sampling noise by something related to hypersphere subtraction? think first, tell "
        "me if my point makes no sense",
        st, W,
    ))
    story.append(Spacer(1, 8))

    prov_tbl = Table([[
        Paragraph(
            "<b>Implementation &amp; Verification</b><br/>"
            "Modules: graph_lang.py, gpu_executor.py, hasa_lang_learner.py<br/>"
            "Hardware: NVIDIA GeForce RTX 3060 (20.7× GPU speedup)<br/>"
            "Tests: 3/3 unit tests passing (incl. 0.00e+00 reversibility)",
            st["foot"],
        ),
        Paragraph(
            "<b>Reproducibility &amp; Provenance</b><br/>"
            "Repo: jutaipal/self-abstracting-networks<br/>"
            "Branch: self-abstracting-graph-language<br/>"
            "Replay: bash benchmarks/self_abstracting_graph_language/replay.sh",
            st["foot"],
        ),
    ]], colWidths=[W * 0.5, W * 0.5])
    prov_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SOFT_GRAY),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(prov_tbl)

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(f"Built {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
