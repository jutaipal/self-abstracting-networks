#!/usr/bin/env python3
"""Build airy 4-page Nature-style Human Research Brief PDF for Bidirectional Neural Residual H-ASA."""
from __future__ import annotations

import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BENCH_DIR = Path(__file__).resolve().parent
RES_DIR = BENCH_DIR / "results"
FIG_DIR = BENCH_DIR / "figures"
PDF_PATH = BENCH_DIR / "Bidirectional_Neural_HASA_Report.pdf"

# Palette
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
        "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=19.0, leading=22.5, textColor=CHARCOAL, spaceAfter=6),
        "deck": ParagraphStyle("deck", fontName="Helvetica", fontSize=9.8, leading=13.5, textColor=SLATE, spaceAfter=10),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5, leading=14.5, textColor=CHARCOAL, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.2, leading=13.2, textColor=CHARCOAL, spaceAfter=6),
        "caption": ParagraphStyle("caption", fontName="Helvetica", fontSize=8.0, leading=10.8, textColor=SLATE, spaceBefore=3, spaceAfter=8),
        "kpi_val": ParagraphStyle("kpi_val", fontName="Helvetica-Bold", fontSize=14.0, leading=16.5, textColor=TEAL),
        "kpi_lbl": ParagraphStyle("kpi_lbl", fontName="Helvetica", fontSize=7.8, leading=10.2, textColor=SLATE),
        "spec_hdr": ParagraphStyle("spec_hdr", fontName="Helvetica-Bold", fontSize=8.0, leading=10.5, textColor=colors.HexColor("#1D4ED8"), spaceAfter=3),
        "spec_body": ParagraphStyle("spec_body", fontName="Helvetica", fontSize=8.3, leading=11.4, textColor=CHARCOAL),
        "th": ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=7.6, leading=9.6, textColor=CHARCOAL),
        "td": ParagraphStyle("td", fontName="Helvetica", fontSize=7.5, leading=9.6, textColor=CHARCOAL),
        "td_b": ParagraphStyle("td_b", fontName="Helvetica-Bold", fontSize=7.5, leading=9.6, textColor=CHARCOAL),
        "td_r": ParagraphStyle("td_r", fontName="Helvetica", fontSize=7.5, leading=9.6, textColor=CHARCOAL, alignment=TA_RIGHT),
        "td_rb": ParagraphStyle("td_rb", fontName="Helvetica-Bold", fontSize=7.5, leading=9.6, textColor=TEAL, alignment=TA_RIGHT),
        "prompt": ParagraphStyle("prompt", fontName="Courier", fontSize=7.3, leading=9.8, textColor=CHARCOAL),
        "foot": ParagraphStyle("foot", fontName="Helvetica", fontSize=7.4, leading=9.8, textColor=MUTED),
    }


def _callout(title: str, body_html: str, st: dict, width: float) -> Table:
    content = [
        Paragraph(title, st["spec_hdr"]),
        Paragraph(body_html, st["spec_body"]),
    ]
    tbl = Table([[content]], colWidths=[width])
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
    canvas.drawString(0.72 * inch, 0.37 * inch, "H-ASA Opt-In Extension · Bidirectional Neural Residual Self-Abstraction · Branch: bidirectional-neural-hasa")
    canvas.drawRightString(letter[0] - 0.72 * inch, 0.37 * inch, f"Page {doc.page} of 4")
    canvas.restoreState()


def build_pdf() -> None:
    st = _styles()
    data = json.loads((RES_DIR / "benchmark_results.json").read_text(encoding="utf-8"))
    summ = data["summary"]

    W = letter[0] - 1.44 * inch  # 7.06 in usable width
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=0.72 * inch,
        rightMargin=0.72 * inch,
        topMargin=0.66 * inch,
        bottomMargin=0.64 * inch,
        title="Bidirectional Neural Residual Self-Abstraction in H-ASA",
    )
    story = []

    # ==========================================================================
    # PAGE 1: Masthead, KPI Strip, Executive Summary, Figure 1
    # ==========================================================================
    story.append(Paragraph("RESEARCH BRIEF · SELF-ABSTRACTING NETWORKS · H-ASA OPT-IN EXTENSION", st["kicker"]))
    story.append(Paragraph("Bidirectional Neural Residual Self-Abstraction", st["title"]))
    story.append(Paragraph(
        "An opt-in extension to H-ASA pairing explicit, Kraft–MDL-gated symbolic abstractions (Crystal) with a "
        "calibrated predictive neural residual (Fluid). Crystal simplifies the neural learning problem via residual "
        "peeling and zero-initialized gated feature injection; Fluid harvests gradient and mixed-Hessian discoveries "
        "back into explicit symbolic laws, with Kantorovich rebalancing and strict reversibility after every revision.",
        st["deck"],
    ))

    # 3-Column KPI Strip
    kpi_data = [[
        [Paragraph("16.4× lower OOD", st["kpi_val"]), Paragraph("On zero-marginal XOR3+Prod (0.151 vs 2.476 Neural, 2.053 Symbolic; 5/5 seeds)", st["kpi_lbl"])],
        [Paragraph("87.6% coverage", st["kpi_val"]), Paragraph("Mean interpretable variance share across R2–R9, with 94.8% OOD cat. resistance", st["kpi_lbl"])],
        [Paragraph("0% null FD rate", st["kpi_val"]), Paragraph("0 Crystal terms & α = 0.00 Fluid retained on R1 null; 144/144 H-ASA tests green", st["kpi_lbl"])],
    ]]
    kpi_tbl = Table(kpi_data, colWidths=[W / 3.0 - 4, W / 3.0 - 4, W / 3.0 - 4], hAlign="LEFT")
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

    story.append(Paragraph("Why bidirectional Crystal–Fluid coupling?", st["h2"]))
    story.append(Paragraph(
        "Purely symbolic discovery excels at out-of-distribution (OOD) extrapolation and zero-false-discovery "
        "parsimony, but fails when part of the target is smooth, dense, or high-order. Pure neural networks fit "
        "dense functions well in-distribution, yet hallucinate under covariate shift, memorize confounders, and "
        "leave zero reusable mechanisms. Existing H-ASA v1 discards its Neural Pioneer critic after proposing "
        "features and only fuses static external pillars at the end. Here we introduce an opt-in bidirectional "
        "loop (<b>san.hasa.bidirectional_residual</b>) tested across <b>315 matched-budget runs</b> (9 regimes × "
        "7 arms × 5 seeds, capped at 360 neural epochs) covering nulls, confounders, interaction-only signals, "
        "coupled multiplicative laws, weak masked mechanisms, dense non-abstractable functions, distribution "
        "shifts, and real aqueous solubility (Delaney ESOL, 1,128 molecules, heavy-MW OOD).",
        st["body"],
    ))

    # Figure 1
    img1 = Image(str(FIG_DIR / "fig1_predictive_and_ood.png"), width=W, height=W * (4.45 / 10.4))
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | Predictive accuracy, OOD robustness, and interpretable coverage across nine regimes.</b> "
        "<b>a,</b> OOD RMSE relative to matched-budget Neural Only (5-seed mean, log scale; values below 1.0× beat "
        "Neural Only). Bidirectional H-ASA achieves 16.4× lower OOD error on R4 (XOR3+Prod), 11.0× on R3 (pure "
        "symbolic), 10.0× on R2 (confounder shift), and beats Neural Only on real ESOL heavy molecules (R9), while "
        "honestly paying an +8% OOD tax on purely dense non-abstractable targets (R7). "
        "<b>b,</b> Mean interpretable variance coverage vs. mean OOD catastrophic-error resistance across R2–R9 "
        "(annotated with geometric-mean ID RMSE), placing Bidirectional H-ASA on the upper-right Pareto frontier.",
        st["caption"],
    ))

    story.append(PageBreak())

    # ==========================================================================
    # PAGE 2: Finite Mathematical Framework, Figure 2, Complexity Reduction
    # ==========================================================================
    story.append(Paragraph("Finite mathematical framework & complexity reduction", st["h2"]))
    story.append(Paragraph(
        "Data are strictly partitioned into train (parameter fitting), val_screen (early stopping, derivative "
        "harvesting, and rebalancing), and untouched val_confirm (Kraft–MDL gating and reversibility). At round "
        "<i>t</i>, the model decomposes predictions as <b>y_hat_t(x) = f_C^(t)(x) + α_t · g_F^(t)(x, Φ_C^(t)(x))</b>, "
        "where f_C is a Ridge readout over Kraft-confirmed declarative features Φ_C and g_F is a SiLU residual MLP "
        "trained on the peeled residual r^(t) = y − f_C^(t)(x). Three design laws govern the bidirectional loop:",
        st["body"],
    ))

    story.append(_callout(
        "FOR SPECIALISTS · FINITE-SAMPLE EQUATIONS, DEFLATED CONFIRMATION & COMPLEXITY METRICS",
        "<b>1. Calibrated Zero-Init Injection (Laws 1–3):</b> Standardized Crystal abstractions enter Fluid via "
        "zero-initialized additive (W_φ = 0) and FiLM multiplicative (V_φ = 0) layers with L2 leash λ_inj = 0.03 "
        "and smooth OOD clipping 8·tanh(z/8), guaranteeing exact identity at step 0 and nonzero first-step "
        "gradients. A per-column val_screen gate zeroes decoupled Crystal columns that fail to improve residual "
        "MSE by ≥0.5%, eliminating OOD drift.<br/>"
        "<b>2. Augmented-Space Neural Harvesting &amp; Deflated-Fluid Confirmation:</b> Exact autograd yields "
        "(g_x, g_φ) and mixed Hessians (H_xx, H_φx, H_φφ) on val_screen, proposing raw 1D–3D terms and Crystal×Raw "
        "compositions (e.g., compose_sin(pair_prod_0_1), eki_product_0_1_2). To prevent double-counting when "
        "migrating a mechanism from Fluid into Crystal, the overlapping component β_ov·Δf_C is projected out of g_F "
        "on val_screen; a candidate enters Crystal iff it beats anytime telescoping Kraft–MDL on untouched "
        "val_confirm on either joint NLL (uncovering weak masked mechanisms) or Crystal NLL without hurting joint NLL.<br/>"
        "<b>3. Kantorovich Rebalancing &amp; Reversibility:</b> Fluid weight α*_sc = clip(&lt;r_sc, g_F&gt; / "
        "(||g_F||² + ε), 0, 1) (group-robust Red Plenty mixer when groups are supplied) is retained iff its "
        "val_confirm bit gain exceeds Kraft + 6 bits; otherwise α_t = 0. Backward pruning drops superseded surrogates "
        "and rollbacks undo any round degrading val_confirm NLL.<br/>"
        "<b>4. Remaining Neural Complexity:</b> Measured on val_screen by Sobolev gradient energy "
        "H1 = E[||∇_x(α g_F)||²], Hessian curvature H2 = E[||∇²_x(α g_F)||²_F], Frobenius norm α||W_F||_F, "
        "Roy–Vetterli hidden effective rank, and residual nonlinearity r_BB (unexplained-structure opportunity).",
        st, W,
    ))
    story.append(Spacer(1, 7))

    img2 = Image(str(FIG_DIR / "fig2_complexity_and_synergy.png"), width=W, height=W * (4.05 / 10.2))
    story.append(img2)
    story.append(Paragraph(
        "<b>Figure 2 | Abstraction reduces remaining neural curvature and enables discoveries neither approach achieves alone.</b> "
        "<b>a,</b> Remaining Fluid Sobolev H2 Hessian energy across signal regimes (symlog scale). Progressive "
        "crystallization cuts neural curvature by 3.5× on ESOL (6.09→1.72), 8× on R5 (24.13→3.06), 30× on R6 "
        "(15.16→0.51), and collapses H2 to exact 0.00 on R3 and R4 as Fluid deactivates. "
        "<b>b,</b> Round-by-round transfer (seed 42): on R4, peeling x3·x4 exposes zero-marginal xor3(x0,x1,x2) "
        "to Fluid, which returns it to Crystal (RMSE 2.01→0.15, α→0); on R5, Fluid discovers x0·x1·x2 and composes "
        "sin(x0·x1) from injected x0·x1 while pruning the Round-1 surrogate sin(x0)sin(x1).",
        st["caption"],
    ))

    story.append(Paragraph(
        "<b>When neither approach achieves discovery alone (R4 &amp; R5):</b> On R4 (2·sgn(x0x1x2) + 1.5·x3x4), "
        "Neural Only fails (ID 2.000, OOD 2.476) because x3x4 dominates raw gradients; Symbolic Only stalls at "
        "order 2 (ID 2.012, OOD 2.053). Peeling x3x4 cuts neural curvature nearly 3× (H2 34.7→12.4), letting Fluid "
        "detect the 3-way parity; Fluid's gradient triples propose xor3_0_1_2 back to Crystal, which confirms it on "
        "val_confirm, prunes temporary helpers, and drops Fluid (α = 0.00) across <b>5/5 seeds</b> (0.148 ID / "
        "0.151 OOD, 0.0% cat). Residual Stacking and One-Way Injection lack Fluid→Crystal feedback and remain "
        "stuck at 1.76–1.96 RMSE (55–65% cat).",
        st["body"],
    ))

    story.append(PageBreak())

    # ==========================================================================
    # PAGE 3: Multi-Regime Scoreboard Table, Ablations & Figure 3
    # ==========================================================================
    story.append(Paragraph("Matched-budget multi-regime scoreboard (315 runs, 5 seeds)", st["h2"]))

    # Compact scoreboard comparing Bidirectional_HASA vs key baselines across all 9 regimes
    rows = [[
        Paragraph("Regime", st["th"]),
        Paragraph("Neural<br/>ID / OOD", st["th"]),
        Paragraph("Symbolic<br/>ID / OOD", st["th"]),
        Paragraph("Stacking<br/>ID / OOD", st["th"]),
        Paragraph("One-Way<br/>ID / OOD", st["th"]),
        Paragraph("Bidirectional<br/>ID / OOD", st["th"]),
        Paragraph("OOD Cat%<br/>N → BiDir", st["th"]),
        Paragraph("IC / α / H2<br/>(BiDir)", st["th"]),
        Paragraph("Verdict", st["th"]),
    ]]
    meta_rows = [
        ("R1_pure_null", "R1 Pure Null", "Clean win", WIN_BG, WIN_FG),
        ("R2_confounder_leakage", "R2 Confounder", "Clean win", WIN_BG, WIN_FG),
        ("R3_pure_symbolic_ood", "R3 Symb. OOD", "Clean win", WIN_BG, WIN_FG),
        ("R4_interaction_only_xor3", "R4 XOR3+Prod", "Clean win", WIN_BG, WIN_FG),
        ("R5_coupled_mult_synergy", "R5 Coupled", "Win + Wall", BOUND_BG, BOUND_FG),
        ("R6_masked_weak_plus_dense", "R6 Weak+Dense", "Mixed win", WIN_BG, WIN_FG),
        ("R7_pure_dense_nonabstract", "R7 Pure Dense", "Boundary", BOUND_BG, BOUND_FG),
        ("R8_regime_sign_shift_ood", "R8 Sign Shift", "Wall (1/5)", WALL_BG, WALL_FG),
        ("R9_real_esol_solubility", "R9 ESOL Real", "Clean win", WIN_BG, WIN_FG),
    ]
    verdict_styles = []
    for r_i, (rk, lbl, v_txt, v_bg, v_fg) in enumerate(meta_rows, start=1):
        s = summ[rk]
        def _pair(ak):
            return f"{s[ak]['id_rmse_mean']:.2f} / {s[ak]['ood_rmse_mean']:.2f}"
        bd = s["Bidirectional_HASA"]
        nu = s["Neural_Only"]
        rows.append([
            Paragraph(lbl, st["td_b"]),
            Paragraph(_pair("Neural_Only"), st["td"]),
            Paragraph(_pair("Symbolic_Only"), st["td"]),
            Paragraph(_pair("Residual_Stacking"), st["td"]),
            Paragraph(_pair("OneWay_Injection"), st["td"]),
            Paragraph(_pair("Bidirectional_HASA"), st["td_b"]),
            Paragraph(f"{nu['ood_cat_pct']:.1f} → <b>{bd['ood_cat_pct']:.1f}</b>", st["td"]),
            Paragraph(f"{bd['ic_var_mean']:.2f} / {bd['fluid_alpha_mean']:.2f} / {bd['hess_h2_mean']:.2f}", st["td"]),
            Paragraph(f"<font color='{v_fg.hexval()}'><b>{v_txt}</b></font>", st["td"]),
        ])
        verdict_styles.append(("BACKGROUND", (8, r_i), (8, r_i), v_bg))

    col_w = [0.95*inch, 0.78*inch, 0.78*inch, 0.78*inch, 0.78*inch, 0.80*inch, 0.74*inch, 0.82*inch, 0.63*inch]
    tbl = Table(rows, colWidths=col_w, repeatRows=1)
    tstyle = [
        ("BACKGROUND", (0, 0), (-1, 0), SOFT_GRAY),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, CHARCOAL),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, CHARCOAL),
        ("ROWBACKGROUNDS", (0, 1), (7, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ] + verdict_styles
    tbl.setStyle(TableStyle(tstyle))
    story.append(tbl)
    story.append(Spacer(1, 7))

    story.append(Paragraph("Ablations, real-world ESOL transfer, and the Law-3 firewall", st["h2"]))
    story.append(Paragraph(
        "On real Delaney ESOL aqueous solubility (R9, 14 pure RDKit descriptors computed from SMILES, excluding "
        "the precomputed ESOL baseline column, tested OOD on the heaviest 22% of molecules), Bidirectional H-ASA "
        "recovers core solvation physics (MolLogP, MolWt, LabuteASA, TPSA, BertzCT) into Crystal (85% variance "
        "coverage), cuts OOD catastrophic errors from 25.6% (Neural Only) and 31.0% (Symbolic Only) down to "
        "<b>19.0%</b>, reduces OOD RMSE (1.299 vs 1.376 Neural, 1.490 Stacking, 1.915 Symbolic), and lowers Fluid "
        "Hessian curvature 3.5× (6.09→1.72).",
        st["body"],
    ))

    img3 = Image(str(FIG_DIR / "fig3_ablations_and_law3.png"), width=W, height=W * (3.85 / 10.2))
    story.append(img3)
    story.append(Paragraph(
        "<b>Figure 3 | Ablations and Law-3 shuffled-decoy injection control.</b> "
        "<b>a,</b> Removing Kantorovich rebalancing &amp; Kraft Fluid deactivation (Abl: No Rebalance, α=1) "
        "degrades nulls (R1), causes OOD neural bleed on pure symbolic laws (R3: 0.254 vs 0.152), and misses "
        "1/5 XOR3 seeds (R4: 0.544 vs 0.151). "
        "<b>b,</b> Bypassing Crystal's Kraft–MDL filter with 24 shuffled decoy channels degrades OOD RMSE 5.8× "
        "for wide layer-1 concatenation (0.233→1.362, ||W_inj||=4.7) and 3.9× even for zero-init wide FiLM "
        "(0.909, ||W_inj||=1.9), confirming that Kraft–MDL pre-filtering serves as an essential Law-3 firewall.",
        st["caption"],
    ))

    story.append(PageBreak())

    # ==========================================================================
    # PAGE 4: Honest Boundaries, Open Walls, References, Verbatim Prompt & Provenance
    # ==========================================================================
    story.append(Paragraph("Honest boundaries, negative results, and open walls", st["h2"]))
    story.append(Paragraph(
        "Active falsification surfaced three concrete failure modes and boundaries—preserved in "
        "<b>OPEN_WALLS.md</b> rather than hidden behind curated benchmarks:",
        st["body"],
    ))

    wall_rows = [[
        Paragraph("Wall / Boundary", st["th"]),
        Paragraph("Empirical Observation", st["th"]),
        Paragraph("Root Mechanism &amp; Likely Unlock", st["th"]),
    ], [
        Paragraph("<b>1. Fluid-Shielded Surrogate Lock-In</b><br/>(R5 seeds 44–45; R8 seed 46)", st["td"]),
        Paragraph("R5 achieves 0.22–0.29 OOD when x0·x1 enters first, but 5.2–5.8 OOD on 2/5 seeds trapped at sin(x0)sin(x1). R8 hits 0.23–0.32 on 4/5 seeds, 1.29 on 1/5 trapped at cos(x0−x1).", st["td"]),
        Paragraph("Close ID surrogates absorb ~85% of ID variance and Fluid masks the remaining 15%, blocking single-feature swaps when 2-for-1 replacement ({x0·x1, sin(x0·x1)}) is needed. <b>Unlock:</b> 2-for-1 beam swaps or active OOD edge probing.", st["td"]),
    ], [
        Paragraph("<b>2. Pure Dense Tax</b><br/>(R7 non-abstractable)", st["td"]),
        Paragraph("Neural Only gets 0.352 ID / 0.542 OOD vs. Bidirectional 0.404 ID / 0.587 OOD (+8% OOD tax; equal 1.6% cat).", st["td"]),
        Paragraph("When zero sparse laws exist, splitting 360 epochs across 3 rounds + linear Crystal pre-peeling trails a single unified MLP pass. <b>Unlock:</b> warm-starting Fluid weights across rounds &amp; early r_BB routing.", st["td"]),
    ], [
        Paragraph("<b>3. Unfiltered Wide Injection (Law 3)</b><br/>(24-decoy stress test)", st["td"]),
        Paragraph("Passing 24 noise channels past Kraft hurts OOD 5.8× (wide concat) and 3.9× (zero-init FiLM, 4,608 weights).", st["td"]),
        Paragraph("Zero-init + L2 alone cannot protect O(k·m) injection weights if k is large and unverified; Kraft–MDL filtering keeps k small (0 on nulls, 2–6 on signal). <b>Unlock:</b> rank-1/bottleneck FiLM adapters (p_cal = 1).", st["td"]),
    ]]
    wtbl = Table(wall_rows, colWidths=[1.48*inch, 2.52*inch, 3.06*inch], repeatRows=1)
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

    story.append(Paragraph("Relation to prior literature & existing SAN machinery", st["h2"]))
    story.append(Paragraph(
        "This study builds directly on prior SAN components—Crystal–Fluid routing (<i>asa-kraft-fluid-router</i>), "
        "Tabular Neural Pioneer autograd harvesting (<i>san.hasa.tabular_pioneer</i>), Feature-Injection Laws 1–3 "
        "(<i>feature-injection-neural-pilot</i>), Layer Cake residual peeling, and Red Plenty Kantorovich mixing "
        "(<i>san.hasa.red_plenty</i>)—and connects to classical semiparametric backfitting (Hastie &amp; Tibshirani, "
        "1990), residual neural augmentation (e.g., hybrid physics–ML residuals), FiLM conditioning (Perez et al., "
        "2018), zero-initialized residual adapters (Zhang et al., 2023; Hu et al., 2022), Krogh–Vedelsby ambiguity "
        "(1995), and Delaney (2004) ESOL solubility. No novelty or breakthrough claims are made; all code, seeds, "
        "raw metrics, and negative findings are submitted for independent evaluation.",
        st["body"],
    ))

    story.append(_callout(
        "VERBATIM MISSION PROMPT (ARCHIVED ON PROMPTS BRANCH)",
        "Mission — Bidirectional neural residual self-abstraction. Extend HASA so that it can retain a predictive "
        "neural residual alongside its interpretable abstractions. Maximise predictive performance while progressively "
        "transferring economically abstractable mechanisms into explicit, reusable representations. The two "
        "representations should actively support each other. Inject interpretable features into neural learning, and "
        "use neural discoveries to propose new abstractions. Rebalance their contributions after each revision. "
        "Preserve complementary interactions, weak mechanisms and reversibility. Investigate when abstraction reduces "
        "the complexity of the remaining neural problem, and whether this enables discoveries that neither approach "
        "achieves alone. Treat currently unexplained structure as an opportunity for future abstraction. Review "
        "existing Crystal–Fluid, Neural Pioneer, feature injection, Layer Cake and Red Plenty work before introducing "
        "new machinery. Keep the implementation opt-in. Compare against matched-budget neural-only, symbolic-only, "
        "conventional residual stacking and one-way feature injection. Include leakage controls, nulls, "
        "interaction-only signals and distribution shifts. Measure predictive performance, catastrophic errors, "
        "interpretable coverage and remaining neural complexity. Develop the finite mathematical framework where "
        "useful. Start with inexpensive discriminating experiments. Preserve negative results, code, seeds and "
        "verbatim prompts on appropriate branches. Do not claim novelty or breakthroughs. Submit the most promising "
        "results for independent evaluation.",
        st, W,
    ))
    story.append(Spacer(1, 8))

    # 2-column Provenance Footer Box
    prov_tbl = Table([[
        Paragraph(
            "<b>Implementation &amp; Verification</b><br/>"
            "Module: san/hasa/bidirectional_residual.py (opt-in)<br/>"
            "Tests: 144/144 passed (including 5 new bidirectional tests)<br/>"
            "Benchmark: 315 runs (9 regimes × 7 arms × 5 seeds, 43.9s)",
            st["foot"],
        ),
        Paragraph(
            "<b>Reproducibility &amp; Provenance</b><br/>"
            "Repo: jutaipal/self-abstracting-networks<br/>"
            "Branch: bidirectional-neural-hasa (from hasa-v1-rc1)<br/>"
            "Replay: bash benchmarks/bidirectional_neural_hasa/replay.sh",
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
