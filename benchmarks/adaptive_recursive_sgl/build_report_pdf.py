"""Build the strictly 4-page Nature-style PDF brief (`Adaptive_Recursive_SGL_Report.pdf`)."""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

_THIS_DIR = Path(__file__).resolve().parent
_RES_DIR = _THIS_DIR / "results"
_FIG_DIR = _THIS_DIR / "figures"
_OUT_PDF = _THIS_DIR / "Adaptive_Recursive_SGL_Report.pdf"

NAVY = colors.HexColor("#1B365D")
TEAL = colors.HexColor("#00796B")
CORAL = colors.HexColor("#C04B30")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
BG_LIGHT = colors.HexColor("#F8FAFC")
BG_CALLOUT = colors.HexColor("#F0F7F7")
BORDER = colors.HexColor("#CBD5E1")


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(0.60 * inch, 0.48 * inch, letter[0] - 0.60 * inch, 0.48 * inch)
    canvas.setFont("Helvetica", 7.3)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.60 * inch, 0.34 * inch, "Self-Abstracting Networks  |  Branch: adaptive-recursive-sgl  |  Reconciling e27a8c94 & b9e65e5f")
    canvas.drawRightString(letter[0] - 0.60 * inch, 0.34 * inch, f"Page {doc.page} of 4")
    canvas.restoreState()


def build_pdf() -> None:
    hs = json.loads((_RES_DIR / "hypersphere_study.json").read_text())
    ab = json.loads((_RES_DIR / "adaptive_benchmark.json").read_text())
    t2 = ab["track2_meta_rules"]
    t3 = ab["track3_adaptive_director"]

    doc = BaseDocTemplate(
        str(_OUT_PDF),
        pagesize=letter,
        leftMargin=0.60 * inch,
        rightMargin=0.60 * inch,
        topMargin=0.52 * inch,
        bottomMargin=0.58 * inch,
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="page", frames=[frame], onPage=_footer)])

    styles = getSampleStyleSheet()
    s_kicker = ParagraphStyle("kicker", fontName="Helvetica-Bold", fontSize=7.5, textColor=TEAL, spaceAfter=2, leading=9)
    s_title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=14.0, textColor=NAVY, leading=16.5, spaceAfter=3)
    s_sub = ParagraphStyle("sub", fontName="Helvetica-Oblique", fontSize=8.5, textColor=SLATE, leading=11.0, spaceAfter=6)
    s_h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.2, textColor=NAVY, spaceBefore=6, spaceAfter=3, leading=12)
    s_body = ParagraphStyle("body", fontName="Helvetica", fontSize=8.35, textColor=colors.HexColor("#1E293B"), leading=11.3, alignment=TA_JUSTIFY, spaceAfter=4)
    s_small = ParagraphStyle("small", fontName="Helvetica", fontSize=7.55, textColor=SLATE, leading=10.0, alignment=TA_JUSTIFY, spaceAfter=3)
    s_cap = ParagraphStyle("cap", fontName="Helvetica", fontSize=7.45, textColor=SLATE, leading=9.7, spaceBefore=2, spaceAfter=5)
    s_box = ParagraphStyle("box", fontName="Helvetica", fontSize=7.85, textColor=colors.HexColor("#1E293B"), leading=10.4, alignment=TA_JUSTIFY)
    s_mono = ParagraphStyle("mono", fontName="Courier", fontSize=6.8, textColor=SLATE, leading=8.8)

    story = []

    # ==========================================================================
    # PAGE 1: Title, Executive Summary, e27a8c94 Reconciliation & Supplied/Discovered Audit
    # ==========================================================================
    story.append(Paragraph("RESEARCH BRIEF  |  ADAPTIVE RECURSIVE SELF-ABSTRACTING GRAPH LANGUAGE (H-ASA)", s_kicker))
    story.append(Paragraph("Learning When to Recurse, Remember, Query, Search, or Retain a Neural Residual Under All-In Cost Accounting", s_title))
    story.append(Paragraph("Empirical reconciliation of pilots e27a8c94 & b9e65e5f, discriminating hypersphere audit, learnable language-writing rules, and a frozen five-action meta-controller (RTX 3060 GPU).", s_sub))

    story.append(Paragraph(
        "<b>Executive Summary.</b> Two prior pilots reached seemingly opposite verdicts on recursive graph languages: "
        "the independent C-bitset pilot (<b>e27a8c94</b>) found that elementary atoms plus learned ordering outperformed nested macros "
        "(63 vs. 42 solved under an equal 537,600 all-in ceiling), whereas the GPU pilot (<b>b9e65e5f</b>) reported that a Level-2 "
        "recursive macro solved 4-hop Go reachability where flat search failed—while leaving curriculum setup uncharged, supplying "
        "binary self-composition unconditionally, and producing 30/30 identical predictive errors with and without hypersphere subtraction. "
        "Here we resolve all three issues directly across three controlled tracks on an NVIDIA RTX 3060 GPU: "
        "(1) a 6-regime discriminating hypersphere audit identifying exactly when noise correction improves predictive RMSE, discovery precision, "
        "and GPU efficiency—and two counterexamples where naive isotropic shells fail; "
        "(2) an explicit 7-rule language-writing search space demonstrating that H-ASA discovers recursive binary composition on compositional curricula "
        "(5/5 seeds, Level 2), rejects decoy bloat rules (0/5), and disables recursion entirely on shallow curricula (5/5, Level 0); and "
        "(3) a frozen five-action meta-controller evaluated under strictly opaque task IDs across 40 unseen shifted tasks per arm with full all-in work accounting (F + H·c). "
        "H-ASA matches the oracle solve rate (<b>92.5% vs. 50.0%–62.5%</b> for every fixed arm; <b>0.000</b> null false discoveries; NRMSE <b>0.230</b>) "
        "while reproducing e27a8c94's exact negative result under tight shared budgets where upfront setup (F = 2.03M) exceeds the ceiling.",
        s_body,
    ))

    # Reconciliation Callout Box
    recon_text = (
        "<b>Reconciliation of Pilots e27a8c94 and b9e65e5f (Why Both Were Right in Their Own Regimes).</b><br/>"
        "<b>1. Bounded shallow exact search (e27a8c94):</b> Over length-≤8 Boolean bitsets (1,786 programs, 0.17 s in C), flat atomic ordering solves "
        "shallow tasks cheaply without paying setup cost F, while macro nesting inflates branching and H-ASA director setup (938k) exceeds the 537.6k shared ceiling. "
        "Crucially, e27a8c94 showed that single-register stateless search cannot solve odd-cycle shortest-path parity (requiring a 2nd memory register) and that "
        "1 distinguishing 14-node query breaks observational bridge ties.<br/>"
        "<b>2. Deep compositional barriers (b9e65e5f):</b> On 4-hop masked Go reachability (16 Level-0 ops), flat enumeration stalls while recursive macros jump across depth—but "
        "b9e65e5f hardcoded P(P(u,v),v) in its generator, omitted curriculum setup from the shared ceiling, and used hypersphere subtraction solely as a redundant pre-filter before val_confirm.<br/>"
        "<b>3. Unified verdict:</b> Neither flat atoms nor unconditional recursion dominates everywhere. Recursion has <i>negative</i> net return on shallow/alien tasks and tight all-in ceilings (B ≤ 1.5M), "
        "but pays off past break-even horizons (H* = 19.2 vs. 4× flat enumeration; H* = 25.8 vs. always-recursive L2) when paired with an adaptive controller that chooses when to change representation, "
        "introduce 2-register memory, acquire a distinguishing probe, expand search, retain a neural residual, or stop at Level 0."
    )
    box_tbl = Table([[Paragraph(recon_text, s_box)]], colWidths=[doc.width])
    box_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_CALLOUT),
        ("BOX", (0, 0), (-1, -1), 0.8, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(box_tbl)
    story.append(Spacer(1, 5))

    # Supplied vs Discovered Capabilities Table
    story.append(Paragraph("1. Explicit Audit: Supplied Capabilities vs. Genuinely Discovered Capabilities", s_h2))
    sd_data = [
        ["Component", "Supplied (Fixed Infrastructure)", "Genuinely Discovered from Data"],
        ["Graph Language\n(Track 2)", "13 Level-0 atomic ops; typed GPU DAG executor;\n7 candidate AST meta-rules (R0..R6 including\ndecoy bloat R6); reversible checkpoint/demote.", "Which meta-rules pay off (R1+R3 on compositional,\nR0-only on shallow; R6 rejected 5/5); 2-op Go dilation\nP1=MASK(x0, NBR_MAX(x1)) & L2 4-hop P2."],
        ["Noise Correction\n(Track 1)", "GPU batched matmul projection; graph-swap\npermutation shadow; split-half active-support\nSNR; Val-MDL radial shrinkage & peeling.", "Effective correlated-noise radius tau_struct per\ndataset; which sparse motifs replicate across halves;\nwhich weak partners emerge after residual peeling."],
        ["2-Register Memory\n(Action A2)", "Generic 2-register sequential accumulator\narchitecture (X_t, Y_t) with 7 masked-neighbor\nwrite primitives (343 candidate machines).", "Exact wiring & update law solving odd-cycle even-\ndistance parity (0.000 NRMSE on unseen 23-node\ngraphs; zero parity routine supplied!)."],
        ["Active Query &\nNeural (A3, A5)", "Synthetic irregular probe-graph pool & oracle\ncallback (400 work charge); compact 2-layer\nSiLU MLP architecture & Two-Part MDL gate.", "Which probe graph maximizes rival disagreement;\nwhich tied rival survives (0.000 test NRMSE); when\nto accept vs. reject Fluid residual (0% null FD)."],
        ["Meta-Controller\n(HASAMetaDirector)", "12 domain-independent diagnostic statistics;\nregularized Ridge action-value learner; strict\nopaque task IDs (task_00..task_07).", "Action-value weights Q_a(s) learned from disjoint\nmeta-dev rollouts (charged F_dir = 1.48M), frozen\nbefore unseen shifted test evaluation."],
    ]
    sd_tbl = Table(sd_data, colWidths=[1.15 * inch, 2.95 * inch, 3.20 * inch])
    sd_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.25),
        ("LEADING", (0, 0), (-1, -1), 9.4),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 1), (0, -1), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(sd_tbl)

    story.append(PageBreak())

    # ==========================================================================
    # PAGE 2: Track 1 — Hypersphere Subtraction Revisited (Diagnosis + 6 Regimes)
    # ==========================================================================
    story.append(Paragraph("2. Track 1 — Revisiting Hypersphere Subtraction: Diagnosis & Six Discriminating Regimes", s_h2))
    story.append(Paragraph(
        "<b>Why b9e65e5f Showed 30/30 Identical Predictive Errors.</b> Auditing commit b9e65e5f revealed a clear structural cause: "
        "hypersphere subtraction acted exclusively as a binary pre-filter on training projections prior to an untouched val_confirm Kraft-MDL gate "
        "(N_cf ≥ 200 nodes), while final predictions came from unshrunk Ridge regression (α = 10<super>-4</super>). Strong true terms always cleared the isotropic shell, "
        "pure-noise terms on U5 were already rejected by val_confirm, and no radial shrinkage was ever applied to predicted weights—making the paired "
        "RMSE identical in all 30 trials. Furthermore, as prior repo audits noted (san/guards/hypersphere.py), naive global isotropic shells suffer two "
        "structural failure modes: they miss rare localized signals buried under global multiplicity and accept false discoveries under correlated graph noise.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Controlled 6-Regime GPU Audit (5 Seeds, Strictly Blind Arms).</b> We evaluate four arms—<b>No_Hypersphere</b>, "
        "<b>Global_Isotropic_HS</b> (b9e65e5f-style pre-filter), <b>Global_Isotropic_HS_Shrink</b> (adds Val-MDL-gated James-Stein radial prediction shrinkage), "
        "and <b>Adaptive_Support_PermShadow_HS</b> (combining vectorized 64-permutation graph-swap null shadows for structured noise, split-half active-support "
        "SNR over sparse candidates only for rare localized motifs, one-step residual peeling for weak complementary mechanisms, and radial shrinkage)—across "
        "six discriminating regimes (H1–H6) on an RTX 3060 GPU.",
        s_body,
    ))

    story.append(Image(str(_FIG_DIR / "fig1_hypersphere_regimes.png"), width=7.25 * inch, height=2.24 * inch))
    story.append(Paragraph(
        "<b>Figure 1. Six-regime hypersphere subtraction audit (RTX 3060, 5 deterministic seeds).</b> "
        "<b>A:</b> Discovery precision and two counterexamples—naive global isotropic HS suffers 40% false discoveries on graph-smooth noise (H5) and drops recall on both 2.5% rare motifs (H4: 0.80→0.40) and weak complementary partners (H6: 0.90→0.50); Adaptive Shadow HS achieves 0% FD on H2 & H5 and 1.00 recall on H6 while partially recovering H4 (0.60). "
        "<b>B:</b> Radial prediction shrinkage genuinely lowers low-SNR RMSE (H1: 1.611→1.549) and residual peeling improves H6 (0.464→0.450 vs. 0.525 for global HS). "
        "<b>C:</b> At B = 4,096 candidates (H3), GPU pre-stripping cuts downstream ridge refits 171× (512→3.0) and wall time 3.74× (87.0→23.3 ms).",
        s_cap,
    ))

    # Compact Track 1 Numerical Table
    hs_s = hs["summary"]
    t1_rows = [["Regime (5-seed mean)", "Metric", "No HS", "Global Iso HS", "Global HS+Shrink", "Adaptive Shadow HS"]]
    t1_spec = [
        ("H1 Low-SNR Multi-Feature", "Test RMSE ↓", "H1_low_snr_predictive", "rmse_te_mean", ".4f"),
        ("H2 Scarce Confirm (B=2048, N_cf=12)", "Any FD ↓ / Fits", "H2_scarce_confirm_discovery", None, ""),
        ("H3 GPU Efficiency (B=4096)", "ms ↓ / Ridge Fits", "H3_gpu_compute_efficiency", None, ""),
        ("H4 Rare 2.5% Motif (Counterex. 1)", "Recall ↑ / Pocket RMSE", "H4_rare_localized_signal", None, ""),
        ("H5 Struct. Noise A²z (Counterex. 2)", "Any FD ↓ / Test RMSE", "H5_structured_graph_noise", None, ""),
        ("H6 Weak Complementary Partner", "Recall ↑ / Test RMSE", "H6_weak_complementary_pair", None, ""),
    ]
    arm_order = ["No_Hypersphere", "Global_Isotropic_HS", "Global_Isotropic_HS_Shrink", "Adaptive_Support_PermShadow_HS"]
    for label, met, reg, key, fmt in t1_spec:
        row = [label, met]
        for a in arm_order:
            sa = hs_s[reg][a]
            if reg == "H1_low_snr_predictive":
                row.append(f"{sa['rmse_te_mean']:.4f}")
            elif reg == "H2_scarce_confirm_discovery":
                row.append(f"{sa['any_fd_rate']:.2f} / {sa['ridge_fits_mean']:.1f}")
            elif reg == "H3_gpu_compute_efficiency":
                row.append(f"{sa['wall_ms_mean']:.1f} ms / {sa['ridge_fits_mean']:.0f}")
            elif reg == "H4_rare_localized_signal":
                row.append(f"{sa['recall_mean']:.2f} / {sa['pocket_rmse_mean']:.3f}")
            elif reg == "H5_structured_graph_noise":
                row.append(f"{sa['any_fd_rate']:.2f} / {sa['rmse_te_mean']:.3f}")
            elif reg == "H6_weak_complementary_pair":
                row.append(f"{sa['recall_mean']:.2f} / {sa['rmse_te_mean']:.4f}")
        t1_rows.append(row)

    t1_tbl = Table(t1_rows, colWidths=[1.95 * inch, 1.25 * inch, 0.95 * inch, 1.00 * inch, 1.05 * inch, 1.10 * inch])
    t1_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t1_tbl)
    story.append(Spacer(1, 4))

    story.append(Paragraph(
        "<b>Four-Regime Practical Verdict & Honest Trade-Off.</b> Noise correction genuinely helps in four distinct ways: "
        "(i) <i>predictive accuracy</i> under low SNR only when radial shrinkage is applied to predictions (H1: −3.8% RMSE); "
        "(ii) <i>discovery precision</i> when confirmation data are scarce (H2: FD 20%→0%, 29× fewer fits); "
        "(iii) <i>GPU compute efficiency</i> on wide searches (H3: 171× fewer downstream fits, 3.74× faster wall time); and "
        "(iv) <i>structured-noise rejection + weak-partner preservation</i> via graph-swap shadows and residual peeling (H5: 0% FD vs. 100% No HS / 40% Global HS; H6: 1.00 recall vs. 0.50 Global HS). "
        "<b>Preserved trade-off:</b> on ultra-rare 2.5% pockets (H4), split-half verification rescues half of what global HS lost (0.40→0.60 recall, 0% FD across 20 sparse decoys) "
        "but remains conservative relative to unstripped screening (0.80), and graph-swap permutation shadows add ~14 ms per call on GPU.",
        s_body,
    ))

    story.append(PageBreak())

    # ==========================================================================
    # PAGE 3: Track 2 (Learnable Meta-Rules) & Track 3 (5-Action Adaptive Director)
    # ==========================================================================
    story.append(Paragraph("3. Track 2 & Track 3 — Learning Language-Writing Rules & Five Adaptive Remedies", s_h2))
    story.append(Paragraph(
        "<b>Track 2: Removing the Supplied P(P(u,v),v) Free Lunch.</b> Instead of hardcoding recursive self-composition inside the candidate generator, "
        "we expose seven explicit AST meta-rules: R0_ATOM_ONLY (reversible elementary fallback), R1_EXTRACT_PAIR (promote repeated subgraphs), "
        "R2_SELF_COMPOSE_1 (unary P(P(u))), R3_SELF_COMPOSE_2 (symmetric binary P(P(u,v),v) / P(u,P(u,v))), R4_CROSS_COMPOSE, R5_DECAY_PRUNE, "
        "and an explicit decoy bloat rule R6_BLOAT_DEC_WRAP. Each rule is evaluated by marginal confirmation R² minus compute and vocabulary penalties on meta-validation tasks. "
        "Across <b>5/5 seeds</b> on the compositional Go curriculum, H-ASA discovered a shorter 2-op idempotent dilation primitive "
        "<b>P1(x0, x1) = MASK(x0, NBR_MAX(x1))</b> from Level-0 atoms, enabled <b>R1 + R3 (100%)</b>, promoted Level-2 4-hop macro "
        "<b>P2 = P1(x0, P1(x0, P1(x0, P1(x0, x1))))</b> (mean max level 2.0), and rejected R2, R4, and decoy bloat R6 (<b>0/5</b>). "
        "Crucially, on the shallow non-recursive counterexample curriculum, H-ASA learned to <b>turn recursion completely OFF (5/5 seeds R0_ATOM_ONLY, level 0)</b>.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Track 3: Opaque Mixed-Regime Benchmark (40 Unseen Shifted Tasks per Arm).</b> Directly implementing the follow-up test posed in e27a8c94, "
        "we mix eight qualitatively distinct problem families under strictly opaque identifiers (task_00..task_07) with shifted unseen test sizes/topologies: "
        "<b>M1</b> 4-hop Go reach (5×5→7×7), <b>M2</b> odd-cycle shortest-path even-distance parity (15→23 nodes, ported from e27a8c94), "
        "<b>M3</b> 3-regular observational tie where NBR_SUM(x0) ≡ 3·NBR_MEAN(x0) on train/confirm but diverges on irregular star+ER test graphs (alternating true law across seeds), "
        "<b>M4</b> alien depth-3 nonlinear NBR_MAX contrast outside the Go library, <b>M5</b> hybrid symbolic + dense smooth trigonometric residual, "
        "<b>M6</b> shallow 2-op counterexample, <b>M7</b> 4% rare localized motif, and <b>M8</b> pure graph-smooth structured noise (2.5·A²z). "
        "A compact Ridge action-value director (HASAMetaDirector) trains via counterfactual rollouts on two strictly disjoint meta-dev seeds (fully charged into F_dir = 1,478,170 work units) "
        "and is frozen before unseen evaluation across five fresh test seeds.",
        s_body,
    ))

    story.append(Image(str(_FIG_DIR / "fig2_meta_rules_and_5actions.png"), width=7.25 * inch, height=2.50 * inch))
    story.append(Paragraph(
        "<b>Figure 2. Learned language-writing meta-rules (Track 2) and opaque five-action problem solving (Track 3).</b> "
        "<b>A:</b> Across 5 seeds, H-ASA enables R1_EXTRACT_PAIR and R3_SELF_COMPOSE_2 (100%) and rejects decoy R6 (0%) on the compositional Go curriculum, while turning recursion completely off (R0_ATOM_ONLY = 100%) on the shallow curriculum. "
        "<b>B:</b> Across 40 unseen opaque shifted tasks (8 families × 5 seeds), H-ASA Adaptive matches the Oracle solve rate (92.5%) vs. 50.0% for Level-0 1× and 4× enumeration and 62.5% for every fixed single remedy—while honestly preserving the M4 alien-max open wall (40%).",
        s_cap,
    ))

    # Track 3 Main Arm Comparison Table
    asum = t3["arm_summary"]
    t3_rows = [["Arm (40 unseen opaque tasks)", "F_setup", "c_online", "Solve ↑", "Null FD ↓", "Catast ↓", "NRMSE ↓", "Remedy Acc", "Wall ms"]]
    for ak, nice in [
        ("Fixed_Level0_1x", "Fixed Level-0 1×"),
        ("Fixed_Level0_4x_Enum", "Fixed Level-0 4× Enum"),
        ("Fixed_Recursive_L2_Always", "Fixed Recursive L2 Always"),
        ("Fixed_Memory_Always", "Fixed 2-Reg Memory Always"),
        ("Fixed_Neural_Always", "Fixed Neural Residual Always"),
        ("HASA_Adaptive_Director", "H-ASA Adaptive 5-Action (Frozen)"),
        ("Oracle_Best_Action", "Oracle Best Action (Upper Bound)"),
    ]:
        sa = asum[ak]
        t3_rows.append([
            nice,
            f"{sa['setup_work_F']:,.0f}",
            f"{sa['mean_online_work_c']:,.0f}",
            f"{sa['solve_rate_all']*100:.1f}%",
            f"{sa['null_fd_rate']*100:.1f}%",
            f"{sa['catastrophic_rate']*100:.1f}%",
            f"{sa['mean_nrmse_non_null']:.3f}",
            f"{sa['preferred_remedy_accuracy']*100:.1f}%",
            f"{sa['mean_wall_ms']:.1f}",
        ])
    t3_tbl = Table(t3_rows, colWidths=[1.85 * inch, 0.78 * inch, 0.65 * inch, 0.56 * inch, 0.60 * inch, 0.60 * inch, 0.60 * inch, 0.72 * inch, 0.60 * inch])
    t3_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.1),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
        ("BACKGROUND", (0, 6), (-1, 6), BG_CALLOUT),
        ("FONTNAME", (0, 6), (-1, 6), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t3_tbl)
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<b>Key Discovery Highlights on Unseen Shifted Tasks.</b> Under opaque IDs, the frozen director routed <b>M1</b>→A1_CHANGE_REPRESENTATION "
        "(100% solved, NRMSE 0.024 on shifted 7×7 boards), <b>M2</b>→A2_INTRODUCE_MEMORY (100% solved, <b>0.000</b> NRMSE on 23-node odd-cycle graphs via GPU-batched 2-register search), "
        "<b>M3</b>→A3_ACQUIRE_OBSERVATION (100% solved, <b>0.000</b> NRMSE via 1 synthesized irregular probe graph), <b>M5</b>→A5_RETAIN_NEURAL_RESIDUAL (100% solved, NRMSE 0.187), "
        "and stopped cleanly at Level 0 on <b>M7</b> and <b>M8</b> (0.0% null FD). Notably, even Oracle achieved 92.5% because <b>M4</b> (40% solved) resisted greedy 4× beam search when linear 1-op proxies reached R² ≈ 0.78.",
        s_body,
    ))

    story.append(PageBreak())

    # ==========================================================================
    # PAGE 4: All-In Cost Accounting, Counterexamples, Open Walls & Verbatim Prompt
    # ==========================================================================
    story.append(Paragraph("4. All-In Total Cost Accounting, Counterexamples & Open Walls", s_h2))
    story.append(Paragraph(
        "<b>Judging Recursion & Adaptation by Total Cost (F + H·c).</b> Charging every single curriculum evaluation (F_lang = 556,528), "
        "counterfactual director rollout (F_dir = 1,478,170; total F_HASA = 2,034,698), online search, memory sweep, oracle query (400 units), "
        "and neural epoch exposes a sharp economic boundary that reconciles both prior pilots:",
        s_body,
    ))

    story.append(Image(str(_FIG_DIR / "fig3_all_in_cost_and_reconciliation.png"), width=7.25 * inch, height=2.36 * inch))
    story.append(Paragraph(
        "<b>Figure 3. All-in cost amortization and equal shared-budget reconciliation with e27a8c94.</b> "
        "<b>A:</b> All-in work per solved task (F + H·c)/(H·solve) across task horizons H. H-ASA Adaptive breaks even against 4× flat enumeration at H* = 19.2 tasks and against always-recursive L2 at H* = 25.8 tasks, while Level-0 1× remains cheapest per solved task only by abandoning the hard 50% of problems. "
        "<b>B:</b> Under tight shared ceilings (B ≤ 1.5M), H-ASA's upfront setup exceeds the ceiling (0 solved, reproducing e27a8c94's negative result); by B = 3.0M, H-ASA overtakes both Level-0 4× and always-recursive L2 while providing 92.5% reliability.",
        s_cap,
    ))

    story.append(Paragraph(
        "<b>Explicit Counterexamples Where Recursion or Adaptation Loses.</b> "
        "(1) <i>Tight shared budgets (B ≤ 1.5M):</i> paying F_dir = 1.48M leaves zero remaining budget; zero-setup elementary atoms win (confirming e27a8c94). "
        "(2) <i>Shallow homogenous workloads (M6):</i> elementary Level-0 solves M6 in ~4,000 work units (NRMSE 0.072); adding recursive language setup or extra actions strictly increases total cost. "
        "(3) <i>Un-greedily-discoverable alien compositions (M4):</i> neither promoted Go recursion nor 4× correlation-guided beam search reliably crossed M4's intermediate subtraction ridge (40% solved). "
        "(4) <i>Ultra-rare 2.5% pockets (H4):</i> split-half localized hypersphere guards protect against sparse decoys (0% FD) at the cost of 20% lower recall than unstripped screening.",
        s_body,
    ))

    story.append(Paragraph("5. Remaining Open Walls (Tracked in OPEN_WALLS.md)", s_h2))
    walls_txt = (
        "• <b>Wall 1 (Upfront Director Training Cost, F_dir = 1.48M):</b> Exhaustive 6-action counterfactual rollouts consume 73% of setup cost; bandit/active counterfactual meta-training or tiny-graph surrogates are needed to shrink F_dir by ~10× so H-ASA survives sub-500k shared ceilings.<br/>"
        "• <b>Wall 2 (Non-Greedy Intermediate Subgraphs, M4 = 40%):</b> Multi-round correlation beams stall when linear 1-op terms explain R² ≈ 0.78 before a nonlinear subtraction/ReLU composition is reached; residual-directed or neural-guided AST proposals are needed.<br/>"
        "• <b>Wall 3 (Ultra-Rare Localized Signal Sensitivity, H4 = 60% vs. 80%):</b> Split-half verification loses √2 SNR on ~12-node active pockets; cross-fitted leave-one-graph-out local permutation shells could tighten sensitivity without losing 0% FD.<br/>"
        "• <b>Wall 4 (Unconstrained Memory Grammars & Noisy Parity):</b> Current 2-register search assumes clean binary masks and bounded register schedules; extending to noisy continuous recurrent registers remains open."
    )
    story.append(Paragraph(walls_txt, s_small))
    story.append(Spacer(1, 3))

    # Verbatim Mission Prompt (Provenance Requirement)
    story.append(Paragraph("6. Verbatim Catalyzing User Prompt (Provenance Archive)", s_h2))
    prompt_verbatim = (
        "\"OK, do that, and push the listed research branches, including writer-reader-math-graph-loops through eb4e642d, "
        "and verify remote accessibility. Consider advice from Astra also. Review the independent SGL pilot at e27a8c94 and "
        "reconcile its findings with your work. Mission: develop a recursively self-abstracting graph language that learns how "
        "to improve its own ability to solve unfamiliar problems, including when to change representation, introduce memory, "
        "acquire distinguishing observations, increase search or retain a neural residual. Investigate whether recursive "
        "composition and the language-writing rules themselves can be learned. Distinguish supplied capabilities from discovered "
        "ones. Revisit hypersphere subtraction. In b9e65e5f all 30 paired trials had identical reported predictive errors with and "
        "without subtraction. Determine when noise correction actually improves discovery, predictive accuracy or computational "
        "efficiency. Preserve weak complementary mechanisms and distinguish structured noise from rare genuine signals. Judge "
        "recursion by total cost to reliable solution, including learning each level. Seek counterexamples and genuinely unfamiliar "
        "tasks. Choose your own approach. Fail fast, preserve negative results and avoid novelty claims.\""
    )
    pbox = Table([[Paragraph(prompt_verbatim, s_mono)]], colWidths=[doc.width])
    pbox.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(pbox)

    doc.build(story)
    print(f"Built 4-page PDF -> {_OUT_PDF}")


if __name__ == "__main__":
    build_pdf()
