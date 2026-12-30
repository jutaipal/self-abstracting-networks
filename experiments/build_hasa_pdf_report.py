"""Build the airy 4-page Nature/Science-style Recursive H-ASA Falsification Report PDF."""
from __future__ import annotations

import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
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

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "figures"
PDF_OUT = REPO_ROOT / "HASA_Recursive_Director_Report.pdf"

INK = colors.HexColor("#111827")
BODY = colors.HexColor("#1F2937")
SLATE = colors.HexColor("#4B5563")
MUTED = colors.HexColor("#6B7280")
TEAL = colors.HexColor("#0E7490")
GREEN = colors.HexColor("#047857")
TBL_HDR = colors.HexColor("#1E293B")
KPI_BG = colors.HexColor("#F4F7FA")
SPEC_BG = colors.HexColor("#EDF5FA")
PROMPT_BG = colors.HexColor("#F5F7F9")
RULE = colors.HexColor("#D1D5DB")
ROW_ALT = colors.HexColor("#F8FAFC")
HI_ROW = colors.HexColor("#EBF7F4")


def build_pdf() -> None:
    syn = json.loads((RESULTS_DIR / "hasa_2x2_synthetic_falsification.json").read_text())
    mega = json.loads((RESULTS_DIR / "hasa_megascale_retrospective_benchmark.json").read_text())
    s_arm = syn["summary_by_arm"]
    m_arm = mega["summary_by_arm"]

    margin_x = 0.72 * inch
    usable_w = letter[0] - 2 * margin_x

    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=0.56 * inch,
        bottomMargin=0.50 * inch,
        title="Recursive Hierarchical Adversarial Self-Abstraction (H-ASA): Finite-Resource Theory and 2x2 Falsification",
        author="Antigravity Agent — Self-Abstracting Networks (h-asa-recursive-director)",
    )

    base = getSampleStyleSheet()
    st_kicker = ParagraphStyle("kicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.7, textColor=TEAL, leading=10, spaceAfter=4)
    st_title = ParagraphStyle("title", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=17.8, textColor=INK, leading=21.2, spaceAfter=5)
    st_deck = ParagraphStyle("deck", parent=base["Normal"], fontName="Helvetica", fontSize=9.5, textColor=SLATE, leading=13.4, spaceAfter=9)

    st_kpi_num = ParagraphStyle("knum", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=14.4, textColor=TEAL, alignment=TA_CENTER, leading=17.2, spaceAfter=2)
    st_kpi_lbl = ParagraphStyle("klbl", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.0, textColor=INK, alignment=TA_CENTER, leading=10.2)
    st_kpi_sub = ParagraphStyle("ksub", parent=base["Normal"], fontName="Helvetica", fontSize=7.3, textColor=MUTED, alignment=TA_CENTER, leading=9.4)

    st_h2 = ParagraphStyle("h2", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=11.0, textColor=INK, leading=13.8, spaceBefore=7, spaceAfter=4.0)
    st_body = ParagraphStyle("body", parent=base["Normal"], fontName="Helvetica", fontSize=8.95, textColor=BODY, leading=12.8, alignment=TA_LEFT, spaceAfter=4.8)
    st_step = ParagraphStyle("step", parent=st_body, leftIndent=14, firstLineIndent=-14, spaceAfter=3.4)
    st_bullet = ParagraphStyle("bullet", parent=st_body, leftIndent=11, firstLineIndent=-8, spaceAfter=4.0)
    st_cap = ParagraphStyle("cap", parent=base["Normal"], fontName="Helvetica", fontSize=7.75, textColor=SLATE, leading=10.5, alignment=TA_LEFT, spaceBefore=4, spaceAfter=5)

    st_spec_hdr = ParagraphStyle("shdr", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.1, textColor=TEAL, leading=10.6, spaceAfter=2.5)
    st_spec_b = ParagraphStyle("sb", parent=base["Normal"], fontName="Helvetica", fontSize=7.9, textColor=BODY, leading=10.7, leftIndent=9, firstLineIndent=-7, spaceAfter=2.4)

    st_ref = ParagraphStyle("ref", parent=base["Normal"], fontName="Helvetica", fontSize=8.0, textColor=BODY, leading=11.0, leftIndent=10, firstLineIndent=-7, spaceAfter=3.0)
    st_prompt = ParagraphStyle("pr", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=7.45, textColor=SLATE, leading=9.9, spaceAfter=2.2)
    st_sig = ParagraphStyle("sig", parent=base["Normal"], fontName="Helvetica", fontSize=7.55, textColor=SLATE, leading=10.1)

    story = []

    # =========================================================================
    # PAGE 1 — MASTHEAD, 3 KPI CARDS, RECURSIVE H-ASA & 2x2 FALSIFICATION FIG 1
    # =========================================================================
    story.append(Paragraph("RESEARCH BRIEF  •  RECURSIVE H-ASA  •  FINITE-RESOURCE THEORY & 2×2 FALSIFICATION", st_kicker))
    story.append(Paragraph("Can a Self-Abstracting Director Learn When to Intervene Without Human Hints?", st_title))
    story.append(Paragraph(
        "We turned every level of Hierarchical Adversarial Self-Abstraction (H-ASA)—including the highest Director—into a "
        "self-abstracting learner with its own adversarial critic, proved finite-resource directing bounds in Lean 4, and "
        "separated access, human hints, and hierarchy in a matched 2×2 falsification study across unseen tasks and protein clusters.",
        st_deck,
    ))

    kpi_tbl = Table(
        [[
            [Paragraph("+0.443 MAE", st_kpi_num), Paragraph("Unaided H-ASA vs. Flat (A−C)", st_kpi_lbl), Paragraph("120 unseen renamed-tool tasks (100% util wins)", st_kpi_sub)],
            [Paragraph("C beats B (+0.019)", st_kpi_num), Paragraph("Replaces Human Hint", st_kpi_lbl), Paragraph("34-bit frozen Director matches prompted flat B", st_kpi_sub)],
            [Paragraph("+0.069 kcal/mol", st_kpi_num), Paragraph("Untouched MegaScale Clusters", st_kpi_lbl), Paragraph("7 held-out clusters, 0.00 cost on null noise", st_kpi_sub)],
        ]],
        colWidths=[usable_w / 3.0] * 3,
    )
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), KPI_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("LINEBEFORE", (1, 0), (2, 0), 0.6, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 8.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 6))

    story.append(Paragraph("Recursive Adversarial Self-Abstraction at Every Level", st_h2))
    story.append(Paragraph(
        "Earlier experiments showed that a short human hint to search sibling repositories unlocked substantially stronger "
        "protein-stability predictors than a single-loop self-abstractor, while an independent design review rightly pointed "
        "out that fixed residual thresholds fail whenever a hidden external source and pure noise share identical input "
        "marginals. Our external <b>H-ASA</b> architecture (strictly outside inner <i>SANSession</i>) resolves this by making "
        "every level self-abstracting:",
        st_body,
    ))
    story.append(Paragraph(
        "<b>1. Local, Representation, &amp; Formulation specialists:</b> Inner <i>SANSession</i> abstracts local rules; the "
        "Representation specialist compares every external tool against matched permuted decoys before fitting; the "
        "Formulation specialist tests physical invariants, nonlinear target links, and assay shifts—returning cost, held-out "
        "predictions, and counterexamples upward.",
        st_step,
    ))
    story.append(Paragraph(
        "<b>2. Parent reversible consolidation:</b> Combines competing specialist proposals, runs 2-fold CV leave-one-out "
        "ablation to prune deadweight components, and preserves a Pareto frontier across accuracy, interpretability, and "
        "catastrophic errors under Tier 0's immutable Kraft MDL and Overfit Detector gates.",
        st_step,
    ))
    story.append(Paragraph(
        "<b>3. Self-Abstracting Director + Director Critic:</b> Treats logged human hints and randomized exploration as "
        "training observations over 16 tool-name-invariant diagnostics, distills compact symbolic action-value laws "
        "<i>G</i><sub>a</sub>(<i>D</i>) (with <i>G</i><sub>stop</sub> = 0), uses an adversarial critic to upweight "
        "wasted-effort and overlooked-source failures, and <b>freezes</b> before untouched test evaluation.",
        st_step,
    ))

    story.append(Spacer(1, 3))
    img1 = Image(str(FIG_DIR / "hasa_fig1_2x2_and_contrasts.png"), width=usable_w, height=usable_w * (3.65 / 10.2))
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | Matched 2×2 falsification across 120 fresh unseen renamed-tool tasks (6 unfamiliar families, fixed "
        "budget = 2.1).</b> <b>a,</b> Mean Net Utility (ΔMAE − 0.08·Cost, ±SE; bar tops show test MAE) across all 10 arms "
        "sharing the identical 5-tool catalogue (plus restricted access control A0). Unaided frozen H-ASA (C, zero hints) "
        "reaches +0.827 utility (0.593 MAE), matching human-prompted flat search B (+0.808, 0.595 MAE) while cutting cost "
        "(1.42 vs. 1.64) and crushing FixedHeuristic (+0.467), JointRefitAll (+0.460), and flat neutral A (+0.337). "
        "<b>b,</b> Paired 95% bootstrap CIs separating pure access (A0−A), unaided hierarchy (C−A), misleading-hint resilience "
        "(D_shuf−B_shuf = +0.563), and empirical Value of Directing over fixed heuristics (V_learned = +0.360).",
        st_cap,
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 2 — PER-FAMILY & MEGASCALE TRANSFER (FIG 2) + COMPLETE SCOREBOARD
    # =========================================================================
    story.append(Paragraph("Transfer to Fresh Families, Pure Noise, Misleading Hints, & Untouched Protein Clusters", st_h2))
    story.append(Paragraph(
        "<b>Synthetic 2×2 falsification (120 unseen tasks, tools renamed to opaque_tool_0..4):</b> Removing the human hint "
        "costs flat search +0.442 MAE (A vs. B), whereas removing the hint costs frozen H-ASA only +0.003 MAE (C vs. D)—"
        "showing the 34-bit learned Director replaced the human hint on fresh families (including sign-XOR, correlated "
        "suppressors, cubic formulation warps, and Astra's exact hidden-sign <i>Z</i> vs. paired pure-noise worlds). "
        "When human hints are deliberately shuffled (misleading advice), flat prompted search collapses to 1.189 MAE "
        "(+0.230 utility), whereas H-ASA verifies hints against its learned action-value laws and holds 0.616 MAE (+0.793 utility).",
        st_body,
    ))
    story.append(Paragraph(
        "<b>Retrospective MegaScale protein transfer (7 completely untouched clusters, 12 proteins, 36 tasks):</b> Holding "
        "out 7 ThermoStack-disjoint protein clusters outside every round of model fitting and Director training, a 14.5-bit "
        "Director trained strictly on 6 disjoint protein clusters (<i>C_cluster</i>, zero hints) achieves 0.642 MAE and "
        "+0.081 Net Utility at 0.52 mean cost—beating flat A (+0.012, cost 2.00; 100% paired wins), human-prompted flat B "
        "(+0.047, cost 1.33), JointRefitAll (+0.035), and FixedHeuristic (−0.039), while stopping at 0.00 cost on real-structure "
        "null noise and 0.37 cost on decoy-only controls. Crucially, a Director trained <i>only</i> on synthetic tasks "
        "(<i>C_synth_zeroshot</i>, zero protein data) still beats flat A (+0.027 vs. +0.012) and FixedHeuristic, but trails "
        "<i>C_cluster</i> because raw MAE units differ across domains—an honest boundary pinpointing dimensionless gain scaling.",
        st_body,
    ))

    img2 = Image(str(FIG_DIR / "hasa_fig2_families_and_megascale.png"), width=usable_w, height=usable_w * (3.60 / 10.2))
    story.append(img2)
    story.append(Paragraph(
        "<b>Figure 2 | Per-family synthetic generalization and retrospective MegaScale cluster-disjoint transfer.</b> "
        "<b>a,</b> Across all 6 fresh unseen families, unaided H-ASA (C, teal) tracks prompted flat search (B, purple) and "
        "beats FixedHeuristic sharply on Hidden Z, Correlated Suppressor, and Coupled Multi while spending minimal probe "
        "cost on Pure Noise. <b>b,</b> On 7 untouched MegaScale protein clusters (12 proteins × 3 regimes: real full, "
        "decoy-only, null-noise; bar labels show mean action cost), C_cluster (+0.081, cost 0.52) beats every control "
        "and C_synth_zeroshot (+0.027) transfers positively without seeing a single protein during Director training.",
        st_cap,
    ))

    t_rows = [["Policy Arm (Same Catalogue & Budget = 2.1)", "Syn MAE", "Syn Util", "Syn Cat", "Syn Cost", "Mega Util", "Mega Cost"]]
    arm_order = [
        ("A0_restricted_flat", "A0: Restricted flat (no external access)"),
        ("A_flat_neutral", "A: Flat search (neutral brief, 0 hint)"),
        ("B_flat_hint", "B: Flat search (+ human hint)"),
        ("C_hasa_neutral", "C: Frozen H-ASA Director (0 hint, renamed)"),
        ("D_hasa_hint", "D: Frozen H-ASA Director (+ human hint)"),
        ("FixedHeuristic", "Fixed residual-threshold heuristic (r_BB)"),
        ("JointRefitAll", "JointRefitAll (flat all-catalogue ridge)"),
        ("RandomRouting", "Random feasible routing"),
        ("B_shuffled_hint", "B_shuf: Flat search (misleading hint)"),
        ("D_shuffled_hint", "D_shuf: H-ASA Director (misleading hint)"),
    ]
    for k, lbl in arm_order:
        sr = s_arm[k]
        mk = "C_hasa_cluster_transfer" if k == "C_hasa_neutral" else k
        mr = m_arm[mk]
        t_rows.append([
            lbl,
            f"{sr['mean_test_mae']:.3f}",
            f"{sr['mean_net_utility']:+.3f}",
            f"{100*sr['mean_cat_rate']:.1f}%",
            f"{sr['mean_action_cost']:.2f}",
            f"{mr['mean_net_utility']:+.3f}",
            f"{mr['mean_action_cost']:.2f}",
        ])
    t_tbl = Table(t_rows, colWidths=[usable_w * 0.42, usable_w * 0.095, usable_w * 0.10, usable_w * 0.09, usable_w * 0.095, usable_w * 0.10, usable_w * 0.10])
    t_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.25),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.6),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor("#E5E7EB")),
        ("BACKGROUND", (0, 4), (-1, 5), HI_ROW),
        ("FONTNAME", (0, 4), (-1, 4), "Helvetica-Bold"),
    ]))
    story.append(t_tbl)

    story.append(PageBreak())

    # =========================================================================
    # PAGE 3 — CRITICAL LEAN 4 FINITE-RESOURCE THEORY & LEARNED DIRECTOR LAWS
    # =========================================================================
    story.append(Paragraph("Critical Lean 4 Theory: When Hierarchy Actually Helps Under Finite Resources", st_h2))
    story.append(Paragraph(
        "The independent review rightly noted that <i>ParallelEKITheory.lean</i> Theorem 10 proved union coverage by "
        "construction rather than finite-resource advantage. We therefore formalized 8 non-trivial theorems in pure Lean 4.16.0 "
        "(<i>HASADirectingTheory.lean</i>, zero <i>sorry</i>, zero external dependencies) establishing exact necessary and "
        "sufficient conditions for hierarchical directing, when it strictly loses, and why fixed input-only thresholds fail:",
        st_body,
    ))

    st_tc = ParagraphStyle("tc", parent=base["Normal"], fontName="Helvetica", fontSize=7.6, textColor=BODY, leading=10.0)
    st_tb = ParagraphStyle("tb", parent=st_tc, fontName="Helvetica-Bold")
    st_th = ParagraphStyle("th", parent=st_tc, fontName="Helvetica-Bold", textColor=colors.white)

    lean_rows = [[Paragraph("Lean 4 Theorem (HASADirectingTheory.lean)", st_th), Paragraph("Exact Mathematical Result", st_th), Paragraph("Operational Consequence", st_th)]]
    for thm, res, op in [
        ("1. Ideal Value of Directing<br/><i>(ideal_value_of_directing_nonneg)</i>", "V = ∑ w(d)·max_a G(d,a) − max_a ∑ w(d)·G(d,a) ≥ 0", "Ideal value of conditioning on pre-action diagnostics D is always nonnegative."),
        ("2. Single-Action Collapse<br/><i>(value_of_directing_zero...)</i>", "Single dominant a* ⇒ V = 0 and ideal − c_dir &lt; best_fixed for all c_dir &gt; 0", "Honest negative law: when one fixed strategy suffices, ANY directing overhead makes hierarchy strictly worse."),
        ("3. Finite-Resource Advantage<br/><i>(learned_director_..._threshold)</i>", "net(π) − net(best_fixed) = V − ε(π) − c_dir (strict win iff c_dir + ε &lt; V)", "Replaces union-coverage tautology with exact finite-resource threshold verified empirically (V_learned = +0.360)."),
        ("4. Stop Protects Noise Tasks<br/><i>(stop_action_protects_...)</i>", "Feasible stop (G = 0) gives ideal ≥ 0 vs. negative fixed action on noise", "Stopping is an essential first-class action preventing futile interventions on irreducible noise."),
        ("5. X-Only Critic Impossibility<br/><i>(fixed_X_critic_indistinguishable)</i>", "World 1 (Y = Z) and World 2 (pure noise) have identical (X,Y) marginals = 2", "Formalizes Astra's exact counterexample: NO critic confined to (X,Y) can separate hidden external Z from noise."),
        ("6. Matched-Decoy Separation<br/><i>(matched_decoy_probe_separates)</i>", "probeAgreementZ(World1) = +8 vs. probeAgreementZ(World2) = 0", "Cheap matched-decoy probing strictly separates real external sources from noise where X-only thresholds fail."),
        ("7–8. Pareto Frontier &amp; LOO MDL<br/><i>(scalar_collapse &amp; leave_one_out)</i>", "MAE vs. CatRes trade-off cannot be captured by 1 scalar; LOO strictly lowers MDL", "Parent consolidator must prune deadweight by LOO ablation and retain a multi-objective Pareto portfolio."),
    ]:
        lean_rows.append([Paragraph(thm, st_tb), Paragraph(res, st_tc), Paragraph(op, st_tc)])
    l_tbl = Table(lean_rows, colWidths=[usable_w * 0.31, usable_w * 0.34, usable_w * 0.35])
    l_st = [
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.0),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor("#E5E7EB")),
    ]
    for ri in range(2, len(lean_rows), 2):
        l_st.append(("BACKGROUND", (0, ri), (-1, ri), ROW_ALT))
    l_tbl.setStyle(TableStyle(l_st))
    story.append(l_tbl)
    story.append(Spacer(1, 6))

    story.append(Paragraph("What Rules Did the Self-Abstracting Director Actually Discover?", st_h2))
    story.append(Paragraph(
        "Rather than opaque neural policy weights or hand-coded benchmark heuristics, the frozen Director distilled compact, "
        "inspectable symbolic action-value equations strictly from logged pre-decision diagnostics (34.0 bits on synthetic "
        "training missions; 14.5 bits on the 6 disjoint MegaScale training clusters):",
        st_body,
    ))

    spec_box = Table(
        [[Paragraph("DISTILLED SYMBOLIC DIRECTOR RULES (FROZEN BEFORE TEST EVALUATION — ZERO TOOL NAMES)", st_spec_hdr)],
         [Paragraph(
             "• <b>Synthetic Director (34.0 bits, 60 train missions):</b> "
             "<i>G(local_rules)</i> = −0.074 + 0.463·(unexplained_var × local_rBB) + 1.587·(local_rBB × sym_viol) [R²=0.72]; "
             "<i>G(probe_decoy)</i> = −0.139 + 0.881·(unexplained_var × suppression_gap); "
             "<i>G(representation)</i> = −0.005 + 4.308·(decoy_gap × frac_passing) − 1.215·(local_rBB × decoy_gap) [R²=0.74]; "
             "<i>G(formulation)</i> = −0.068 + 0.369·(cur_r2 × sym_viol) [R²=0.98]; <i>G(consolidate)</i> = +0.764.",
             st_spec_b,
         )],
         [Paragraph(
             "• <b>Protein Cluster-Disjoint Director (14.5 bits, 6 train clusters):</b> "
             "<i>G(probe_decoy)</i> = +0.149 − 0.225·suppression_gap (automatically stops at 0.00 cost on permuted null-noise "
             "proteins where linear variance collapses!); "
             "<i>G(representation)</i> = +0.0005 + 1.324·(cur_r2 × decoy_gap) (commits heavy representation fitting ONLY when "
             "matched-decoy probing passes!). DirectorCritic audited 36 decisions with 5.6% wasted-effort and 0.0042 mean regret.",
             st_spec_b,
         )]],
        colWidths=[usable_w],
    )
    spec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SPEC_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3.2, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (0, 0), 4.5),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 4.5),
        ("TOPPADDING", (0, 1), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -2), 1),
    ]))
    story.append(spec_box)

    story.append(PageBreak())

    # =========================================================================
    # PAGE 4 — HONEST BOUNDARIES, NEGATIVE FINDINGS, PROMPTS & PROVENANCE
    # =========================================================================
    story.append(Paragraph("Honest Boundaries, Negative Findings, & Next Discriminating Tests", st_h2))
    story.append(Paragraph(
        "Scientific integrity requires highlighting exactly where our current recursive H-ASA fails or stops short:",
        st_body,
    ))
    story.append(Paragraph(
        "• <b>Cross-domain scale calibration gap (Negative / Partial Finding):</b> Although the Director trained solely on "
        "synthetic tasks (<i>C_synth_zeroshot</i>) transferred positively to untouched MegaScale clusters (+0.027 vs. +0.012 "
        "flat A), it substantially trailed the in-domain protein-cluster Director (+0.081) and over-spent on protein null "
        "noise (cost 1.24 vs. 0.00). The root cause is clear: raw MAE gains scale with target standard deviation (~1.5 in "
        "synthetic tasks vs. ~0.4 kcal/mol in MegaScale). Expressing both predicted utility and action cost in dimensionless "
        "standardized units (ΔMAE / σ_y) is the cleanest next upgrade for true cross-domain Director transfer.",
        st_bullet,
    ))
    story.append(Paragraph(
        "• <b>Irreducible probe tax on paired pure noise:</b> On Astra's exact paired pure-noise world (identical (X,Y) "
        "distribution to Hidden Z), unaided H-ASA (C) spent 0.625 mean cost (utility −0.050) vs. oracle human-hinted stop "
        "(0.000), confirming Lean Theorems 5–6: an unaided learner must pay a finite matched-decoy probe tax before certifying "
        "that no external source explains the residual.",
        st_bullet,
    ))
    story.append(Paragraph(
        "• <b>Retrospective vs. prospective real-data scope:</b> Our MegaScale retrospective benchmark strictly held out 7 "
        "protein clusters outside both model fitting and Director policy selection, isolating directing over pretrained "
        "tools without leaking clusters—but it did not retrain upstream 3D or PLM models from scratch. Testing frozen H-ASA "
        "prospectively on a genuinely new biological assay (e.g., 3D Domainome abundance or unseen regulatory sequence tasks) "
        "remains the next discriminating test. We make no novelty or breakthrough claims and submit all artifacts for review.",
        st_bullet,
    ))

    story.append(Paragraph("Credit to Prior Science & Independent Review", st_h2))
    story.append(Paragraph(
        "• <b>Independent experimental & theoretical critique:</b> Astra Design Note (<i>HASA / Architecture, Evidence &amp; "
        "Falsification</i>, 30 Dec 2026) — contributed the finite-resource Value of Directing formulation, the hidden-sign "
        "<i>Z</i> two-world impossibility counterexample, the 2×2 matched-catalogue falsification matrix, and the Pareto "
        "multi-objective caution on MegaScale.",
        st_ref,
    ))
    story.append(Paragraph(
        "• <b>External benchmarks &amp; internal frameworks:</b> Tsuboyama et al. (MegaScale, <i>Nature</i> 2023); Cho et al. "
        "(MGnify / ESM3dG, 2025/2026); Dieckhaus et al. (ThermoMPNN, <i>PNAS</i> 2024); Widatalla et al. (ProteinDPO, 2024); "
        "<i>reasoning_helper</i> (F03–F47 audits &amp; MaturityPolicy); <i>auftragstaktik-mission</i>; <i>ParallelEKITheory.lean</i>.",
        st_ref,
    ))

    story.append(Paragraph("Relevant Mission & User Prompt", st_h2))
    prompt_box = Table(
        [[Paragraph(
            "<i>\"OK, look at the advice from Astra, and the design docs. Comment if needed, otherwise proceed autonomously and "
            "report back. call it MISSION — Hierarchical Adversarial Self-Abstraction (H-ASA) ... Every level of the hierarchy "
            "should itself be capable of self-abstraction, including the highest level ... Follow the experimental design in the "
            "attached document ... Reconsider the existing Lean results critically. In particular, theorem 10 establishes coverage "
            "by construction. Investigate the conditions under which hierarchy provides an actual advantage under finite resources.\"</i>",
            st_prompt,
        )]],
        colWidths=[usable_w],
    )
    prompt_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PROMPT_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(prompt_box)
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.6, color=RULE, spaceAfter=6))

    sig_left = Paragraph(
        "<b>Signed:</b> Antigravity Agent (Google DeepMind) — Self-Abstracting Networks<br/>"
        "<b>Repo / Branch:</b> jutaipal/self-abstracting-networks · h-asa-recursive-director<br/>"
        "<b>Agent Companion Dossier:</b> <i>HASA_Recursive_Director_Agent_Report.md</i><br/>"
        "<b>Date:</b> 2026-12-30  •  <b>Seed:</b> 2026  •  <b>Paid API Spend:</b> $0.00",
        st_sig,
    )
    sig_right = Paragraph(
        "<b>Formal &amp; Empirical Provenance:</b><br/>"
        "Lean 4.16.0: HASADirectingTheory.lean (8/8 zero-sorry)<br/>"
        "Synthetic 2×2: results/hasa_2x2_synthetic_falsification.json<br/>"
        "MegaScale 7-cluster: results/hasa_megascale_retrospective_benchmark.json",
        st_sig,
    )
    sig_tbl = Table([[sig_left, sig_right]], colWidths=[usable_w * 0.56, usable_w * 0.44])
    sig_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (0, 0), 10),
        ("RIGHTPADDING", (1, 0), (1, 0), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(sig_tbl)

    doc.build(story)
    print(f"Built 4-page Recursive H-ASA Report PDF -> {PDF_OUT} ({PDF_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
