"""Build the 4-page Nature-style PDF scientific report for Mission 1 & Mission 2."""
from __future__ import annotations

import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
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

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "figures"
PDF_OUT = REPO_ROOT / "SAN_Protein_Stability_Report.pdf"

NAVY = colors.HexColor("#1B365D")
TEAL = colors.HexColor("#0E7C7B")
CORAL = colors.HexColor("#B91C1C")
AMBER = colors.HexColor("#B45309")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
BG_LIGHT = colors.HexColor("#F8FAFC")
BG_TEAL = colors.HexColor("#F0FDFA")
BG_AMBER = colors.HexColor("#FFFBEB")
BORDER = colors.HexColor("#CBD5E1")
ROW_ALT = colors.HexColor("#F1F5F9")


VERBATIM_PROMPT = (
    "can you fix one bug and do a real world test? "
    "MISSION — Repair SAN and demonstrate its utility on protein stability prediction. "
    "Repository: jutaipal/self-abstracting-networks | Starting branch: unified-self-abstractor-api | Independent review attached. Read it first. "
    "MISSION 1 — Correct the general algorithm: The independent review reproduced all 35 synthetic benchmark scores but exposed a serious dependence "
    "on arbitrary feature ordering. Rotating identical input columns reduced mean test R² from 0.989 to 0.387. Investigate and correct the underlying "
    "cause throughout SAN. Examine pairwise and higher-order discovery, autonomous search and adviser diagnostics. The objective is permutation-equivariant "
    "discovery under bounded computational resources. Preserve the ability to discover interactions whose constituent features have negligible marginal "
    "predictive power. Simply increasing the column cutoff is insufficient. Also address the reported validation isolation, expenditure accounting and "
    "rollback defects. Preserve existing functionality and default API compatibility. Demonstrate the corrections using the independent reproduction scripts, "
    "fresh permutations, distractor features, null controls and matched computational budgets. Report remaining limitations. "
    "MISSION 2 — Apply adversarial self-abstraction to protein stability: Proceed automatically after establishing correctness. Determine whether adversarial "
    "self-abstraction improves zero-shot prediction of individual amino-acid substitution effects on protein folding stability. Use the published MegaScale "
    "and MGnify Stability datasets from the Rocklin laboratory. Consider Domainome abundance measurements from the Lehner laboratory as a separate auxiliary "
    "endpoint. The scientific objective is accurate prediction of individual ΔΔG values in previously unseen proteins, without experimental measurements from "
    "the target protein. Ensure the actual protein adversarial self-abstractor participates in the discovery and evaluation loop. Implement missing "
    "general-purpose integration where necessary. Demonstrate which components actually contribute. Establish leakage-resistant protein and family splits "
    "across datasets. Compare against strong published predictors, simple baselines and the same model without self-abstraction. Distinguish absolute "
    "stability prediction from mutation-effect prediction. Evaluate per-protein MAE in kcal/mol, rank correlation, uncertainty, catastrophic errors, residual "
    "structure and computational cost. Preserve negative results. Use your judgment regarding implementation. Seek the simplest general solution supported by "
    "evidence. Start with inexpensive reproducible pilots. Continue autonomously within available resources. No paid escalation. Commit intermediate work to "
    "research branches, preserving prompts, seeds, configurations and results. Deliver a four-page Nature-style scientific report following the attached "
    "example, accessible to general readers and technically precise for specialists. Cite primary literature carefully and append the prompts. Make no novelty "
    "or breakthrough claims. Submit the strongest results and remaining uncertainties for independent evaluation."
)


def _header_footer(canvas, doc):
    canvas.saveState()
    w, h = letter
    if doc.page > 1:
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(0.52 * inch, h - 0.42 * inch, w - 0.52 * inch, h - 0.42 * inch)
        canvas.setFont("Helvetica-Bold", 7.2)
        canvas.setFillColor(NAVY)
        canvas.drawString(0.52 * inch, h - 0.36 * inch, "SELF-ABSTRACTING NETWORKS  ·  PERMUTATION-EQUIVARIANT REPAIR & ZERO-SHOT PROTEIN STABILITY")
        canvas.setFont("Helvetica", 7.2)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(w - 0.52 * inch, h - 0.36 * inch, f"Page {doc.page} of 4")
    # Bottom footer on all pages
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.45)
    canvas.line(0.52 * inch, 0.42 * inch, w - 0.52 * inch, 0.42 * inch)
    canvas.setFont("Helvetica", 6.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.52 * inch, 0.28 * inch, "jutaipal/self-abstracting-networks · branch: unified-self-abstractor-api · seed=2026 · no novelty or breakthrough claims")
    canvas.drawRightString(w - 0.52 * inch, 0.28 * inch, f"{doc.page} / 4")
    canvas.restoreState()


def build_pdf() -> None:
    m1 = json.loads((RESULTS_DIR / "mission1_permutation_and_integrity_audit.json").read_text())
    m2 = json.loads((RESULTS_DIR / "mission2_protein_stability_results.json").read_text())
    a = m2["experiment_a_megascale_ddg"]
    b = m2["experiment_b_mgnify_abs_dg"]
    c = m2["experiment_c_domainome_apca"]
    prov = m2["provenance"]

    w, h = letter
    margin_x = 0.52 * inch
    usable_w = w - 2 * margin_x

    doc = BaseDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=0.52 * inch,
        bottomMargin=0.50 * inch,
        title="Permutation-Equivariant SAN Repair and Zero-Shot Protein Folding Stability Evaluation",
        author="Self-Abstracting Networks Research Thread (unified-self-abstractor-api)",
    )
    frame_p1 = Frame(margin_x, 0.48 * inch, usable_w, h - 0.86 * inch, id="p1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    frame_rest = Frame(margin_x, 0.48 * inch, usable_w, h - 1.00 * inch, id="rest", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([
        PageTemplate(id="First", frames=[frame_p1], onPage=_header_footer),
        PageTemplate(id="Later", frames=[frame_rest], onPage=_header_footer),
    ])

    base = getSampleStyleSheet()
    st_kicker = ParagraphStyle("kicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.2, textColor=colors.HexColor("#99F6E4"), leading=9)
    st_title = ParagraphStyle("title", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=14.0, textColor=colors.white, leading=16.8, spaceAfter=3)
    st_sub = ParagraphStyle("sub", parent=base["Normal"], fontName="Helvetica", fontSize=8.4, textColor=colors.HexColor("#E2E8F0"), leading=11.0)
    st_h2 = ParagraphStyle("h2", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=9.6, textColor=NAVY, leading=11.8, spaceBefore=6, spaceAfter=3)
    st_body = ParagraphStyle("body", parent=base["Normal"], fontName="Helvetica", fontSize=7.8, textColor=SLATE, leading=10.0, alignment=TA_JUSTIFY, spaceAfter=3.0)
    st_bullet = ParagraphStyle("bullet", parent=st_body, leftIndent=10, firstLineIndent=-6, spaceAfter=2.2)
    st_cap = ParagraphStyle("cap", parent=base["Normal"], fontName="Helvetica", fontSize=7.0, textColor=colors.HexColor("#334155"), leading=8.9, alignment=TA_JUSTIFY, spaceBefore=2, spaceAfter=3.5)
    st_kpi_num = ParagraphStyle("knum", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=12.0, textColor=NAVY, alignment=TA_CENTER, leading=14)
    st_kpi_lbl = ParagraphStyle("klbl", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=6.9, textColor=TEAL, alignment=TA_CENTER, leading=8.5)
    st_kpi_sub = ParagraphStyle("ksub", parent=base["Normal"], fontName="Helvetica", fontSize=6.4, textColor=MUTED, alignment=TA_CENTER, leading=7.8)
    st_box_title = ParagraphStyle("bt", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.1, textColor=NAVY, leading=10.2, spaceAfter=2)
    st_box_body = ParagraphStyle("bb", parent=base["Normal"], fontName="Helvetica", fontSize=7.3, textColor=SLATE, leading=9.5, alignment=TA_JUSTIFY)
    st_ref = ParagraphStyle("ref", parent=base["Normal"], fontName="Helvetica", fontSize=7.0, textColor=SLATE, leading=8.9, leftIndent=10, firstLineIndent=-10, spaceAfter=1.8)
    st_prompt = ParagraphStyle("prompt", parent=base["Normal"], fontName="Courier", fontSize=5.8, textColor=colors.HexColor("#1E293B"), leading=7.2, alignment=TA_LEFT)

    story = []

    # =========================================================================
    # PAGE 1: MASTHEAD, KPI CARDS, PLAIN-ENGLISH SUMMARY & FIGURE 1
    # =========================================================================
    banner = Table(
        [[
            Paragraph("SELF-ABSTRACTING NETWORKS  ·  ALGORITHMIC REPAIR & EMPIRICAL BIOPHYSICS EVALUATION", st_kicker),
        ], [
            Paragraph("Permutation-Equivariant Self-Abstraction and Zero-Shot Protein Folding Stability Prediction", st_title),
        ], [
            Paragraph(
                "Repairing feature-ordering bias in SAN and testing whether adversarial self-abstraction improves zero-shot ΔΔG prediction "
                "on MegaScale, MGnify Stability, and Domainome 1.0 under strict cluster-disjoint and sequence-identity-audited splits.",
                st_sub,
            ),
        ]],
        colWidths=[usable_w],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 11),
        ("RIGHTPADDING", (0, 0), (-1, -1), 11),
        ("TOPPADDING", (0, 0), (0, 0), 7),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
        ("TOPPADDING", (0, 1), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -2), 1),
    ]))
    story.append(banner)
    story.append(Spacer(1, 6))

    # 4 Headline KPI Cards
    kpi_data = [
        [
            [Paragraph("0.000000", st_kpi_num), Paragraph("Max Permutation Drift", st_kpi_lbl), Paragraph("5 perms × 5 seeds; d=64 R²=0.988\nNull FWER = 0/20 (0.0%)", st_kpi_sub)],
            [Paragraph("0.600 kcal/mol", st_kpi_num), Paragraph("SAN PureBiophys MAE", st_kpi_lbl), Paragraph("40 params vs 228k MLP (0.587)\n60.1% of r_BB critic whitened", st_kpi_sub)],
            [Paragraph("1.65 bits", st_kpi_num), Paragraph("Best OOD Calibration", st_kpi_lbl), Paragraph("cov90=91.6%, error-σ ρ=+0.282\nvs f_BB 1.77b (ρ=-0.012)", st_kpi_sub)],
            [Paragraph("0.06–0.11", st_kpi_num), Paragraph("Gap to PLM / GNNs", st_kpi_lbl), Paragraph("ThermoMPNN 0.529, SaProtdG 0.503\nESM3dG 0.489 kcal/mol MAE", st_kpi_sub)],
        ]
    ]
    kpi_tbl = Table(kpi_data, colWidths=[usable_w / 4.0] * 4)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (2, 0), BG_LIGHT),
        ("BACKGROUND", (3, 0), (3, 0), BG_AMBER),
        ("BOX", (0, 0), (0, 0), 0.7, BORDER),
        ("BOX", (1, 0), (1, 0), 0.7, BORDER),
        ("BOX", (2, 0), (2, 0), 0.7, TEAL),
        ("BOX", (3, 0), (3, 0), 0.7, colors.HexColor("#F59E0B")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 5))

    story.append(Paragraph("Plain-Language Overview: Fixing an Algorithmic Blind Spot and Testing on Real Proteins", st_h2))
    story.append(Paragraph(
        "<b>Why this study was done.</b> Self-Abstracting Networks (SAN) aim to discover compact, human-readable mathematical laws from data "
        "by pairing an interpretable model with an adversarial neural critic (<i>r</i><sub>BB</sub>) that hunts for systematic errors, and a strict "
        "statistical gate (Minimum Description Length with an anytime Kraft bound) that prevents false discoveries. An independent audit recently "
        "reproduced all 35 synthetic SAN benchmarks but uncovered a critical defect: simply rotating the order of identical input columns caused "
        "test accuracy to collapse from <i>R</i>² = 0.989 to 0.387 because internal interaction screens truncated features by column index. "
        "Mission 1 repairs this bug throughout SAN alongside validation isolation, expenditure accounting, and rollback defects.",
        st_body,
    ))
    story.append(Paragraph(
        "<b>The real-world protein folding test (Mission 2).</b> Once algorithmic correctness was restored, we tested whether Adversarial Self-Abstraction "
        "(ASA) actually helps predict <b>zero-shot protein folding stability changes (ΔΔ<i>G</i>, kcal/mol)</b> caused by single amino-acid substitutions "
        "in completely unseen proteins—using zero experimental measurements from the target protein. We evaluated strictly leakage-resistant splits "
        "across three published experimental benchmarks: <b>MegaScale</b> (Tsuboyama et al., 2023; 298 proteins, 271,231 mutations, 298/298 AlphaFold PDBs), "
        "<b>MGnify Stability</b> (Cho et al., 2025/2026; 455,589 domains measuring absolute Δ<i>G</i>), and <b>Domainome 1.0</b> (Beltran et al., 2025; "
        "human cellular abundance aPCA across 48 unseen Pfam families as a separate auxiliary endpoint). We report both genuine gains and negative results without hype.",
        st_body,
    ))
    story.append(Paragraph(
        "<b>Headline takeaway.</b> Replacing column-prefix cutoffs with vectorized all-pairs and conditioned 2nd-moment parity screening eliminates "
        "feature-order drift completely (0.000000 across 5 permutations and up to <i>d</i> = 64 distractor dimensions, 0/20 null false positives). "
        "On unseen MegaScale proteins (≤26.6% global sequence identity to training), <b>SAN PureBiophys ASA</b> discovers 6 explicit nonlinear "
        "thermodynamic laws using just <b>40 scalar parameters</b>, improving per-protein MAE from 0.620 to 0.600 kcal/mol (0.588 → 0.568 across 3-fold "
        "cluster CV), whitening <b>60.1%</b> of the nonlinear residual variance extractable by a 228k-parameter GPU neural critic, and achieving the "
        "best out-of-distribution uncertainty calibration (NLL 1.65 bits, error–uncertainty ρ = +0.282 vs. −0.012 for the neural baseline). However, "
        "adding ASA to a 228k-parameter MLP does <i>not</i> beat the MLP's mean per-protein MAE (0.592 vs. 0.587), and a substantial 0.06–0.11 kcal/mol "
        "gap persists relative to atomic-graph and foundation predictors (ThermoMPNN 0.529, SaProtdG 0.503, ESM3dG 0.489 kcal/mol).",
        st_body,
    ))

    # Figure 1
    img1 = Image(str(FIG_DIR / "fig1_m1_and_megascale_ladder.png"), width=usable_w, height=usable_w * (4.15 / 11.6))
    story.append(Spacer(1, 2))
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | Mission 1 permutation-equivariant repair and Mission 2 MegaScale zero-shot ΔΔ<i>G</i> ladder.</b> "
        "<b>a,</b> Before repair, rotating identical columns reduced test <i>R</i>² from 0.989 to 0.387 due to index-prefix screening. "
        "After repair, exact permutation equivariance holds across 5 permutations × 5 seeds (max drift = 0.000000) and scales to <i>d</i> = 48 and "
        "<i>d</i> = 64 distractor dimensions with zero-marginal 3-way XOR signal placed in the final columns (<i>R</i>² = 0.988, 0/20 null FWER). "
        "<b>b,</b> Zero-shot per-protein MAE (kcal/mol; Spearman ρ in parentheses) on the exact 28 unseen MegaScale test proteins (28,172 point mutants) "
        "from Rocklin-lab fig3, with all 17 test clusters and 3 sequence-similar clusters (>30% global identity) excluded from training (verified max "
        "train/val-to-test identity = 26.6%). SAN PureBiophys ASA (40 parameters) improves over H1 Linear 3D and outperforms published ProteinDPO in MAE "
        "and tail errors, while trailing atomic-structure GNN and foundation-PLM predictors (ThermoMPNN, SaProtdG, ESM3dG).",
        st_cap,
    ))

    story.append(NextPageTemplate("Later"))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: MISSION 1 SUMMARY, MEGASCALE TABLE, FIGURE 2 & SPECIALIST BOX
    # =========================================================================
    story.append(Paragraph("1. Mission 1 Verification: Permutation Equivariance and Session Integrity", st_h2))
    story.append(Paragraph(
        "In <i>san/session/engine.py</i> and <i>san/advisers/builtin.py</i>, all column-index prefixes (<i>[:14]</i>, <i>[:8]</i>, <i>[:7]</i>) and "
        "marginal-only pair pre-filters were replaced with vectorized all-pairs BLAS screening (<i>d</i> ≤ 96) and exact conditioned 2nd-moment parity "
        "matrices Δ<i>H</i><sup>(<i>k</i>)</sup><sub><i>ij</i></sub> = <i>N</i><sup>−1</sup>∑<sub><i>n</i></sub> <i>r</i><sub><i>n</i></sub> "
        "<i>s</i><sub><i>ni</i></sub><i>s</i><sub><i>nj</i></sub><i>s</i><sub><i>nk</i></sub> across all C(<i>d</i>,3) triples (<i>d</i> ≤ 80), "
        "recovering zero-marginal interactions regardless of column order. We also canonicalized symmetric feature IDs, score-merged pair and triple "
        "proposals in <i>AlgorithmicAdviser</i>, isolated <i>val_confirm</i> completely from <i>inspect()</i> and advisers (evaluating only the top-1 "
        "screened candidate via Law-2 Telescoping Kraft), fixed <i>CompositeAdviser</i> sub-call accounting and <i>AWAITING_HUMAN</i> double-charging, "
        "and enforced strictly monotonic cumulative candidate, budget, and Kraft-step counters across <i>rollback()</i>. Across 5 seeds × 5 permutations "
        "(identity, rotate+5, reversed, 2 random), all 5 active arms achieve max <i>R</i>² drift = 0.000000 (<i>R</i>² = 0.9888); tail-placed signal "
        "at <i>d</i> = 64 recovers both <i>corr_diff</i> and <i>xor3</i> in 271 ms (<i>R</i>² = 0.9876); pure-null 20-seed FWER is 0/20 (0.0%); and "
        "general-purpose <i>val_groups</i> (group-disjoint <i>val_screen</i>/<i>val_confirm</i>) plus asymmetric hinge primitives "
        "(<i>pos_part_prod</i>, <i>neg_part_prod</i>) were added for protein stability without breaking default API compatibility (commit <i>92777f1</i>).",
        st_body,
    ))

    story.append(Paragraph("2. Mission 2 Primary Benchmark: MegaScale Zero-Shot ΔΔG on 28 Unseen Proteins", st_h2))
    md = a["models"]
    tbl_rows = [[
        "Model (Zero-Shot on 28 Unseen Proteins, N=28,172)",
        "Prot MAE", "Prot ρ", "All r", "Cat>2", "Cov90", "NLL(b)", "Unc ρ", "Params", "Train(s)",
    ]]
    row_specs = [
        ("Baseline_Mean", "Train Mean Baseline"),
        ("MGnify_AbsDG_FiniteDiff", "MGnify ΔG CNN Finite-Diff"),
        ("H0_SeqOnly_Linear", "H0 Seq-Only Linear (no 3D)"),
        ("H1_Linear_3D", "H1 Linear 3D (28 PDB feat.)"),
        ("SAN_Autonomous_ASA", "SAN Autonomous ASA (no adviser)"),
        ("SAN_PureBiophys_ASA", "SAN PureBiophys ASA (r_BB + Kraft)"),
        ("f_BB_NoASA", "f_BB Heteroscedastic MLP (No ASA)"),
        ("SAN_ASA_Guided_NN", "SAN ASA-Guided MLP (same arch.)"),
        ("SAN_ASA_Plus_MGnify", "SAN ASA-Guided MLP + MGnify ΔG"),
        ("Published_ProteinDPO", "ProteinDPO (Published, fig3)"),
        ("Published_ThermoMPNN", "ThermoMPNN (Published, fig3)"),
        ("Published_SaProtdG", "SaProtdG (Published, fig3)"),
        ("Published_ESM3dG", "ESM3dG (Published, fig3)"),
    ]
    for key, label in row_specs:
        r = md[key]
        p_str = "—" if r.get("n_params") is None else (f"{r['n_params']/1000:.0f}k" if r["n_params"] >= 1000 else str(r["n_params"]))
        t_str = "—" if r.get("train_seconds") is None else f"{r['train_seconds']:.1f}"
        tbl_rows.append([
            label,
            f"{r['per_protein_mae_mean']:.3f}",
            f"{r['per_protein_rho_mean']:.3f}",
            f"{r['overall_r']:.3f}",
            f"{100*r['cat_rate_2kcal']:.1f}%",
            f"{100*r['cov90']:.1f}%",
            f"{r['nll_bits']:.2f}",
            f"{r['unc_error_spearman']:+.2f}" if r.get("n_params") is not None and key != "Baseline_Mean" and key != "H0_SeqOnly_Linear" and key != "MGnify_AbsDG_FiniteDiff" else "—",
            p_str,
            t_str,
        ])
    col_w = [2.44*inch, 0.56*inch, 0.49*inch, 0.46*inch, 0.49*inch, 0.50*inch, 0.52*inch, 0.50*inch, 0.50*inch, 0.50*inch]
    t_main = Table(tbl_rows, colWidths=col_w, repeatRows=1)
    t_style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.9),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.65),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.65),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.2),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, NAVY),
        ("LINEBELOW", (0, 9), (-1, 9), 0.8, AMBER),
        ("LINEBELOW", (0, -1), (-1, -1), 0.7, SLATE),
        ("BACKGROUND", (0, 6), (-1, 6), BG_TEAL),
        ("FONTNAME", (0, 6), (-1, 6), "Helvetica-Bold"),
    ]
    for ri in range(1, len(tbl_rows)):
        if ri != 6 and ri % 2 == 0:
            t_style.append(("BACKGROUND", (0, ri), (-1, ri), ROW_ALT))
    t_main.setStyle(TableStyle(t_style))
    story.append(t_main)
    story.append(Spacer(1, 4))

    # Figure 2 (slightly tighter aspect height so "For Specialists" fits cleanly on Page 2!)
    img2 = Image(str(FIG_DIR / "fig2_biophysical_laws_and_calibration.png"), width=usable_w * 0.96, height=(usable_w * 0.96) * (4.15 / 11.8))
    img2.hAlign = "CENTER"
    story.append(img2)
    story.append(Paragraph(
        "<b>Figure 2 | Discovered explicit biophysical laws, out-of-distribution uncertainty reliability, and burial-stratified error.</b> "
        "<b>a,</b> The 6 nonlinear thermodynamic laws accepted by cluster-disjoint Law-2 Kraft confirmation inside <i>SAN PureBiophys ASA</i> "
        "(combining <i>r</i><sub>BB</sub>-prioritized biophysical hypotheses and autonomous SAN discoveries), which absorb 60.1% of the nonlinear "
        "test residual variance detectable by a 3-seed GPU neural critic <i>r</i><sub>BB</sub> (7.18% → 3.05% <i>R</i>²). "
        "<b>b,</b> Out-of-distribution reliability curves on 28,172 unseen test mutants: the 4-feature physical heteroscedastic calibrator "
        "([CN<sub>8Å</sub>, |Δ<i>V</i>|, pLDDT]) tracks empirical RMSE almost linearly across all deciles (NLL = 1.65 bits, ρ = +0.282), whereas "
        "neural log-variance ensembles (<i>f</i><sub>BB</sub> and SAN+NN) overfit training noise and fail to rank OOD errors (ρ = −0.012 to −0.194). "
        "<b>c,</b> Burial-stratified MAE shows that 3D ASA closes most of the surface error gap, while buried-core packing errors (0.75–0.77 vs. "
        "0.68–0.70 kcal/mol for ESM3dG/ThermoMPNN) account for the largest remaining residual.",
        st_cap,
    ))

    # For Specialists Callout Box
    cv_m = a["internal_3fold_cluster_cv"]["mean"]
    spec_box = Table(
        [[
            Paragraph("For Specialists: Leakage Audit, Cluster-Grouped Kraft Gate, and 3-Fold Internal CV", st_box_title),
        ], [
            Paragraph(
                f"<b>Zero-leakage protocol:</b> Upstream MegaScale CV splits share 4 WT_clusters between train and test (164, HEEH, HHH, hall). "
                f"We therefore anchored the untouched test set to the exact 28 proteins (17 clusters, 28,172 mutants) in Rocklin-lab fig3 (matching "
                f"MegaScale ddG_ML to 2.4×10<sup>−7</sup> kcal/mol), excluded all 75 proteins in those 17 clusters, and ran global pairwise alignment "
                f"(Biopython PairwiseAligner) to additionally exclude 3 clusters (15, 47, 135) containing any sequence >30% identity to test. "
                f"Verified max global sequence identity between all 200 train+val proteins (97 clusters) and the 28 test proteins is <b>26.6%</b>. "
                f"<b>Internal ASA loop:</b> <i>SANSession</i> received <i>val_groups=val_clusters</i> (16 screen vs. 8 confirm clusters, strictly disjoint) "
                f"and zero-preserving RMS feature scaling so signed physical zeros (Δ<i>V</i>=0, Δ<i>q</i>=0) remained exact. "
                f"<b>3-fold cluster-disjoint CV (200 non-test proteins):</b> Confirms the exact same hierarchy on 3/3 folds—H1 Linear 3D "
                f"(MAE {cv_m['H1_Linear_3D_protMAE']:.3f}, ρ={cv_m['H1_Linear_3D_protRho']:.3f}) → SAN PureBiophys ASA "
                f"(MAE {cv_m['SAN_PureBiophys_ASA_protMAE']:.3f}, ρ={cv_m['SAN_PureBiophys_ASA_protRho']:.3f}) vs. f_BB MLP No-ASA "
                f"(MAE {cv_m['f_BB_NoASA_protMAE']:.3f}, ρ={cv_m['f_BB_NoASA_protRho']:.3f}) and SAN ASA-Guided MLP "
                f"(MAE {cv_m['SAN_ASA_Guided_NN_protMAE']:.3f}, ρ={cv_m['SAN_ASA_Guided_NN_protRho']:.3f}).",
                st_box_body,
            ),
        ]],
        colWidths=[usable_w],
    )
    spec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.75, NAVY),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (0, 0), 3.5),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 3.5),
        ("TOPPADDING", (0, 1), (0, 1), 1),
    ]))
    story.append(spec_box)

    story.append(PageBreak())

    # =========================================================================
    # PAGE 3: MGNIFY ABSOLUTE ΔG, DOMAINOME AUXILIARY ENDPOINT, FIG 3 & ABLATIONS
    # =========================================================================
    story.append(Paragraph("3. Absolute Stability (MGnify ΔG) vs. Mutation Effects (ΔΔG) and Domainome Abundance", st_h2))
    story.append(Paragraph(
        "<b>Distinguishing absolute Δ<i>G</i> from mutational ΔΔ<i>G</i>.</b> On Rocklin-lab MGnify Stability (451,221 training domains; 817 validation; "
        "3,282 unseen test domains matched to fig1/2), a compact 123k-parameter 1D dilated CNN (<i>MGnify_AbsDG_CNN</i>, trained in 48 s on one RTX 3060) "
        "reaches test MAE = 1.063 kcal/mol (<i>r</i> = 0.567, ρ = 0.586), improving over sequence-composition linear regression (1.143) and matching or "
        "edging published IFUM in MAE (1.135, though IFUM achieves higher <i>r</i> = 0.598), while trailing BioEMU (0.971) and large protein language "
        "models (SaProtdG 0.615, ESM3dG 0.595). Critically, evaluating that same MGnify CNN zero-shot on MegaScale via finite differences "
        "Δ<i>G</i><sub>pred</sub>(mut) − Δ<i>G</i><sub>pred</sub>(WT) performs <i>worse</i> than predicting the constant training mean (MAE = 0.851 vs. 0.814 kcal/mol; ρ = 0.314; "
        "catastrophic error rate 11.5%). Moreover, running SAN on 25 global sequence-composition descriptors for absolute Δ<i>G</i> accepted <b>zero</b> "
        "pairwise interactions (MAE = 1.143), demonstrating that global foldability is governed by sequence-order folding motifs rather than global AA-fraction products.",
        st_body,
    ))
    story.append(Paragraph(
        "<b>Auxiliary endpoint: Domainome 1.0 human cellular abundance (aPCA).</b> To test cross-assay generalization strictly without Domainome labels, "
        "we evaluated all MegaScale sequence-only models on 138 high-quality human domains spanning 48 distinct Pfam families (174,752 clean missense "
        "variants; 12 domains with >30% global sequence identity to MegaScale training were excluded, leaving verified max seq-id = 29.7%). "
        "Because AlphaFold PDB structures were not included in this sequence-only transfer arm, absolute correlations are modest—yet a clean structural "
        "separation emerges: explicit <i>SAN_Seq_ASA</i> (mean per-domain ρ = 0.285, median 0.292) transfers substantially better across assays than "
        "overparameterized neural nets trained on the exact same MegaScale split (<i>f</i><sub>BB</sub> Seq NN ρ = 0.250; SAN+NN ρ = 0.243; MGnify "
        "finite-diff ρ = 0.106). Even so, zero-parameter evolutionary <b>BLOSUM62</b> (ρ = 0.299) remains slightly ahead without 3D burial coordinates.",
        st_body,
    ))

    # Compact side-by-side summary tables for MGnify and Domainome
    mg_m = b["models"]
    dom_m = c["models"]
    t_mg_rows = [["MGnify Abs. ΔG (3,282 Test Domains)", "MAE", "r", "ρ", "Cat>2"]]
    for k, l in [
        ("SeqComp_Linear_AbsDG", "SeqComp Linear (26p)"),
        ("SAN_AbsDG_ASA", "SAN AbsΔG ASA (0 nonlin.)"),
        ("MGnify_AbsDG_CNN", "MGnify 1D-CNN (123kp)"),
        ("Published_IFUM", "IFUM (Published)"),
        ("Published_BioEMU", "BioEMU (Published)"),
        ("Published_SaProtdG", "SaProtdG (Published)"),
        ("Published_ESM3dG", "ESM3dG (Published)"),
    ]:
        v = mg_m[k]
        t_mg_rows.append([l, f"{v['mae_kcal']:.3f}", f"{v['pearson_r']:.3f}", f"{v['spearman_rho']:.3f}", f"{100*v['cat_rate_2kcal']:.1f}%"])

    t_dom_rows = [["Domainome aPCA (138 Domains, 48 Pfams)", "Dom ρ", "Med ρ", "Pfam ρ"]]
    for k, l in [
        ("MGnify_AbsDG_FiniteDiff", "MGnify ΔG Finite-Diff"),
        ("SAN_Seq_ASA_Guided_NN", "SAN Seq+NN (MegaScale)"),
        ("f_BB_SeqOnly_NoASA", "f_BB Seq NN (MegaScale)"),
        ("H0_SeqOnly_Linear", "H0 Seq Linear (MegaScale)"),
        ("SAN_Seq_ASA", "SAN Seq ASA (MegaScale)"),
        ("BLOSUM62_Only", "BLOSUM62 (0-Param)"),
    ]:
        v = dom_m[k]
        t_dom_rows.append([l, f"{v['per_domain_spearman_mean']:.3f}", f"{v['per_domain_spearman_median']:.3f}", f"{v['per_pfam_spearman_mean']:.3f}"])
    t_dom_rows.append(["(Seq-only, ≤29.7% ID vs MegaScale)", "—", "—", "—"])

    w_left = usable_w * 0.505
    w_right = usable_w * 0.475
    t_mg = Table(t_mg_rows, colWidths=[w_left * 0.52, w_left * 0.12, w_left * 0.12, w_left * 0.12, w_left * 0.12])
    t_dom = Table(t_dom_rows, colWidths=[w_right * 0.55, w_right * 0.15, w_right * 0.15, w_right * 0.15])
    for tbl, hi_row in [(t_mg, 3), (t_dom, 5)]:
        st_sub_t = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 6.7),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("BACKGROUND", (0, hi_row), (-1, hi_row), BG_TEAL),
            ("FONTNAME", (0, hi_row), (-1, hi_row), "Helvetica-Bold"),
            ("LINEBELOW", (0, -1), (-1, -1), 0.6, SLATE),
        ]
        for ri in range(1, len(t_mg_rows)):
            if ri != hi_row and ri % 2 == 0:
                st_sub_t.append(("BACKGROUND", (0, ri), (-1, ri), ROW_ALT))
        tbl.setStyle(TableStyle(st_sub_t))
    t_dom.setStyle(TableStyle([("TEXTCOLOR", (0, 7), (-1, 7), MUTED), ("FONTNAME", (0, 7), (-1, 7), "Helvetica-Oblique")]))

    dual_tbl = Table([[t_mg, Spacer(usable_w * 0.02, 1), t_dom]], colWidths=[w_left, usable_w * 0.02, w_right])
    dual_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    story.append(dual_tbl)
    story.append(Spacer(1, 4))

    # Figure 3
    img3 = Image(str(FIG_DIR / "fig3_absdg_vs_ddg_and_domainome.png"), width=usable_w, height=usable_w * (3.85 / 11.8))
    story.append(img3)
    story.append(Paragraph(
        "<b>Figure 3 | Absolute folding stability (MGnify Δ<i>G</i>) versus mutation-effect (ΔΔ<i>G</i>) and Domainome aPCA transfer.</b> "
        "<b>a,</b> Absolute Δ<i>G</i> test MAE across 3,282 unseen MGnify domains: sequence-order 1D-CNN (1.06 kcal/mol) improves over composition-only "
        "linear and SAN models (1.14, where SAN's Kraft gate rightly accepted 0 nonlinear composition pairs), while trailing foundation models. "
        "<b>b,</b> Taking finite differences Δ<i>G</i><sub>pred</sub>(mut) − Δ<i>G</i><sub>pred</sub>(WT) from the MGnify CNN degrades sharply on MegaScale single mutants "
        "(ρ = 0.314, 11.5% catastrophic errors) compared with direct 3D ΔΔ<i>G</i> self-abstraction (ρ = 0.625, 2.1%). "
        "<b>c,</b> On Domainome 1.0 human cellular abundance (138 unseen domains, 48 Pfam families, zero Domainome training labels), explicit "
        "<i>SAN Seq ASA</i> (ρ = 0.285) outperforms all MegaScale-trained sequence neural networks (0.243–0.250) but sits just below zero-parameter BLOSUM62 (0.299).",
        st_cap,
    ))

    story.append(Paragraph("4. Component Attribution and Preserved Negative Results", st_h2))
    story.append(Paragraph(
        "• <b>Where Adversarial Self-Abstraction demonstrably contributes:</b> (1) <i>3D geometry vs. sequence</i> delivers the largest single jump "
        "(H0 MAE 0.700 → H1 0.620 kcal/mol); (2) <i>autonomous SAN</i> reduces MAE further to 0.606 (all <i>r</i> 0.634 → 0.652) using 0 domain hints; "
        "(3) adding the <i>r</i><sub>BB</sub>-prioritized <i>BiophysicalStabilityAdviser</i> + cluster-disjoint Kraft gate yields <b>SAN PureBiophys ASA</b> "
        "(MAE 0.600, all <i>r</i> 0.661, 40 parameters—<b>5,700× smaller</b> than <i>f</i><sub>BB</sub>, whitening <b>60.1%</b> of <i>r</i><sub>BB</sub>); "
        "(4) physical heteroscedastic uncertainty calibration atop SAN delivers the best OOD NLL (1.65 bits) and error–uncertainty ranking (ρ = +0.282); "
        "and (5) on Domainome cross-assay transfer, compact explicit SAN abstractions resist overfitting better than neural MLPs (+0.035 Spearman ρ).",
        st_bullet,
    ))
    story.append(Paragraph(
        "• <b>Honest negative results preserved:</b> (1) Combining SAN with the 228k-parameter MLP (<i>SAN_ASA_Guided_NN</i>) improved buried-core MAE "
        "(0.764 → 0.749), pooled <i>r</i> (0.674 → 0.679), catastrophic tail (2.1% → 1.9%), and 3-fold CV ρ (0.629 → 0.634), but did <b>not</b> improve "
        "mean per-protein MAE over <i>f</i><sub>BB</sub> without ASA (0.592 vs. 0.587; CV 0.548 vs. 0.546); (2) adding MGnify finite-diff features gave "
        "only a marginal nudge (0.587 MAE, ρ = 0.661); (3) SAN accepted 0 composition interactions on MGnify absolute Δ<i>G</i>; (4) sequence-only "
        "MegaScale transfer to Domainome remained slightly below BLOSUM62 (0.285 vs. 0.299); and (5) all 28-feature models trail atomic-graph and "
        "billion-parameter foundation models (ThermoMPNN 0.529, SaProtdG 0.503, ESM3dG 0.489 kcal/mol) because coarse Cβ contact descriptors omit "
        "side-chain rotamer packing, explicit hydrogen-bond geometry, and evolutionary co-variation.",
        st_bullet,
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 4: OPEN BOUNDARIES, PRIMARY LITERATURE, VERBATIM PROMPTS & PROVENANCE
    # =========================================================================
    story.append(Paragraph("5. Open Scientific Boundaries and Remaining Uncertainties for Independent Review", st_h2))
    story.append(Paragraph(
        "1. <b>Representation ceiling vs. discovery ceiling.</b> Our residual critic <i>r</i><sub>BB</sub> extracts only 3.05% residual variance on "
        "the 28 scalar PDB descriptors after <i>SAN PureBiophys ASA</i>, yet ~0.61 kcal²/mol² of test variance remains relative to zero error (and "
        "~0.11 kcal/mol MAE remains relative to ESM3dG). This cleanly separates two distinct bottlenecks: SAN's permutation-equivariant discovery "
        "loop already extracts most of the nonlinear signal present in 28 coarse structural descriptors, whereas closing the remaining gap to "
        "ThermoMPNN/ESM3dG will require richer atomic-level or evolutionary candidate bases (e.g., side-chain rotamer clash energy, explicit H-bond "
        "satisfaction, or frozen PLM log-odds as declarative SAN primitives)—an open direction for future work.",
        st_bullet,
    ))
    story.append(Paragraph(
        "2. <b>Why neural heteroscedastic uncertainty failed OOD.</b> Both <i>f</i><sub>BB</sub> and <i>SAN_ASA_Guided_NN</i> trained with Gaussian NLL "
        "exhibited inverted OOD uncertainty ranking (ρ = −0.012 to −0.194, 95% over-coverage), whereas a 4-parameter physical variance law over "
        "[CN<sub>8Å</sub>, |Δ<i>V</i>|, pLDDT] generalized cleanly (ρ = +0.282, 91.6% coverage). Whether explicit SAN uncertainty laws should replace "
        "neural log-variance heads across general regression tasks warrants independent investigation.",
        st_bullet,
    ))
    story.append(Paragraph(
        "3. <b>Scope of Mission 1 complexity bounds.</b> Mission 1's exact vectorized all-pairs screen covers <i>d</i> ≤ 96 and exact conditioned "
        "2nd-moment 3-way parity covers <i>d</i> ≤ 80 (~271 ms at <i>d</i> = 64). Above <i>d</i> > 96, SAN falls back to a permutation-equivariant "
        "coordinate-ranking pool, where purely zero-marginal 3-way interactions with flat conditional variance can still evade bounded screening. "
        "We make no novelty or breakthrough claims and submit all code, seeds, splits, and JSON artifacts on branch <i>unified-self-abstractor-api</i> "
        "(leaving <i>main</i> unchanged) for independent audit.",
        st_bullet,
    ))

    story.append(Paragraph("6. Primary Literature and Credit to Prior Science", st_h2))
    refs = [
        "[1] Tsuboyama, K. et al. Mega-scale experimental analysis of protein folding stability in biology and design. <i>Nature</i> <b>620</b>, 434–444 (2023). [MegaScale cDNA proteolysis Δ<i>G</i>/ΔΔ<i>G</i> dataset and AlphaFold PDBs.]",
        "[2] Cho, T., Tsuboyama, K., Rocklin, G. J., Ovchinnikov, S. et al. MGnify Stability dataset and ESM3dG / SaProtdG benchmark predictions. Zenodo record 19411306 (2025/2026). [455,589 absolute-Δ<i>G</i> domains and matched fig1/2 & fig3 baseline predictions.]",
        "[3] Beltran, A., Jiang, X., Shen, Y. & Lehner, B. Site-saturation mutagenesis of 500 human protein domains (Domainome 1.0). <i>Nature</i> <b>637</b>, 885–894 (2025); Zenodo record 14356805. [Auxiliary human cellular abundance aPCA endpoint.]",
        "[4] Dieckhaus, H., Brocidiacono, M., Randolph, N. Z. & Kuhlman, B. Transfer learning to leverage larger datasets for improving prediction of protein stability changes (ThermoMPNN). <i>Proc. Natl. Acad. Sci. USA</i> <b>121</b>, e2314853121 (2024).",
        "[5] Widatalla, T., Rafailov, R. & Hie, B. Aligning protein generative models with experimental fitness via Direct Preference Optimization (ProteinDPO). <i>bioRxiv</i> (2024).",
        "[6] Henikoff, S. & Henikoff, J. G. Amino acid substitution matrices from protein blocks (BLOSUM62). <i>Proc. Natl. Acad. Sci. USA</i> <b>89</b>, 10915–10919 (1992).",
        "[7] Kyte, J. & Doolittle, R. F. A simple method for displaying the hydropathic character of a protein. <i>J. Mol. Biol.</i> <b>157</b>, 105–132 (1982); Zamyatnin, A. A. Protein volume in solution. <i>Prog. Biophys. Mol. Biol.</i> <b>24</b>, 107–123 (1972).",
        "[8] Rissanen, J. Modeling by shortest data description. <i>Automatica</i> <b>14</b>, 465–471 (1978); Grünwald, P. D. <i>The Minimum Description Length Principle</i> (MIT Press, 2007). [Two-Part MDL and Kraft inequality foundations.]",
    ]
    for rf in refs:
        story.append(Paragraph(rf, st_ref))

    story.append(Paragraph("Appendix: Verbatim Mission Prompt (Appended for Full Provenance)", st_h2))
    p_box = Table([[Paragraph(VERBATIM_PROMPT, st_prompt)]], colWidths=[usable_w])
    p_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(p_box)
    story.append(Spacer(1, 5))

    # Provenance Footer Box
    prov_txt = (
        f"<b>Reproducibility & Data Provenance:</b> Repo <i>jutaipal/self-abstracting-networks</i> · Branch <i>unified-self-abstractor-api</i> "
        f"(Mission 1 commit <i>92777f1</i>; <i>main</i> unchanged) · Device: {prov['device']} · Seed: {prov['seed']} · Total runtime: "
        f"{prov['total_wall_seconds']:.1f} s · Paid API cost: $0.00. "
        f"Scripts: <i>experiments/run_mission1_audit.py</i>, <i>experiments/run_mission2_protein_stability.py</i>, "
        f"<i>experiments/generate_mission2_figures.py</i>, <i>experiments/build_mission2_pdf_report.py</i>. "
        f"SHA-256 prefixes: megascale_train0={prov['megascale_train0_sha256']}, megascale_val0={prov['megascale_val0_sha256']}, "
        f"megascale_test0={prov['megascale_test0_sha256']}, fig3_pub={prov['fig3_published_sha256']}, "
        f"mgnify_splits={prov['mgnify_splits_sha256']}, domainome_t2={prov['domainome_t2_sha256']}."
    )
    prov_box = Table([[Paragraph(prov_txt, st_ref)]], colWidths=[usable_w])
    prov_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_TEAL),
        ("BOX", (0, 0), (-1, -1), 0.6, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(prov_box)

    doc.build(story)
    print(f"Built PDF report -> {PDF_OUT} ({PDF_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
