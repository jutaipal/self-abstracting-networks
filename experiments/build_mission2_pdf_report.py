"""Build the airy 4-page Nature/Science-style Human Research Brief PDF (REPORT_STYLE_GUIDE.md)."""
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
PDF_OUT = REPO_ROOT / "SAN_Protein_Stability_Report.pdf"

# Exact clean Nature/Science palette matching Protein_DMS_Self_Abstraction_Report.pdf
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
    m2 = json.loads((RESULTS_DIR / "mission2_protein_stability_results.json").read_text())
    a = m2["experiment_a_megascale_ddg"]
    b = m2["experiment_b_mgnify_abs_dg"]
    c = m2["experiment_c_domainome_apca"]
    prov = m2["provenance"]
    md = a["models"]
    cv_m = a["internal_3fold_cluster_cv"]["mean"]

    margin_x = 0.72 * inch
    usable_w = letter[0] - 2 * margin_x

    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=0.58 * inch,
        bottomMargin=0.52 * inch,
        title="Testing Whether Self-Abstracting Physics Transfers to Unseen Proteins",
        author="Antigravity Agent — Self-Abstracting Networks (unified-self-abstractor-api)",
    )

    base = getSampleStyleSheet()
    st_kicker = ParagraphStyle("kicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.8, textColor=TEAL, leading=10, spaceAfter=4)
    st_title = ParagraphStyle("title", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=18.8, textColor=INK, leading=22.5, spaceAfter=5)
    st_deck = ParagraphStyle("deck", parent=base["Normal"], fontName="Helvetica", fontSize=9.8, textColor=SLATE, leading=13.8, spaceAfter=10)

    st_kpi_num = ParagraphStyle("knum", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=15.0, textColor=TEAL, alignment=TA_CENTER, leading=18.0, spaceAfter=2)
    st_kpi_lbl = ParagraphStyle("klbl", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.2, textColor=INK, alignment=TA_CENTER, leading=10.5)
    st_kpi_sub = ParagraphStyle("ksub", parent=base["Normal"], fontName="Helvetica", fontSize=7.6, textColor=MUTED, alignment=TA_CENTER, leading=9.8)

    st_h2 = ParagraphStyle("h2", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=11.4, textColor=INK, leading=14.5, spaceBefore=8, spaceAfter=4.5)
    st_body = ParagraphStyle("body", parent=base["Normal"], fontName="Helvetica", fontSize=9.15, textColor=BODY, leading=13.2, alignment=TA_LEFT, spaceAfter=5.5)
    st_step = ParagraphStyle("step", parent=st_body, leftIndent=14, firstLineIndent=-14, spaceAfter=4.0)
    st_bullet = ParagraphStyle("bullet", parent=st_body, leftIndent=11, firstLineIndent=-8, spaceAfter=4.5)
    st_cap = ParagraphStyle("cap", parent=base["Normal"], fontName="Helvetica", fontSize=7.9, textColor=SLATE, leading=10.8, alignment=TA_LEFT, spaceBefore=4, spaceAfter=6)

    st_spec_hdr = ParagraphStyle("shdr", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.3, textColor=TEAL, leading=11.0, spaceAfter=3)
    st_spec_b = ParagraphStyle("sb", parent=base["Normal"], fontName="Helvetica", fontSize=8.1, textColor=BODY, leading=11.1, leftIndent=9, firstLineIndent=-7, spaceAfter=3.0)

    st_ref = ParagraphStyle("ref", parent=base["Normal"], fontName="Helvetica", fontSize=8.2, textColor=BODY, leading=11.3, leftIndent=10, firstLineIndent=-7, spaceAfter=3.5)
    st_prompt = ParagraphStyle("pr", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=7.6, textColor=SLATE, leading=10.2, spaceAfter=2.5)
    st_sig = ParagraphStyle("sig", parent=base["Normal"], fontName="Helvetica", fontSize=7.7, textColor=SLATE, leading=10.4)

    story = []

    # =========================================================================
    # PAGE 1 — CLEAN WHITE MASTHEAD, 3 KPI CARDS, PLAIN-ENGLISH IDEA & FIG 1
    # =========================================================================
    story.append(Paragraph("RESEARCH BRIEF  •  ZERO-SHOT PROTEIN STABILITY  •  SELF-ABSTRACTING NETWORKS", st_kicker))
    story.append(Paragraph("Testing Whether Self-Abstracting Physics Transfers to Unseen Proteins", st_title))
    story.append(Paragraph(
        "After eliminating a column-order blind spot in Self-Abstracting Networks, we pitted a 40-parameter thermodynamic "
        "law against deep neural nets and foundation models on unseen MegaScale, MGnify, and Domainome proteins—preserving "
        "both what worked and where coarse 3D physics stops.",
        st_deck,
    ))

    # 3 Airy KPI Cards (exact style of attached example!)
    kpi_tbl = Table(
        [[
            [Paragraph("0.600 kcal/mol", st_kpi_num), Paragraph("40-parameter physics law", st_kpi_lbl), Paragraph("on 28 unseen MegaScale proteins", st_kpi_sub)],
            [Paragraph("60% whitened", st_kpi_num), Paragraph("Signal emptied from AI critic", st_kpi_lbl), Paragraph("down from 7.2% to 3.1% residual R²", st_kpi_sub)],
            [Paragraph("1.65 bits/mut", st_kpi_num), Paragraph("Best OOD uncertainty", st_kpi_lbl), Paragraph("error–σ ρ = +0.28 vs −0.01 MLP", st_kpi_sub)],
        ]],
        colWidths=[usable_w / 3.0] * 3,
    )
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), KPI_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("LINEBEFORE", (1, 0), (2, 0), 0.6, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 7))

    story.append(Paragraph("The Idea, in Plain Terms", st_h2))
    story.append(Paragraph(
        "Predicting how a single amino-acid substitution changes a protein's folding free energy (ΔΔ<i>G</i>) in a brand-new "
        "protein—with zero experimental measurements from that protein—is a demanding test of biophysical generalization. "
        "Before touching real proteins, an independent review uncovered a serious flaw in our discovery engine: rotating "
        "identical input columns dropped synthetic test <i>R</i>² from 0.989 to 0.387. We repaired that first, then ran "
        "Adversarial Self-Abstraction in three steps:",
        st_body,
    ))
    story.append(Paragraph(
        "<b>1. Make discovery blind to column order:</b> Replace index-truncated interaction screens with exact all-pairs "
        "and 3-way 2nd-moment parity screening, plus strict validation isolation—eliminating permutation drift completely "
        "(0.000000 across 5 permutations; 0/20 null false positives).",
        st_step,
    ))
    story.append(Paragraph(
        "<b>2. Ask a neural critic what simple 3D physics misses:</b> Start from 28 additive AlphaFold geometry and "
        "biophysical descriptors (H1), train an ensemble neural critic (<i>r</i><sub>BB</sub>) strictly on its mistakes, "
        "and let the critic prioritize physical interaction hypotheses.",
        st_step,
    ))
    story.append(Paragraph(
        "<b>3. Keep only laws that generalize to unseen folds:</b> Admit a candidate interaction only if it clears an "
        "independent Minimum Description Length (Kraft) gate evaluated on held-out protein clusters—producing a 40-parameter "
        "explicit equation tested head-to-head against matched neural nets and published predictors.",
        st_step,
    ))

    story.append(Spacer(1, 4))
    img1 = Image(str(FIG_DIR / "fig1_m1_and_megascale_ladder.png"), width=usable_w, height=usable_w * (3.55 / 10.2))
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | Zero-shot protein stability whitening and column-order repair.</b> "
        "<b>a,</b> On 28 completely unseen MegaScale proteins (28,172 point mutants; ≤26.6% global sequence identity to training), "
        "per-protein MAE drops from sequence-only (0.700) to 3D additive physics (0.620) to a 40-parameter explicit law discovered "
        "by SAN (<b>0.600 kcal/mol</b>), removing 60% of the nonlinear residual detectable by the AI critic (7.2% → 3.1%). Dashed "
        "lines honestly mark a 228k-param MLP (0.587), ThermoMPNN (0.529), and ESM3dG (0.489). "
        "<b>b,</b> Mission 1 algorithmic repair: rotating columns previously collapsed SAN (0.989 → 0.387); after repair, test "
        "<i>R</i>² holds at 0.989 across 5 permutations (max drift = 0.000000) and 0.988 at <i>d</i> = 64 distractor dimensions.",
        st_cap,
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 2 — INSIDE 28 UNSEEN PROTEINS, FIG 2, COMPACT TABLE & SPECIALISTS BOX
    # =========================================================================
    story.append(Paragraph("Inside 28 Unseen Proteins: Compact Physics, Sharp Uncertainty, Honest Ceiling", st_h2))
    story.append(Paragraph(
        "On unseen folds from the Rocklin-lab MegaScale benchmark (Tsuboyama et al., 2023), additive 3D descriptors already "
        "capture burial and secondary structure (MAE = 0.620 kcal/mol), yet our neural critic <i>r</i><sub>BB</sub> still "
        "found 7.2% extractable nonlinear variance in their mistakes. Guided by <i>r</i><sub>BB</sub> and verified on "
        "cluster-disjoint validation folds, SAN accepted <b>six explicit thermodynamic interactions</b>—led by buried polarity "
        "desolvation (ΔPolarity × CN<sub>8Å</sub>), rigid-core fragility (HSE-up × pLDDT), and 3D Coulomb repulsion.",
        st_body,
    ))
    story.append(Paragraph(
        "The biggest surprise came from <b>out-of-distribution uncertainty</b>. A 4-parameter physical variance law over "
        "burial, volume change, and pLDDT tracked empirical error linearly across all ten deciles on unseen proteins "
        "(1.65 bits/mutant, error–σ ρ = +0.28). By contrast, both 228k-parameter neural ensembles trained with Gaussian NLL "
        "overfit training-protein noise and failed to rank OOD errors (ρ = −0.01 and −0.19). Yet adding SAN's equation "
        "to the MLP did <i>not</i> beat the MLP's mean MAE (0.592 vs. 0.587), and all 28-feature models still trail "
        "atomic-graph and language-model predictors by 0.06–0.11 kcal/mol.",
        st_body,
    ))

    img2 = Image(str(FIG_DIR / "fig2_biophysical_laws_and_calibration.png"), width=usable_w, height=usable_w * (3.60 / 10.2))
    story.append(img2)
    story.append(Paragraph(
        "<b>Figure 2 | Discovered thermodynamic terms and out-of-distribution uncertainty calibration.</b> "
        "<b>a,</b> The 6 nonlinear terms accepted by cluster-disjoint Kraft MDL inside <i>SAN PureBiophys ASA</i> (40 scalar "
        "parameters total—5,700× smaller than the neural MLP), whitening 60.1% of the nonlinear signal in <i>r</i><sub>BB</sub>. "
        "<b>b,</b> Reliability curve on 28,172 unseen mutants: a 4-parameter physical uncertainty law tracks empirical RMSE cleanly "
        "(NLL = 1.65 bits, ρ = +0.28), whereas neural log-variance ensembles invert on unseen proteins (1.77–1.78 bits).",
        st_cap,
    ))

    # Compact, airy 8-row human table (full 13-model scoreboard lives in Agent Report!)
    t_rows = [["Model on 28 unseen MegaScale proteins (28,172 mutants)", "Params", "Prot MAE", "Prot ρ", "NLL (bits)", "Unc ρ"]]
    pick = [
        ("H0_SeqOnly_Linear", "Sequence-only additive physics (H0)", "19", False),
        ("H1_Linear_3D", "3D additive PDB descriptors (H1)", "29", True),
        ("SAN_PureBiophys_ASA", "SAN PureBiophys ASA (r_BB + Kraft MDL)", "40", True),
        ("f_BB_NoASA", "Neural MLP baseline without ASA (f_BB)", "228k", True),
        ("SAN_ASA_Guided_NN", "Same neural MLP guided by SAN physics", "241k", True),
        ("Published_ProteinDPO", "ProteinDPO (published baseline, fig3)", "—", False),
        ("Published_ThermoMPNN", "ThermoMPNN (published 3D-GNN, fig3)", "—", False),
        ("Published_ESM3dG", "ESM3dG (published 1.4B PLM, fig3)", "—", False),
    ]
    for k, lbl, p_str, show_u in pick:
        r = md[k]
        t_rows.append([
            lbl, p_str,
            f"{r['per_protein_mae_mean']:.3f}",
            f"{r['per_protein_rho_mean']:.3f}",
            f"{r['nll_bits']:.2f}",
            f"{r['unc_error_spearman']:+.2f}" if show_u else "—",
        ])
    t_main = Table(t_rows, colWidths=[usable_w * 0.48, usable_w * 0.10, usable_w * 0.11, usable_w * 0.10, usable_w * 0.11, usable_w * 0.10])
    t_st = [
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.0),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor("#E5E7EB")),
        ("LINEBELOW", (0, 5), (-1, 5), 0.8, RULE),
        ("BACKGROUND", (0, 3), (-1, 3), HI_ROW),
        ("FONTNAME", (0, 3), (-1, 3), "Helvetica-Bold"),
    ]
    t_main.setStyle(TableStyle(t_st))
    story.append(t_main)
    story.append(Spacer(1, 7))

    # Soft blue-tinted FOR SPECIALISTS box (exact style of attached example!)
    spec_box = Table(
        [[Paragraph("FOR SPECIALISTS — LEAKAGE AUDIT, CLUSTER-DISJOINT KRAFT GATE & 3-FOLD CV", st_spec_hdr)],
         [Paragraph(
             "• <b>Strict zero-leakage split:</b> Upstream MegaScale CV splits share 4 <i>WT_cluster</i>s between train and test "
             "(<i>164, HEEH, HHH, hall</i>). We anchored the untouched test set to the exact 28 proteins (17 clusters, 28,172 mutants) "
             "in Rocklin-lab fig3, excluded all 75 proteins in those clusters, and ran global pairwise alignment to exclude 3 more "
             "clusters (<i>15, 47, 135</i>) exceeding 30% identity. Verified max global sequence identity across all 200 train+val "
             "proteins vs. the 28 test proteins is <b>26.6%</b>; <i>SANSession</i> further split validation by cluster (16 screen vs. 8 confirm).",
             st_spec_b,
         )],
         [Paragraph(
             f"• <b>Replication across 3-fold cluster-disjoint CV (200 non-test proteins):</b> Exact same hierarchy holds on 3/3 folds—"
             f"H1 linear ({cv_m['H1_Linear_3D_protMAE']:.3f} MAE, ρ={cv_m['H1_Linear_3D_protRho']:.3f}) → SAN PureBiophys "
             f"({cv_m['SAN_PureBiophys_ASA_protMAE']:.3f}, ρ={cv_m['SAN_PureBiophys_ASA_protRho']:.3f}), while f_BB MLP "
             f"({cv_m['f_BB_NoASA_protMAE']:.3f}) and SAN-guided MLP ({cv_m['SAN_ASA_Guided_NN_protMAE']:.3f}) remain tied on MAE "
             f"(full 13-model scoreboard, strata, and timings in <i>SAN_Protein_Stability_Agent_Report.md</i>).",
             st_spec_b,
         )]],
        colWidths=[usable_w],
    )
    spec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SPEC_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3.2, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (0, 0), 6),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 6),
        ("TOPPADDING", (0, 1), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -2), 1),
    ]))
    story.append(spec_box)

    story.append(PageBreak())

    # =========================================================================
    # PAGE 3 — ABSOLUTE ΔG VS ΔΔG, DOMAINOME, FIG 3 & VERDICT TABLE
    # =========================================================================
    story.append(Paragraph("Global Folding Stability vs. Single Mutations—and Unseen Human Domains", st_h2))
    story.append(Paragraph(
        "A common intuition is that predicting a protein's absolute folding stability (Δ<i>G</i>) across hundreds of thousands "
        "of sequences should automatically yield accurate mutation effects (ΔΔ<i>G</i>) by subtraction. Testing that directly "
        "on Rocklin-lab <b>MGnify Stability</b> (451,221 training domains; 3,282 unseen test domains) proves otherwise: a compact "
        "1D dilated CNN predicts absolute Δ<i>G</i> reasonably well (MAE = 1.06 kcal/mol, <i>r</i> = 0.57—edging published IFUM "
        "at 1.14 kcal/mol, though trailing ESM3dG at 0.60), yet taking finite differences Δ<i>G</i><sub>pred</sub>(mut) − "
        "Δ<i>G</i><sub>pred</sub>(WT) on MegaScale single mutants collapses to ρ = 0.31 with 11.5% catastrophic errors (>2 kcal/mol)—"
        "worse than predicting the constant training mean.",
        st_body,
    ))
    story.append(Paragraph(
        "To test cross-assay transfer without using any target-dataset labels, we also evaluated MegaScale sequence-only models "
        "zero-shot on Lehner-lab <b>Domainome 1.0</b> human cellular abundance (aPCA across 138 unseen domains in 48 Pfam families; "
        "174,752 missense variants; ≤29.7% identity to MegaScale). Without 3D structures, explicit <b>SAN sequence physics</b> "
        "(ρ = 0.285) resisted overfitting better than neural networks trained on the same split (0.243–0.250)—yet zero-parameter "
        "<b>BLOSUM62</b> (ρ = 0.299) still stayed slightly ahead.",
        st_body,
    ))

    img3 = Image(str(FIG_DIR / "fig3_absdg_vs_ddg_and_domainome.png"), width=usable_w, height=usable_w * (3.50 / 10.2))
    story.append(img3)
    story.append(Paragraph(
        "<b>Figure 3 | Absolute Δ<i>G</i> versus mutational ΔΔ<i>G</i> and cross-assay transfer to unseen human domains.</b> "
        "<b>a,</b> Global foldability (MGnify 1D-CNN on 3,282 unseen domains, ρ = 0.59) does not translate into local mutation "
        "effects via finite differences on MegaScale (ρ = 0.31, 11.5% catastrophic errors vs. 2.1% for direct 3D SAN physics). "
        "<b>b,</b> Zero-shot transfer to Domainome 1.0 cellular abundance (138 unseen human domains, 48 Pfams, sequence-only): "
        "compact SAN abstractions (ρ = 0.285) beat every learned MegaScale neural baseline (0.243–0.250), while highlighting "
        "that 3D burial coordinates are needed to surpass the zero-parameter BLOSUM62 evolutionary ceiling (0.299).",
        st_cap,
    ))

    story.append(Paragraph("Testing Each Component: What Worked—and What Didn't", st_h2))
    story.append(Paragraph(
        "Separating genuine algorithmic gains from honest null results across both missions clarifies where SAN helps today:",
        st_body,
    ))

    st_tbl_cell = ParagraphStyle("tcell", parent=base["Normal"], fontName="Helvetica", fontSize=7.8, textColor=BODY, leading=10.3)
    st_tbl_bold = ParagraphStyle("tbold", parent=st_tbl_cell, fontName="Helvetica-Bold")
    st_tbl_hdr = ParagraphStyle("thdr", parent=st_tbl_cell, fontName="Helvetica-Bold", textColor=colors.white)

    v_raw = [
        ("Permutation-equivariant SAN<br/>(Mission 1 algorithm fix)", "Major fix", GREEN,
         "Eliminated column-order collapse (0.387 → 0.989; max drift 0.000000 across 5 perms, d=64 tail recovery, 0/20 null FWER)."),
        ("SAN PureBiophys ASA<br/>(40-param explicit 3D law)", "Clean win", GREEN,
         "Improved H1 across 28 unseen proteins (0.620 → 0.600 kcal/mol) &amp; 3/3 CV folds (0.588 → 0.568); whitened 60.1% of r_BB."),
        ("Physical variance calibration<br/>([CN_8Å, |ΔV|, pLDDT])", "Strong win", GREEN,
         "Best OOD NLL (1.65 bits) and error–σ ranking (ρ = +0.28), while neural log-variance heads inverted on unseen proteins (−0.01 to −0.19)."),
        ("SAN physics + 228k MLP<br/>(SAN_ASA_Guided_NN)", "Mixed / parity", colors.HexColor("#B45309"),
         "Trimmed buried-core MAE (0.764 → 0.749) and catastrophic tail (2.1% → 1.9%), but did not beat f_BB MLP on mean MAE (0.592 vs 0.587)."),
        ("Absolute ΔG → ΔΔG transfer<br/>(MGnify 1D-CNN finite-diff)", "Negative result", colors.HexColor("#B91C1C"),
         "Good absolute ΔG (1.06 kcal/mol) failed on single-mutant ΔΔG (0.851 MAE, 11.5% cat>2); SAN found 0 global composition pairs."),
        ("Seq-only Domainome transfer<br/>(138 unseen human domains)", "Honest boundary", colors.HexColor("#B91C1C"),
         "Explicit SAN (ρ = 0.285) beat MegaScale neural nets (0.243–0.250), but trailed zero-parameter BLOSUM62 (0.299) without 3D PDBs."),
    ]
    v_rows = [[Paragraph("Component / Hypothesis Tested", st_tbl_hdr), Paragraph("Verdict", st_tbl_hdr), Paragraph("What Happened on Real Data", st_tbl_hdr)]]
    for c1, c2, col2, c3 in v_raw:
        st_v = ParagraphStyle("tv", parent=st_tbl_bold, textColor=col2)
        v_rows.append([Paragraph(c1, st_tbl_cell), Paragraph(c2, st_v), Paragraph(c3, st_tbl_cell)])
    v_tbl = Table(v_rows, colWidths=[usable_w * 0.29, usable_w * 0.16, usable_w * 0.55])
    v_st = [
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 1), (-1, -1), 0.45, colors.HexColor("#E5E7EB")),
    ]
    for ri in range(2, len(v_rows), 2):
        v_st.append(("BACKGROUND", (0, ri), (-1, ri), ROW_ALT))
    v_tbl.setStyle(TableStyle(v_st))
    story.append(v_tbl)

    story.append(PageBreak())

    # =========================================================================
    # PAGE 4 — OPEN BOUNDARIES, PRIOR SCIENCE, PROMPTS & CLEAN SIGNATURE FOOTER
    # =========================================================================
    story.append(Paragraph("Open Boundaries & What Comes Next", st_h2))
    story.append(Paragraph(
        "Honest scientific tools should clearly mark where they stop working. Our experiments across synthetic stress tests, "
        "unseen MegaScale folds, MGnify Stability, and Domainome 1.0 highlight three concrete boundaries:",
        st_body,
    ))
    story.append(Paragraph(
        "• <b>Representation ceiling vs. discovery ceiling:</b> After SAN discovers 6 nonlinear interactions, our GPU critic "
        "<i>r</i><sub>BB</sub> extracts only 3.05% remaining signal from the 28 coarse PDB descriptors—yet a 0.06–0.11 kcal/mol "
        "gap remains to ThermoMPNN (0.529), SaProtdG (0.503), and ESM3dG (0.489). That gap lives in atomic rotamer packing, "
        "explicit hydrogen-bond geometry, and evolutionary co-variation absent from coarse Cβ contact counts. Feeding atomic "
        "energy terms or frozen language-model log-odds as declarative SAN primitives is the clearest next test.",
        st_bullet,
    ))
    story.append(Paragraph(
        "• <b>Simple physical uncertainty laws beat neural variance heads OOD:</b> Across 28 unseen proteins, neural Gaussian-NLL "
        "ensembles overfit training noise and ranked errors backwards (ρ = −0.01 to −0.19), whereas a 4-parameter physical "
        "variance law tracked real error cleanly (ρ = +0.28, 91.6% coverage at 90% nominal). Whether explicit SAN uncertainty "
        "abstraction improves OOD calibration across other scientific domains deserves independent study.",
        st_bullet,
    ))
    story.append(Paragraph(
        "• <b>Bounded compute in very high dimensions:</b> Mission 1's exact vectorized all-pairs screen covers <i>d</i> ≤ 96 "
        "and exact 3-way parity covers <i>d</i> ≤ 80 (~271 ms at <i>d</i> = 64). Above <i>d</i> > 96, SAN falls back to an "
        "equivariant coordinate pool where zero-marginal 3-way interactions with flat conditional variance can still evade "
        "bounded search. We make no novelty or breakthrough claims and submit all artifacts for independent audit.",
        st_bullet,
    ))

    story.append(Paragraph("Credit to Prior Science (Collegial Attribution)", st_h2))
    story.append(Paragraph(
        "Our zero-shot biophysical descriptors rest on classical protein thermodynamics, and every benchmark comparison relies "
        "directly on published experimental datasets and baseline predictions from prior groups:",
        st_body,
    ))
    story.append(Paragraph(
        "• <b>Protein stability datasets & benchmarks:</b> Tsuboyama et al. (MegaScale folding stability, <i>Nature</i> 2023); "
        "Cho, Tsuboyama, Rocklin, Ovchinnikov et al. (MGnify Stability & ESM3dG / SaProtdG benchmarks, Zenodo 19411306, 2025/2026); "
        "Beltran, Jiang, Shen & Lehner (Domainome 1.0 aPCA, <i>Nature</i> 2025, Zenodo 14356805); Dieckhaus et al. (ThermoMPNN, "
        "<i>PNAS</i> 2024); Widatalla et al. (ProteinDPO, <i>bioRxiv</i> 2024).",
        st_ref,
    ))
    story.append(Paragraph(
        "• <b>Biophysical scales & compression theory:</b> Henikoff & Henikoff (BLOSUM62, <i>PNAS</i> 1992); Kyte & Doolittle "
        "(hydropathy, <i>JMB</i> 1982); Zamyatnin (side-chain volume, 1972); Rissanen (Minimum Description Length, <i>Automatica</i> "
        "1978); Grünwald (<i>The MDL Principle</i>, MIT Press, 2007).",
        st_ref,
    ))

    story.append(Paragraph("Relevant User Prompts", st_h2))
    prompt_box = Table(
        [[Paragraph(
            "1. <i>\"MISSION 1 — Correct the general algorithm: The independent review reproduced all 35 synthetic benchmark scores "
            "but exposed a serious dependence on arbitrary feature ordering. Rotating identical input columns reduced mean test R² "
            "from 0.989 to 0.387... The objective is permutation-equivariant discovery under bounded computational resources. Also "
            "address validation isolation, expenditure accounting and rollback defects.\"</i>",
            st_prompt,
        )],
         [Paragraph(
             "2. <i>\"MISSION 2 — Apply adversarial self-abstraction to protein stability: Determine whether adversarial self-abstraction "
             "improves zero-shot prediction of individual amino-acid substitution effects (ΔΔG) on protein folding stability using "
             "MegaScale, MGnify Stability, and Domainome as an auxiliary endpoint... Establish leakage-resistant protein and family "
             "splits, compare against strong published predictors, preserve negative results, and make no novelty or breakthrough claims.\"</i>",
             st_prompt,
         )],
         [Paragraph(
             "3. <i>\"can you rewrite in this style please, add style guidance to SAN, consider target audience. 2 reports, for agents "
             "and another for humans, in the style of the attached (it is directed to protein biophysicists, others should be directed "
             "towards other fields, but retain access to general scientific reader, like Nature or Science style)\"</i>",
             st_prompt,
         )]],
        colWidths=[usable_w],
    )
    prompt_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PROMPT_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (0, 0), 6),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 5),
        ("TOPPADDING", (0, 1), (-1, -1), 1),
    ]))
    story.append(prompt_box)
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.6, color=RULE, spaceAfter=6))

    # Clean 2-column Signature & Data Provenance Footer (exact style of attached example!)
    sig_left = Paragraph(
        "<b>Signed:</b> Antigravity Agent (Google DeepMind) — Self-Abstracting Networks<br/>"
        "<b>Repo / Branch:</b> jutaipal/self-abstracting-networks · unified-self-abstractor-api<br/>"
        "<b>Agent Companion Dossier:</b> <i>SAN_Protein_Stability_Agent_Report.md</i><br/>"
        f"<b>Date:</b> 2026-12-30  •  <b>Hardware:</b> {prov['device']} (seed={prov['seed']}, $0.00)",
        st_sig,
    )
    sig_right = Paragraph(
        "<b>Data Provenance (SHA-256 prefixes):</b><br/>"
        f"MegaScale: {prov['megascale_train0_sha256']} / {prov['megascale_test0_sha256']}<br/>"
        f"MGnify &amp; fig3: {prov['mgnify_splits_sha256']} / {prov['fig3_published_sha256']}<br/>"
        f"Domainome 1.0: {prov['domainome_t2_sha256']}  •  <b>Commits:</b> 92777f1, e97a011",
        st_sig,
    )
    sig_tbl = Table([[sig_left, sig_right]], colWidths=[usable_w * 0.58, usable_w * 0.42])
    sig_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (0, 0), 10),
        ("RIGHTPADDING", (1, 0), (1, 0), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(sig_tbl)

    doc.build(story)
    print(f"Built airy 4-page Nature-style Human Report -> {PDF_OUT} ({PDF_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
