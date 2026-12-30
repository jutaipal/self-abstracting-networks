"""Build the airy 4-page Nature/Science-style Human Research Brief PDF (Mission 2 Only)."""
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
    orth = json.loads((RESULTS_DIR / "mission2_orthogonality_audit.json").read_text())
    a = m2["experiment_a_megascale_ddg"]
    prov = m2["provenance"]
    md = a["models"]
    cv_m = a["internal_3fold_cluster_cv"]["mean"]
    comps = orth["comparisons"]

    margin_x = 0.72 * inch
    usable_w = letter[0] - 2 * margin_x

    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=0.58 * inch,
        bottomMargin=0.52 * inch,
        title="Zero-Shot Protein Folding Stability with Adversarial Self-Abstraction",
        author="Antigravity Agent — Self-Abstracting Networks (unified-self-abstractor-api)",
    )

    base = getSampleStyleSheet()
    st_kicker = ParagraphStyle("kicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.8, textColor=TEAL, leading=10, spaceAfter=4)
    st_title = ParagraphStyle("title", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=18.6, textColor=INK, leading=22.2, spaceAfter=5)
    st_deck = ParagraphStyle("deck", parent=base["Normal"], fontName="Helvetica", fontSize=9.8, textColor=SLATE, leading=13.8, spaceAfter=10)

    st_kpi_num = ParagraphStyle("knum", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=15.0, textColor=TEAL, alignment=TA_CENTER, leading=18.0, spaceAfter=2)
    st_kpi_lbl = ParagraphStyle("klbl", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.2, textColor=INK, alignment=TA_CENTER, leading=10.5)
    st_kpi_sub = ParagraphStyle("ksub", parent=base["Normal"], fontName="Helvetica", fontSize=7.6, textColor=MUTED, alignment=TA_CENTER, leading=9.8)

    st_h2 = ParagraphStyle("h2", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=11.3, textColor=INK, leading=14.4, spaceBefore=8, spaceAfter=4.5)
    st_body = ParagraphStyle("body", parent=base["Normal"], fontName="Helvetica", fontSize=9.15, textColor=BODY, leading=13.2, alignment=TA_LEFT, spaceAfter=5.5)
    st_step = ParagraphStyle("step", parent=st_body, leftIndent=14, firstLineIndent=-14, spaceAfter=4.0)
    st_bullet = ParagraphStyle("bullet", parent=st_body, leftIndent=11, firstLineIndent=-8, spaceAfter=4.5)
    st_cap = ParagraphStyle("cap", parent=base["Normal"], fontName="Helvetica", fontSize=7.9, textColor=SLATE, leading=10.8, alignment=TA_LEFT, spaceBefore=4, spaceAfter=6)

    st_spec_hdr = ParagraphStyle("shdr", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.3, textColor=TEAL, leading=11.0, spaceAfter=3)
    st_spec_b = ParagraphStyle("sb", parent=base["Normal"], fontName="Helvetica", fontSize=8.05, textColor=BODY, leading=11.0, leftIndent=9, firstLineIndent=-7, spaceAfter=3.0)

    st_ref = ParagraphStyle("ref", parent=base["Normal"], fontName="Helvetica", fontSize=8.2, textColor=BODY, leading=11.3, leftIndent=10, firstLineIndent=-7, spaceAfter=3.5)
    st_prompt = ParagraphStyle("pr", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=7.6, textColor=SLATE, leading=10.2, spaceAfter=2.5)
    st_sig = ParagraphStyle("sig", parent=base["Normal"], fontName="Helvetica", fontSize=7.7, textColor=SLATE, leading=10.4)

    story = []

    # =========================================================================
    # PAGE 1 — CLEAN WHITE MASTHEAD, 3 KPI CARDS, PLAIN-ENGLISH IDEA & FIG 1
    # =========================================================================
    story.append(Paragraph("RESEARCH BRIEF  •  ZERO-SHOT PROTEIN STABILITY  •  SELF-ABSTRACTING NETWORKS", st_kicker))
    story.append(Paragraph("Can Self-Abstracting Physics Predict Folding Stability in Unseen Proteins?", st_title))
    story.append(Paragraph(
        "We tested whether Adversarial Self-Abstraction—distilling neural residuals into explicit thermodynamic equations—improves "
        "zero-shot ΔΔ<i>G</i> prediction on unseen MegaScale, MGnify, and Domainome proteins. Standalone, 40-parameter physics "
        "trails large structure-GNN and language-model predictors, yet adds measurable orthogonal tail-error and uncertainty value to all of them.",
        st_deck,
    ))

    # 3 Airy KPI Cards (100% Mission 2 protein biophysics!)
    kpi_tbl = Table(
        [[
            [Paragraph("0.600 kcal/mol", st_kpi_num), Paragraph("40-parameter physics law", st_kpi_lbl), Paragraph("60% of AI critic whitened (vs 0.489 ESM3dG)", st_kpi_sub)],
            [Paragraph("−24% tail errors", st_kpi_num), Paragraph("Orthogonal blend w/ ESM3dG", st_kpi_lbl), Paragraph("cat > 2 kcal/mol: 1.69% → 1.28% (LOCO)", st_kpi_sub)],
            [Paragraph("−0.10 bits/mut", st_kpi_num), Paragraph("Orthogonal uncertainty value", st_kpi_lbl), Paragraph("physical σ on ESM3dG (ρ = +0.26, 89% cov)", st_kpi_sub)],
        ]],
        colWidths=[usable_w / 3.0] * 3,
    )
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), KPI_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("LINEBEFORE", (1, 0), (2, 0), 0.6, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 7))

    story.append(Paragraph("The Idea, in Plain Terms", st_h2))
    story.append(Paragraph(
        "Predicting how a single amino-acid substitution alters a protein's folding free energy (ΔΔ<i>G</i>) in a previously "
        "unseen protein—without any experimental measurements from that protein—tests whether a model captures general physical "
        "principles rather than memorizing protein families. Using strictly homology-cleaned splits of Rocklin-lab MegaScale "
        "(298 proteins, 271,231 mutants, AlphaFold PDBs), our Adversarial Self-Abstractor runs in three steps:",
        st_body,
    ))
    story.append(Paragraph(
        "<b>1. Start with coarse 3D descriptors:</b> Fit an additive baseline (H1) over 28 AlphaFold geometric and amino-acid "
        "thermodynamic descriptors—contact numbers, side-chain half-sphere exposure (HSE-up), pLDDT rigidity, hydropathy, volume, "
        "charge, secondary structure, and BLOSUM62.",
        st_step,
    ))
    story.append(Paragraph(
        "<b>2. Ask a neural critic what additive physics misses:</b> Train a 3-seed neural ensemble (<i>r</i><sub>BB</sub>) strictly "
        "on H1's residuals, then let the critic prioritize physical interaction hypotheses alongside autonomous interaction screening.",
        st_step,
    ))
    story.append(Paragraph(
        "<b>3. Admit only laws that transfer across protein folds:</b> Keep a candidate interaction only if it passes an independent "
        "Minimum Description Length (Kraft) gate on held-out protein clusters—producing a 40-parameter thermodynamic law tested both "
        "standalone and combined with published predictors.",
        st_step,
    ))

    story.append(Spacer(1, 4))
    img1 = Image(str(FIG_DIR / "fig1_m1_and_megascale_ladder.png"), width=usable_w, height=usable_w * (3.55 / 10.2))
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | Zero-shot ΔΔ<i>G</i> whitening on unseen MegaScale proteins and orthogonal value on published predictors.</b> "
        "<b>a,</b> On 28 unseen MegaScale proteins (28,172 point mutants; ≤26.6% global sequence identity to training), per-protein MAE "
        "improves from sequence-only (0.700) to 3D linear physics (0.620) to 40-parameter SAN physics (<b>0.600 kcal/mol</b>), removing "
        "60% of the nonlinear residual in the AI critic (7.2% → 3.0%). Dashed lines honestly show standalone gaps to f_BB MLP (0.587), "
        "ThermoMPNN (0.529), and ESM3dG (0.489). "
        "<b>b,</b> In strict leave-one-cluster-out (LOCO) ensembles across all 17 test clusters, blending 40-parameter SAN physics trims "
        "catastrophic |e| > 2 kcal/mol errors by 17–24% on every published model, while transferring SAN's 4-parameter physical variance "
        "law cuts probabilistic NLL by 0.08–0.19 bits/mutant.",
        st_cap,
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 2 — BETTER OR WORSE? ORTHOGONAL VALUE, FIG 2, TABLE & SPECIALIST BOX
    # =========================================================================
    story.append(Paragraph("Better or Worse Than Existing Methods—and Where Orthogonal Signal Lives", st_h2))
    story.append(Paragraph(
        "<b>Standalone performance:</b> On the 28 unseen MegaScale proteins (Rocklin-lab fig3), 40-parameter <i>SAN PureBiophys ASA</i> "
        "(MAE = 0.600 kcal/mol, ρ = 0.625) beats published <b>ProteinDPO</b> in MAE and tail errors (0.693 kcal/mol; 17/28 proteins; "
        "2.1% vs. 8.1% cat>2), though ProteinDPO ranks better within proteins (ρ = 0.754). Standalone SAN performs <b>worse</b> than "
        "<b>ThermoMPNN</b> (0.529), <b>SaProtdG</b> (0.503), and <b>ESM3dG</b> (0.489) by 0.07–0.11 kcal/mol, and adding SAN to our "
        "228k-param MLP (0.592) did not beat the MLP alone (0.587).",
        st_body,
    ))
    story.append(Paragraph(
        "<b>Orthogonal predictive &amp; uncertainty value:</b> Crucially, 40-parameter SAN is <i>not</i> redundant with those large models. "
        "Controlling linearly for ESM3dG, SaProtdG, ThermoMPNN, or ProteinDPO, SAN retains positive residual correlation (<b>partial "
        "<i>r</i> = +0.20 to +0.31</b>). In strict leave-one-cluster-out blends, adding SAN cuts catastrophic errors (>2 kcal/mol) on "
        "all four published predictors (ESM3dG 1.69% → 1.28%; ThermoMPNN 1.60% → 1.33%). Even more strikingly, pairing SAN's 4-parameter "
        "physical variance law ([CN<sub>8Å</sub>, |Δ<i>V</i>|, pLDDT]) with unmodified point predictions cuts NLL by <b>0.08–0.19 "
        "bits/mutant</b> across all four models (error–σ ρ = +0.26 to +0.35), while neural log-variance heads inverted OOD (−0.01 to −0.19).",
        st_body,
    ))

    img2 = Image(str(FIG_DIR / "fig2_biophysical_laws_and_calibration.png"), width=usable_w * 0.89, height=(usable_w * 0.89) * (3.60 / 10.2))
    img2.hAlign = "CENTER"
    story.append(img2)
    story.append(Paragraph(
        "<b>Figure 2 | Six discovered thermodynamic laws and out-of-distribution uncertainty reliability.</b> "
        "<b>a,</b> Nonlinear terms admitted by cluster-disjoint Kraft MDL inside <i>SAN PureBiophys ASA</i> (40 parameters total—5,700× "
        "smaller than the MLP), led by buried polarity desolvation, rigid-core fragility (HSE-up × pLDDT), and 3D Coulomb repulsion, "
        "whitening 60.1% of <i>r</i><sub>BB</sub>. "
        "<b>b,</b> Reliability curve on 28,172 unseen mutants: the 4-parameter physical variance law tracks observed RMSE linearly "
        "(1.65 bits, ρ = +0.28), whereas neural Gaussian-NLL ensembles overfit training proteins and fail to rank OOD errors.",
        st_cap,
    ))

    # Compact comparison + catastrophic resistance + orthogonality table!
    cat_s = json.loads((RESULTS_DIR / "mission2_catastrophic_and_visionary.json").read_text())
    cb = cat_s["catastrophic_resistance_audit"]["standalone"]
    vis = cat_s["visionary_creativity_experiment"]["Arm1_SAN_Visionary_Declarative"]

    t_rows = [["Model (28 unseen MegaScale proteins, N = 28,172)", "MAE", "Prot ρ", "CatRes", "DetAUC", "+SAN CatRes", "+SAN ΔNLL"]]
    specs = [
        ("H1_Linear_3D", "3D additive PDB descriptors (H1, 29p)", None),
        ("SAN_PureBiophys_ASA", "SAN PureBiophys ASA (40p, r_BB + Kraft)", None),
        ("VIS_ARM1", "SAN + Visionary Creativity (43p, +3 laws)", None),
        ("f_BB_NoASA", "Neural MLP baseline without ASA (228k p)", None),
        ("Published_ProteinDPO", "ProteinDPO (published, fig3)", "ProteinDPO"),
        ("Published_ThermoMPNN", "ThermoMPNN (published 3D-GNN, fig3)", "ThermoMPNN"),
        ("Published_SaProtdG", "SaProtdG (published 650M PLM, fig3)", "SaProtdG"),
        ("Published_ESM3dG", "ESM3dG (published 1.4B PLM, fig3)", "ESM3dG"),
    ]
    loco_cb = cat_s["catastrophic_resistance_audit"]["loco_blends_with_san40"]
    for k, lbl, okey in specs:
        if k == "VIS_ARM1":
            t_rows.append([
                lbl, f"{vis['per_protein_mae']:.3f}", f"{vis['per_protein_rho']:.3f}",
                f"{100*vis['cat_resistance_2kcal']:.2f}%", f"{vis['cat_detection_auroc']:.2f}", "—", "—",
            ])
        elif okey is None:
            r = md[k]
            c_r = cb[k]
            t_rows.append([
                lbl, f"{r['per_protein_mae_mean']:.3f}", f"{r['per_protein_rho_mean']:.3f}",
                f"{100*c_r['cat_resistance_2kcal']:.2f}%", f"{c_r['cat_detection_auroc']:.2f}", "—", "—",
            ])
        else:
            r = md[k]
            c_r = cb[k]
            oc = comps[okey]
            lc = loco_cb[f"{okey}+SAN40"]
            t_rows.append([
                lbl, f"{r['per_protein_mae_mean']:.3f}", f"{r['per_protein_rho_mean']:.3f}",
                f"{100*c_r['cat_resistance_2kcal']:.2f}%", f"{c_r['cat_detection_auroc']:.2f}",
                f"{100*lc['cat_resistance_2kcal']:.2f}%",
                f"{oc['san_physical_uncertainty_on_pub']['delta_nll_bits']:+.2f}b",
            ])
    t_main = Table(t_rows, colWidths=[usable_w * 0.40, usable_w * 0.08, usable_w * 0.09, usable_w * 0.10, usable_w * 0.10, usable_w * 0.13, usable_w * 0.10])
    t_main.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.6),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.0),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor("#E5E7EB")),
        ("LINEBELOW", (0, 4), (-1, 4), 0.8, RULE),
        ("BACKGROUND", (0, 2), (-1, 3), HI_ROW),
        ("FONTNAME", (0, 3), (-1, 3), "Helvetica-Bold"),
    ]))
    story.append(t_main)
    story.append(Spacer(1, 5))

    spec_box = Table(
        [[Paragraph("FOR SPECIALISTS — LEAKAGE AUDIT, LOCO ORTHOGONALITY & 3-FOLD CLUSTER CV", st_spec_hdr)],
         [Paragraph(
             "• <b>Zero-leakage splits:</b> Upstream MegaScale CV shares 4 <i>WT_cluster</i>s (<i>164, HEEH, HHH, hall</i>) between train and test. "
             "We locked the test set to the exact 28 proteins (17 clusters, 28,172 mutants) in Rocklin-lab fig3, excluded all 75 proteins in "
             "those clusters, and removed 3 more clusters (<i>15, 47, 135</i>) >30% global pairwise identity—giving verified max train/val-to-test "
             "identity of <b>26.6%</b> and cluster-disjoint validation (16 screen vs. 8 confirm clusters inside <i>SANSession</i>).",
             st_spec_b,
         )],
         [Paragraph(
             f"• <b>Catastrophic resistance, overfit detector &amp; 3-fold CV:</b> 40p SAN surpasses 650M SaProtdG in CatRes (97.86% vs. 97.30%), "
             f"passes 3D context-shuffling (+30.8% MAE jump), and lifts ESM3dG+SAN40 to <b>98.72%</b> CatRes (DetAUC 0.77). "
             f"Our finished overfit detector honestly flags 3 symmetry/prior gaps in 40p SAN (WT self-bias 0.38, antisym −1.47, 90% StabInv), "
             f"84% tail suppression in ProteinDPO, and a +0.11–+0.12 de novo gap in ESM3dG/SaProtdG vs. clean ~1.7M ThermoMPNN (0 flags, StdRat 0.95). "
             f"3-fold CV (200 prots): SAN beats H1 on 3/3 folds ({cv_m['H1_Linear_3D_protMAE']:.3f} → {cv_m['SAN_PureBiophys_ASA_protMAE']:.3f}).",
             st_spec_b,
         )]],
        colWidths=[usable_w],
    )
    spec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SPEC_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3.2, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (0, 0), 5.5),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 5.5),
        ("TOPPADDING", (0, 1), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -2), 1),
    ]))
    story.append(spec_box)

    story.append(PageBreak())

    # =========================================================================
    # PAGE 3 — ABSOLUTE ΔG VS ΔΔG, DOMAINOME, FIG 3 & VERDICT TABLE (MISSION 2)
    # =========================================================================
    story.append(Paragraph("Global Folding Stability vs. Single Mutations—and Unseen Human Domains", st_h2))
    story.append(Paragraph(
        "Predicting a protein's absolute folding stability (Δ<i>G</i>) across diverse sequences is often assumed to yield mutation "
        "effects (ΔΔ<i>G</i>) by subtraction. Testing that directly on Rocklin-lab <b>MGnify Stability</b> (451,221 training domains; "
        "3,282 unseen test domains) shows they behave as distinct regimes: a compact 1D dilated CNN predicts absolute Δ<i>G</i> "
        "well (MAE = 1.06 kcal/mol, <i>r</i> = 0.57—edging published IFUM at 1.14 kcal/mol, while trailing BioEMU 0.97 and ESM3dG "
        "0.60), yet taking finite differences Δ<i>G</i><sub>pred</sub>(mut) − Δ<i>G</i><sub>pred</sub>(WT) on MegaScale single "
        "mutants degrades to ρ = 0.31 with 11.5% catastrophic errors (>2 kcal/mol)—worse than predicting the constant training mean.",
        st_body,
    ))
    story.append(Paragraph(
        "To probe cross-assay transfer with zero target-dataset training labels, we also evaluated MegaScale sequence-only models "
        "zero-shot on Lehner-lab <b>Domainome 1.0</b> human cellular abundance (aPCA across 138 unseen domains in 48 Pfam families; "
        "174,752 missense variants; ≤29.7% identity to MegaScale). Without 3D structures, explicit <b>SAN sequence physics</b> "
        "(ρ = 0.285) resisted cross-assay overfitting better than neural networks trained on the same split (0.243–0.250)—yet "
        "zero-parameter <b>BLOSUM62</b> (ρ = 0.299) still stayed slightly ahead.",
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

    story.append(Paragraph("Component Attribution: What Contributed—and What Didn't", st_h2))
    story.append(Paragraph(
        "Evaluating each protein-stability component separately separates genuine biophysical gains from honest null results:",
        st_body,
    ))

    st_tbl_cell = ParagraphStyle("tcell", parent=base["Normal"], fontName="Helvetica", fontSize=7.8, textColor=BODY, leading=10.3)
    st_tbl_bold = ParagraphStyle("tbold", parent=st_tbl_cell, fontName="Helvetica-Bold")
    st_tbl_hdr = ParagraphStyle("thdr", parent=st_tbl_cell, fontName="Helvetica-Bold", textColor=colors.white)

    v_raw = [
        ("SAN PureBiophys ASA<br/>(40-param explicit 3D law)", "Clean win", GREEN,
         "Improved H1 across 28 unseen proteins (0.620 → 0.600 kcal/mol) &amp; 3/3 CV folds (0.588 → 0.568); CatRes 97.86%; whitened 60.1% of r_BB."),
        ("Visionary creativity<br/>(san.visionary on stall)", "Modest win / safe", GREEN,
         "Declarative VisionaryAdviser + AdviceDeviation broke stall (+3 laws: MAE 0.600→0.598, ρ 0.625→0.629, CatRes 97.91%); continuous oblique jump safely rejected by Kraft Destructor (−14.3b)."),
        ("Orthogonal uncertainty &amp; CatRes<br/>(4p physical σ on published)", "Strong win", GREEN,
         "Cut NLL by 0.08–0.19 bits/mut &amp; raised catastrophic-detection AUROC to 0.75–0.78 on ESM3dG, SaProtdG, ThermoMPNN &amp; ProteinDPO; LOCO blend lifted ESM3dG CatRes to 98.72%."),
        ("SAN physics + 228k MLP<br/>(SAN_ASA_Guided_NN)", "Mixed / parity", colors.HexColor("#B45309"),
         "Highest standalone CatRes (98.10%, core 96.2%), but did not beat f_BB MLP on mean MAE (0.592 vs 0.587) and inverted DetAUC (0.35)."),
        ("Absolute ΔG → ΔΔG transfer<br/>(MGnify 1D-CNN finite-diff)", "Negative result", colors.HexColor("#B91C1C"),
         "Good absolute ΔG (1.06 kcal/mol) failed on single-mutant ΔΔG (0.851 MAE, CatRes 88.5%); SAN found 0 global composition pairs."),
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
        "Honest scientific tools should clearly mark where they stop working. Our zero-shot experiments across MegaScale, "
        "MGnify Stability, and Domainome 1.0 highlight three clear biophysical and modeling boundaries:",
        st_body,
    ))
    story.append(Paragraph(
        "• <b>Representation ceiling vs. discovery ceiling:</b> After SAN discovers 6 nonlinear interactions, our GPU critic "
        "<i>r</i><sub>BB</sub> extracts only 3.05% remaining signal from the 28 coarse PDB descriptors—yet a 0.07–0.11 kcal/mol "
        "standalone gap remains to ThermoMPNN (0.529), SaProtdG (0.503), and ESM3dG (0.489). That gap lives in atomic rotamer "
        "packing, explicit hydrogen-bond geometry, and evolutionary co-variation absent from coarse Cβ contact counts. Exposing "
        "atomic packing energies or frozen language-model log-odds as declarative SAN primitives is the clearest next test.",
        st_bullet,
    ))
    story.append(Paragraph(
        "• <b>Why explicit physical uncertainty generalized where neural variance failed:</b> On 28 unseen proteins, neural "
        "Gaussian-NLL ensembles overfit training noise and ranked errors backwards (ρ = −0.01 to −0.19), whereas a 4-parameter "
        "physical variance law over [CN<sub>8Å</sub>, |Δ<i>V</i>|, pLDDT] generalized cleanly both to SAN and to all four "
        "published predictors (ρ = +0.26 to +0.35, cutting NLL by 0.08–0.19 bits/mut). Extending self-abstraction explicitly "
        "to heteroscedastic uncertainty laws is a promising, lightweight complement to black-box foundation models.",
        st_bullet,
    ))
    story.append(Paragraph(
        "• <b>Bringing 3D structure to Domainome abundance transfer:</b> Without AlphaFold coordinates on Domainome 1.0, sequence-only "
        "transfer from MegaScale stayed just below BLOSUM62 (0.285 vs. 0.299). Evaluating 3D <i>SAN PureBiophys ASA</i> on "
        "AlphaFoldDB structures for the 138 Domainome domains will test whether the discovered burial-desolvation and rigidity "
        "laws transfer directly from in-vitro proteolysis (MegaScale) to cellular protein abundance (aPCA). We make no novelty "
        "or breakthrough claims and submit all results for independent evaluation.",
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
            "1. <i>\"MISSION 2 — Apply adversarial self-abstraction to protein stability: Determine whether adversarial self-abstraction "
            "improves zero-shot prediction of individual amino-acid substitution effects (ΔΔG) on protein folding stability using "
            "MegaScale, MGnify Stability, and Domainome as an auxiliary endpoint... Establish leakage-resistant protein and family "
            "splits, compare against strong published predictors, preserve negative results, and make no novelty or breakthrough claims.\"</i>",
            st_prompt,
        )],
         [Paragraph(
             "2. <i>\"can you rewrite in this style please, add style guidance to SAN, consider target audience. 2 reports, for agents "
             "and another for humans, in the style of the attached (it is directed to protein biophysicists, others should be directed "
             "towards other fields, but retain access to general scientific reader, like Nature or Science style)\"</i>",
             st_prompt,
         )],
         [Paragraph(
             "3. <i>\"can you remove the description of the bug fix from the report, and report only mission 2. also add brief comparison "
             "to existing methods, does the method work better or worse, and does it have orthogonal predictive value\"</i>",
             st_prompt,
         )],
         [Paragraph(
             "4. <i>\"can you add resistance to catastrophic error in the evals, I thought this was standard. is it not on agents.md "
             "then, can you try the visionary creativity option, does it improve your model?\"</i>",
             st_prompt,
         )],
         [Paragraph(
             "5. <i>\"and can we add to evals estimate of overfitting / memorisation, for example variant effect suppression, sign "
             "inversion? ... OK, finish the work on overfit detector, use it and make new PDF report that includes all we have done "
             "since the original was made.\"</i>",
             st_prompt,
         )]],
        colWidths=[usable_w],
    )
    prompt_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PROMPT_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (0, 0), 5),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 4),
        ("TOPPADDING", (0, 1), (-1, -1), 1),
    ]))
    story.append(prompt_box)
    story.append(Spacer(1, 7))
    story.append(HRFlowable(width="100%", thickness=0.6, color=RULE, spaceAfter=6))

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
        f"Domainome 1.0: {prov['domainome_t2_sha256']}  •  <b>Commit:</b> e97a011+",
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
    print(f"Built Mission-2-only 4-page Human Report -> {PDF_OUT} ({PDF_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
