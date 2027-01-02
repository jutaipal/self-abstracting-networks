"""Build strictly 4-page House-Style Nature/Science Research Brief: `Self_Abstracting_Biomed_V11_Report.pdf`.

Follows `REPORT_STYLE_GUIDE.md` dual-audience standard:
  - Generous 0.72 in margins, airy 9.0pt/12.6pt body typography, clean white masthead
  - 3-column KPI hero strip on Page 1 + plain-English 1-2-3 mechanism steps
  - Nature-style lowercase a/b figures, minimalist horizontal-rule tables (<=8 rows)
  - Tinted left-accent 'FOR SPECIALISTS' callout box + color-coded 'Component Attribution' table
  - 'Open Boundaries & Future Directions', 'Credit to Prior Science', 'Relevant User Prompts',
    and 2-column Signature + SHA-256 Data Provenance footer (paired with SAN_Biomed_V11_Agent_Report.md).
"""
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

_THIS_DIR = Path(__file__).resolve().parent
_RES_PATH = _THIS_DIR / "results" / "biomed_v11_results.json"
_FIG1 = _THIS_DIR / "figures" / "fig1_ebi_goa_and_4scale.png"
_FIG2 = _THIS_DIR / "figures" / "fig2_qm9_134k_scaling_uncertainty.png"
_FIG3 = _THIS_DIR / "figures" / "fig3_admet_pcba_orthogonal_value.png"
_PDF_OUT = _THIS_DIR / "Self_Abstracting_Biomed_V11_Report.pdf"

TEAL = colors.HexColor("#0F766E")
NAVY = colors.HexColor("#1E293B")
CHARCOAL = colors.HexColor("#0F172A")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F4F7FA")
RULE = colors.HexColor("#DCE3EA")
SPEC_BG = colors.HexColor("#EFF7F7")
AMBER = colors.HexColor("#B45309")
CRIMSON = colors.HexColor("#B91C1C")
TINT_ROW = colors.HexColor("#F0FDFA")


def _styles():
    b = getSampleStyleSheet()["Normal"]
    return {
        "kicker": ParagraphStyle("kicker", parent=b, fontName="Helvetica-Bold", fontSize=7.8, leading=10.0, textColor=TEAL, spaceAfter=4),
        "title": ParagraphStyle("title", parent=b, fontName="Helvetica-Bold", fontSize=18.0, leading=21.0, textColor=CHARCOAL, spaceAfter=6),
        "lead": ParagraphStyle("lead", parent=b, fontName="Helvetica", fontSize=9.6, leading=13.4, textColor=MUTED, spaceAfter=8),
        "kpi_num": ParagraphStyle("kpi_num", parent=b, fontName="Helvetica-Bold", fontSize=15.4, leading=17.8, textColor=TEAL, alignment=TA_CENTER),
        "kpi_sub": ParagraphStyle("kpi_sub", parent=b, fontName="Helvetica-Bold", fontSize=8.3, leading=10.4, textColor=CHARCOAL, alignment=TA_CENTER),
        "kpi_note": ParagraphStyle("kpi_note", parent=b, fontName="Helvetica", fontSize=7.3, leading=9.5, textColor=MUTED, alignment=TA_CENTER),
        "h1": ParagraphStyle("h1", parent=b, fontName="Helvetica-Bold", fontSize=11.3, leading=14.0, textColor=CHARCOAL, spaceBefore=6, spaceAfter=4),
        "body": ParagraphStyle("body", parent=b, fontName="Helvetica", fontSize=8.95, leading=12.5, textColor=SLATE, alignment=TA_LEFT, spaceAfter=4.5),
        "step": ParagraphStyle("step", parent=b, fontName="Helvetica", fontSize=8.85, leading=12.3, textColor=SLATE, leftIndent=12, firstLineIndent=-12, spaceAfter=3.1),
        "bullet": ParagraphStyle("bullet", parent=b, fontName="Helvetica", fontSize=8.65, leading=12.0, textColor=SLATE, leftIndent=10, firstLineIndent=-7, spaceAfter=3.3),
        "cap": ParagraphStyle("cap", parent=b, fontName="Helvetica", fontSize=7.85, leading=10.5, textColor=MUTED, alignment=TA_LEFT, spaceBefore=3.5, spaceAfter=5),
        "th": ParagraphStyle("th", parent=b, fontName="Helvetica-Bold", fontSize=7.75, leading=9.7, textColor=colors.white, alignment=TA_CENTER),
        "thl": ParagraphStyle("thl", parent=b, fontName="Helvetica-Bold", fontSize=7.75, leading=9.7, textColor=colors.white, alignment=TA_LEFT),
        "td": ParagraphStyle("td", parent=b, fontName="Helvetica", fontSize=7.75, leading=9.9, textColor=CHARCOAL, alignment=TA_CENTER),
        "tdl": ParagraphStyle("tdl", parent=b, fontName="Helvetica", fontSize=7.75, leading=9.9, textColor=CHARCOAL, alignment=TA_LEFT),
        "tdlb": ParagraphStyle("tdlb", parent=b, fontName="Helvetica-Bold", fontSize=7.75, leading=9.9, textColor=CHARCOAL, alignment=TA_LEFT),
        "tdb": ParagraphStyle("tdb", parent=b, fontName="Helvetica-Bold", fontSize=7.75, leading=9.9, textColor=CHARCOAL, alignment=TA_CENTER),
        "v_win": ParagraphStyle("v_win", parent=b, fontName="Helvetica-Bold", fontSize=7.75, leading=9.9, textColor=TEAL, alignment=TA_LEFT),
        "v_mix": ParagraphStyle("v_mix", parent=b, fontName="Helvetica-Bold", fontSize=7.75, leading=9.9, textColor=AMBER, alignment=TA_LEFT),
        "v_neg": ParagraphStyle("v_neg", parent=b, fontName="Helvetica-Bold", fontSize=7.75, leading=9.9, textColor=CRIMSON, alignment=TA_LEFT),
        "spec_hdr": ParagraphStyle("spec_hdr", parent=b, fontName="Helvetica-Bold", fontSize=7.85, leading=10.1, textColor=TEAL, spaceAfter=2.5),
        "spec_b": ParagraphStyle("spec_b", parent=b, fontName="Helvetica", fontSize=7.8, leading=10.4, textColor=SLATE, leftIndent=8, firstLineIndent=-6, spaceAfter=2.2),
        "cite": ParagraphStyle("cite", parent=b, fontName="Helvetica", fontSize=7.95, leading=10.8, textColor=SLATE, leftIndent=9, firstLineIndent=-6, spaceAfter=2.5),
        "prompt": ParagraphStyle("prompt", parent=b, fontName="Helvetica-Oblique", fontSize=7.55, leading=10.1, textColor=MUTED, spaceAfter=2.1),
        "foot": ParagraphStyle("foot", parent=b, fontName="Helvetica", fontSize=7.35, leading=9.7, textColor=MUTED),
    }


def _clean_table(rows, col_widths, highlight_rows=()):
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, NAVY),
        ("LINEBELOW", (0, 1), (-1, -1), 0.45, colors.HexColor("#E2E8F0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.4),
    ]
    for ri in highlight_rows:
        cmds.append(("BACKGROUND", (0, ri), (-1, ri), TINT_ROW))
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle(cmds))
    return tbl


def build_pdf() -> None:
    data = json.loads(_RES_PATH.read_text())
    st = _styles()
    doc = SimpleDocTemplate(
        str(_PDF_OUT),
        pagesize=letter,
        leftMargin=0.72 * inch,
        rightMargin=0.72 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.54 * inch,
    )
    W = letter[0] - 1.44 * inch
    story = []

    e1 = data["exp1_full_ebi_goa_4scale"]
    e2 = data["exp2_qm9_134k_admet_reg_uncertainty"]
    e3 = data["exp3_tdc_admet_motifs_pcba"]
    audit = data["global_null_fd_audit"]
    cs_ebi = e1["task1a_full_ebi_goa_dti"]["inductive_cold_start_protein"]["summary"]
    qm_full = e2["part2a_qm9_134k_scaling_uncertainty"]["scales"]["N_FULL"]["summary"]
    qma_full = e2["part2a_qm9_alpha_134k"]["scales"]["N_FULL"]["summary"]
    u_gap = e2["part2a_qm9_134k_scaling_uncertainty"]["uncertainty_transfer"]
    u_alp = e2["part2a_qm9_alpha_134k"]["uncertainty_transfer"]
    pcba = e3["part3c_pcba_hts"]["assays"]

    # ==========================================================================
    # PAGE 1: Masthead, 3-Column KPI Strip, The Idea in Plain Terms, Figure 1
    # ==========================================================================
    story.append(Paragraph("RESEARCH BRIEF  •  BIOMEDICAL SELF-ABSTRACTION  •  43+ DATASETS ACROSS 6 SCALES", st["kicker"]))
    story.append(Paragraph("Do Self-Abstracting Graph Laws Scale to 134k Quantum Molecules, Full Human Ontologies, and Clinical ADMET?", st["title"]))
    story.append(Paragraph(
        "Integrating 15 new published biomedical datasets (43+ cumulative across six biological scales)—including the full EBI Human Gene Ontology, 133,885 QM9 DFT molecules, all 12 official TDC clinical ADMET panels, and the 437,929-compound PubChem BioAssay library—reveals a sharp empirical picture. Full ontology overlap shatters our prior cold-start proteomics wall (0.600 → 0.912 AUROC), compact 4–6 parameter physical variance laws calibrate OOD uncertainty where neural variance heads fail, and blending SAN with 2048-bit Morgan fingerprints adds orthogonal predictive lift on 11 of 12 clinical and HTS screens—at 0/34 shuffled-label false discoveries.",
        st["lead"],
    ))

    kpi = Table([[
        [Paragraph(f"0.912 AUROC", st["kpi_num"]),
         Paragraph("Cold-start unseen proteins", st["kpi_sub"]),
         Paragraph(f"0.600 (1-row GO) → {cs_ebi['Full_EBI_GOA_All3_Crystal']['auroc_mean']:.3f} EBI GOA", st["kpi_note"])],
        [Paragraph(f"R<super>2</super> = {qma_full['BiomedLangV11_Hybrid']['r2_mean']:.3f}", st["kpi_num"]),
         Paragraph("134k QM9 scaling &amp; physical σ", st["kpi_sub"]),
         Paragraph("QM9 gap 0.931 · DetAUC 0.89–0.91", st["kpi_note"])],
        [Paragraph(f"0 / {audit['n_regimes_audited']} Null FD", st["kpi_num"]),
         Paragraph("Zero false discoveries", st["kpi_sub"]),
         Paragraph("Orthogonal blend wins 11/12 ADMET+PCBA", st["kpi_note"])],
    ]], colWidths=[W / 3.0] * 3)
    kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.7, RULE),
        ("LINEBEFORE", (1, 0), (1, 0), 0.7, RULE),
        ("LINEBEFORE", (2, 0), (2, 0), 0.7, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(kpi)
    story.append(Spacer(1, 5))

    story.append(Paragraph("The Idea, in Plain Terms", st["h1"]))
    story.append(Paragraph(
        "Rather than treating quantum physics, medicinal chemistry, clinical pharmacology, and human protein networks as separate black boxes, we evaluate one leakage-cleaned Self-Abstracting Graph Language across 15 new real-world datasets (all evaluated on unseen Bemis–Murcko scaffolds or zero-edge cold-start proteins and drugs):",
        st["body"],
    ))
    story.append(Paragraph("<b>1. Replace sparse ontology summaries with complete biological graphs:</b> Join DrugBank targets directly to the unmodified EBI Human Gene Ontology (99.4% exact UniProt match, 5,977 shared functional terms across Molecular Function, Biological Process, and Cellular Component) and compose 4-scale clinical drug–target–ontology–disease paths.", st["step"]))
    story.append(Paragraph("<b>2. Discover compact laws for both predictions and uncertainty:</b> Pair 12-term symbolic graph laws (including localized 2-hop chemical-alert motifs computed strictly from bond graphs) with a 4–6 parameter physical variance law σ<sub>phys</sub>(x) selected by Minimum Description Length, then test whether σ<sub>phys</sub> transfers onto unmodified MPNN and Morgan-fingerprint baselines.", st["step"]))
    story.append(Paragraph("<b>3. Measure orthogonal value head-to-head against strong domain baselines:</b> Benchmark every molecular task against 2048-bit Morgan ECFP4 and matched 12-channel sparse MPNNs, fitting a single confirm-set blend weight to test whether symbolic-neural graph laws capture structure that fingerprints miss—while auditing 0% false discoveries on shuffled labels.", st["step"]))

    story.append(Spacer(1, 2))
    story.append(Image(str(_FIG1), width=W, height=W * (3.25 / 10.8)))
    story.append(Paragraph(
        "<b>Figure 1 | Shattering the cold-start proteomics wall with official EBI Human GOA and lifting 4-scale polypharmacy.</b> "
        "<b>a,</b> Replacing BioSNAP's single-row-per-GO GF-Miner with full EBI Human GOA (2,310/2,324 UniProt match; 5,977 shared GO terms) jumps cold-start unseen-protein drug targeting from 0.500 (single-scale) and 0.600 (1-row GO) to <b>0.899</b> (Molecular Function alone) and <b>0.912 AUROC</b> (all three GO branches, pure 5-term symbolic crystal, 0% FD), while lifting transductive DTI to <b>0.932</b>. "
        "<b>b,</b> Adding full EBI GOA and CTD diseases to DrugBank DDI × DTI lifts transductive polypharmacy to <b>0.940</b> and cold-start unseen-drug polypharmacy from 0.738 to <b>0.751 AUROC</b> (0.760 AUPRC, 0% FD).",
        st["cap"],
    ))

    # ==========================================================================
    # PAGE 2: 134k QM9 Scaling + Physical Uncertainty + Figure 2 + Table + For Specialists
    # ==========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Scaling to 133,885 Quantum Molecules and Explicit Physical Uncertainty", st["h1"]))
    story.append(Paragraph(
        "Across four orders of magnitude of training data on <b>QM9</b> (N = 500 → 106,211; zero 3D geometries; evaluated on a locked 26,700-molecule unseen-scaffold vault), SAN Hybrid scales smoothly to <b>R² = 0.931</b> on HOMO–LUMO gap (CatRes = 99.86%, vs. 0.922 MPNN and 0.800 ECFP4) and <b>R² = 0.987</b> on isotropic polarizability α (MAE = 0.570 vs. 0.901 MPNN—cutting neural MAE by 36.8%—and 3.338 ECFP4; pure 12-term symbolic crystal alone hits R² = 0.944).",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Why compact physical uncertainty beats neural variance heads OOD:</b> Fitting a 4–6 parameter log-variance law σ<sub>phys</sub> over elementary graph topology (polarity, formal charge, halogen count, ring fusion, eccentricity) cuts test Gaussian NLL on QM9 gap (−0.066 bits/mol, <b>DetAUC = 0.892</b>), QM9 α (−0.141 bits/mol, <b>DetAUC = 0.908</b>), acute in-vivo toxicity TDC LD50 (−0.098 bits/mol), and human plasma protein binding PPBR (−0.208 bits/mol, error–σ <b>ρ = +0.495</b>). Crucially, the exact same σ<sub>phys</sub> law transfers orthogonally onto <i>unmodified</i> Pure MPNN (−0.056 / −0.142 bits/mol on QM9) and Morgan ECFP4 (−0.085 / −0.156 bits/mol on LD50 / PPBR), whereas a standard Neural LogVar MLP catastrophically degrades OOD on QM9 (+0.373 / +0.220 bits/mol).",
        st["body"],
    ))

    story.append(Image(str(_FIG2), width=W, height=W * (3.30 / 10.8)))
    story.append(Paragraph(
        "<b>Figure 2 | Four-order-of-magnitude QM9 quantum scaling and out-of-distribution physical uncertainty transfer.</b> "
        "<b>a,</b> On 133,885 QM9 molecules (26,700 unseen-scaffold test), SAN Hybrid beats Morgan ECFP4 at every large scale and surpasses Pure MPNN at N=8k (+0.121 R² under scaffold shift), 32k (0.907 vs. 0.894), and 106k (<b>0.931</b> vs. 0.922; QM9 α reaches <b>0.987</b>). "
        "<b>b,</b> Compact 4–6 parameter σ<sub>phys</sub> improves Gaussian NLL on SAN and transfers directly onto unmodified MPNN (QM9) and ECFP4 (LD50, PPBR), whereas Neural LogVar MLP over-inflates OOD variance on QM9 (+0.37 / +0.22 bits/mol).",
        st["cap"],
    ))

    t_rows = [[
        Paragraph("Benchmark (Scale / N / Metric)", st["thl"]),
        Paragraph("ECFP4-2048", st["th"]),
        Paragraph("Pure MPNN", st["th"]),
        Paragraph("SAN Hybrid", st["th"]),
        Paragraph("Orthog. Blend", st["th"]),
        Paragraph("Null FD", st["th"]),
    ], [
        Paragraph("QM9 HOMO–LUMO gap (133,885 mols, R²)", st["tdlb"]),
        Paragraph("0.7998", st["td"]), Paragraph("0.9216", st["td"]), Paragraph("0.9305", st["tdb"]), Paragraph("0.9313", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ], [
        Paragraph("QM9 polarizability α (133,885 mols, R²)", st["tdlb"]),
        Paragraph("0.6478", st["td"]), Paragraph("0.9716", st["td"]), Paragraph("0.9868", st["tdb"]), Paragraph("0.9868", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ], [
        Paragraph("TDC LD50 acute in-vivo toxicity (n=7,385, R²)", st["tdl"]),
        Paragraph("0.3316", st["td"]), Paragraph("0.2661", st["td"]), Paragraph("0.3060", st["td"]), Paragraph("0.3599", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ], [
        Paragraph("TDC Caco-2 permeability (n=910, R²)", st["tdl"]),
        Paragraph("0.6007", st["td"]), Paragraph("0.6055", st["td"]), Paragraph("0.5783", st["td"]), Paragraph("0.6288", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ], [
        Paragraph("TDC hERG cardiac block (n=655, AUROC)", st["tdl"]),
        Paragraph("0.7877", st["td"]), Paragraph("0.8060", st["td"]), Paragraph("0.8109 Crys", st["tdb"]), Paragraph("0.8209", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ], [
        Paragraph("ClinTox trial toxicity (n=1,477, AUROC)", st["tdlb"]),
        Paragraph("0.8267", st["td"]), Paragraph("0.8844", st["td"]), Paragraph("0.8343", st["td"]), Paragraph("0.9199", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ], [
        Paragraph("PCBA-588342 / PCBA-652104 (54k/63k, AUROC)", st["tdlb"]),
        Paragraph("0.879 / 0.751", st["td"]), Paragraph("0.839 / 0.770", st["td"]), Paragraph("0.886 / 0.789", st["tdb"]), Paragraph("0.906 / 0.805", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ]]
    story.append(_clean_table(t_rows, [2.42*inch, 0.88*inch, 0.85*inch, 0.90*inch, 0.92*inch, W - 5.97*inch], highlight_rows=(1, 2, 6, 7)))
    story.append(Spacer(1, 5))

    spec_box = Table([[
        [Paragraph("FOR SPECIALISTS — PURE GRAPH LOCAL MOTIFS, ZERO-LEAKAGE BLENDING & CALIBRATED UNCERTAINTY", st["spec_hdr"]),
         Paragraph("• <b>Zero precomputed tabular descriptors or SMARTS:</b> All 48 localized chemical-alert primitives (polyaromatic fused junctions, hetero–hetero bonds, nitro-like, aryl/alkyl halides, basic-lipophilic 2-hop hERG pharmacophores) are computed strictly on GPU from sparse bond tensors (A, W, X12, X16). On TDC Ames (7,278 mols), SAN independently rediscovered fused polyaromatics and hetero–hetero bonds, lifting Crystal AUROC +0.0123 and halving seed SD (0.034 → 0.019).", st["spec_b"]),
         Paragraph("• <b>Strictly confirm-fitted orthogonal blend &amp; physical variance:</b> Both the 1-scalar logit/linear blend weight combining SAN with 2048-bit Morgan ECFP4 and the 1-scalar scale calibration of σ<sub>phys</sub> are fitted strictly on scaffold-disjoint val_confirm—zero test labels ever enter model selection, calibration, or blending. All 34 shuffled-label null audits returned 0.0% false discoveries.", st["spec_b"])]
    ]], colWidths=[W])
    spec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SPEC_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, TEAL),
        ("TOPPADDING", (0, 0), (-1, -1), 5.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(spec_box)

    # ==========================================================================
    # PAGE 3: Clinical ADMET, 438k PCBA HTS, Orthogonal Value + Figure 3 + Component Attribution
    # ==========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Clinical ADMET, 438k-Library PCBA HTS, and Orthogonal Value Over ECFP4", st["h1"]))
    story.append(Paragraph(
        "<b>Where fingerprints lead alone—and why combining them with SAN wins almost everywhere:</b> Across the 8 official TDC clinical binary ADMET endpoints and 4 PubChem BioAssay (PCBA) HTS panels (68,181 molecules, 1.77M atoms, 3.82M bonds sampled uniformly from the 437,929-compound deck; 54k–63k measured per assay), 2048-bit Morgan ECFP4 is a formidable standalone baseline on substructure-driven tasks (CYP3A4 0.878, DILI 0.887, P-gp 0.934, MUV-548 0.946). Standalone SAN beats both ECFP4 and MPNN on TDC hERG (0.811 vs. 0.788), PCBA-588342 (<b>0.886</b>, AUPRC 0.523 vs. 0.468 ECFP4), and PCBA-652104 (<b>0.789</b> vs. 0.751). More strikingly, confirm-fitted <b>Orthogonal Blend (ECFP4 + SAN)</b> outperforms <i>both</i> models on <b>11 of 12</b> clinical ADMET and PCBA assays—lifting ClinTox by <b>+0.093 AUROC</b> (0.827 → <b>0.920</b>, AUPRC 0.459 → 0.607), PCBA-652104 by <b>+0.054</b>, hERG by +0.033, PCBA-588342 by +0.027 (AUPRC 0.468 → <b>0.572</b>), CYP2C9/2D6 by +0.021/+0.022, and cutting probabilistic NLL and Brier score simultaneously.",
        st["body"],
    ))

    story.append(Image(str(_FIG3), width=W, height=W * (3.35 / 10.8)))
    story.append(Paragraph(
        "<b>Figure 3 | Orthogonal predictive value over 2048-bit Morgan ECFP4 across clinical ADMET &amp; PCBA HTS, plus honest ablation audit.</b> "
        "<b>a,</b> Blending SAN v11 Hybrid with Morgan ECFP4 via a single confirm-set scalar lifts unseen-scaffold AUROC over both models on 11/12 assays (all 7 major TDC ADMET tasks, ClinTox +0.093, and all 4 54k–63k PCBA HTS assays +0.012 to +0.054; 0% FD). "
        "<b>b,</b> Distilling a 16-term in-vitro dialect from 44.8k CYP+Ames rows lifts P-gp (+0.019) and hERG (+0.007) warm-start crystals, but causes honest negative transfer on small-N DILI (−0.060); pure-graph LOCAL_MOTIF lifts Ames Crystal (+0.012).",
        st["cap"],
    ))

    story.append(Paragraph("Component Attribution: What Worked—and Honest Boundaries", st["h1"]))
    story.append(Paragraph("Locked ablations across all 4 experiments separate genuine scientific gains from clear negative boundaries:", st["body"]))

    attr_rows = [[
        Paragraph("Component / Hypothesis Tested", st["thl"]),
        Paragraph("Verdict", st["thl"]),
        Paragraph("Observed Evidence on Locked Out-of-Sample Splits", st["thl"]),
    ], [
        Paragraph("Official Full EBI Human GOA<br/>(goa_human.gaf, 5,977 shared GO)", st["tdl"]),
        Paragraph("Major win", st["v_win"]),
        Paragraph("Shattered Wall 2: cold-start unseen-protein DTI 0.600 (1-row GO) → 0.912 Crystal (+0.312); 4-scale cold-start DDI → 0.751.", st["tdl"]),
    ], [
        Paragraph("4–6 param physical variance law<br/>vs. Const σ &amp; Neural LogVar MLP", st["tdl"]),
        Paragraph("Strong win", st["v_win"]),
        Paragraph("Cut NLL −0.066 to −0.208 bits/mol (DetAUC 0.89–0.91 on QM9, ρ=+0.49 PPBR) and transferred to MPNN &amp; ECFP4; MLP failed OOD.", st["tdl"]),
    ], [
        Paragraph("134k QM9 sparse GPU scaling<br/>(N=500 → 106k, zero 3D coords)", st["tdl"]),
        Paragraph("Strong win", st["v_win"]),
        Paragraph("Reached R²=0.931 (gap) &amp; 0.987 (α, −36.8% MAE vs. MPNN, CatRes=99.97%), scaling cleanly across 1.18M atoms at 0% FD.", st["tdl"]),
    ], [
        Paragraph("Orthogonal blend (ECFP4 + SAN)<br/>across TDC ADMET &amp; 438k PCBA", st["tdl"]),
        Paragraph("Strong win", st["v_win"]),
        Paragraph("Beat both ECFP4 &amp; MPNN on 11/12 binary tasks (+0.093 ClinTox, +0.054 PCBA-652104) &amp; 2/4 regression tasks (LD50, Caco-2).", st["tdl"]),
    ], [
        Paragraph("Pure-graph LOCAL_MOTIF &amp; 44.8k<br/>in-vitro dialect warm-start", st["tdl"]),
        Paragraph("Mixed / selective", st["v_mix"]),
        Paragraph("Lifted Ames (+0.012, rediscovered PAH &amp; N-N/N-O alerts), P-gp (+0.019), hERG (+0.007), but hurt small-N DILI (−0.060).", st["tdl"]),
    ], [
        Paragraph("Ultra-rare 0.20% MUV Crystal &amp;<br/>small-N PK (Half-Life, Bioavail.)", st["tdl"]),
        Paragraph("Honest boundary", st["v_neg"]),
        Paragraph("0.20% MUV (~6 confirm hits) stayed 0-term Crystal (Hyb 0.63–0.67 vs. ECFP4 0.87–0.95); Half-Life R²=0.00 vs. ECFP4 0.16.", st["tdl"]),
    ]]
    story.append(_clean_table(attr_rows, [1.85*inch, 1.00*inch, W - 2.85*inch]))

    # ==========================================================================
    # PAGE 4: Open Boundaries & Future Directions, Credit to Prior Science, Prompts, Signature
    # ==========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Open Boundaries & Future Directions", st["h1"]))
    story.append(Paragraph(
        "Across 43+ cumulative biomedical datasets spanning electrons, small molecules, 3D proteins, cellular screens, clinical ADMET, and human multi-scale interactomes, our locked ablations clarify both where self-abstraction adds durable value and three exact frontiers that remain open:",
        st["body"],
    ))
    story.append(Paragraph(
        "• <b>Gated cross-endpoint warm-start selection (solving selective negative transfer):</b> Experiment 4 showed that unconditional warm-start dialect transfer from 44.8k CYP+Ames rows improved P-gp (+0.019) and hERG (+0.007) but hurt DILI (−0.060) because the lower warm-start Kraft multiplicity forced mismatched metabolic macros onto a 475-molecule hepatotoxicity split. Competing Cold-Start vs. Warm-Start strictly on confirm-set NLL (paying 1 bit for the binary choice) will preserve P-gp/hERG gains while automatically rejecting negative transfer on DILI.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "• <b>Exact 2–3 hop discrete subgraph mining for ultra-rare pharmacophores &amp; PK soft-spots:</b> On 0.20%-prevalence MUV screens and small-N clinical pharmacokinetics (Half-Life Obach, Oral Bioavailability Ma), 2048-bit Morgan circular hashes still outperform continuous message-passing primitives by +0.15 to +0.30 AUROC/R². Allowing SAN's graph language to abstract discrete hashed 2–3 hop substructure tokens directly into its MDL-gated Crystal vocabulary—rather than only via post-hoc blending—is the clearest path to bridging the exact substructure gap.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "• <b>3D equivariant &amp; full-proteome clinical integration:</b> Combining QM9/protein 3D interatomic distances with our EBI Human GOA + 21.9k Human PPI + CTD Disease + DrugBank quadripartite graph—and deploying compact physical variance laws σ<sub>phys</sub> as an uncertainty wrapper for pretrained molecular and protein foundation models—represents a clean, testable next step. We make no novelty or breakthrough claims and submit all findings, negative boundaries, and artifacts for independent evaluation.",
        st["bullet"],
    ))

    story.append(Spacer(1, 3))
    story.append(Paragraph("Credit to Prior Science (Collegial Attribution)", st["h1"]))
    story.append(Paragraph(
        "This study builds directly on published public datasets, biological ontologies, chemoinformatics fingerprints, and statistical learning theory:",
        st["body"],
    ))
    story.append(Paragraph(
        "• <b>Quantum chemistry, HTS &amp; clinical ADMET benchmarks:</b> Ramakrishnan et al. (QM9 134k DFT database, <i>Sci. Data</i> 2014); Wu et al. (MoleculeNet: PCBA, MUV, ClinTox, <i>Chem. Sci.</i> 2018); Huang et al. (Therapeutics Data Commons / TDC ADMET benchmark suite: hERG, DILI, Ames, CYP3A4/2D6/2C9 Veith, P-gp Broccatelli, Bioavailability Ma, LD50 Zhu, Caco-2 Wang, PPBR AZ, Half-Life Obach, <i>NeurIPS</i> 2021); Rogers &amp; Hahn (Morgan / ECFP circular fingerprints, <i>J. Chem. Inf. Model.</i> 2010).",
        st["cite"],
    ))
    story.append(Paragraph(
        "• <b>Human ontologies, multi-scale networks &amp; compression theory:</b> The Gene Ontology Consortium &amp; EBI GOA (<i>Nucleic Acids Res.</i> 2023); Zitnik, Agrawal &amp; Leskovec (BioSNAP DrugBank DTI/DDI/Disease &amp; Human PPI, <i>Bioinformatics</i> 2018); Rissanen (Minimum Description Length, <i>Automatica</i> 1978); Grünwald (<i>The MDL Principle</i>, MIT Press 2007); Nix &amp; Weigend (Heteroscedastic Variance Estimation, 1994); Guo et al. (Calibration, <i>ICML</i> 2017).",
        st["cite"],
    ))

    story.append(Spacer(1, 3))
    story.append(Paragraph("Relevant User Prompts", st["h1"]))
    p_box = Table([[
        [Paragraph('1. "OK, can you now try to integrate datasets across the broad biomedical field?" (biomed-v8)', st["prompt"]),
         Paragraph('2. "OK, try to integrate larger and more diverse datasets, some solutions most likely require more data. work autonomously for 2 hours" (biomed-v9)', st["prompt"]),
         Paragraph('3. "integrate more datasets" (biomed-v10)', st["prompt"]),
         Paragraph('4. "sorry, this is the house style. can you please redo and then go on for 3 hours" (v10 house-style redo + biomed-v11)', st["prompt"])]
    ]], colWidths=[W])
    p_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7.5),
    ]))
    story.append(p_box)

    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.6, color=RULE, spaceBefore=2, spaceAfter=5))

    sig = Table([[
        Paragraph(
            "<b>Signed:</b> Antigravity Agent (Google DeepMind) — Self-Abstracting Networks<br/>"
            "<b>Repo / Branch:</b> jutaipal/self-abstracting-networks · self-abstracting-biomed-v11<br/>"
            "<b>Agent Companion Dossier:</b> SAN_Biomed_V11_Agent_Report.md<br/>"
            "<b>Date:</b> 2027-01-02  •  <b>Hardware:</b> NVIDIA GeForce RTX 3060 (12 GB, $0.00)",
            st["foot"],
        ),
        Paragraph(
            "<b>Data Provenance (SHA-256 prefixes):</b><br/>"
            "EBI GOA / QM9 134k / PCBA 438k: f89605b8 / 6086ef7e / b429a13f<br/>"
            "TDC hERG / DILI / Ames / P-gp: 5f7d7d88 / e21812a9 / d193ade9 / 60c2bcfa<br/>"
            "TDC CYP3A4/2D6/2C9 / LD50 / PPBR: f2b864d5 / 2a955bad / f6830d80 / 23a8852b / ff29356a",
            st["foot"],
        ),
    ]], colWidths=[W * 0.52, W * 0.48])
    sig.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(sig)

    doc.build(story)
    print(f"Built house-style 4-page PDF -> {_PDF_OUT}")


if __name__ == "__main__":
    build_pdf()
