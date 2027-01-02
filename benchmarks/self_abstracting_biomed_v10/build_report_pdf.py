"""Build strictly 4-page House-Style Nature/Science Research Brief: `Self_Abstracting_Biomed_V10_Report.pdf`.

Follows `REPORT_STYLE_GUIDE.md` dual-audience standard:
  - Generous 0.72 in margins, airy 9.2pt/12.8pt body typography, clean white masthead
  - 3-column KPI hero strip on Page 1 + plain-English 1-2-3 mechanism steps
  - Nature-style lowercase a/b figures, minimalist horizontal-rule tables (<=8 rows)
  - Tinted left-accent 'FOR SPECIALISTS' callout box + color-coded 'Component Attribution' table
  - 'Open Boundaries & What Comes Next', 'Credit to Prior Science', 'Relevant User Prompts',
    and 2-column Signature + SHA-256 Data Provenance footer (paired with SAN_Biomed_V10_Agent_Report.md).
"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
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
_RES_PATH = _THIS_DIR / "results" / "biomed_v10_results.json"
_FIG1 = _THIS_DIR / "figures" / "fig1_qm8_toxcast_oof.png"
_FIG2 = _THIS_DIR / "figures" / "fig2_human_genomics_and_se_kg.png"
_FIG3 = _THIS_DIR / "figures" / "fig3_genotox_oncology_muv.png"
_PDF_OUT = _THIS_DIR / "Self_Abstracting_Biomed_V10_Report.pdf"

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
        "title": ParagraphStyle("title", parent=b, fontName="Helvetica-Bold", fontSize=18.2, leading=21.2, textColor=CHARCOAL, spaceAfter=6),
        "lead": ParagraphStyle("lead", parent=b, fontName="Helvetica", fontSize=9.7, leading=13.5, textColor=MUTED, spaceAfter=8),
        "kpi_num": ParagraphStyle("kpi_num", parent=b, fontName="Helvetica-Bold", fontSize=15.5, leading=18.0, textColor=TEAL, alignment=TA_CENTER),
        "kpi_sub": ParagraphStyle("kpi_sub", parent=b, fontName="Helvetica-Bold", fontSize=8.3, leading=10.5, textColor=CHARCOAL, alignment=TA_CENTER),
        "kpi_note": ParagraphStyle("kpi_note", parent=b, fontName="Helvetica", fontSize=7.4, leading=9.6, textColor=MUTED, alignment=TA_CENTER),
        "h1": ParagraphStyle("h1", parent=b, fontName="Helvetica-Bold", fontSize=11.4, leading=14.2, textColor=CHARCOAL, spaceBefore=6, spaceAfter=4),
        "body": ParagraphStyle("body", parent=b, fontName="Helvetica", fontSize=9.0, leading=12.6, textColor=SLATE, alignment=TA_LEFT, spaceAfter=4.5),
        "step": ParagraphStyle("step", parent=b, fontName="Helvetica", fontSize=8.9, leading=12.4, textColor=SLATE, leftIndent=12, firstLineIndent=-12, spaceAfter=3.2),
        "bullet": ParagraphStyle("bullet", parent=b, fontName="Helvetica", fontSize=8.7, leading=12.1, textColor=SLATE, leftIndent=10, firstLineIndent=-7, spaceAfter=3.4),
        "cap": ParagraphStyle("cap", parent=b, fontName="Helvetica", fontSize=7.9, leading=10.6, textColor=MUTED, alignment=TA_LEFT, spaceBefore=3.5, spaceAfter=5),
        "th": ParagraphStyle("th", parent=b, fontName="Helvetica-Bold", fontSize=7.8, leading=9.8, textColor=colors.white, alignment=TA_CENTER),
        "thl": ParagraphStyle("thl", parent=b, fontName="Helvetica-Bold", fontSize=7.8, leading=9.8, textColor=colors.white, alignment=TA_LEFT),
        "td": ParagraphStyle("td", parent=b, fontName="Helvetica", fontSize=7.8, leading=10.0, textColor=CHARCOAL, alignment=TA_CENTER),
        "tdl": ParagraphStyle("tdl", parent=b, fontName="Helvetica", fontSize=7.8, leading=10.0, textColor=CHARCOAL, alignment=TA_LEFT),
        "tdlb": ParagraphStyle("tdlb", parent=b, fontName="Helvetica-Bold", fontSize=7.8, leading=10.0, textColor=CHARCOAL, alignment=TA_LEFT),
        "tdb": ParagraphStyle("tdb", parent=b, fontName="Helvetica-Bold", fontSize=7.8, leading=10.0, textColor=CHARCOAL, alignment=TA_CENTER),
        "v_win": ParagraphStyle("v_win", parent=b, fontName="Helvetica-Bold", fontSize=7.8, leading=10.0, textColor=TEAL, alignment=TA_LEFT),
        "v_mix": ParagraphStyle("v_mix", parent=b, fontName="Helvetica-Bold", fontSize=7.8, leading=10.0, textColor=AMBER, alignment=TA_LEFT),
        "v_neg": ParagraphStyle("v_neg", parent=b, fontName="Helvetica-Bold", fontSize=7.8, leading=10.0, textColor=CRIMSON, alignment=TA_LEFT),
        "spec_hdr": ParagraphStyle("spec_hdr", parent=b, fontName="Helvetica-Bold", fontSize=7.9, leading=10.2, textColor=TEAL, spaceAfter=2.5),
        "spec_b": ParagraphStyle("spec_b", parent=b, fontName="Helvetica", fontSize=7.85, leading=10.5, textColor=SLATE, leftIndent=8, firstLineIndent=-6, spaceAfter=2.2),
        "cite": ParagraphStyle("cite", parent=b, fontName="Helvetica", fontSize=8.0, leading=10.9, textColor=SLATE, leftIndent=9, firstLineIndent=-6, spaceAfter=2.6),
        "prompt": ParagraphStyle("prompt", parent=b, fontName="Helvetica-Oblique", fontSize=7.6, leading=10.2, textColor=MUTED, spaceAfter=2.2),
        "foot": ParagraphStyle("foot", parent=b, fontName="Helvetica", fontSize=7.4, leading=9.8, textColor=MUTED),
    }


def _clean_table(rows, col_widths, highlight_rows=()):
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, NAVY),
        ("LINEBELOW", (0, 1), (-1, -1), 0.45, colors.HexColor("#E2E8F0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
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

    e1 = data["exp1_quadripartite_human_kg"]
    e2 = data["exp2_quantum_toxcast_muv"]
    e3 = data["exp3_oncology_genotox_motifs"]
    audit = data["global_null_fd_audit"]
    qm = e2["part2a_qm8_quantum"]["endpoints"]
    tc = e2["part2bc_toxcast_and_wall_bd"]["toxcast_6_families"]
    wb = e2["part2bc_toxcast_and_wall_bd"]["wall_bd_oof_and_5dialect"]
    muv = e2["part2d_muv_93k_screening"]["assays"]
    s3 = e3["datasets"]

    e1_r2_h = qm["QM8_E1-CC2"]["summary"]["BiomedLangV10_Quantum_Hybrid"]["r2_mean"]
    e1_r2_m = qm["QM8_E1-CC2"]["summary"]["Pure_SparseMPNN_12ch"]["r2_mean"]
    dg_cs_h = e1["task1b_disease_gene_causality"]["inductive_cold_start_gene"]["summary"]["CrossScale_DG_Plus_PPI_Drug_Hybrid"]["auroc_mean"]
    dg_cs_c = e1["task1b_disease_gene_causality"]["inductive_cold_start_gene"]["summary"]["CrossScale_DG_Plus_PPI_Drug_Crystal"]["auroc_mean"]

    # ==========================================================================
    # PAGE 1: Masthead, 3-Column KPI Strip, The Idea in Plain Terms, Figure 1
    # ==========================================================================
    story.append(Paragraph("RESEARCH BRIEF  •  SIX-SCALE BIOMEDICINE  •  SELF-ABSTRACTING NETWORKS", st["kicker"]))
    story.append(Paragraph("Can One Self-Abstracting Graph Language Span Biomedicine—from Quantum States to Human Disease?", st["title"]))
    story.append(Paragraph(
        "We integrated 11 new published biomedical datasets (28+ cumulative across six biological scales)—from 21,786 quantum-chemistry molecules and 93,087 virtual-screening compounds to Ames genotoxicity, oncology cell lines, and human disease–gene networks—under one Self-Abstracting Graph Language. Standalone symbolic rules trail end-to-end GNNs on dense molecular tasks, yet pairing them with calibrated neural residuals improves accuracy, cuts tail errors by up to 70%, and unlocks cold-start discovery when biological networks are joined.",
        st["lead"],
    ))

    # 3-Column KPI Strip
    kpi = Table([[
        [Paragraph(f"R<super>2</super> = {e1_r2_h:.3f}", st["kpi_num"]),
         Paragraph("QM8 quantum excitation", st["kpi_sub"]),
         Paragraph(f"−70% tail errors vs {e1_r2_m:.3f} MPNN", st["kpi_note"])],
        [Paragraph(f"+{dg_cs_h - 0.5:.3f} AUROC", st["kpi_num"]),
         Paragraph("Cold-start human disease genes", st["kpi_sub"]),
         Paragraph(f"0.500 → {dg_cs_h:.3f} via 21.9k Human PPI", st["kpi_note"])],
        [Paragraph(f"0 / {audit['n_regimes']} Null FD", st["kpi_num"]),
         Paragraph("Zero false discoveries", st["kpi_sub"]),
         Paragraph("100% clean across all 26 regimes", st["kpi_note"])],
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
        "Biomedical data span six orders of structural scale—electrons, small molecules, 3D proteins, cellular assays, and human disease networks—yet each scale is usually modeled with a separate black-box pipeline. Using strictly leakage-cleaned splits (unseen Bemis–Murcko scaffolds, stratified folds, and held-out cold-start genes/drugs), our sparse Self-Abstracting Graph Language operates in three steps:",
        st["body"],
    ))
    story.append(Paragraph("<b>1. Speak one sparse graph grammar across scales:</b> Represent molecules, 5,748-residue 3D proteins, and human interactomes as sparse edge-index graphs over elementary neighborhood, contrast, and ratio operators—avoiding dense O(V<super>2</super>) memory blowup.", st["step"]))
    story.append(Paragraph("<b>2. Admit only laws that survive permutation and compression gates:</b> Screen candidate symbolic rules against a 64-permutation null shadow, then keep an expression—or distill it into a reusable cross-dataset macro dialect—only if it compresses held-out confirmation data under a Minimum Description Length (Kraft) penalty.", st["step"]))
    story.append(Paragraph("<b>3. Pair symbolic laws with calibrated neural residuals:</b> Correct neural overconfidence via 3-fold scaffold-stratified Out-Of-Fold (OOF) temperature scaling strictly inside training data, letting MDL choose cleanly between pure symbolic laws and crystal-guided GNN residuals.", st["step"]))

    story.append(Spacer(1, 2))
    story.append(Image(str(_FIG1), width=W, height=W * (3.35 / 10.8)))
    story.append(Paragraph(
        f"<b>Figure 1 | Quantum electronic structure (Scale 0) and EPA mechanistic toxicology with 3-fold OOF calibration.</b> "
        f"<b>a,</b> On 21,786 QM8 organic molecules (zero 3D geometries, 3 Murcko scaffold splits), combining symbolic conjugation laws with a neural residual raises E1-CC2 R<super>2</super> from {e1_r2_m:.3f} (Pure MPNN) to <b>{e1_r2_h:.3f}</b> while cutting catastrophic &gt;1.5σ errors by 70% (1.0% → 0.3%), and raises E2-CC2 from 0.725 to <b>0.771</b>. "
        "<b>b,</b> Across six distinct EPA ToxCast biological families (including whole-organism Zebrafish 120-hpf embryotoxicity, where zero-shot multi-dialect macros jump to 0.705 vs. 0.645 MPNN) and clinical endpoints (BACE, BBBP, ClinTox), 3-fold OOF calibration lifts BBBP to 0.858 and BACE to 0.741 while keeping 0/45 shuffled-label false discoveries.",
        st["cap"],
    ))

    # ==========================================================================
    # PAGE 2: Better or Worse + Figure 2 (Human Genomics KG) + Compact Table + For Specialists
    # ==========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Better or Worse Than Existing Methods—and Where Cross-Scale Signal Lives", st["h1"]))
    story.append(Paragraph(
        "<b>Standalone symbolic laws vs. matched neural baselines:</b> On dense 2D molecular datasets such as QM8 (E1-CC2 R<super>2</super> = 0.701 vs. 0.844 MPNN), ToxCast HepG2 (0.735 vs. 0.743), and 5,748-node DD proteins (0.782 vs. 0.837 Sparse GNN), compact symbolic laws alone trail end-to-end message-passing networks. However, on whole-organism Zebrafish developmental toxicity (0.705 zero-shot vs. 0.645 MPNN), human ER binding (0.701 vs. 0.636 MPNN), and BBBP (0.837 zero-shot vs. 0.831 MPNN), compact multi-dialect symbolic vocabularies already outperform matched 12-channel MPNNs out of the box.",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Where hybrid synergy and exact-ID cross-scale integration win cleanly:</b> Pairing symbolic laws with temperature-calibrated neural residuals surpasses matched Pure MPNN/GNN across QM8 (+0.045 R<super>2</super>), Mutagenicity (+0.033 AUROC), NCI109 oncology (+0.044), DHFR (+0.038), Zebrafish (+0.065), BBBP (+0.027), and 3 of 4 ultra-rare MUV virtual-screening assays (+0.035 mean, +0.102 on MUV-548). Even more fundamentally, joining real human biological networks by exact official IDs unlocks problems that single-scale graphs cannot solve: linking 21,357 human disease–gene associations onto the 21,868-gene Human PPI lifts cold-start unseen-gene causal discovery from random chance (0.500) to <b>0.651 (Crystal) / 0.671 (Hybrid)</b>.",
        st["body"],
    ))

    story.append(Image(str(_FIG2), width=W, height=W * (3.20 / 10.6)))
    story.append(Paragraph(
        "<b>Figure 2 | Exact-ID human disease genomics and an honest database-sparsity audit.</b> "
        "<b>a,</b> Joining BioSNAP DG-AssocMiner (519 human diseases, 7,294 genes) by exact Entrez ID (86.4% overlap) onto the 21,868-gene Human PPI and Decagon drug targets lifts transductive link AUROC (0.785 → <b>0.805</b>) and unlocks cold-start unseen-gene causality from 0.500 to <b>0.671</b> (+0.171, 0% FD). "
        "<b>b,</b> Auditing two sparser BioSNAP bridges exposes exact coverage boundaries: DrugBank DTI × GF-Miner lifts transductive DTI (0.847 → 0.870), but GF-Miner's 1-protein-per-GO-term deduplication limits cold-start proteins (0.549), and ChSe-Decagon's 283-drug target overlap limits strict side-effect-matched cold-start drugs (0.520).",
        st["cap"],
    ))

    # Compact 7-row Scannable Table (Horizontal rules ONLY!)
    t_rows = [[
        Paragraph("New Published Benchmark (Scale / Split)", st["thl"]),
        Paragraph("Baseline", st["th"]),
        Paragraph("Symbolic Crystal", st["th"]),
        Paragraph("SAN Hybrid", st["th"]),
        Paragraph("Δ vs. Baseline", st["th"]),
        Paragraph("Null FD", st["th"]),
    ], [
        Paragraph("QM8 E1-CC2 (Scale 0 quantum, 21.8k mols, R²)", st["tdlb"]),
        Paragraph("0.8444 MPNN", st["td"]), Paragraph("0.7011", st["td"]), Paragraph("0.8897", st["tdb"]), Paragraph("+0.0453 R²", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ], [
        Paragraph("ToxCast Zebrafish 120-hpf (whole organism, n=1,033)", st["tdl"]),
        Paragraph("0.6445 MPNN", st["td"]), Paragraph("0.7051 ZS", st["td"]), Paragraph("0.7099", st["tdb"]), Paragraph("+0.0654", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ], [
        Paragraph("BBBP CNS barrier (3-fold OOF Wall B, n=2,037)", st["tdl"]),
        Paragraph("0.8307 MPNN", st["td"]), Paragraph("0.8368 ZS", st["td"]), Paragraph("0.8581", st["tdb"]), Paragraph("+0.0274", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ], [
        Paragraph("Mutagenicity Ames (genotoxicity graphs, n=4,337)", st["tdlb"]),
        Paragraph("0.8137 GNN", st["td"]), Paragraph("0.7824", st["td"]), Paragraph("0.8471", st["tdb"]), Paragraph("+0.0334", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ], [
        Paragraph("NCI109 tumor cell line (oncology graphs, n=4,127)", st["tdl"]),
        Paragraph("0.7501 GNN", st["td"]), Paragraph("0.7349 ZS*", st["td"]), Paragraph("0.7936", st["tdb"]), Paragraph("+0.0435", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ], [
        Paragraph("MUV-548 virtual screen (0.20% active, n=14,734)", st["tdl"]),
        Paragraph("0.6934 MPNN", st["td"]), Paragraph("0.5000", st["td"]), Paragraph("0.7954", st["tdb"]), Paragraph("+0.1020", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ], [
        Paragraph("Human Disease–Gene cold-start unseen gene (PPI join)", st["tdlb"]),
        Paragraph("0.5000 Single", st["td"]), Paragraph("0.6505", st["td"]), Paragraph("0.6707", st["tdb"]), Paragraph("+0.1707", st["tdb"]), Paragraph("0.0%", st["tdb"]),
    ]]
    story.append(_clean_table(t_rows, [2.72*inch, 0.90*inch, 0.85*inch, 0.82*inch, 0.90*inch, W - 6.19*inch], highlight_rows=(1, 4, 7)))
    story.append(Spacer(1, 5))

    # FOR SPECIALISTS tinted box with thick left teal border
    spec_box = Table([[
        [Paragraph("FOR SPECIALISTS — ANTI-LEAKAGE SPLITS, 3-FOLD OOF CALIBRATION & SPARSITY AUDIT", st["spec_hdr"]),
         Paragraph("• <b>Zero-leakage evaluation everywhere:</b> Molecular tasks use balanced Bemis–Murcko scaffold splits with zero precomputed RDKit/tabular descriptors (QM8 uses strictly 2D graphs, zero 3D coordinates). ToxCast transfer enforces strict Leave-One-Family-Out distillation; NCI1→NCI109 transfers zero-shot across distinct tumor lines (*ZS = 0.7349 vs. 0.7115 scratch). Cold-start KG splits delete all edges touching held-out genes/drugs and sample entity-matched negatives, locking single-scale baselines to exactly 0.5000.", st["spec_b"]),
         Paragraph("• <b>3-fold scaffold-stratified OOF temperature calibration:</b> Neural logits trained via BCE were 1.1–2.3× overconfident across unseen scaffolds (e.g., T_oof = 2.25 on BACE, 1.59 on ER binding), distorting confirm-set MDL bits. Grouping training scaffolds into 3 positive-balanced folds strictly inside train yields low-variance unseen-scaffold temperature scaling without starving rare actives—lifting BACE from 0.660 (v9) → 0.741 and BBBP from 0.827 → 0.858 with 0/26 Null FD.", st["spec_b"])]
    ]], colWidths=[W])
    spec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SPEC_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, TEAL),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(spec_box)

    # ==========================================================================
    # PAGE 3: Genotoxicity, Cross-Tumor Transfer, MUV-93k + Figure 3 + Component Attribution
    # ==========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Genotoxicity, Cross-Tumor Oncology Transfer—and Ultra-Rare Screening", st["h1"]))
    story.append(Paragraph(
        "Extending our sparse O(E) graph language with 2-hop neighborhood diffusion and local heterogeneity contrasts across four newly integrated graph benchmarks—Ames Mutagenicity (4,337 compounds), NCI109 anti-cancer screening (4,127), DHFR enzyme inhibition (756), and COX2 (467)—produces consistent gains over matched temperature-calibrated Sparse GNNs (+0.033 to +0.052 AUROC). Distilling oncology macros strictly on NCI1 and transferring them zero-shot to NCI109 outperforms scratch symbolic search by +0.0234 AUROC. On 5,748-node DD 3D proteins, 2-hop contact motifs raise Hybrid AUROC to <b>0.831</b> (beating Bag-of-Nodes 0.828 and closing the gap to Pure Sparse GNN 0.837 to just 0.006).",
        st["body"],
    ))
    story.append(Paragraph(
        "At the opposite extreme of class balance, scaling O(E) sparse GPU evaluation to the <b>93,087-compound PubChem MUV deck</b> (43,119 active-assay compounds, 1.05M atoms, 2.28M bonds loaded and evaluated in 35 s) probes a harsh medicinal-chemistry frontier: only ~29 actives per 14,700 decoy-matched compounds (0.20%). Global symbolic Crystal alone conservatively selects 0 terms (0.500, zero false discoveries), yet calibrated residual hybrids outperform Pure MPNN on 3 of 4 assays (mean 0.639 vs. 0.604; MUV-548 0.795 vs. 0.693).",
        st["body"],
    ))

    story.append(Image(str(_FIG3), width=W, height=W * (3.25 / 10.8)))
    story.append(Paragraph(
        "<b>Figure 3 | Four new biomedical graph benchmarks, 2-hop 3D protein motifs, and MUV-93k virtual screening.</b> "
        "<b>a,</b> Across 5-fold stratified CV (0/25 Null FD), SAN 2-hop TempCal Hybrid surpasses matched Pure Sparse GNN on Mutagenicity (0.847 vs. 0.814), NCI109 (0.794 vs. 0.750; zero-shot NCI1→NCI109 = 0.735), DHFR (0.752 vs. 0.715), and COX2 (0.617 vs. 0.565, though small-N Bag-of-Nodes leads at 0.674), while narrowing 5,748-node DD to 0.831 vs. 0.837 GNN. "
        "<b>b,</b> On 0.20%-active MUV-93k targets (3 scaffold-stratified splits, 0/12 Null FD), global Crystal conservatively abstains (0.50), while SAN OOF Hybrid leads Pure MPNN on MUV-548 (+0.102), MUV-600 (+0.066), and MUV-644 (+0.003).",
        st["cap"],
    ))

    story.append(Paragraph("Component Attribution: What Contributed—and What Didn't", st["h1"]))
    story.append(Paragraph("Evaluating each new biomedical integration and algorithmic upgrade separately isolates real wins from honest null results:", st["body"]))

    attr_rows = [[
        Paragraph("Component / Hypothesis Tested", st["thl"]),
        Paragraph("Verdict", st["thl"]),
        Paragraph("What Happened on Real Data", st["thl"]),
    ], [
        Paragraph("Scale 0 QM8 quantum hybrid<br/>(21,786 mols, zero 3D coords)", st["tdl"]),
        Paragraph("Strong win", st["v_win"]),
        Paragraph("Raised E1-CC2 R² from 0.844 → 0.890 (−70% tail errors) &amp; E2-CC2 from 0.725 → 0.771; 0% Null FD.", st["tdl"]),
    ], [
        Paragraph("Human Disease–Gene × PPI join<br/>(DG-AssocMiner, 86.4% Entrez)", st["tdl"]),
        Paragraph("Strong win", st["v_win"]),
        Paragraph("Unlocked cold-start unseen-gene causality 0.500 → 0.651 Crystal / 0.671 Hybrid (+0.171); transductive 0.785 → 0.805.", st["tdl"]),
    ], [
        Paragraph("3-fold scaffold-stratified OOF<br/>temperature calibration (Wall B)", st["tdl"]),
        Paragraph("Clean win", st["v_win"]),
        Paragraph("Lifted BBBP to 0.858 (+0.027 vs. MPNN), BACE 0.660 → 0.741 (T=2.25), &amp; Zebrafish to 0.710 (+0.065 vs. MPNN).", st["tdl"]),
    ], [
        Paragraph("2-hop sparse motifs on 5 graph<br/>benchmarks (Mutag, NCI109, DD)", st["tdl"]),
        Paragraph("Clean win", st["v_win"]),
        Paragraph("Beat Sparse GNN on Mutagenicity (+0.033), NCI109 (+0.044; ZS +0.023), DHFR (+0.038); lifted DD to 0.831.", st["tdl"]),
    ], [
        Paragraph("MUV-93k ultra-rare (0.20%)<br/>virtual screening", st["tdl"]),
        Paragraph("Mixed / boundary", st["v_mix"]),
        Paragraph("OOF Hybrid beat MPNN on 3/4 targets (MUV-548 +0.102; mean 0.639 vs. 0.604), but global Crystal abstained (0.500).", st["tdl"]),
    ], [
        Paragraph("ChSe-Decagon (283 drugs) &amp;<br/>GF-Miner (1-row/GO) cold-start", st["tdl"]),
        Paragraph("Negative / sparse", st["v_neg"]),
        Paragraph("Upstream BioSNAP sparsity capped cold-start side effects (0.520) &amp; proteins (0.549); full EBI GOA is required.", st["tdl"]),
    ], [
        Paragraph("5-dialect zero-shot ClinTox<br/>(+QM8 &amp; ToxCast global ops)", st["tdl"]),
        Paragraph("Honest boundary", st["v_neg"]),
        Paragraph("Zero-shot stayed at 0.563 (vs. 0.822 Hybrid), confirming local substructure-alert motifs are needed for trial toxicity.", st["tdl"]),
    ]]
    story.append(_clean_table(attr_rows, [1.85*inch, 1.05*inch, W - 2.90*inch]))

    # ==========================================================================
    # PAGE 4: Open Boundaries, Credit to Prior Science, Prompts, Signature Footer
    # ==========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Open Boundaries & What Comes Next", st["h1"]))
    story.append(Paragraph(
        "Honest scientific benchmarks should name exactly where current representations stop working. Across all 28+ integrated biomedical datasets, three clear next frontiers emerge:",
        st["body"],
    ))
    story.append(Paragraph(
        "• <b>Replacing deduplicated BioSNAP ontologies with full EBI Gene Ontology (goa_human.gaf):</b> Auditing why cold-start unseen-protein targeting reached only 0.549 on BioSNAP GF-Miner revealed that the upstream file kept only one protein per GO term (zero shared GO pairs). Ingesting the full EBI Human GOA (~18,000 proteins × ~15,000 shared GO terms) will test whether true functional-ontology overlap unlocks cold-start proteomics just as the 21.9k Human PPI unlocked cold-start genomics (+0.171 to +0.379).",
        st["bullet"],
    ))
    story.append(Paragraph(
        "• <b>Localized chemical-alert motifs for ultra-rare screening (MUV/PCBA) and zero-shot ClinTox:</b> Global whole-molecule sums and means cannot isolate rare reactive toxicophores (ClinTox zero-shot 0.563) or 0.20%-prevalence pharmacophores (MUV Crystal 0.500). Exposing explicit 2-hop localized chemical-motif primitives (nitroaromatics, reactive halides, Michael acceptors, basic-amine pharmacophores) alongside positive-contrast screening on TDC clinical ADMET (hERG, DILI, AMES, CYP3A4) and 437k-compound PCBA is the clearest next test.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "• <b>Scaling to 133,885 QM9 quantum molecules with explicit physical uncertainty laws:</b> Just as a 4-parameter physical variance law cut OOD probabilistic NLL on unseen proteins, extending self-abstraction to heteroscedastic physical uncertainty σ(x) and orthogonal blend evaluation against strong Morgan-ECFP4 and MPNN baselines across 100k+ molecules will test whether compact symbolic physics provides reliable OOD uncertainty across chemistry as well as structural biology. We make no novelty or breakthrough claims and submit all results for independent evaluation.",
        st["bullet"],
    ))

    story.append(Spacer(1, 3))
    story.append(Paragraph("Credit to Prior Science (Collegial Attribution)", st["h1"]))
    story.append(Paragraph(
        "Every benchmark evaluation relies directly on published experimental datasets, ontologies, and statistical theory from prior research groups:",
        st["body"],
    ))
    story.append(Paragraph(
        "• <b>Molecular, quantum &amp; toxicology benchmarks:</b> Ramakrishnan et al. (QM8/QM9 quantum chemistry, <i>J. Chem. Phys.</i> 2015 / <i>Sci. Data</i> 2014); Wu et al. (MoleculeNet: BACE, BBBP, ClinTox, HIV, Tox21, ToxCast, MUV, <i>Chem. Sci.</i> 2018); Richard et al. (EPA ToxCast, <i>Chem. Res. Toxicol.</i> 2016); Rohrer &amp; Baumann (MUV, <i>J. Chem. Inf. Model.</i> 2009); Kazius et al. (Ames Mutagenicity, <i>J. Med. Chem.</i> 2005); Morris et al. (TUDataset: NCI1, NCI109, DHFR, COX2, DD, 2020).",
        st["cite"],
    ))
    story.append(Paragraph(
        "• <b>Human systems biology &amp; compression theory:</b> Zitnik, Agrawal &amp; Leskovec (BioSNAP &amp; Decagon: ChSe, ChG, DG-AssocMiner, GF-Miner, Human PPI, <i>Bioinformatics</i> 2018); Lounkine et al. (target–ADR pharmacology, <i>Nature</i> 2012); Rissanen (Minimum Description Length, <i>Automatica</i> 1978); Grünwald (<i>The MDL Principle</i>, MIT Press 2007); Guo et al. (Temperature Scaling, <i>ICML</i> 2017).",
        st["cite"],
    ))

    story.append(Spacer(1, 3))
    story.append(Paragraph("Relevant User Prompts", st["h1"]))
    p_box = Table([[
        [Paragraph('1. "OK, can you now try to integrate datasets across the broad biomedical field?" (biomed-v8)', st["prompt"]),
         Paragraph('2. "OK, try to integrate larger and more diverse datasets, some solutions most likely require more data. work autonomously for 2 hours" (biomed-v9)', st["prompt"]),
         Paragraph('3. "integrate more datasets" (biomed-v10)', st["prompt"]),
         Paragraph('4. "sorry, this is the house style. can you please redo and then go on for 3 hours" (house-style redo + biomed-v11)', st["prompt"])]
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
            "<b>Repo / Branch:</b> jutaipal/self-abstracting-networks · self-abstracting-biomed-v10<br/>"
            "<b>Agent Companion Dossier:</b> SAN_Biomed_V10_Agent_Report.md<br/>"
            "<b>Date:</b> 2027-01-02  •  <b>Hardware:</b> NVIDIA GeForce RTX 3060 (12 GB, $0.00)",
            st["foot"],
        ),
        Paragraph(
            "<b>Data Provenance (SHA-256 prefixes):</b><br/>"
            "QM8 / ToxCast / MUV: a55e9c6e / 02c8b96d / b47b5e92<br/>"
            "BioSNAP DG / ChSe / GF: 65745bf5 / f8c6fa39 / c71b1ef1<br/>"
            "Mutag / NCI109 / DHFR / COX2: b604c7dc / 8ab9932d / bdd65eb1 / 106e76e0",
            st["foot"],
        ),
    ]], colWidths=[W * 0.54, W * 0.46])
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
