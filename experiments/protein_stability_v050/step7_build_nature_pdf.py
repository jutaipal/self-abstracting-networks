#!/usr/bin/env python3
"""Step 7b: Build Exact 4-Page Nature-Style Scientific Brief PDF (REPORT_STYLE_GUIDE.md)."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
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

REPO_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/hasa-v050-protein-stability")
FIG_DIR = REPO_DIR / "figures" / "protein_stability_v050"
OUT_PDF = REPO_DIR / "HASA_v050_Protein_Folding_Stability_Report.pdf"

# Register DejaVuSans TTF family (clean Unicode for Δ, ΔΔG, ρ, σ, ±, ×, ≥, ≤, →, —)
TTF_DIR = Path(os.path.dirname(matplotlib.__file__)) / "mpl-data" / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(TTF_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(TTF_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Italic", str(TTF_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-BoldItalic", str(TTF_DIR / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFontFamily(
    "DejaVu",
    normal="DejaVu",
    bold="DejaVu-Bold",
    italic="DejaVu-Italic",
    boldItalic="DejaVu-BoldItalic",
)

# Colorblind-safe Nature / editorial palette
C_TEAL = colors.HexColor("#0E7C7B")
C_NAVY = colors.HexColor("#1B365D")
C_CHARCOAL = colors.HexColor("#0F172A")
C_SLATE = colors.HexColor("#475569")
C_BODY = colors.HexColor("#1E293B")
C_SOFT_BG = colors.HexColor("#F4F7FA")
C_ICE_BG = colors.HexColor("#EEF6FA")
C_PROMPT_BG = colors.HexColor("#F8FAFC")
C_RULE = colors.HexColor("#DCE3EA")
C_TBL_HDR = colors.HexColor("#1E293B")
C_TBL_RULE = colors.HexColor("#E2E8F0")
C_HILITE = colors.HexColor("#E6F4F4")
C_WIN = colors.HexColor("#0F766E")
C_WARN = colors.HexColor("#B45309")
C_NEG = colors.HexColor("#B91C1C")

# Split verbatim prompt evenly across 2 balanced columns (100% character-for-character verbatim!)
VERBATIM_PROMPT_COL1 = """MISSION — Zero-Shot Protein Folding Stability Discovery with H-ASA (v0.5.0)

Repository: jutaipal/self-abstracting-networks
Starting branch / tag: h-asa-recursive-director (tag: hasa-v0.5.0, commit: 2ae6d79)
Create your own isolated working branch from hasa-v0.5.0 before committing any new work.

BLINDNESS & LEAKAGE GUARDRAILS (STRICT)

- Do NOT read prior chat transcripts, prior mission reports/PDFs, or external prediction repositories/directories outside the raw benchmark datasets.
- Do NOT load pre-computed ensemble predictions or reference model outputs as training/validation features.
- Enforce strict homology-cluster-disjoint splits across train, val_screen, val_confirm, and locked test vaults. Zero experimental measurements from any validation or test protein may ever enter training or feature scaling.
- Preserve all existing SAN / H-ASA tests (95/95 green) and default API compatibility.

SCIENTIFIC OBJECTIVE

Determine whether Hierarchical Adversarial Self-Abstraction (H-ASA v0.5.0) improves zero-shot prediction of individual amino-acid substitution effects (ΔΔG, kcal/mol) on protein folding stability in previously unseen proteins, without experimental measurements from the target protein.

Use the published MegaScale and MGnify Stability datasets from the Rocklin laboratory, and evaluate cross-assay zero-shot transfer on Domainome 1.0 abundance measurements from the Lehner laboratory as a separate auxiliary endpoint (zero Domainome training labels).

REQUIREMENTS

1. Full H-ASA v0.5.0 participation & locked ablations:
   - Ensure the actual H-ASA v0.5.0 stack participates end-to-end (Tier 0 Gatekeeper with standard GIGO/shadow defaults, Tier 1 StrategicMetaAuditor, Tier 2 SymbolicASAWorker / ParallelEKIScoutWorker / Symmetry / Visionary workers, Tier 3 CrystalFluidConsolidator, and ExperimentalDirectionHead for Future Directions)."""

VERBATIM_PROMPT_COL2 = """   - Use WT-identity-free state potentials, residual assay-nuisance factorization, Law-of-Total-Variance uncertainty, and Red Plenty / Kantorovich–Novozhilov components wherever empirically justified on val_screen / val_confirm.
   - Run locked ablations isolating which components actually contribute (including H-ASA Full vs. ParallelEKI_Only_NoASA, Crystal Cold-Start vs. Warm-Start, flat mutation-row vs. state-potential symmetry, and naive vs. nuisance-factorized cross-assay transfer).

2. Rigorous evaluation (F45 + Overfit/Memorization Detector):
   - Distinguish absolute stability prediction (ΔG) from single-mutation effect prediction (ΔΔG).
   - Report per-protein MAE (kcal/mol) and Spearman ρ with homology-cluster-level bootstrap 95% CIs, pooled R², Gaussian NLL (bits), catastrophic error rate (|e| > 2.0 kcal/mol) and detection AUROC, stabilizing-mutation recall (ΔΔG > +0.5 kcal/mol), physical symmetry checks (WT self-mutation bias and forward/reverse antisymmetry), residual structure (r_BB), and wall-clock compute.
   - Compare honestly against strong published zero-shot / pretrained predictors, simple baselines, and the same predictor without self-abstraction. Check whether H-ASA adds orthogonal predictive value.
   - Preserve negative results and unresolved walls honestly.

3. Execution & Deliverables:
   - Start with inexpensive reproducible pilots; continue autonomously within local CPU/GPU resources (no paid API escalation).
   - Commit intermediate code, seeds, configurations, and numerical results to your research branch (do not modify main).
   - Deliver a four-page Nature-style scientific report (PDF) following `REPORT_STYLE_GUIDE.md` in the repository — accessible to general scientific readers and technically precise for protein biophysicists — citing primary literature carefully, including a mandatory **Future Directions** section backed by H-ASA's `ExperimentalDirectionHead`, and appending this prompt verbatim.
   - Make no novelty or breakthrough claims. Submit the strongest findings and remaining uncertainties for independent evaluation."""


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")


def footer_canvas(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("DejaVu", 7.2)
    canvas.setFillColor(C_SLATE)
    y = 0.38 * inch
    canvas.setStrokeColor(C_RULE)
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, y + 9, letter[0] - doc.rightMargin, y + 9)
    canvas.drawString(doc.leftMargin, y, "H-ASA v0.5.0 · Zero-Shot Protein Folding Stability Evaluation · Strict Homology-Disjoint Audit")
    canvas.drawRightString(letter[0] - doc.rightMargin, y, f"Page {doc.page} of 4")
    canvas.restoreState()


def make_styles() -> dict:
    return {
        "kicker": ParagraphStyle("kicker", fontName="DejaVu-Bold", fontSize=7.4, leading=9.2, textColor=C_TEAL, spaceAfter=1.5),
        "title": ParagraphStyle("title", fontName="DejaVu-Bold", fontSize=16.0, leading=19.0, textColor=C_CHARCOAL, spaceAfter=2.5),
        "subtitle": ParagraphStyle("subtitle", fontName="DejaVu", fontSize=8.3, leading=11.2, textColor=C_SLATE, spaceAfter=4.5),
        "h2": ParagraphStyle("h2", fontName="DejaVu-Bold", fontSize=9.8, leading=12.0, textColor=C_NAVY, spaceBefore=4.5, spaceAfter=2.0),
        "body": ParagraphStyle("body", fontName="DejaVu", fontSize=8.15, leading=11.1, textColor=C_BODY, spaceAfter=2.8),
        "bullet": ParagraphStyle("bullet", fontName="DejaVu", fontSize=7.95, leading=10.6, textColor=C_BODY, leftIndent=10, firstLineIndent=-8, spaceAfter=2.0),
        "caption": ParagraphStyle("caption", fontName="DejaVu", fontSize=7.1, leading=9.3, textColor=C_SLATE, spaceBefore=1.0, spaceAfter=3.2),
        "spec_title": ParagraphStyle("spec_title", fontName="DejaVu-Bold", fontSize=7.3, leading=9.2, textColor=C_TEAL, spaceAfter=1.5),
        "spec_body": ParagraphStyle("spec_body", fontName="DejaVu", fontSize=7.15, leading=9.5, textColor=C_BODY, spaceAfter=1.5),
        "kpi_val": ParagraphStyle("kpi_val", fontName="DejaVu-Bold", fontSize=11.2, leading=13.2, textColor=C_TEAL, alignment=TA_CENTER),
        "kpi_lbl": ParagraphStyle("kpi_lbl", fontName="DejaVu-Bold", fontSize=7.3, leading=9.1, textColor=C_NAVY, alignment=TA_CENTER),
        "kpi_sub": ParagraphStyle("kpi_sub", fontName="DejaVu", fontSize=6.7, leading=8.5, textColor=C_SLATE, alignment=TA_CENTER),
        "th": ParagraphStyle("th", fontName="DejaVu-Bold", fontSize=6.8, leading=8.4, textColor=colors.white, alignment=TA_LEFT),
        "th_r": ParagraphStyle("th_r", fontName="DejaVu-Bold", fontSize=6.8, leading=8.4, textColor=colors.white, alignment=TA_RIGHT),
        "td": ParagraphStyle("td", fontName="DejaVu", fontSize=6.8, leading=8.6, textColor=C_BODY, alignment=TA_LEFT),
        "td_b": ParagraphStyle("td_b", fontName="DejaVu-Bold", fontSize=6.8, leading=8.6, textColor=C_CHARCOAL, alignment=TA_LEFT),
        "td_r": ParagraphStyle("td_r", fontName="DejaVu", fontSize=6.8, leading=8.6, textColor=C_BODY, alignment=TA_RIGHT),
        "td_rb": ParagraphStyle("td_rb", fontName="DejaVu-Bold", fontSize=6.8, leading=8.6, textColor=C_NAVY, alignment=TA_RIGHT),
        "prompt": ParagraphStyle("prompt", fontName="DejaVu-Italic", fontSize=5.15, leading=6.35, textColor=C_SLATE),
        "ref": ParagraphStyle("ref", fontName="DejaVu", fontSize=6.9, leading=9.0, textColor=C_BODY, spaceAfter=2.0),
        "sig": ParagraphStyle("sig", fontName="DejaVu", fontSize=6.5, leading=8.4, textColor=C_SLATE),
    }


def specialist_box(title: str, bullets: list[str], st: dict, width: float) -> Table:
    inner = [Paragraph(title, st["spec_title"])]
    for b in bullets:
        inner.append(Paragraph(f"• {b}", st["spec_body"]))
    tbl = Table([[inner]], colWidths=[width])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_ICE_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, C_TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    return tbl


def build_pdf() -> None:
    st = make_styles()
    W = letter[0] - 1.44 * inch  # 7.06 in content width (0.72 in left/right margins)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=0.72 * inch,
        rightMargin=0.72 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.58 * inch,
        title="Zero-Shot Protein Folding Stability Discovery with H-ASA (v0.5.0)",
        author="Antigravity Autonomous Scientific Audit (H-ASA v0.5.0)",
    )

    story = []

    # =========================================================================
    # PAGE 1: MASTHEAD, KPI STRIP, 3-STEP MECHANISM, FIGURE 1, LEAKAGE BOX
    # =========================================================================
    story.append(Paragraph("RESEARCH BRIEF  ·  PROTEIN BIOPHYSICS &amp; SELF-ABSTRACTING NETWORKS (H-ASA v0.5.0)", st["kicker"]))
    story.append(Paragraph("Thermodynamic State Potentials and Orthogonal Fusion for Zero-Shot Protein Folding Stability", st["title"]))
    story.append(Paragraph(
        "We evaluate Hierarchical Adversarial Self-Abstraction (H-ASA v0.5.0) on strict superfamily-disjoint zero-shot prediction of single-mutation folding free energies (ΔΔG) across Rocklin MegaScale and MGnify Stability, and on cross-assay cellular abundance transfer in Lehner Domainome 1.0 (535,051 human variants, zero Domainome labels). State-potential fusion improves ranking and exact physical symmetry while exposing sharp boundaries on fixed-backbone bias, inner symbolic search, and in vitro-to-in vivo assay shift.",
        st["subtitle"],
    ))

    kpi_data = [[
        [Paragraph("ρ = 0.723 · 0.514 MAE", st["kpi_val"]),
         Paragraph("Locked MegaScale Zero-Shot ΔΔG", st["kpi_lbl"]),
         Paragraph("50 unseen proteins (25 superfamilies); +0.278 ρ over ESM-2 650M zero-shot", st["kpi_sub"])],
        [Paragraph("0.000 Bias · 60.0% Rec", st["kpi_val"]),
         Paragraph("Exact Symmetry &amp; Stabilizing Recall", st["kpi_lbl"]),
         Paragraph("0.000 WT self-bias &amp; antisymmetry; nearly 2× Flat GBDT stabilizing recall (30.9%)", st["kpi_sub"])],
        [Paragraph("0.573 Top-200 · 0.490", st["kpi_val"]),
         Paragraph("Domainome 1.0 Cross-Assay Transfer", st["kpi_lbl"]),
         Paragraph("Beats ESM-2 (0.555) on Top-200 folds; pure ESM-2 (0.490) wins all 521 domains", st["kpi_sub"])],
    ]]
    kpi_tbl = Table(kpi_data, colWidths=[W / 3.0] * 3)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_SOFT_BG),
        ("BOX", (0, 0), (-1, -1), 0.7, C_RULE),
        ("LINEBEFORE", (1, 0), (1, 0), 0.7, C_RULE),
        ("LINEBEFORE", (2, 0), (2, 0), 0.7, C_RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 3))

    story.append(Paragraph("The Problem &amp; Three-Step H-ASA v0.5.0 Mechanism", st["h2"]))
    story.append(Paragraph(
        "Predicting single-mutation folding free-energy changes (ΔΔG, kcal/mol) in unseen proteins fails along two axes: flat models memorize wild-type (WT) burial offsets (violating antisymmetry ΔΔG(A→B) = −ΔΔG(B→A) and suppressing rare stabilizing mutations), while standalone pretrained models hit a representation ceiling. H-ASA v0.5.0 separates three mechanisms:",
        st["body"],
    ))
    story.append(Paragraph("<b>1. WT-identity-free state potentials:</b> Parameterize per-site energy E(c<sub>i</sub>, s(i, a)) from 3D AlphaFold backbone geometry and WT-masked ESM-2 states, predicting ΔΔG = E(B) − E(A) with all-pairs site augmentation and Tobit censored likelihood—guaranteeing exact 0.000 self-bias and antisymmetry.", st["bullet"]))
    story.append(Paragraph("<b>2. Tier 1/2 routing &amp; orthogonal EKI fusion:</b> Tier 1 monitors nonlinear residual structure (r<sub>BB</sub>) and the Overfit Detector, dispatching Tier 2A symbolic ASA, Tier 2C antisymmetrization, and Tier 2B Parallel EKI across five orthogonal pillars (3D+ESM-2 NeuralSP, zero-MegaScale-label MGnify ΔG differences, 3D-physics-only NeuralSP, Crystal SymbolicSP, and ESM-2 650M LLR).", st["bullet"]))
    story.append(Paragraph("<b>3. Immutable Tier 0 confirmation &amp; LTV uncertainty:</b> Candidates are gated strictly on untouched val_confirm via Kraft multiplicity MDL, symmetry blocks, and an Active Doubt prior-independent shadow, calibrating aleatoric + epistemic variance on val_screen.", st["bullet"]))

    img1 = Image(str(FIG_DIR / "fig1_megascale_benchmark_symmetry.png"), width=W * 0.91, height=(W * 0.91) * (4.0 / 10.6))
    img1.hAlign = "CENTER"
    story.append(Spacer(1, 1))
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | Strict homology-disjoint MegaScale benchmark and thermodynamic symmetry.</b> <b>a,</b> Per-protein Spearman ρ (1,000-resample superfamily bootstrap 95% CIs) and MAE on test_locked (50 unseen proteins, 25 superfamilies, 47,218 mutations). H-ASA v0.5.0 Full reaches ρ = 0.723 (MAE = 0.514 kcal/mol), beating ESM-2 650M zero-shot (0.445), MGnify ΔG diff (0.557), solo NeuralSP (0.709), and flat baselines (0.720–0.721). <b>b,</b> Antisymmetry error vs. stabilizing recall (ΔΔG &gt; +0.5 predicted &gt; 0): flat models incur 0.79–0.95 kcal/mol violation and 31–38% recall, whereas H-ASA reaches exact 0.000 violation and 60.0% recall.",
        st["caption"],
    ))

    story.append(specialist_box(
        "FOR SPECIALISTS — STRICT HOMOLOGY LEAKAGE AUDIT &amp; SPLIT REPAIR",
        [
            "<b>Raw MegaScale split leaks uncovered:</b> BLOSUM62 global + local audits of published train0/val0/test0 exposed 4 shared WT_clusters and 19 test0 WTs with ≥30% identity to train0—including SH3 circular permutants (1TUD vs. 6SCW, 73.8% global / 95.7% local ID), Pin1 WW tags (2M8I vs. 2KCF, 81.4% in val0/train0), and Villin HP35/HP67 (3MYC vs. 1VII, 55.6% in test0/val0).",
            "<b>Repaired 4-way superfamily vaults:</b> Clustering all 298 WTs (271,231 muts; 298/298 exact AlphaFold PDB matches) by WT_cluster ∪ (global ID ≥ 30%, sc ≥ 60) ∪ (local ID ≥ 25%, sc ≥ 65) yielded 94 superfamilies split disjointly into train (160 WTs, 31 SFs, 141,703 muts), val_screen (45 WTs, 19 SFs, 41,267), val_confirm (43 WTs, 19 SFs, 41,043), and test_locked (50 WTs, 25 SFs, 47,218)—0 shared clusters, 0 homology edges, max cross-split local score 62.0 (vs. 232.0 raw).",
        ],
        st, W,
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: COMPACT 8-ROW TABLE 1, ΔG vs ΔΔG, FIGURE 2, H-ASA TRACE BOX
    # =========================================================================
    story.append(Paragraph("Locked MegaScale Scoreboard &amp; Controlled Ablations", st["h2"]))
    story.append(Paragraph(
        "Table 1 summarizes key models and ablations on untouched test_locked (47,218 mutations, 50 unseen proteins, 25 superfamilies; complete 19-row unabridged table in the paired Agent Dossier). External 3D inverse-folding predictors fine-tuned on MegaScale (ThermoMPNN, Dieckhaus et al. PNAS 2024; Stability Oracle, Diaz et al. Nat. Commun. 2024) report ρ ≈ 0.75–0.78 on original MegaScale splits; our vault removes the 19 leaked homologs above and uses no pretrained 3D inverse-folding backbone (ranked #1 in Future Directions).",
        st["body"],
    ))

    t1_hdr = [
        Paragraph("Model / Ablation (Locked Test Vault)", st["th"]),
        Paragraph("Prot MAE [95% CI]", st["th_r"]),
        Paragraph("Prot ρ [95% CI]", st["th_r"]),
        Paragraph("R²", st["th_r"]),
        Paragraph("NLL", st["th_r"]),
        Paragraph("Cat% / DetAUC", st["th_r"]),
        Paragraph("Stab%", st["th_r"]),
        Paragraph("Self / Anti", st["th_r"]),
    ]
    t1_rows = [
        ("ESM-2 650M Zero-Shot LLR", "0.697 [0.65, 0.75]", "0.445 [0.36, 0.52]", "0.124", "1.98", "5.1% / 0.50", "29.1%", "0.00 / 0.00", False),
        ("MGnify ΔG Diff (0 MS labels)", "0.730 [0.67, 0.80]", "0.557 [0.51, 0.61]", "−0.085", "2.14", "8.0% / 0.50", "79.6%", "0.00 / 0.00", False),
        ("Crystal ASA Cold / Warm-Start", "0.590 / 0.566", "0.600 / 0.653", "0.449", "1.56", "1.9% / 0.78", "27.2%", "0.20 / 0.70", False),
        ("Crystal SymbolicSP (3D+ESM-2)", "0.552 [0.52, 0.59]", "0.672 [0.64, 0.70]", "0.430", "1.53", "2.7% / 0.78", "55.1%", "0.00 / 0.00", False),
        ("NeuralSP 3D+ESM-2 (solo sym)", "0.534 [0.50, 0.57]", "0.709 [0.67, 0.74]", "0.452", "1.38", "2.6% / 0.83", "57.7%", "0.00 / 0.00", False),
        ("Flat GBDT (asym mutation-row)", "0.517 [0.49, 0.54]", "0.721 [0.70, 0.75]", "0.528", "1.54", "1.6% / 0.50", "30.9%", "0.23 / 0.95", False),
        ("Flat NeuralMLP (asym baseline)", "0.509 [0.48, 0.54]", "0.720 [0.70, 0.74]", "0.525", "1.33", "1.7% / 0.80", "38.2%", "0.17 / 0.79", False),
        ("H-ASA v0.5.0 Full (= ParEKI)", "0.514 [0.47, 0.56]", "0.723 [0.68, 0.76]", "0.465", "1.44", "2.6% / 0.81", "60.0%", "0.00 / 0.00", True),
    ]
    t1_data = [t1_hdr]
    for r in t1_rows:
        s_l = st["td_b"] if r[8] else st["td"]
        s_r = st["td_rb"] if r[8] else st["td_r"]
        t1_data.append([Paragraph(r[0], s_l)] + [Paragraph(x, s_r) for x in r[1:8]])

    t1 = Table(t1_data, colWidths=[1.66 * inch, 1.12 * inch, 1.12 * inch, 0.48 * inch, 0.38 * inch, 0.84 * inch, 0.46 * inch, 1.00 * inch])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TBL_HDR),
        ("BACKGROUND", (0, -1), (-1, -1), C_HILITE),
        ("LINEBELOW", (0, 0), (-1, -1), 0.45, C_TBL_RULE),
        ("LINEABOVE", (0, -1), (-1, -1), 0.9, C_TEAL),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.0),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(t1)
    story.append(Spacer(1, 4))

    story.append(Paragraph("Absolute Stability (ΔG) vs. Single-Mutation Effects (ΔΔG)", st["h2"]))
    story.append(Paragraph(
        "A Ridge + 3-seed MLP ensemble trained on ESM-2 650M embeddings over 34,778 leak-purged MGnify Stability domains (222 sequences purged for 8-mer overlap with MegaScale val/test) achieves strong absolute ΔG ranking on MGnify test (3,282 domains: ρ = 0.685, MAE = 1.256 kcal/mol, R² = 0.347). Direct zero-shot transfer of absolute ΔG to MegaScale suffers severe scaffold baseline shift (50 WTs: ρ = 0.331, R² = −0.945; pooled mutants R² = −0.215). Taking the exact state difference ΔΔG = Ĝ(x<sub>mut</sub>) − Ĝ(x<sub>wt</sub>) cancels this global offset—reaching per-protein ρ = 0.557 with 0.000 symmetry and zero MegaScale labels, earning 24.6% normalized fusion weight (raw 0.252) as H-ASA's second-largest orthogonal pillar (error r = 0.307 vs. NeuralSP).",
        st["body"],
    ))

    img2 = Image(str(FIG_DIR / "fig2_hasa_orthogonality_and_ablations.png"), width=W * 0.89, height=(W * 0.89) * (3.9 / 10.6))
    img2.hAlign = "CENTER"
    story.append(Spacer(1, 1))
    story.append(img2)
    story.append(Paragraph(
        "<b>Figure 2 | Orthogonal EKI fusion and burial-regime uncertainty calibration.</b> <b>a,</b> Normalized Tier 2B Contrast-Ridge weights (zero-intercept, fit on val_screen) across all five orthogonal pillars (10/10 pairs satisfy Lean 4 Thm 3 sub-min orthogonality). Fusing 3D+ESM-2 NeuralSP (46.4%), zero-MegaScale-label MGnify ΔG diff (24.6%), 3D-physics-only NeuralSP (13.4%), Crystal SymbolicSP (8.2%), and ESM-2 zero-shot (7.3%) lifts test_locked ρ from 0.709 to 0.723 and lowers MAE from 0.534 to 0.514 kcal/mol. <b>b,</b> Buried core (CN8 ≥ 8) remains 1.6× harder than exposed surface (MAE 0.61 vs. 0.38 kcal/mol); Law-of-Total-Variance σ detects catastrophic errors (|e| &gt; 2.0 kcal/mol) at AUROC = 0.812 (vs. 0.500 for Flat GBDT).",
        st["caption"],
    ))

    story.append(specialist_box(
        "FOR SPECIALISTS — LIVE 6-CYCLE H-ASA v0.5.0 EXECUTION TRACE &amp; RESIDUAL WHITENING",
        [
            "<b>End-to-end participation:</b> Cycle 1 dispatched 2A SymbolicASAWorker (Warm-Start; +17,548b raw gain, cfMAE 0.524), which Tier 0 hard-blocked for wt_self_mutation_bias (0.20) &amp; antisymmetry_violation (0.70). Cycle 2 dispatched 2C SymmetryReformulatorWorker (odd projection 0.5[f(x)−f(−x)]), accepted at +12,400b (cfMAE 0.551) as the prior-independent Crystal shadow. Cycle 3 detected the F43 representation ceiling and dispatched 2B ParallelEKIScoutWorker, accepting ContrastRidge (+4,980b, cfMAE 0.498, 0.000 symmetry). Cycle 4 ran Tier 3 CrystalFluidConsolidator, which Tier 0 rejected (−19.4b) since Crystal SymbolicSP was already fused inside Tier 2B. Cycle 5 tested 2D VisionaryRedTeamWorker (hard-blocked); Cycle 6 stopped cleanly (F42).",
            "<b>Whitening, compute &amp; GIGO audit:</b> Residual r<sub>BB</sub> dropped from 0.2247 (null) and 0.0849 (ESM-2) to 0.0000 after H-ASA. GIGO stress testing caught 100% of synthetic F31 echoes and rejected 100% of inverted EKI pillars with zero champion loss. Compute: 146 s H-ASA Full (34 s ParallelEKI-only; 75 s ESM-2 masked pass on 1× RTX 3060).",
        ],
        st, W,
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 3: DOMAINOME 1.0 CROSS-ASSAY TRANSFER, FIGURE 3, VERDICT TABLE
    # =========================================================================
    story.append(Paragraph("Cross-Assay Zero-Shot Transfer: Domainome 1.0 (Lehner Lab)", st["h2"]))
    story.append(Paragraph(
        "Evaluating all sequence-universal models on Domainome 1.0 cellular yeast abundance (aPCA; Beltran et al. Nature 2025; 535,051 missense variants across 521 human domains, 509 strictly 8-mer disjoint from MegaScale train; strictly zero Domainome labels) exposes both a transfer advantage of state potentials and a genuine cross-assay physics boundary.",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>State potentials beat flat models and orthogonal fusion wins Top-200 folding domains—but pure ESM-2 wins all 521 domains.</b> Naive NeuralSP (ρ = 0.446 [0.435, 0.459]; Top-200 0.548) and SymbolicSP (0.432) outperform Naive Flat GBDT (0.417; Top-200 0.522; self-bias 0.215), yet every standalone MegaScale model trails pure zero-shot ESM-2 650M LLR (all-domain ρ = 0.490 [0.478, 0.501]; Top-200 0.556). An equal-prior blend of ESM-2 + protease-factorized NeuralSP (0 Domainome labels) reaches <b>ρ = 0.573 on Top-200 high-quality folding domains</b> (+0.017 over ESM-2), while trailing ESM-2 on all 521 domains (0.472 vs. 0.490).",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>Mechanistic diagnosis of nuisance factorization (negative result preserved).</b> Broad X<sub>nuis</sub> (12 features including surface Δhydropathy) suffered collinearity—g<sub>nuis</sub> absorbed 29.5% of universal hydrophobic folding variance (dropping Domainome ρ to 0.313). Restricting X<sub>nuis</sub> strictly to the 6 protease cleavage sites (trypsin K/R, chymotrypsin F/W/Y/L) eliminated trypsin K/R residual bias (corr −0.047 → −0.009; +0.001 in ESM-2 blend), <i>but</i> removing MegaScale's negative chymotrypsin F/W/Y/L weight (−0.134) amplified mismatch against yeast cellular hydrophobic-degron toxicity (FWYL error jumped +0.208 → +0.306, standalone ρ = 0.358). Source-nuisance removal works when the target lacks that artifact (trypsin) and fails when the target carries a same-sign unmodeled nuisance (cellular degrons).",
        st["body"],
    ))

    img3 = Image(str(FIG_DIR / "fig3_domainome_transfer_and_future.png"), width=W * 0.92, height=(W * 0.92) * (3.95 / 11.0))
    img3.hAlign = "CENTER"
    story.append(Spacer(1, 1))
    story.append(img3)
    story.append(Paragraph(
        "<b>Figure 3 | Domainome 1.0 zero-shot transfer and ExperimentalDirectionHead roadmap.</b> <b>a,</b> Per-domain Spearman ρ across all 521 human domains (535k variants, 0 labels) and Top-200 high-quality folding domains. State potentials beat Flat GBDT, and ESM-2 + Protease-Only NF NeuralSP beats ESM-2 on Top-200 folds (0.573 vs. 0.555), while pure ESM-2 leads all 521 domains (0.490). <b>b,</b> ExperimentalDirectionHead $100k budgeted EIG plan (2.49× over narrow allocation), prioritizing cheap Wave-0 3D inverse folding and calorimetry while flagging small proteolysis repeats as collinear.",
        st["caption"],
    ))

    story.append(Paragraph("Locked Component &amp; Ablation Verdict Summary", st["h2"]))
    v_hdr = [
        Paragraph("Component / Locked Ablation", st["th"]),
        Paragraph("Verdict", st["th"]),
        Paragraph("What Happened on Real Homology-Disjoint Data", st["th"]),
    ]
    v_rows = [
        ("WT-Identity-Free State Potentials\n(vs. Flat GBDT &amp; Flat MLP)", "Major win\n(w/ boundary)", C_WIN,
         "Eliminated WT self-bias (0.23 → 0.000) &amp; antisymmetry error (0.95 → 0.000), lifted stabilizing recall (31–38% → 60.0%) &amp; Domainome transfer (+0.030 ρ vs. Flat GBDT); small 0.004 kcal/mol MAE gap vs. Flat MLP reflects fixed-WT-PDB packing asymmetry."),
        ("Tier 2B Parallel EKI Fusion\n(5 Orthogonal Pillars + LTV σ)", "Major win", C_WIN,
         "10/10 pairs passed Lean Thm 3 sub-min orthogonality; fused ρ = 0.723 (+0.014 over solo), MAE = 0.514 (−0.020), DetAUROC = 0.812, r_BB = 0.000; zero-MegaScale-label MGnify ΔG diff earned 24.6% weight."),
        ("Crystal Cold vs. Warm-Start &\nAll-Pairs + Tobit Ablations", "Clean win", C_WIN,
         "Warm-start improved inner ASA (0.590 → 0.566 MAE, 0.600 → 0.653 ρ, 0.691 → 0.776 DetAUC). All-pairs + Tobit improved NeuralSP across every metric (MAE 0.537 → 0.534, ρ 0.705 → 0.709, StabRec 54.0% → 57.7%)."),
        ("H-ASA Full vs. ParallelEKI_Only\n(Inner SANSession + Tier 3)", "Honest\nboundary", C_WARN,
         "Identical test point accuracy (0.514 MAE / 0.723 ρ): Tier 0 rejected consolidating weaker inner ASA (0.582) onto 5-pillar Parallel EKI. Inner ASA's verified role was the prior-independent Crystal shadow for Active Doubt / GIGO defense."),
        ("Red Plenty Mixer vs.\nNovozhilov Hard Partitioning", "Mixed /\nNegative", C_NEG,
         "Red Plenty group-robust Kantorovich mixer lowered val_screen worst-group MSE (0.893 → 0.886, α=0.25). Hard 6-regime Novozhilov splitting fragmented training data and hurt test accuracy (0.558 vs. pooled 0.552 MAE; ρ 0.661 vs. 0.672)."),
        ("Residual Nuisance Factorization\n(Domainome 1.0 Transfer)", "Negative\nresult", C_NEG,
         "Broad X_nuis stole hydropathy (ρ 0.313); protease-only X_nuis eliminated trypsin K/R bias (−0.047 → −0.009) but amplified yeast hydrophobic-degron mismatch (FWYL +0.208 → +0.306, ρ 0.358)."),
    ]
    v_data = [v_hdr]
    for comp, verd, vcol, desc in v_rows:
        vp = Paragraph(f"<font color='{vcol.hexval()}'><b>{verd.replace(chr(10), '<br/>')}</b></font>", st["td"])
        v_data.append([Paragraph(comp.replace("\n", "<br/>"), st["td_b"]), vp, Paragraph(desc, st["td"])])

    vt = Table(v_data, colWidths=[1.72 * inch, 0.84 * inch, W - 2.56 * inch])
    vt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), C_TBL_HDR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, C_SOFT_BG]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.45, C_TBL_RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(vt)

    story.append(PageBreak())

    # =========================================================================
    # PAGE 4: FUTURE DIRECTIONS, CREDIT TO PRIOR SCIENCE, 2-COL VERBATIM PROMPT, FOOTER
    # =========================================================================
    story.append(Paragraph("Open Boundaries &amp; Future Directions (Backed by H-ASA ExperimentalDirectionHead)", st["h2"]))
    story.append(Paragraph(
        "Cross-fitted, superfamily-disjoint oblique residual projections on val_confirm (zero peeking at test_locked; 64-permutation null p = 0.0154 for all four signals) diagnosed where H-ASA v0.5.0 still errs: buried steric volume clashes load onto the representation ceiling (+0.194) and buried-core tails (+0.179); AlphaFold structural uncertainty (1 − pLDDT) loads onto scaffold generalization and missing 3D context (+0.623); and surface protease features load onto cross-assay transfer (+0.433). Running ExperimentalDirectionHead (25% GIGO discount on assumed priors; $100k budget → 1.917 bits EIG, 2.49× over narrow allocation) yields four concrete directions:",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>(a) Highest-value existing data &amp; representations to ingest first (Wave 0, $4,550, +1.120 bits; estimated_cross_fitted):</b> "
        "(1) Extract WT-masked 3D inverse-folding log-probabilities (ProteinMPNN / ESM-IF1) on the 298 AlphaFold PDBs ($150, +0.551b, 36.74 util/$10k, 81.5% angle-break efficiency); "
        "(2) ingest non-proteolysis calorimetry benchmarks (ProThermDB / ThermoMutDB; $700, +0.367b, 86.8% angle efficiency) to anchor large multi-domain folds; "
        "(3) compute explicit mutant sidechain repacking / local backbone relaxation (Rosetta/Boltz/AF3; $3,700, +0.202b) on buried clash tails.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>(b) Highest-marginal-utility wet-lab experiments &amp; collinear repeats to avoid (Wave 1, $93k, +0.798 bits; assumed):</b> "
        "Target stabilizing-enriched multi-assay DMS pairing nanoDSF thermal melts with cellular abundance ($61k, +0.423b, 99.1% angle efficiency) and explicit-water alchemical FEP probes on catastrophic buried outliers ($32k, +0.375b). "
        "<b>Avoid</b> repeating small (&lt;72 aa) cDNA proteolysis domains (0.0005 util/$10k—73,000× lower marginal value than 3D inverse folding).",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>(c) High-upside over-the-horizon exploratory probes (Weitzman Pandora's Box, $25k sequential probe budget):</b> "
        "(1) Short explicit-water FEP on top-50 buried outliers (p=0.35, probe $4.5k, z<sub>Weitzman</sub> = $62.1k), (2) buried-core double-mutant thermodynamic cycles (p=0.30, probe $7k, z = $41.7k), and (3) mutant 3D repacking pilots (p=0.60, probe $900, z = $30.5k)—all gated strictly on unwarped superfamily-disjoint confirmation.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>(d) Unresolved modeling &amp; theoretical walls:</b> "
        "(1) Replace static WT-PDB context c<sub>i</sub> with symmetric pair-relaxed context c<sub>i</sub>(A,B) = c<sub>i</sub>(B,A) to close the 0.029 kcal/mol buried-core MAE gap against asymmetric flat MLPs while keeping 0.000 symmetry; "
        "(2) replace single-source nuisance subtraction with two-assay modeling separating proteolysis from cellular hydrophobic-degron toxicity; "
        "(3) re-test inner ASA once 3D inverse-folding &amp; repacking features lift the representation ceiling.",
        st["bullet"],
    ))

    story.append(Paragraph("Credit to Prior Science (Collegial Attribution)", st["h2"]))
    story.append(Paragraph(
        "This study relies on primary experimental and computational benchmarks: MegaScale cDNA-display proteolysis stability (Tsuboyama et al., <i>Nature</i> 2023) and MGnify Stability (Rocklin laboratory); Domainome 1.0 human domain abundance (Beltran et al., <i>Nature</i> 2025, Lehner laboratory); ESM-2 protein language models (Lin et al., <i>Science</i> 2023) and masked-marginal scoring (Meier et al., <i>NeurIPS</i> 2021); Miyazawa–Jernigan contact potentials (<i>J. Mol. Biol.</i> 1996); fixed-backbone antisymmetry studies (Pucci et al., <i>Bioinformatics</i> 2018; Usmanova et al., 2018); 3D inverse-folding stability transfer (ThermoMPNN, Dieckhaus et al., <i>PNAS</i> 2024; Stability Oracle, Diaz et al., <i>Nat. Commun.</i> 2024); and optimal-planning / feedback-cost theory (Kantorovich, 1959; Novozhilov, 1967). No novelty or breakthrough claims are made; all findings and negative results are submitted for independent evaluation.",
        st["ref"],
    ))

    # 2-Column 100% Verbatim Mission Prompt Box
    story.append(Spacer(1, 2))
    story.append(Paragraph("Relevant User Prompt (Appended Verbatim)", st["spec_title"]))
    p_tbl = Table(
        [[Paragraph(_esc(VERBATIM_PROMPT_COL1), st["prompt"]), Paragraph(_esc(VERBATIM_PROMPT_COL2), st["prompt"])]],
        colWidths=[W * 0.50, W * 0.50],
    )
    p_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_PROMPT_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, C_RULE),
        ("LINEBEFORE", (1, 0), (1, 0), 0.4, C_RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5.5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(p_tbl)

    # 2-Column Signature & SHA-256 Provenance Footer
    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=0.6, color=C_RULE, spaceAfter=3))
    sig_left = Paragraph(
        "<b>Provenance &amp; Reproducibility</b><br/>"
        "Repo: jutaipal/self-abstracting-networks · Branch: protein-folding-hasa-v050<br/>"
        "Base tag: hasa-v0.5.0 (2ae6d79) · H-ASA v0.5.0 · Tests: 116/116 green<br/>"
        "Hardware: 1× RTX 3060, i9-13900KS · Paid API: $0.00 · Seed: 42",
        st["sig"],
    )
    sig_right = Paragraph(
        "<b>Raw Dataset SHA-256 Prefixes (Strict Zero-Leakage Vaults)</b><br/>"
        "megascale train0: d12e8a865e52fc9a · val0: 2fb0c40731275cc1<br/>"
        "test0: 143813ce81bfefb7 · mgnify: f0e146fab1e2fd32 · domainome: d51e28772201eb05<br/>"
        "Agent Dossier: HASA_v050_Protein_Folding_Stability_Agent_Report.md",
        st["sig"],
    )
    sig_tbl = Table([[sig_left, sig_right]], colWidths=[W * 0.49, W * 0.51])
    sig_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (0, -1), 10),
        ("RIGHTPADDING", (1, 0), (1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(sig_tbl)

    doc.build(story, onFirstPage=footer_canvas, onLaterPages=footer_canvas)
    print(f"Compiled {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
