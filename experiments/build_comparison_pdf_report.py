"""Build the airy 4-page Nature/Science-style Comparison & HASA Report PDF."""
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
PDF_OUT = REPO_ROOT / "SAN_vs_Manual_ZeroShot_Comparison_Report.pdf"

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
    d = json.loads((RESULTS_DIR / "san_vs_manual_thermostack_comparison.json").read_text())
    m2 = json.loads((RESULTS_DIR / "mission2_protein_stability_results.json").read_text())
    prov = m2["provenance"]
    disj = d["scoreboard_strict_disjoint_20_proteins"]
    od = d["overfit_memorization_detector"]
    sym = d["san_physics_symmetry_probes"]

    margin_x = 0.72 * inch
    usable_w = letter[0] - 2 * margin_x

    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=0.56 * inch,
        bottomMargin=0.50 * inch,
        title="Autonomous SAN vs. Manual ThermoStack-SAN and the HASA Architecture",
        author="Antigravity Agent — Self-Abstracting Networks (unified-self-abstractor-api)",
    )

    base = getSampleStyleSheet()
    st_kicker = ParagraphStyle("kicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.7, textColor=TEAL, leading=10, spaceAfter=4)
    st_title = ParagraphStyle("title", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=18.0, textColor=INK, leading=21.5, spaceAfter=5)
    st_deck = ParagraphStyle("deck", parent=base["Normal"], fontName="Helvetica", fontSize=9.6, textColor=SLATE, leading=13.5, spaceAfter=9)

    st_kpi_num = ParagraphStyle("knum", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=14.6, textColor=TEAL, alignment=TA_CENTER, leading=17.6, spaceAfter=2)
    st_kpi_lbl = ParagraphStyle("klbl", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.0, textColor=INK, alignment=TA_CENTER, leading=10.2)
    st_kpi_sub = ParagraphStyle("ksub", parent=base["Normal"], fontName="Helvetica", fontSize=7.4, textColor=MUTED, alignment=TA_CENTER, leading=9.5)

    st_h2 = ParagraphStyle("h2", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=11.1, textColor=INK, leading=14.0, spaceBefore=7, spaceAfter=4.0)
    st_body = ParagraphStyle("body", parent=base["Normal"], fontName="Helvetica", fontSize=9.0, textColor=BODY, leading=12.9, alignment=TA_LEFT, spaceAfter=5.0)
    st_step = ParagraphStyle("step", parent=st_body, leftIndent=14, firstLineIndent=-14, spaceAfter=3.6)
    st_bullet = ParagraphStyle("bullet", parent=st_body, leftIndent=11, firstLineIndent=-8, spaceAfter=4.2)
    st_cap = ParagraphStyle("cap", parent=base["Normal"], fontName="Helvetica", fontSize=7.8, textColor=SLATE, leading=10.6, alignment=TA_LEFT, spaceBefore=4, spaceAfter=5)

    st_spec_hdr = ParagraphStyle("shdr", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.2, textColor=TEAL, leading=10.8, spaceAfter=2.5)
    st_spec_b = ParagraphStyle("sb", parent=base["Normal"], fontName="Helvetica", fontSize=7.95, textColor=BODY, leading=10.8, leftIndent=9, firstLineIndent=-7, spaceAfter=2.6)

    st_ref = ParagraphStyle("ref", parent=base["Normal"], fontName="Helvetica", fontSize=8.1, textColor=BODY, leading=11.1, leftIndent=10, firstLineIndent=-7, spaceAfter=3.2)
    st_prompt = ParagraphStyle("pr", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=7.5, textColor=SLATE, leading=10.0, spaceAfter=2.3)
    st_sig = ParagraphStyle("sig", parent=base["Normal"], fontName="Helvetica", fontSize=7.6, textColor=SLATE, leading=10.2)

    story = []

    # =========================================================================
    # PAGE 1 — MASTHEAD, 3 KPI CARDS, PLAIN-LANGUAGE COMPARISON & FIG 1
    # =========================================================================
    story.append(Paragraph("COMPARISON BRIEF  •  AUTONOMOUS SAN VS. MANUAL CUSTOM STACK  •  HASA BLUEPRINT", st_kicker))
    story.append(Paragraph("Autonomous Self-Abstraction vs. Manual Multi-Pillar Physics—and How HASA Unifies Them", st_title))
    story.append(Paragraph(
        "Comparing our autonomous 40-parameter SAN stack head-to-head against the manually prompted ThermoStack-SAN custom stack "
        "on identical MegaScale folds shows that the manual stack won decisively with zero overfit flags—yet 40-parameter SAN still "
        "adds orthogonal signal, revealing the exact architectural recipe for a Hierarchical Agentic Self-Abstractor (HASA).",
        st_deck,
    ))

    kpi_tbl = Table(
        [[
            [Paragraph("0.499 kcal/mol", st_kpi_num), Paragraph("Manual ThermoStack-SAN", st_kpi_lbl), Paragraph("18 cluster-disjoint folds, 0 overfit flags", st_kpi_sub)],
            [Paragraph("partial r = +0.20", st_kpi_num), Paragraph("40p SAN orthogonality", st_kpi_lbl), Paragraph("still trims ThermoStack tail errors (98.83%)", st_kpi_sub)],
            [Paragraph("0.461 / 99.17%", st_kpi_num), Paragraph("ThermoStack + ESM3dG", st_kpi_lbl), Paragraph("strict LOCO MAE & CatRes (partial r +0.38)", st_kpi_sub)],
        ]],
        colWidths=[usable_w / 3.0] * 3,
    )
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), KPI_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("LINEBEFORE", (1, 0), (2, 0), 0.6, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 8.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 7))

    story.append(Paragraph("The Two Experiments, Side by Side", st_h2))
    story.append(Paragraph(
        "Two independent research threads tackled the exact same zero-shot protein stability problem—predicting single-mutation "
        "ΔΔ<i>G</i> on Rocklin-lab MegaScale (28,172 test mutants across 28 unseen folds) without experimental labels from the "
        "target protein—using very different levels of agentic freedom:",
        st_body,
    ))
    story.append(Paragraph(
        "<b>1. Autonomous SAN stack (40–43 parameters):</b> Started strictly from 28 coarse AlphaFold Cβ/biophysical descriptors, "
        "used an adversarial residual critic (<i>r</i><sub>BB</sub>) + cluster-disjoint Kraft MDL + <i>san.visionary</i> to "
        "discover 6–9 explicit thermodynamic laws and a 4-parameter physical variance law.",
        st_step,
    ))
    story.append(Paragraph(
        "<b>2. Manually prompted custom stack (ThermoStack-SAN):</b> Recruited the lab's full multi-repo physics and ML toolkit—"
        "ProteinMPNN (0.02/0.20/0.30 Å), <i>TFin3D</i> GIST explicit-water &amp; correlated rotamer voxels, <i>Autoseed-Per|Mut</i> "
        "MD, ESM2-650M + <i>lovers</i> reversible contrast (esm2 − mpnn), MGnify count-space hyperspheres, Domainome affine "
        "co-training with degron subtraction, and exact fixed-backbone antisymmetry (<i>f</i>(mut) − <i>f</i>(wt)).",
        st_step,
    ))
    story.append(Paragraph(
        "<b>3. Locked apples-to-apples &amp; overfit audit:</b> We aligned all 28,172 test mutants to machine precision "
        "(8.9 × 10<sup>−16</sup>), isolated the <b>18 strictly cluster-disjoint proteins</b> (19,784 mutants) unseen at the "
        "cluster level by <i>both</i> stacks, and ran our finished model-agnostic Overfit &amp; Memorization Detector on every predictor.",
        st_step,
    ))

    story.append(Spacer(1, 3))
    img1 = Image(str(FIG_DIR / "cmp_fig1_disjoint_and_overfit.png"), width=usable_w, height=usable_w * (3.60 / 10.2))
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | Strictly cluster-disjoint MegaScale scoreboard and overfit/memorization detector map.</b> "
        "<b>a,</b> On the 18 proteins (19,784 mutants) strictly disjoint from every training cluster in <i>both</i> stacks, "
        "manual <i>ThermoStack-SAN Grand</i> (0.499 MAE, ρ = 0.81) and even pure-3D <i>ThermoStack A2</i> (0.513, ρ = 0.79) "
        "outperform 1.4B ESM3dG (0.535), 1.7M ThermoMPNN (0.536), 650M SaProtdG (0.546), and 40p SAN (0.616). "
        "<b>b,</b> Plotting dynamic-range fidelity (StdRat, ideal = 1.0) against Natural − De Novo MAE gap separates the "
        "zero-flag CLEAN zone (<i>ThermoStack Grand</i>, <i>ThermoStack A2 3D</i>, <i>ThermoMPNN</i>) from scaffold-familiar PLMs "
        "(ESM3dG, SaProtdG), severe effect suppression (ProteinDPO), and SAN's symmetry/prior flags.",
        st_cap,
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 2 — DID MANUAL WIN? OVERFIT DETECTOR & ORTHOGONALITY, FIG 2 & TABLE
    # =========================================================================
    story.append(Paragraph("Did the Manual Stack Find a Better Solution—and Is There Still Orthogonal Signal?", st_h2))
    story.append(Paragraph(
        "<b>1. Yes—ThermoStack-SAN is decisively better, and genuinely clean:</b> On the 18 strictly cluster-disjoint proteins, "
        "<i>ThermoStack-SAN Grand</i> reaches 0.499 kcal/mol MAE, ρ = 0.807, 98.55% catastrophic resistance, and 0.861 "
        "catastrophic-detection AUROC—beating 40p SAN by 0.117 kcal/mol and beating 1.4B ESM3dG by 0.036 kcal/mol. Crucially, "
        "even its pure-3D arm (<i>A2_3D</i>, zero PLM/MGnify/Domainome) hits 0.513 MAE with <b>0 overfit flags</b> and a flat "
        "Natural − De Novo gap (−0.019), proving the gain is real local 3D water/rotamer/backbone physics—not scaffold leakage. "
        "By contrast, our finished Overfit Detector honestly flagged 3 structural defects in 40p SAN (WT self-bias = 0.378, "
        "antisymmetry bias = −1.466, 89.9% stabilizing sign inversion), even though SAN strongly uses 3D context (+30.8% MAE "
        "increase under within-protein 3D shuffling).",
        st_body,
    ))
    story.append(Paragraph(
        "<b>2. Yes—meaningful orthogonality exists at two levels:</b> First, even on top of <i>ThermoStack-SAN Grand</i>, 40p SAN "
        "retains positive residual correlation (<b>partial <i>r</i> = +0.20</b> on Disj18; +0.18 on All28), nudging strict LOCO "
        "pooled <i>r</i> (0.765 → 0.774), CatRes (98.65% → 98.83% on All28), and NLL (1.350 → 1.332 bits when combining "
        "uncertainties). Second, <i>ThermoStack-SAN + ESM3dG</i> exhibits massive mutual orthogonality (<b>partial <i>r</i> = +0.38</b>), "
        "jumping to <b>0.461 MAE, ρ = 0.826, and 99.17% CatRes</b>—showing that 3D atomic/solvent physics and 1.4B evolutionary "
        "co-variation remain genuinely complementary.",
        st_body,
    ))

    img2 = Image(str(FIG_DIR / "cmp_fig2_orthogonality_and_symmetry.png"), width=usable_w * 0.94, height=(usable_w * 0.94) * (3.55 / 10.2))
    img2.hAlign = "CENTER"
    story.append(img2)
    story.append(Paragraph(
        "<b>Figure 2 | Strict LOCO orthogonality blends and asymmetric sign-inversion diagnostics.</b> "
        "<b>a,</b> Blending 40p SAN with <i>ThermoStack-SAN</i> trims catastrophic errors (98.65% → 98.83% CatRes, partial <i>r</i> = +0.20), "
        "while blending <i>ThermoStack-SAN</i> with 1.4B ESM3dG reaches 0.461 MAE and 99.17% CatRes (partial <i>r</i> = +0.38). "
        "<b>b,</b> Asymmetric sign inversion separates stabilizing-prior blindness in 40p SAN / MLP (81–90% StabInv) from "
        "destabilizing over-optimism in PLMs (2.6–3.1% DestInv) and the balanced, antisymmetric fidelity of <i>ThermoStack-SAN</i> "
        "(44% StabInv, 0.5% DestInv, 0.000 fixed-backbone antisymmetry error).",
        st_cap,
    ))

    # Compact apples-to-apples + Overfit Detector table!
    t_rows = [["Model (18 Disjoint Folds & Full Overfit Audit)", "Disj18 MAE", "Disj18 ρ", "CatRes", "StdRat", "Stab/Dest Inv", "DetAUC", "Flags"]]
    order_t = [
        ("SAN_PureBiophys_ASA", "SAN PureBiophys ASA (40p, auto)"),
        ("f_BB_NoASA", "f_BB MLP baseline (228k p)"),
        ("Published_ProteinDPO", "ProteinDPO (published)"),
        ("Published_ThermoMPNN", "ThermoMPNN (1.7M 3D-GNN)"),
        ("Published_SaProtdG", "SaProtdG (650M PLM)"),
        ("Published_ESM3dG", "ESM3dG (1.4B PLM)"),
        ("ThermoStack_A2_3D", "ThermoStack A2 (3D water+MD)"),
        ("ThermoStack_Grand", "ThermoStack-SAN Grand (11×)"),
    ]
    for k, lbl in order_t:
        r = disj[k]
        o = od[k]
        t_rows.append([
            lbl,
            f"{r['prot_mae']:.3f}",
            f"{r['prot_rho']:.3f}",
            f"{100*r['cat_resistance_2kcal']:.2f}%",
            f"{o['effect_std_ratio']:.2f}",
            f"{100*o['pos_sign_inversion_rate']:.0f}% / {100*o['neg_sign_inversion_rate']:.1f}%",
            f"{r['cat_detection_auroc']:.2f}",
            "CLEAN (0)" if o["n_flags"] == 0 else f"{o['n_flags']} flags",
        ])
    t_main = Table(t_rows, colWidths=[usable_w * 0.34, usable_w * 0.09, usable_w * 0.08, usable_w * 0.09, usable_w * 0.08, usable_w * 0.13, usable_w * 0.08, usable_w * 0.11])
    t_main.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.3),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.8),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor("#E5E7EB")),
        ("LINEBELOW", (0, 6), (-1, 6), 0.8, RULE),
        ("BACKGROUND", (0, 7), (-1, 8), HI_ROW),
        ("FONTNAME", (0, 8), (-1, 8), "Helvetica-Bold"),
        ("TEXTCOLOR", (7, 4), (7, 4), GREEN),
        ("TEXTCOLOR", (7, 7), (7, 8), GREEN),
    ]))
    story.append(t_main)
    story.append(Spacer(1, 5))

    spec_box = Table(
        [[Paragraph("FOR SPECIALISTS — CLUSTER-OVERLAP AUDIT & 6 EXTERNAL BLIND VAULTS", st_spec_hdr)],
         [Paragraph(
             "• <b>Split fairness:</b> Upstream MegaScale CV (used by ThermoMPNN &amp; ThermoStack-SAN) has 0 PDB overlap with test "
             "but shares 4 <i>WT_cluster</i>s (9, HEEH, HHH, hall; 10/28 test proteins). Evaluating strictly on the <b>18 unseen-cluster "
             "proteins (19,784 muts)</b> confirms ThermoStack-SAN's lead is even wider against 1.4B ESM3dG (0.499 vs. 0.535 MAE) "
             "and 650M SaProtdG (0.546), with zero Natural − De Novo jump (+0.006 vs. +0.110 / +0.122).",
             st_spec_b,
         )],
         [Paragraph(
             "• <b>External blind confirmation (zero MegaScale overlap):</b> ThermoStack-SAN also beat ThermoMPNN across all 5 "
             "independent external vaults: S669 (<i>r</i> 0.457 vs 0.423), Ssym inverse (RMSE 1.31 vs 1.51, 2× lower bias +0.36 vs +0.70), "
             "FireProt-HF (<i>r</i> 0.674 vs 0.648), ProteinGym Human VAMP-seq (macro ρ 0.633 vs 0.521), and Domainome Unseen-Pfam (0.635 vs 0.569).",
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
    # PAGE 3 — THE 6 ORTHOGONAL UNLOCKS & THE HASA ARCHITECTURE (FIG 3)
    # =========================================================================
    story.append(Paragraph("Why the Manual Stack Won—and How HASA Automates All Six Unlocks", st_h2))
    story.append(Paragraph(
        "The single-level autonomous <i>SANSession</i> hit a hard representation ceiling—not because Kraft MDL or residual whitening "
        "failed (it whitened 60% of <i>r</i><sub>BB</sub>), but because a single feature-combiner loop cannot step outside its "
        "fixed 28-column input table, rewrite its own symmetry head, or recruit pretrained 3D-water and evolutionary tools from "
        "sibling repositories. Every gain of the manual stack maps cleanly onto a distinct specialist capability inside a "
        "<b>Hierarchical Agentic Self-Abstractor (HASA)</b>:",
        st_body,
    ))

    st_tc = ParagraphStyle("tc", parent=base["Normal"], fontName="Helvetica", fontSize=7.55, textColor=BODY, leading=9.9)
    st_tb = ParagraphStyle("tb", parent=st_tc, fontName="Helvetica-Bold")
    st_th = ParagraphStyle("th", parent=st_tc, fontName="Helvetica-Bold", textColor=colors.white)

    u_raw = [
        ("1. Exact antisymmetry<br/>f(mut) − f(wt) head", "WT self-bias = 0.378 &amp; antisym = −1.47 (flagged!)", "Exact 0.000 fixed-backbone antisym &amp; self-bias", "Tier 2C · Symmetry &amp; Loss Reformulator"),
        ("2. Cross-repo 3D/water/<br/>rotamer/PLM pillars", "Locked to 28 coarse Cβ scalar PDB counts", "Recruited MPNN, TFin3D GIST water, Per|Mut MD, ESM2", "Tier 2B · Cross-Repo Prior Scout"),
        ("3. All-pairs permutations<br/>+ Tobit censored NLL", "89.9% stabilizing sign inversion (prior trap)", "10× stabilizing supervision → StabInv cut to 44%", "Tier 2C · Symmetry &amp; Loss Reformulator"),
        ("4. Assay nuisance<br/>disentanglement", "Seq-only Domainome stayed below BLOSUM62", "Affine head + hypersphere yeast-degron subtraction", "Tier 2A/2C · Residual Hypersphere Audit"),
        ("5. Cross-modal BGC +<br/>calibrated ensemble σ", "4p physical σ hit DetAUC 0.74 (neural MLP inverted)", "Native ensemble + 3D/Seq BGC hit DetAUC 0.86", "Tier 3 · Crystal ↔ Fluid Consolidator"),
        ("6. 6 locked external<br/>homology-clean vaults", "MegaScale + MGnify + seq-only Domainome", "Added S669, Ssym, FireProt-HF, ProteinGym VAMP", "Tier 0/2D · Vault Commander &amp; Red-Teamer"),
    ]
    u_rows = [[Paragraph("Unlock Found Manually", st_th), Paragraph("Autonomous SAN Bottleneck", st_th), Paragraph("Manual ThermoStack-SAN Solution", st_th), Paragraph("HASA Specialist Owner", st_th)]]
    for a1, a2, a3, a4 in u_raw:
        u_rows.append([Paragraph(a1, st_tb), Paragraph(a2, st_tc), Paragraph(a3, st_tc), Paragraph(a4, ParagraphStyle("t4", parent=st_tb, textColor=TEAL))])
    u_tbl = Table(u_rows, colWidths=[usable_w * 0.21, usable_w * 0.26, usable_w * 0.30, usable_w * 0.23])
    u_st = [
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor("#E5E7EB")),
    ]
    for ri in range(2, len(u_rows), 2):
        u_st.append(("BACKGROUND", (0, ri), (-1, ri), ROW_ALT))
    u_tbl.setStyle(TableStyle(u_st))
    story.append(u_tbl)
    story.append(Spacer(1, 6))

    img3 = Image(str(FIG_DIR / "cmp_fig3_hasa_architecture.png"), width=usable_w, height=usable_w * (3.70 / 10.2))
    story.append(img3)
    story.append(Paragraph(
        "<b>Figure 3 | Architecture of the Hierarchical Agentic Self-Abstractor (HASA).</b> "
        "Combining <i>Auftragstaktik</i> (mission-type intent with inviolable vaults and zero micro-management) with "
        "<i>reasoning_helper</i> failure-mode auditing and SAN's mathematical guards (Kraft Destructor + Overfit Detector) lets "
        "Tier 1 route every round's bottleneck—symbolic whitening (2A), cross-repo pillar scouting (2B), symmetry/loss reformulation "
        "(2C), or beyond-horizon visionary escape &amp; external red-teaming (2D)—while Tier 3 consolidates fluid accuracy and crystal physics.",
        st_cap,
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 4 — CONCRETE HASA DESIGN RULES, ATTRIBUTION, PROMPTS & PROVENANCE
    # =========================================================================
    story.append(Paragraph("How to Build HASA: Auftragstaktik + Reasoning Helper + SAN Guards", st_h2))
    story.append(Paragraph(
        "Why did a human-prompted agent outperform a fixed single-loop self-abstractor? Not because humans micro-managed weights, "
        "but because the user issued <b>mission-type intent</b> (<i>\"use the stack... just make a better predictor\"</i>) while "
        "leaving the agent free to diagnose bottlenecks, cross repository boundaries, and discard weak abstractions. HASA "
        "institutionalizes that exact loop in four minimal, auditable rules:",
        st_body,
    ))
    story.append(Paragraph(
        "• <b>1. Auftragstaktik separation of powers (Tier 0 vs. Tier 2):</b> Tier 0 owns ONLY the locked multi-vault "
        "scoreboards, homology-clean splits, physical invariants (exact antisymmetry, zero self-bias), and immutable acceptance "
        "gates (<i>san.guards.kraft</i> + <i>san.eval.detect_overfitting_and_memorization</i>). Tier 2 workers have full tactical "
        "autonomy to replace any model, loss, or representation—nothing below Tier 0 is sacred—but <i>no</i> worker can touch test "
        "vaults or waive an Overfit Detector or Kraft Destructor rejection.",
        st_bullet,
    ))
    story.append(Paragraph(
        "• <b>2. Diagnostic routing via reasoning_helper + Overfit Detector (Tier 1):</b> Instead of blindly running more rounds "
        "of one solver, Tier 1 reads the live diagnostic vector after each round: high residual <i>r</i><sub>BB</sub> (&gt;5%) "
        "dispatches <b>2A (Symbolic ASA)</b>; low <i>r</i><sub>BB</sub> (&lt;3.5%) with high MAE triggers <b>2B (Cross-Repo Prior "
        "Scout)</b> to recruit external 3D/evolutionary tools; any Overfit Detector flag (e.g., <i>antisymmetry_violation</i>, "
        "<i>positive_effect_blindness</i>, <i>ood_uncertainty_inversion</i>) dispatches <b>2C (Symmetry &amp; Loss Reformulator)</b>; and "
        "stall/slop triggers <b>2D (<i>san.visionary</i> Warp-11 + external vault red-teaming)</b>.",
        st_bullet,
    ))
    story.append(Paragraph(
        "• <b>3. Bidirectional Crystal ↔ Fluid consolidation (Tier 3):</b> Rather than forcing a false choice between a 40-parameter "
        "equation and an 11-model multi-pillar ensemble, Tier 3 maintains both in lockstep: fluid multi-pillar discoveries "
        "(e.g., <i>ThermoStack-SAN</i>'s GIST water, rotamer entropy, and yeast surface degrons) are continuously distilled back "
        "into declarative SAN crystal laws, while crystal laws and physical variance probes supply zero-leakage priors, "
        "orthogonality checks, and catastrophic-error guards to the fluid tier.",
        st_bullet,
    ))

    story.append(Paragraph("Credit to Prior Science & Internal Lab Stack", st_h2))
    story.append(Paragraph(
        "• <b>External benchmarks &amp; published predictors:</b> Tsuboyama et al. (MegaScale, <i>Nature</i> 2023); Cho, Tsuboyama, "
        "Rocklin, Ovchinnikov et al. (MGnify Stability &amp; ESM3dG/SaProtdG, Zenodo 19411306); Beltran et al. (Domainome 1.0, "
        "<i>Nature</i> 2025); Dieckhaus et al. (ThermoMPNN, <i>PNAS</i> 2024); Diaz et al. (Stability Oracle thermodynamic "
        "permutations, <i>Nat. Commun.</i> 2024); Widatalla et al. (ProteinDPO, 2024); Lin et al. (ESM-2, <i>Science</i> 2023).",
        st_ref,
    ))
    story.append(Paragraph(
        "• <b>Internal stack &amp; governance frameworks compared:</b> <i>ThermoStack-SAN</i> (scratch/ddg-predictor, commit 4ed58b3), "
        "<i>TFin3D</i> (v4/v5 GIST water &amp; correlated rotamer), <i>Autoseed-Per|Mut</i> MD, <i>lovers</i> reversible "
        "contrast &amp; BGC diagnostics, <i>reasoning_helper</i> (F03–F47 audits &amp; MaturityPolicy), and <i>auftragstaktik-mission</i>.",
        st_ref,
    ))

    story.append(Paragraph("Relevant User Prompts", st_h2))
    prompt_box = Table(
        [[Paragraph(
            "1. <i>\"OK, finish the work on overfit detector, use it and make new PDF report that includes all we have done since the "
            "original was made. Then please, can you compare to the manually prompted thread with custom stack that was potentially "
            "useful, 'Design zero shot...'? did it find a better solution? write report of the comparison in the PDF style.\"</i>",
            st_prompt,
        )],
         [Paragraph(
             "2. <i>\"Once you have given me the link, check if the manual was better or found orthogonal solutions (I am hoping so), "
             "how can we build the self-abstractor stack so that it accomplishes all that? hierarchical agentic self abstractor, using "
             "auftragstaktik or reasoning helper style agent hierarchy? HASA?\"</i>",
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

    sig_left = Paragraph(
        "<b>Signed:</b> Antigravity Agent (Google DeepMind) — Self-Abstracting Networks<br/>"
        "<b>Repo / Branch:</b> jutaipal/self-abstracting-networks · unified-self-abstractor-api<br/>"
        "<b>Agent Companion Dossier:</b> <i>SAN_vs_Manual_ZeroShot_Agent_Report.md</i><br/>"
        f"<b>Date:</b> 2026-12-30  •  <b>Hardware:</b> {prov['device']} ($0.00 API)",
        st_sig,
    )
    sig_right = Paragraph(
        "<b>Comparison Provenance:</b><br/>"
        "Autonomous SAN: unified-self-abstractor-api (seed=2026)<br/>"
        "Manual Stack: scratch/ddg-predictor @ 4ed58b3 (read-only)<br/>"
        "Alignment: 28,172/28,172 muts (max diff 8.9e-16) · 0 novelty claims",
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
    print(f"Built 4-page Comparison & HASA Report PDF -> {PDF_OUT} ({PDF_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
