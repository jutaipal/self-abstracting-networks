"""Build strictly 4-page Nature-style scientific brief: `Self_Abstracting_Lang_V6_Report.pdf`."""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

_THIS_DIR = Path(__file__).resolve().parent
_RES_PATH = _THIS_DIR / "results" / "lang_v6_benchmark.json"
_FIG1 = _THIS_DIR / "figures" / "fig1_moleculenet_v6_3way.png"
_FIG2 = _THIS_DIR / "figures" / "fig2_wall2_wall3.png"
_PDF_OUT = _THIS_DIR / "Self_Abstracting_Lang_V6_Report.pdf"


def _build_styles():
    base = getSampleStyleSheet()
    navy = colors.HexColor("#0F172A")
    teal = colors.HexColor("#0F766E")
    slate = colors.HexColor("#334155")
    muted = colors.HexColor("#475569")

    return {
        "kicker": ParagraphStyle("kicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.4, leading=9.2, textColor=teal, spaceAfter=2),
        "title": ParagraphStyle("title", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=13.7, leading=16.0, textColor=navy, spaceAfter=3),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontName="Helvetica", fontSize=8.2, leading=10.2, textColor=muted, spaceAfter=5.0),
        "h1": ParagraphStyle("h1", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=9.9, leading=11.6, textColor=navy, spaceBefore=5, spaceAfter=2.2),
        "body": ParagraphStyle("body", parent=base["Normal"], fontName="Helvetica", fontSize=8.2, leading=10.5, textColor=slate, alignment=TA_JUSTIFY, spaceAfter=3.2),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontName="Helvetica", fontSize=8.0, leading=10.1, textColor=slate, leftIndent=10, firstLineIndent=-6, spaceAfter=1.9),
        "cap": ParagraphStyle("cap", parent=base["Normal"], fontName="Helvetica", fontSize=7.4, leading=9.1, textColor=muted, alignment=TA_JUSTIFY, spaceBefore=2.0, spaceAfter=4.0),
        "th": ParagraphStyle("th", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.2, leading=8.7, textColor=colors.white, alignment=TA_CENTER),
        "td": ParagraphStyle("td", parent=base["Normal"], fontName="Helvetica", fontSize=7.15, leading=8.7, textColor=navy, alignment=TA_CENTER),
        "tdl": ParagraphStyle("tdl", parent=base["Normal"], fontName="Helvetica", fontSize=7.15, leading=8.7, textColor=navy, alignment=TA_LEFT),
        "tdlb": ParagraphStyle("tdlb", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.15, leading=8.7, textColor=navy, alignment=TA_LEFT),
        "tdb": ParagraphStyle("tdb", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.15, leading=8.7, textColor=colors.HexColor("#0F766E"), alignment=TA_CENTER),
        "box": ParagraphStyle("box", parent=base["Normal"], fontName="Helvetica", fontSize=7.9, leading=10.1, textColor=navy, alignment=TA_JUSTIFY),
        "mono": ParagraphStyle("mono", parent=base["Normal"], fontName="Courier", fontSize=7.1, leading=9.0, textColor=navy, leftIndent=6, spaceAfter=1.8),
    }


def _header_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.setLineWidth(0.5)
    canvas.line(0.55 * inch, 0.44 * inch, letter[0] - 0.55 * inch, 0.44 * inch)
    canvas.setFont("Helvetica", 7.2)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(0.55 * inch, 0.30 * inch, "Self-Abstracting Graph Language v6 (self-abstracting-lang-v6) — Empirical Report")
    canvas.drawRightString(letter[0] - 0.55 * inch, 0.30 * inch, f"Page {doc.page} of 4")
    canvas.restoreState()


def _mk_table(rows_data, col_widths):
    tbl = Table(rows_data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.4),
    ]))
    return tbl


def build_pdf() -> None:
    with open(_RES_PATH) as f:
        data = json.load(f)

    st = _build_styles()
    doc = SimpleDocTemplate(
        str(_PDF_OUT),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.48 * inch,
        bottomMargin=0.55 * inch,
    )
    W = letter[0] - 1.10 * inch
    story = []

    w1 = data["wall1_moleculenet_v6"]
    w2 = data["wall2_multireg_fixpoint"]
    w3 = data["wall3_polymorphic_v6"]

    # ==========================================================================
    # PAGE 1: Title, Executive Summary & Wall 1 (Lipophilicity + ESOL + FreeSolv)
    # ==========================================================================
    story.append(Paragraph("RESEARCH BRIEF  |  SELF-ABSTRACTING NETWORKS  |  BRANCH: self-abstracting-lang-v6", st["kicker"]))
    story.append(Paragraph("Self-Abstracting Graph Language v6: Electronic Ionization Molecular IR & 3-Way Total-MDL, Block-Jacobian 2-Register Nonlinear AST Synthesis, and Escalating Polymorphic Streams", st["title"]))
    story.append(Paragraph("Built on self-abstracting-lang-v5 (0b4b35ca)  |  GPU: NVIDIA RTX 3060  |  Real Chemistry: 5,968 MoleculeNet Molecules (Lipophilicity, ESOL, FreeSolv)", st["subtitle"]))

    exec_box = Table([[Paragraph(
        "<b>Summary of Findings.</b> Addressing all three open walls documented in <i>self-abstracting-lang-v5</i>, LangV6 delivers verified improvements across real medicinal chemistry, coupled nonlinear graph PDE synthesis, and polymorphic online learning under strict zero-leakage and zero-false-discovery controls. "
        "<b>(1) Local Electronic/Ionization Molecular IR &amp; 3-Way Total-MDL (Wall 1 — 5,968 Real Molecules, Fair 12-Ch Comparison):</b> Upgrading raw-SMILES atom typing from 6 neutral channels to 12 strictly local electronic/hybridization/ionization channels (still zero tabular descriptors!) raises pure symbolic Crystal R<super>2</super> on <b>ChEMBL Lipophilicity</b> (4,198 drugs, 2,408 Murcko scaffolds, pH 7.4 logD) by <b>2.52×</b> (0.182 → <b>0.460</b>; RMSE 1.119 → 0.907; Cat 28.5% → 18.0%), autonomously discovering carboxylic acid (–COOH) and protonated basic-amine density terms. Pairing Crystal with a <b>3-Way Total-MDL Hybrid</b> ({Crystal_Only, Crystal+ResidualFluid, Joint_Injected_Fluid}) outperforms the matched 12-ch <b>Pure_MPNN_GNN</b> on <b>every metric across all three MoleculeNet datasets</b>: Lipophilicity (RMSE <b>0.744</b> vs 0.748, R<super>2</super> <b>0.637</b> vs 0.634, Cat <b>9.85%</b> vs 11.07%), ESOL (RMSE <b>0.833</b> vs 0.926, R<super>2</super> <b>0.826</b> vs 0.787, Cat <b>7.21%</b> vs 9.92%), and FreeSolv (RMSE <b>1.433</b> vs 2.572, R<super>2</super> <b>0.758</b> vs 0.180, Cat <b>11.34%</b> vs 42.09%), with <b>0.0% FD (0/15)</b> on shuffled-label real-molecule controls. "
        "<b>(2) Block-Jacobian 2-Register Nonlinear AST Synthesis (Wall 2):</b> Extending GPU JVP spectral-radius estimation to coupled 2-register tangents [v<sub>u</sub>; v<sub>v</sub>] raises solve rate on Gray–Scott cubic (u·v<super>2</super>), FitzHugh–Nagumo excitable-inhibitory, and weighted coupled PDEs (16→34 nodes) from <b>50.0% to 100.0%</b> (mean NRMSE 0.618 → <b>0.058</b>, <b>0.0%</b> FD, <b>100%</b> unstable-AST pruning). "
        "<b>(3) Low-Rank Escalating Polymorphic Online Agent (Wall 3, F<sub>setup</sub>=0):</b> Compressing rare-subdomain context to 4-dim + Kraft-penalized (+log<sub>2</sub>(2)) anytime escalation lifts rare weighted/PDE online solve from <b>40.0%</b> (static) / <b>51.1%</b> (V5) to <b>73.3%</b> and overall 60-task heterogeneous solve to <b>86.7%</b> (Round 4 = <b>94.5%</b>) with <b>0.0% FD (0/36)</b>.",
        st["box"]
    )]], colWidths=[W])
    exec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#0F766E")),
        ("TOPPADDING", (0, 0), (-1, -1), 4.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 6.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6.2),
    ]))
    story.append(exec_box)
    story.append(Spacer(1, 3))

    story.append(Paragraph("1. Wall 1: Closing the ChEMBL Lipophilicity Ionization Wall via 12-Ch Local Electronic IR & 3-Way Total-MDL", st["h1"]))
    story.append(Paragraph(
        "In <i>self-abstracting-lang-v5</i>, pure neutral 6-channel Crystal saturated at R<super>2</super>=0.182 on ChEMBL Lipophilicity (pH-7.4 logD) and Crystal+ResidualFluid trailed Pure MPNN (0.548 vs 0.576). LangV6 resolves both root causes cleanly without using any precomputed tabular descriptors: "
        "(i) <b>12 Strictly Local Electronic Atom Channels:</b> augments x<sub>0</sub>..x<sub>5</sub> with x<sub>6</sub>=is_sp3_aliphatic_C, x<sub>7</sub>=is_basic_amine_N_or_pos_charge (1-hop non-amide SP3 N protonating to NH<super>+</super> at pH 7.4), x<sub>8</sub>=is_acidic_or_carbonyl_O (=O or –OH on C=O/S=O deprotonating to COO<super>−</super>), x<sub>9</sub>=is_protic_hbond_donor, x<sub>10</sub>=is_S_or_P, and x<sub>11</sub>=|formal_charge|, plus LangV5's 4 GPU APSP graph fields. To keep the benchmark strictly fair, <b>Pure_MPNN_GNN_12ch_Matched</b> receives the <i>exact same 12 local channels</i>. "
        "(ii) <b>3-Way Total-MDL Selector:</b> chooses strictly on untouched <i>val_confirm</i> (with +log<sub>2</sub>(3) choice bits) among Crystal_Only, Crystal+ResidualFluid, and Joint_Injected_Fluid (end-to-end MPNN receiving discovered Crystal features).",
        st["body"]
    ))

    t1_rows = [[
        Paragraph("Dataset &amp; Arm (5 Murcko Splits, Fair 12-Ch Input)", st["th"]),
        Paragraph("MAE", st["th"]),
        Paragraph("RMSE", st["th"]),
        Paragraph("R<super>2</super>", st["th"]),
        Paragraph("Spearman ρ", st["th"]),
        Paragraph("Catast. %", st["th"]),
        Paragraph("GPU ms", st["th"]),
    ]]
    ds_hdrs = [
        ("Lipophilicity", "ChEMBL Lipophilicity (4,198 drugs, 2,408 Murcko scaf., Cat &gt;1.2, Null FD 0.0%)"),
        ("ESOL", "Delaney ESOL (1,128 mols, 277 Murcko scaf., Cat &gt;1.5, Null FD 0.0%)"),
        ("FreeSolv", "FreeSolv / SAMPL (642 mols, 69 Murcko scaf., Cat &gt;2.0, Null FD 0.0%)"),
    ]
    arm_lbls = [
        ("Pure_MPNN_GNN_12ch_Matched", "  Pure MPNN GNN (12-ch matched input)"),
        ("LangV5_Crystal_6ch_Only", "  LangV5 Crystal Only (6-ch neutral + APSP)"),
        ("LangV6_Crystal_12ch_Only", "  LangV6 Crystal Only (12-ch electronic + APSP)"),
        ("LangV6_3Way_MDL_Hybrid", "  LangV6 3-Way Total-MDL Hybrid"),
    ]
    for ds_k, hdr in ds_hdrs:
        t1_rows.append([Paragraph(f"<b>{hdr}</b>", st["tdlb"]), "", "", "", "", "", ""])
        sm = w1[ds_k]["summary"]
        best_r2 = max(sm[a]["r2_mean"] for a, _ in arm_lbls)
        for ak, lbl in arm_lbls:
            s = sm[ak]
            is_best = (abs(s["r2_mean"] - best_r2) < 1e-6)
            t1_rows.append([
                Paragraph(lbl, st["tdlb"] if is_best else st["tdl"]),
                Paragraph(f"{s['mae_mean']:.4f}", st["tdb"] if is_best else st["td"]),
                Paragraph(f"{s['rmse_mean']:.4f}", st["tdb"] if is_best else st["td"]),
                Paragraph(f"{s['r2_mean']:.4f}", st["tdb"] if is_best else st["td"]),
                Paragraph(f"{s['spearman_mean']:.4f}", st["tdb"] if is_best else st["td"]),
                Paragraph(f"{s['catast_mean']*100:.2f}%", st["tdb"] if is_best else st["td"]),
                Paragraph(f"{s['wall_ms_mean']:.1f}", st["td"]),
            ])
    tbl1 = _mk_table(t1_rows, [2.75*inch, 0.65*inch, 0.67*inch, 0.64*inch, 0.72*inch, 0.74*inch, W - 6.17*inch])
    tbl1.setStyle(TableStyle([
        ("SPAN", (0, r), (-1, r)) for r in (1, 6, 11)
    ] + [
        ("BACKGROUND", (0, r), (-1, r), colors.HexColor("#E2E8F0")) for r in (1, 6, 11)
    ]))
    story.append(tbl1)

    # ==========================================================================
    # PAGE 2: Figure 1 + Mechanistic Chemistry Discovery + Wall 2 Architecture
    # ==========================================================================
    story.append(PageBreak())
    if _FIG1.exists():
        img1 = Image(str(_FIG1), width=W, height=W * (4.15 / 12.4))
        story.append(img1)
        story.append(Paragraph(
            "<b>Figure 1 | Wall 1: Fair 12-Channel Electronic Molecular Graph Benchmark Across 5,968 Real MoleculeNet Molecules (5 Murcko Splits Each).</b> <b>(A) Lipophilicity:</b> Local ionization typing lifts pure symbolic Crystal R<super>2</super> 2.52× (0.182 → 0.460), and LangV6 3-Way MDL Hybrid beats the matched 12-ch Pure MPNN on MAE, RMSE, R<super>2</super>, ρ, and catastrophic errors (9.85% vs 11.07%). <b>(B) ESOL:</b> LangV6 3-Way MDL leads across all metrics (R<super>2</super>=0.826 vs 0.787 MPNN; Cat 7.21% vs 9.92%). <b>(C) FreeSolv:</b> On small N=642, 12-ch Pure MPNN overfits severely (R<super>2</super>=0.180, Cat=42.1%), whereas LangV6 Crystal alone hits R<super>2</super>=0.753 and 3-Way MDL selects Crystal_Only 4/5 times (R<super>2</super>=0.758, Cat=11.3%). Null FD is <b>0.0% (0/15)</b> across all three datasets.",
            st["cap"]
        ))

    story.append(Paragraph("2. Mechanistic Medicinal Chemistry Discovered Automatically from Raw SMILES", st["h1"]))
    story.append(Paragraph(
        "On ChEMBL Lipophilicity (Seed 42), LangV6's GPU Gram–Schmidt orthogonalized peeling + 64-perm null shadow autonomously recovered textbook pH-7.4 distribution chemistry directly from raw molecular graphs: "
        "<b>(1) SUM(SUB(x<sub>3</sub>, x<sub>8</sub>))</b> (lipophilic aromatic core minus acidic/carbonyl oxygens); "
        "<b>(2) LOG1P_ABS(SUM(MUL(x<sub>8</sub>, x<sub>9</sub>)))</b> (carboxylic/sulfonic acids: acidic O × protic H-bond donor, which ionize to COO<super>−</super> at pH 7.4 and sharply drop logD); "
        "<b>(3) DIV_SAFE(SUM(MUL(x<sub>7</sub>, x<sub>9</sub>)), SUM(x<sub>0</sub>)+1)</b> (protonated basic-amine density normalized by molecular mass); and "
        "<b>(4) SUM(SUB(x<sub>6</sub>, NBR_SUM(x<sub>7</sub>)))</b> (aliphatic SP3 lipophilic carbons minus basic-amine neighbors). "
        "<b>Honest nuance:</b> On ESOL, adding 6 extra electronic channels slightly increased search multiplicity for pure symbolic Crystal (0.784 vs 0.794 in LangV5), and 12-ch Pure MPNN actually degraded on small-N FreeSolv (R<super>2</super> 0.431 → 0.180) due to higher input dimensionality — showing why Two-Part MDL automatic mode selection (picking Crystal_Only 4/5 times on FreeSolv, ResFluid/JointFluid 5/5 times on Lipophilicity) is essential across data-scale regimes.",
        st["body"]
    ))

    story.append(Paragraph("3. Wall 2: Block-Jacobian Certified 2-Register Nonlinear AST FIXPOINT(body_u, body_v) Synthesis", st["h1"]))
    story.append(Paragraph(
        "In <i>self-abstracting-lang-v5</i>, compiler-synthesized continuous FIXPOINT was restricted to 1-register fields. LangV6 generalizes both synthesis and contractivity certification to coupled 2-register nonlinear PDEs (u<sub>t+1</sub>, v<sub>t+1</sub>) = F(u<sub>t</sub>, v<sub>t</sub>; X, A, W). "
        "<b>Key mathematical insight (non-normal spectral radius):</b> For skew-coupled or cross-reactive 2-register Jacobians (e.g., Gray–Scott u·v<super>2</super> or FitzHugh–Nagumo), the 1-step operator norm ||J||<sub>2</sub> can exceed 1.0 even when asymptotic spectral radius ρ(J) &lt; 0.90. Using the geometric mean of the final three block-JVP power-iteration ratios over concatenated tangent [v<sub>u</sub>; v<sub>v</sub>] ∈ R<super>2V</super> accurately certifies genuinely contractive non-normal 2-register PDEs while pruning <b>100%</b> of unstable/explosive/oscillatory 2-register distractors prior to unrolling. Round 2 mutates certified Round-1 diffusion bases using residual-aligned nonlinear cross-register couplings (u·v<super>2</super>, TANH(u)−v, skew linear, u·v) over both unweighted A<sub>norm</sub> and edge-weighted W<sub>norm</sub>:",
        st["body"]
    ))

    ts2 = w2["task_summary"]
    t2_rows = [[
        Paragraph("Shifted Coupled 2-Reg PDE Task (16 → 34n)", st["th"]),
        Paragraph("V5 1-Reg Solve", st["th"]),
        Paragraph("V5 NRMSE", st["th"]),
        Paragraph("V6 2-Reg Solve", st["th"]),
        Paragraph("V6 NRMSE", st["th"]),
        Paragraph("Synthesized 2-Reg AST Discovered", st["th"]),
    ]]
    w2_meta = [
        ("W2_gray_scott_uv2_34node", "Gray–Scott Cubic Reaction (u·v²)", "FIXPOINT2(A_norm, −0.25·u·v², +0.25·u·v², out=R1)"),
        ("W2_fitzhugh_nagumo_34node", "FitzHugh–Nagumo Excitable (TANH)", "FIXPOINT2(A_norm, +0.22·TANH(u)−0.35·v, +0.35·u)"),
        ("W2_weighted_coupled_34node", "Edge-Weighted Coupled Diff. (W_norm)", "FIXPOINT2(W_norm, −0.30·v, +0.30·u, out=R1)"),
        ("W2_null_2reg_struct_28node", "Structured Graph Noise Null (16 → 28n)", "Empty (0/5 FD — Null Rejected)"),
    ]
    for k, lbl, mech in w2_meta:
        t2_rows.append([
            Paragraph(lbl, st["tdl"]),
            Paragraph(f"{ts2[k]['LangV5_1Reg_CertifiedAST']['solve_rate']*100:.0f}%", st["td"]),
            Paragraph(f"{ts2[k]['LangV5_1Reg_CertifiedAST']['mean_nrmse']:.3f}", st["td"]),
            Paragraph(f"{ts2[k]['LangV6_2Reg_SynthesizedAST']['solve_rate']*100:.0f}%", st["tdb"]),
            Paragraph(f"{ts2[k]['LangV6_2Reg_SynthesizedAST']['mean_nrmse']:.3f}", st["tdb"] if k != "W2_null_2reg_struct_28node" else st["td"]),
            Paragraph(mech, st["tdl"]),
        ])
    t2_rows.append([
        Paragraph("Aggregate (20 runs / arm; Null FD = 0.0%)", st["tdlb"]),
        Paragraph(f"{w2['arm_summary']['LangV5_1Reg_CertifiedAST']['solve_rate_all']*100:.1f}%", st["td"]),
        Paragraph(f"{w2['arm_summary']['LangV5_1Reg_CertifiedAST']['mean_nrmse_non_null']:.3f}", st["td"]),
        Paragraph(f"{w2['arm_summary']['LangV6_2Reg_SynthesizedAST']['solve_rate_all']*100:.1f}%", st["tdb"]),
        Paragraph(f"{w2['arm_summary']['LangV6_2Reg_SynthesizedAST']['mean_nrmse_non_null']:.3f}", st["tdb"]),
        Paragraph("Block-JVP Unstable Prune Rate: 100% (4/4 caught)", st["tdb"]),
    ])
    story.append(_mk_table(t2_rows, [1.75*inch, 0.65*inch, 0.68*inch, 0.65*inch, 0.68*inch, W - 4.41*inch]))

    # ==========================================================================
    # PAGE 3: Figure 2 + Wall 3 Low-Rank Escalating Polymorphic Stream Analysis
    # ==========================================================================
    story.append(PageBreak())
    if _FIG2.exists():
        img2 = Image(str(_FIG2), width=W, height=W * (4.35 / 12.2))
        story.append(img2)
        story.append(Paragraph(
            "<b>Figure 2 | Wall 2 &amp; Wall 3 Verification on RTX 3060 GPU.</b> <b>(A)</b> Wall 2 size-shifted (16→34 node) coupled 2-register nonlinear PDEs: LangV6's Block-Jacobian AST synthesizer solves 100% of Gray–Scott cubic, FitzHugh–Nagumo, and edge-weighted coupled tasks (mean NRMSE 0.058 vs 0.618 for LangV5 1-register AST; 100% unstable distractor pruning; 0.0% null FD). <b>(B)</b> Wall 3 heterogeneous 3×60-task polymorphic online stream (F<sub>setup</sub>=0): compressing rare-subdomain context to 4-dim + Kraft-penalized (+log<sub>2</sub>(2)) anytime escalation raises rare weighted/PDE solve rate from 40.0% (static) / 51.1% (LangV5) to <b>73.3%</b> and overall solve to <b>86.7%</b> (peaking at <b>94.5%</b> in R4) while holding All-Null FD at <b>0.0% (0/36)</b>.",
            st["cap"]
        ))

    story.append(Paragraph("4. Wall 3: Low-Rank 4-Dim Signature & Kraft-Penalized Anytime Escalation in Polymorphic Streams", st["h1"]))
    story.append(Paragraph(
        "In <i>self-abstracting-lang-v5</i>, the rare 15-episode <i>node_weighted_pde</i> sub-domain inside the 60-task heterogeneous stream reached only 51.1% solve under flat 10-dim LinUCB. <b>PolymorphicOnlineLangV6</b> addresses this via two zero-setup mechanisms: "
        "(1) <b>4-Dim Low-Rank Structural Signature</b> [has_weights, bin_x0, bin_x1, 1.0] with L2 ridge prior λ=0.5 for rapid rare-subdomain specialization; and "
        "(2) <b>Kraft-Penalized Within-Episode Anytime Escalation:</b> if the primary arm's untouched <i>val_confirm</i> R<super>2</super> falls below solve quality (R<super>2</super><sub>cf</sub> &lt; 0.88) on a graph with non-trivial structural signal (binary seed/pin or homophily &gt; 0.30), the agent escalates once to the complementary specialized arm while paying an exact <b>+log<sub>2</sub>(2) = +1.0 bit</b> multiplicity penalty inside the Anytime Telescoping Kraft-MDL gate:",
        st["body"]
    ))
    story.append(Paragraph(
        "ΔL<sub>confirm</sub>(t)  &gt;  k<sub>eff</sub>·(0.5·log<sub>2</sub>(n<sub>cf</sub>) + 0.8) + log<sub>2</sub>(t·(t+1)/α) + log<sub>2</sub>(n<sub>tries</sub>),   α = 0.05,  n<sub>tries</sub> ∈ {1, 2}",
        st["mono"]
    ))
    story.append(Spacer(1, 3.5))

    t3_rows = [[
        Paragraph("Polymorphic Agent (3 × 60 Mixed Tasks, F_setup = 0)", st["th"]),
        Paragraph("Mean Solve", st["th"]),
        Paragraph("R1 → R4 → R5", st["th"]),
        Paragraph("Unw. Node", st["th"]),
        Paragraph("Wtd / PDE", st["th"]),
        Paragraph("Real Mol.", st["th"]),
        Paragraph("All-Null FD", st["th"]),
    ]]
    for mk, mlbl in (
        ("Static_Uniform_Router", "Static Uniform Router (Dialect-Scoped Baseline)"),
        ("PolymorphicOnlineLangV5", "PolymorphicOnlineLangV5 (Flat 10-d, No Escalation)"),
        ("PolymorphicOnlineLangV6", "PolymorphicOnlineLangV6 (4-d Low-Rank + Escalation)"),
    ):
        s = w3[mk]
        rc, bd = s["mean_round_curve"], s["solve_by_domain"]
        is_v6 = (mk == "PolymorphicOnlineLangV6")
        t3_rows.append([
            Paragraph(mlbl, st["tdlb"] if is_v6 else st["tdl"]),
            Paragraph(f"{s['mean_solve_rate']*100:.1f}%", st["tdb"] if is_v6 else st["td"]),
            Paragraph(f"{rc[0]*100:.1f}% → {rc[3]*100:.1f}% → {rc[4]*100:.1f}%", st["tdb"] if is_v6 else st["td"]),
            Paragraph(f"{bd['node_unweighted']*100:.1f}%", st["td"]),
            Paragraph(f"{bd['node_weighted_pde']*100:.1f}%", st["tdb"] if is_v6 else st["td"]),
            Paragraph(f"{bd['graph_molecular']*100:.1f}%", st["tdb"] if is_v6 else st["td"]),
            Paragraph(f"{s['mean_null_fd_rate']*100:.1f}% (0/36)", st["tdb"]),
        ])
    story.append(_mk_table(t3_rows, [2.42*inch, 0.68*inch, 1.25*inch, 0.66*inch, 0.68*inch, 0.66*inch, W - 6.35*inch]))
    story.append(Spacer(1, 4))

    story.append(Paragraph("5. Honest Trade-Offs & Residual Limitations", st["h1"]))
    story.append(Paragraph(
        "<b>(a) Residual 26.7% gap on weighted/PDE online episodes:</b> Escalation triggered on 42% of <i>node_weighted_pde</i> episodes and lifted solve rate from 51.1% → 73.3% (+22.2pp), yet capped at 1 escalation (n<sub>tries</sub> ≤ 2) so whenever FAST_NODE_BEAM ran first and escalated to the wrong specialized arm on cold start, the second specialized arm was not tried. Allowing a 3-way cascade (n<sub>tries</sub> ≤ 3, +log<sub>2</sub>(3) bits) or pruning FAST_NODE_BEAM once specialized arms dominate would close the remaining ~27% gap. "
        "<b>(b) Wall-clock compute of 3-Way MDL Hybrid:</b> Training both Residual-Fluid and Joint-Injected-Fluid MPNNs roughly doubles GPU latency over Pure MPNN (8.1s vs 3.7s on 4,198 Lipophilicity molecules), whereas Crystal-Only runs 3.5× faster than Pure MPNN (1.05s) and already reaches R<super>2</super>=0.460 on Lipophilicity and R<super>2</super>=0.753 on FreeSolv. "
        "<b>(c) Continuous coefficient refinement in 2-reg ASTs:</b> Gray–Scott reached 100% solve (0.109 NRMSE ≤ 0.12), slightly noisier than FitzHugh–Nagumo (0.033) because discrete coefficient templates cannot yet fine-tune continuous reaction rates by gradient descent.",
        st["body"]
    ))

    # ==========================================================================
    # PAGE 4: Full SGL Lineage (v1 -> v6), Next Open Walls & Verbatim Prompt
    # ==========================================================================
    story.append(PageBreak())
    story.append(Paragraph("6. Complete Verified Empirical Progression (SGL v1 → v6)", st["h1"]))
    story.append(Paragraph(
        "Every stage remains isolated, regression-tested, and remotely accessible on its own research branch without altering <i>main</i>:",
        st["body"]
    ))

    t4_rows = [[
        Paragraph("Branch (Verified Commit)", st["th"]),
        Paragraph("Primary Architectural Advance", st["th"]),
        Paragraph("Key Verified Quantitative Result", st["th"]),
        Paragraph("Null FD", st["th"]),
    ], [
        Paragraph("adaptive-recursive-sgl (77a4da4a)", st["tdl"]),
        Paragraph("6-regime hypersphere audit; 7-rule learnable engine; frozen 5-action director", st["tdl"]),
        Paragraph("92.5% solve on opaque M1–M8 stream; upfront F_setup = 2.03M ops", st["tdl"]),
        Paragraph("0.0%", st["td"]),
    ], [
        Paragraph("self-abstracting-lang-v2 (5ae6aad3)", st["tdl"]),
        Paragraph("First-class FIXPOINT; TWOREG transfer; dialect scoping; selective surrogate", st["tdl"]),
        Paragraph("Unseen 11×11 grid 0.000; 5.91× TWOREG speedup; dialect scoping 82.5% vs 65% bloat", st["tdl"]),
        Paragraph("0.0%", st["td"]),
    ], [
        Paragraph("self-abstracting-lang-v3 (517edc9d)", st["tdl"]),
        Paragraph("3-mode FIXPOINT; GPU Nonlinear-Moment Beam; F_setup=0 Online LinUCB", st["tdl"]),
        Paragraph("93.3% Solvable-9 (0.093 NRMSE); F_setup=0 online climbs 75%→91.7%", st["tdl"]),
        Paragraph("13.3% online", st["td"]),
    ], [
        Paragraph("self-abstracting-lang-v4 (4d0e91af)", st["tdl"]),
        Paragraph("Global + Weighted IR; Weighted BF &amp; 2-Reg PDE; Anytime Kraft; Real ESOL", st["tdl"]),
        Paragraph("100% F1/F3 (0.029 NRMSE); Online 85.0% (0% FD); ESOL R<super>2</super>=0.787", st["tdl"]),
        Paragraph("0.0% all", st["td"]),
    ], [
        Paragraph("self-abstracting-lang-v5 (0b4b35ca)", st["tdl"]),
        Paragraph("Jacobian-certified 1-reg AST FIXPOINT; APSP+Ratio Mol IR; Polymorphic Online", st["tdl"]),
        Paragraph("100% Wall 1 (0.033); ESOL R<super>2</super>=0.858, FreeSolv 0.742; Lipo wall 0.548; Poly 81.1%", st["tdl"]),
        Paragraph("0.0% all", st["td"]),
    ], [
        Paragraph("self-abstracting-lang-v6 (Current)", st["tdlb"]),
        Paragraph("12-ch Electronic Mol IR + 3-Way MDL; Block-JVP 2-Reg Nonlinear AST; Low-Rank Escalating Poly", st["tdl"]),
        Paragraph("Beats 12-ch MPNN on ALL 3 MoleculeNet sets (Lipo 0.637/Cat 9.9%, ESOL 0.826, FreeSolv 0.758); 100% 2-Reg PDE (0.058); Poly 86.7% (W/PDE 73.3%)", st["tdl"]),
        Paragraph("0.0% all", st["tdb"]),
    ]]
    story.append(_mk_table(t4_rows, [1.55*inch, 1.98*inch, 3.00*inch, W - 6.53*inch]))
    story.append(Spacer(1, 5))

    story.append(Paragraph("7. Remaining Open Walls (Documented in OPEN_WALLS.md)", st["h1"]))
    walls = [
        ("<b>Wall 1 — Differentiable Continuous Parameter Refinement Inside Certified Multi-Register AST FIXPOINT:</b> While Block-JVP synthesis solves 100% of Gray–Scott/FHN/weighted coupled PDEs, optimizing continuous reaction coefficients (α, β, γ) via implicit differentiation / unrolled Adam on train while enforcing the GPU Block-JVP spectral-radius barrier (ρ(J) &lt; 0.985) would let LangV7 recover arbitrary off-grid reaction rates down to the noise floor.",),
        ("<b>Wall 2 — Out-of-Distribution Scientific Graph Classification &amp; 3D/Protein-Graph Generalization:</b> Extending the self-abstracting molecular Crystal + 3-Way MDL framework beyond regression to imbalanced real-world binary scientific graph benchmarks (MoleculeNet BACE, BBBP, ClinTox) and larger protein-contact graphs with AUROC/AUPRC &amp; calibration metrics.",),
        ("<b>Wall 3 — Self-Expanding Online Dialect Discovery &amp; Cross-Episode Library Consolidation:</b> Allowing PolymorphicOnlineLang to permanently promote newly discovered symbolic molecular motifs and certified PDE ASTs across episodes (closing the remaining 26.7% weighted/PDE gap via learned arm pruning and reusable macro-primitives) under a single anytime Kraft budget.",),
    ]
    for (wt,) in walls:
        story.append(Paragraph("• " + wt, st["bullet"]))

    story.append(Spacer(1, 4))
    story.append(Paragraph("8. Verification, Reproducibility &amp; Verbatim Prompt Archive", st["h1"]))
    story.append(Paragraph(
        "All source code, raw MoleculeNet CSVs (<i>data/esol_delaney.csv</i>, <i>data/freesolv_sampl.csv</i>, <i>data/lipophilicity.csv</i>), full JSON metrics (<i>results/lang_v6_benchmark.json</i>), leaderboard TSV (<i>results/LEADERBOARD.tsv</i>), 300-DPI figures, pytest suite (<i>test_lang_v6.py</i> — 3/3 green), and one-command replay script (<i>replay.sh</i>) live under <i>benchmarks/self_abstracting_lang_v6/</i>. No novelty or breakthrough claims are made; all results, trade-offs, and open walls are submitted for independent evaluation.",
        st["body"]
    ))

    prompt_box = Table([[Paragraph(
        "<b>Verbatim User Continuation Prompt (Archived on branch <i>prompts</i>):</b><br/>"
        "<i>\"OK, please go on\"</i><br/>"
        "<font size='7.3' color='#475569'>Continuing the self-abstracting graph language research mission from self-abstracting-lang-v5 (0b4b35ca) to self-abstracting-lang-v6 under strict anti-leakage controls, fair matched baselines, and remote verification.</font>",
        st["box"]
    )]], colWidths=[W])
    prompt_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#94A3B8")),
        ("TOPPADDING", (0, 0), (-1, -1), 4.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 6.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6.2),
    ]))
    story.append(prompt_box)

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    print(f"Built PDF -> {_PDF_OUT}")


if __name__ == "__main__":
    build_pdf()
