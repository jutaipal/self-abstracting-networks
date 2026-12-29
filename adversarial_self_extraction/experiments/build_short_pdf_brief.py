"""Generate a publication-grade 4-page Research Brief PDF (`Adversarial_Self_Extraction_Brief.pdf`)
summarizing Phases 1-3 of Adversarial Self-Extraction (ASE), honest failure boundaries,
4th-domain transfer validation, and the Phase 4 publication roadmap (TMLR / ICLR)."""
from __future__ import annotations

import os
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "figures")
OUT_PDF = os.path.join(ROOT, "Adversarial_Self_Extraction_Brief.pdf")

NAVY = colors.HexColor("#0f172a")
BLUE = colors.HexColor("#1d4ed8")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748b")
LIGHT_BG = colors.HexColor("#f8fafc")
BLUE_BG = colors.HexColor("#eff6ff")
BORDER = colors.HexColor("#cbd5e1")
GREEN = colors.HexColor("#047857")
AMBER_BG = colors.HexColor("#fffbeb")
AMBER_BD = colors.HexColor("#f59e0b")


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        0.65 * inch, 0.42 * inch,
        "Adversarial Self-Extraction (ASE) — Research Brief & Publication Roadmap (Branch: adversarial-self-extraction, Commit: c90c157)",
    )
    canvas.drawRightString(letter[0] - 0.65 * inch, 0.42 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf():
    doc = SimpleDocTemplate(
        OUT_PDF,
        pagesize=letter,
        leftMargin=0.62 * inch,
        rightMargin=0.62 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.62 * inch,
        title="Adversarial Self-Extraction: Research Brief & Publication Roadmap",
        author="Autonomous Research Mission (jutaipal/self-abstracting-networks)",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=16.5, leading=20.0, textColor=NAVY, alignment=TA_LEFT, spaceAfter=4,
    )
    s_sub = ParagraphStyle(
        "SubCustom", parent=styles["Normal"], fontName="Helvetica",
        fontSize=9.0, leading=12.0, textColor=SLATE, spaceAfter=8,
    )
    s_h1 = ParagraphStyle(
        "H1Custom", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=11.5, leading=14.0, textColor=NAVY, spaceBefore=9, spaceAfter=4,
    )
    s_h2 = ParagraphStyle(
        "H2Custom", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=9.8, leading=12.5, textColor=BLUE, spaceBefore=6, spaceAfter=3,
    )
    s_body = ParagraphStyle(
        "BodyCustom", parent=styles["Normal"], fontName="Helvetica",
        fontSize=8.7, leading=12.2, textColor=colors.HexColor("#1e293b"),
        alignment=TA_JUSTIFY, spaceAfter=5,
    )
    s_bullet = ParagraphStyle(
        "BulletCustom", parent=s_body, leftIndent=12, firstLineIndent=-8, spaceAfter=3.2,
    )
    s_caption = ParagraphStyle(
        "CapCustom", parent=styles["Normal"], fontName="Helvetica-Oblique",
        fontSize=7.8, leading=10.2, textColor=SLATE, alignment=TA_LEFT, spaceBefore=3, spaceAfter=6,
    )
    s_box = ParagraphStyle(
        "BoxCustom", parent=s_body, fontSize=8.4, leading=11.6, spaceAfter=0,
    )

    story = []
    W = letter[0] - 1.24 * inch  # usable width ~ 7.26 in

    def make_box(title_html: str, body_html: str, bg=BLUE_BG, bd=BLUE):
        tbl = Table(
            [[Paragraph(f"<b>{title_html}</b><br/>{body_html}", s_box)]],
            colWidths=[W],
        )
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), bg),
            ("BOX", (0, 0), (-1, -1), 0.8, bd),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        return tbl

    def make_table(data, col_widths, font_size=7.4):
        s_th = ParagraphStyle(
            "THCustom", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=font_size, leading=font_size + 2.0, textColor=colors.white, alignment=TA_LEFT,
        )
        s_td = ParagraphStyle(
            "TDCustom", parent=styles["Normal"], fontName="Helvetica",
            fontSize=font_size, leading=font_size + 2.0, textColor=colors.HexColor("#1e293b"), alignment=TA_LEFT,
        )
        wrapped = []
        for r_i, row in enumerate(data):
            st = s_th if r_i == 0 else s_td
            wrapped.append([
                Paragraph(str(cell).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>"), st)
                for cell in row
            ])
        t = Table(wrapped, colWidths=col_widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
            ("TOPPADDING", (0, 0), (-1, -1), 3.0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ]))
        return t

    # =========================================================================
    # PAGE 1: TITLE, CANDID VERDICT, & ALGORITHM FORMULATION
    # =========================================================================
    story.append(Paragraph(
        "Adversarial Self-Extraction: Converting Neural Discriminator Residuals into Minimal Interpretable Generative Models",
        s_title,
    ))
    story.append(Paragraph(
        "<b>Research Brief &amp; Publication Roadmap</b>  |  Date: 2026-12-29  |  "
        "Branch: <font face='Courier'>adversarial-self-extraction</font>  |  Hardware: Local 1x RTX 3060 (5.25 h total, zero cloud compute)",
        s_sub,
    ))
    story.append(HRFlowable(width="100%", thickness=1.4, color=BLUE, spaceAfter=7))

    story.append(make_box(
        "Candid Executive Verdict — Does It Work, and Is It Publishable?",
        "<b>1. Yes on discrete, causal, and relational sequence domains:</b> One domain-agnostic core algorithm recovered "
        "100% of deliberately omitted mechanisms on synthetic worlds, matched within <b>0.95 bits/phrase</b> of a 570k-bit "
        "Causal Transformer on Haydn public-domain string quartets at <b>638 bits (895x smaller)</b> while preserving "
        "8-phrase Mozart-vs-Haydn identity (<b>0.89–0.94 AUROC</b>), jumped dense-graph recovery from F1 0.13 to 0.57 "
        "(3/3 FFL) via a permutation-equivariant 2-WL GNN, and transferred <b>with zero tweaks</b> to a 4th real-world "
        "domain (AI-vs-Human text dynamics), gaining <b>+12 to +15 AUROC points</b> over one-shot motif mining.<br/>"
        "<b>2. Not yet on continuous 2D visual generation:</b> On Omniglot (strictly image-only discovery), ASE beat "
        "interpretable baselines and recovered hidden human stroke structure (MAE 0.96, 76.3% within-1), but image realism "
        "stalled at <b>0.951 maxAUC vs the 0.598 renderer ceiling</b> because single quadratic Beziers cannot express compound "
        "cubic motor curvature.<br/>"
        "<b>3. Publication verdict:</b> Genuinely publishable (<b>arXiv + TMLR</b> near-term; <b>ICLR/ICML/NeurIPS</b> once "
        "hardened with external baselines, 5+ seeds, 3/3 ensembled GNN, and 2-voice Music). No claims of theoretical "
        "breakthroughs are made; every ingredient builds on MDL, exponential-family tilting, Autoseed, BPL, and EIG.",
    ))
    story.append(Spacer(1, 6))

    story.append(Paragraph("1. Algorithm: Domain-Agnostic Adversarial Self-Extraction (ASE)", s_h1))
    story.append(Paragraph(
        "ASE separates a single domain-agnostic abstraction engine (<font face='Courier'>core/</font>) from thin domain "
        "representation adapters (<font face='Courier'>domains/</font>). Given an observation set D_train, validation set "
        "D_val, and an interpretable generative model M_{t-1} parameterized by a finite set of explicit rules R_{t-1}, "
        "each cycle t = 1..T executes five closed-loop steps:",
        s_body,
    ))
    story.append(Paragraph(
        "&bull; <b>Step 1 — Forward Generation &amp; Escalating Neural Critic:</b> Draw synthetic samples X_gen ~ P_{M_{t-1}} "
        "(zero training-data copying). Train an unrestricted calibrated PyTorch discriminator D_t on (X_real, X_gen) along "
        "a 6-level architecture ladder: <i>D0 LinearBag &rarr; D1 LocalCNN &rarr; D2 DilatedResNet &rarr; D3 Transformer &rarr; "
        "D4 Pairwise/MultiScaleHybrid &rarr; D5 GraphMPNN2WL</i> (permutation-equivariant 2-WL directed graph network). "
        "Whenever val AUROC nears chance, ASE automatically escalates to a stronger critic and checks a historical regression "
        "bank plus Real-vs-Real permutation negative controls.",
        s_bullet,
    ))
    story.append(Paragraph(
        "&bull; <b>Step 2 — Two-Sided Residual Extraction &amp; Localized Attributions:</b> From calibrated discriminator "
        "log-odds s(x) = logit D_t(x), form bounded two-sided sample weights w_+(x) = softplus(s(x)) on real observations "
        "(highlighting <i>underrepresented / missing positive structure</i>) and w_-(x) = softplus(-s(x)) on generated "
        "samples (highlighting <i>overrepresented / forbidden failure modes</i>), paired with Gradient x Input per-site "
        "attributions a(x; site) that focus candidate mining onto exact failing positions.",
        s_bullet,
    ))
    story.append(Paragraph(
        "&bull; <b>Step 3 — Automatic Candidate Synthesis &amp; Rao-MDL Ranking:</b> Domain adapters mine candidate symbolic "
        "rules — n-grams, distal lags, Level-2 phrase returns (<font face='Courier'>motif_copy</font>), universal run caps "
        "(<font face='Courier'>run_cap</font>), recursive stack balances, 2D Huddinge-1 patches "
        "(<font face='Courier'>autoseed_graph.kmer_nd</font>), and labelled directed subgraph motifs "
        "(<font face='Courier'>autoseed_graph.fastmotifs</font>) — ranked by combined exponential-family Rao MDL gain "
        "and discriminator log-odds covariance Cov(s, phi_r).",
        s_bullet,
    ))
    story.append(Paragraph(
        "&bull; <b>Step 4 — Natural-Frequency MLE &amp; Two-Part MDL Feature Lifecycle:</b> Every candidate rule set is "
        "refitted strictly at <i>natural frequencies</i> (unweighted D_train via globally convex L-BFGS-B for exact causal "
        "exponential-family models, or exact Monte Carlo log-Z normalized tilting for non-causal potentials) and accepted "
        "iff held-out Two-Part MDL <b>L(M) + L(D_val | M)</b> strictly decreases across all five lifecycle operators: "
        "<b>emerge</b> (+ and -), <b>fragment/specialise</b> (triggered by bimodal discriminator residuals on active sites), "
        "<b>merge</b> (Huddinge-1 &amp; functional meta-class compression), and <b>disappear</b> (pruning superseded rules).",
        s_bullet,
    ))
    story.append(Paragraph(
        "&bull; <b>Step 5 — Version Space &amp; Active EIG Intervention Proposal:</b> Near-tied competing hypotheses within "
        "delta_equiv bits of optimal MDL are retained in a version space V_t. When hypotheses are observationally "
        "indistinguishable, ASE selects the intervention a* maximizing Expected Information Gain "
        "EIG(a) = H(E_{M in V_t}[P_M(y | do(a))]) - E_{M in V_t}[H(P_M(y | do(a)))].",
        s_bullet,
    ))

    story.append(Paragraph("2. Common Evaluation Protocol &amp; Controls", s_h1))
    story.append(Paragraph(
        "Every benchmark compares <b>A</b> (existing domain generator), <b>B</b> (statistical baseline), <b>C</b> (one-shot "
        "Autoseed / Autoseed-Graph without adversarial revision), <b>D</b> (ASE), and <b>E</b> (neural generator: 570k-bit "
        "Causal Transformer or 3.89M-bit ConvVAE) on strictly <b>grouped train/val/test splits</b> across multiple seeds, "
        "judged by a <b>fresh 5-critic independent battery</b> (2 neural + GBDT + RF + LogReg) with bootstrap CIs, "
        "Real-vs-Real permutation negative controls, deliberately defective positive controls (AUC &gt; 0.997), exact copy "
        "rate, held-out NLL, Two-Part MDL, and ground-truth recovery where available.",
        s_body,
    ))

    # =========================================================================
    # PAGE 2: SYNTHETIC WORLDS & DENSE RELATIONAL GRAPHS
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("3. Benchmark 1: Synthetic Worlds, Causal Interventions &amp; Relational Graphs", s_h1))
    story.append(Paragraph(
        "Across four mechanistic worlds (recursive parenthesis grammar, 2D Rule-110-style cellular automaton with a rare "
        "2-row-back exception, interacting multi-agent lattice dynamics, and a hierarchical grammar with rare overrides), "
        "ASE recovered <b>100% of deliberately omitted mechanisms</b> (Exp 1A, dropping fresh maxAUC from 0.800–0.981 to "
        "0.517–0.528) and dominated A/B/C/E from scratch (Exp 1B) with <b>56x–267x better sample efficiency</b> than a "
        "Causal Transformer (Exp 1D). Phase 2 &amp; 3 resolved every synthetic wall: <font face='Courier'>kmer_nd</font> + "
        "<font face='Courier'>bimodal[:6]</font> pushed 2D CA recovery to <b>3/3 exact F1 = 1.00</b>; "
        "<font face='Courier'>D0_LinearBag</font> on pure <font face='Courier'>xor_lag5_6</font> parity gave a clean "
        "<b>3/3 adversary-blindness escalation proof</b>; and upgrading to permutation-equivariant "
        "<font face='Courier'>D5_GraphMPNN2WL</font> jumped moderate-density labelled graph recovery from F1 0.13 to 0.57.",
        s_body,
    ))

    fig1_path = os.path.join(FIG_DIR, "fig1_synthetic_worlds.png")
    if os.path.exists(fig1_path):
        story.append(Image(fig1_path, width=W, height=4.05 * inch, kind="proportional"))
        story.append(Paragraph(
            "<b>Figure 1 (Synthetic Worlds, Phase 1):</b> From-scratch A/B/C/D/E comparison across 4 worlds x 3 seeds, "
            "omitted-mechanism recovery trajectories, exact observational equivalence (0.000000b obs gap -> 99.9% EIG "
            "causal ID at 8 interventions), and sample-efficiency &amp; ablation curves isolating two-sided residuals and "
            "bimodal specialisation.",
            s_caption,
        ))

    synth_tbl = [
        ["Synthetic / Graph Experiment (3-5 Seeds)", "Key Baseline / Ablation", "ASE (D) Result", "Takeaway"],
        ["Exp 1A: Omitted Mechanism Proof (4 worlds)", "Pre-rev maxAUC 0.800-0.981", "100% func. recovery; maxAUC 0.517-0.528", "Automatic residual -> rule proof"],
        ["Exp 1B+2A-2: 2D CA + Rare Exc. (kmer_nd)", "Phase 1: F1=0.90 (2/3); E: 0.996", "F1=1.00 (3/3), rare=1.00, maxAUC=0.520", "Wall 3 resolved via kmer_nd + bimodal[:6]"],
        ["Exp 1C-v2: Exact Obs. Equivalence (5 seeds)", "Obs. sampling: 50.5% ID (0.000b gap)", "5/5 exact do(0,1); EIG=0.405b; 99.9% @8", "Version-space active intervention works"],
        ["Exp 2A-3: XOR-Lag5^6 Blindness (3 seeds)", "D0_LinearBag locked: F1=0.00, AUC=1.00", "D_Escalate: F1=1.00 (3/3), AUC=0.525", "Wall 4a resolved: true escalation proof"],
        ["Exp 2A-1: Sparse Labelled Graph (fastmotifs)", "C_AutoseedGraph 1-shot: 0/3 (0.631)", "3/3 Coherent FFL; maxAUC 0.561 (-0.35b)", "Adversarial fastmotifs beats 1-shot null"],
        ["Exp 3B: Dense Graph (2-WL GNN vs 2D CNN)", "C_AG: F1=0.00; 2D CNN: F1=0.13 (0/3 FFL)", "GNN2WL: F1=0.57 (3/3 FFL; s823 F1=0.80)", "Permutation equivariance key on graphs"],
        ["Exp 1D+6A: Core Ablations (3 seeds)", "No-Neg: forbid 0.00; No-Spec: rare 0.00", "Full ASE: 1.00; Merge: -28b L(M) (3/3)", "Every lifecycle op empirically necessary"],
    ]
    story.append(make_table(synth_tbl, [2.05 * inch, 1.85 * inch, 1.90 * inch, 1.46 * inch], font_size=7.4))

    # =========================================================================
    # PAGE 3: REAL-WORLD BENCHMARKS & 4TH-DOMAIN TRANSFER
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("4. Real-World Transfer: Classical Music, Omniglot Handwriting, &amp; AI Text Detection", s_h1))
    story.append(Paragraph(
        "Using the <i>exact same core ASE engine</i>, we evaluated transfer to (a) <b>Mozart &amp; Haydn public-domain "
        "string quartets</b> (264 movements strictly &ge; 95-year editions, quartet-grouped splits, existing Track AC "
        "De Bruijn stitcher preserved as Baseline A), (b) <b>Omniglot handwriting</b> (alphabet-grouped splits, strict "
        "firewall hiding human pen trajectories from discovery and model selection), and (c) an independent <b>4th domain "
        "(AI-vs-Human text probability-dynamics trajectories)</b> run by our sibling thread on <font face='Courier'>Qwen2.5-0.5B</font>.",
        s_body,
    ))

    fig6_path = os.path.join(FIG_DIR, "fig6_phase3_self_abstraction.png")
    if os.path.exists(fig6_path):
        story.append(Image(fig6_path, width=W, height=4.15 * inch, kind="proportional"))
        story.append(Paragraph(
            "<b>Figure 2 (Phase 3 Recursive Self-Abstraction &amp; 4th-Domain Transfer):</b> (A) 2-WL GNN beats 2D CNN and "
            "one-shot Autoseed-Graph on dense graphs; (B) Stage-2 self-abstraction on Mozart &amp; Haydn closes Haydn NLL "
            "to 0.95b of a 570k-bit Transformer at 638b; (C) Omniglot spatial-frame self-abstraction cuts MDL by -402b "
            "(3/3 seeds) while exposing the Bezier realism wall; (D) Unmodified ASE transfers to AI-vs-Human text dynamics.",
            s_caption,
        ))

    real_tbl = [
        ["Domain & Benchmark", "Prior / Baseline", "Best ASE Model", "Honest Assessment"],
        ["Music: Haydn Quartets\n(3 quartet-grouped seeds)", "C_AG: 121.98b / 0.956 nAUC\nA_TrackAC: 42.6k MDL\nE_Transf (570kb): 109.61b",
         "D_v3_SelfAbs (638b, 29 rules):\nNLL=110.56b (0.95b gap!)\nMDL=40.44k, nAUC=0.744",
         "Lowest MDL of all models; 895x smaller than E; tabular maxAUC 0.870 still open"],
        ["Music: Mozart Quartets\n+ 8-Phrase Identity", "C_AG: 120.02b / 0.938 nAUC\nE_Transf (570kb): 108.89b\nReal 8-phr: 0.718/0.631",
         "D_v2/v3 (419-437b, 18-19r):\nNLL=110.64b, MDL=29.13k\n8-phr ID: NN=0.886 / LR=0.936",
         "Level-2 motif_copy + run_cap + merged classes beat concrete graph_triad under MDL"],
        ["Omniglot Handwriting\n(strictly image-only, 3s)", "A_BPL: 0.956 maxAUC\nE_ConvVAE (3.89Mb): 1.000\nCeiling (parsed real): 0.598",
         "D_v3/v4 (272-362b):\nmaxAUC=0.951, MDL=106.74k\nStrokes: MAE=0.96, 76.3%<=1",
         "Best interpretable MDL & stroke recovery; Wall 1 (0.951 vs 0.598) remains open"],
        ["4th Domain: AI Text\n(Qwen2.5 dyn_seqs, V=16)", "0-AI Anomaly: 0.704 (0.291 mpt)\n1-shot kmer_nd: 0.826 HC3,\n0.755 RAID, 0.541 GPT-4 para",
         "Unmodified ASE (166-322b):\n0-AI: 0.737 HC3 / 0.629 mpt\nPaired: 0.962 / 0.906 / 0.657",
         "Zero-tweak +12 to +15 pts over 1-shot; zero <0.50 inversions across 11 tests"],
    ]
    story.append(make_table(real_tbl, [1.55 * inch, 1.85 * inch, 1.88 * inch, 1.98 * inch], font_size=7.3))

    # =========================================================================
    # PAGE 4: OPEN WALLS, FALSIFIED HYPOTHESES, & PUBLICATION ROADMAP
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("5. Where ASE &amp; autoseed_graph Helped vs Where They Hit Hard Walls", s_h1))
    story.append(Paragraph(
        "A key finding of this mission is an empirical rule of thumb for <b>when lexicalized subgraph mining "
        "(<font face='Courier'>autoseed_graph</font>) vs parameterized relational hierarchy dominates under MDL</b>:",
        s_body,
    ))
    story.append(Paragraph(
        "&bull; <b>Where <font face='Courier'>autoseed_graph</font> directly won:</b> On native relational graphs "
        "(<font face='Courier'>fastmotifs</font> recovered planted FFLs &amp; forbidden 3-cycles where one-shot "
        "<font face='Courier'>fm.grow</font> got 0/3) and 2D spacetime grids (<font face='Courier'>kmer_nd</font> pushed "
        "2D CA recovery to 3/3 exact F1 = 1.00).",
        s_bullet,
    ))
    story.append(Paragraph(
        "&bull; <b>Where concrete subgraph motifs lost under MDL:</b> On both 16-symbol Music (0/6 concrete "
        "<font face='Courier'>graph_triad</font> rules retained) and 30-script Omniglot (0/3 concrete "
        "<font face='Courier'>stroke_graph_motif</font> rules retained once exact Monte Carlo log-Z normalization was "
        "enforced), lexicalized 2–3-node tuples had too narrow support to pay their 21–28 bit code cost; Two-Part MDL "
        "consistently preferred <i>parameterized cross-symbol abstractions</i> (<font face='Courier'>motif_copy</font>, "
        "<font face='Courier'>run_cap</font>, <font face='Courier'>merged_ngram</font>, <font face='Courier'>cross_mid</font>, "
        "<font face='Courier'>t_junction</font>).",
        s_bullet,
    ))
    story.append(Paragraph(
        "&bull; <b>Falsified hypotheses preserved transparently:</b> (1) Removing Omniglot bitmap normalization (Exp 6B) "
        "broke anti-aliasing spectrum match (ceiling 0.598 &rarr; 1.000); (2) Post-hoc affine bounding-box scaling on "
        "Omniglot (Exp 3C) compressed MDL by -402b but stretched quadratic Bezier arcs (maxAUC 0.952 &rarr; 0.962); "
        "(3) Unphased lag-2/lag-3 observational equivalence (Exp 1C-v1) leaked 47.8b through the spacer slot (fixed to "
        "0.000000b in Exp 1C-v2); (4) 2D adjacency CNNs broke down on moderate-density graphs (fixed by "
        "<font face='Courier'>D5_GraphMPNN2WL</font>).",
        s_bullet,
    ))

    story.append(Paragraph("6. Concrete Publication Roadmap (From Working System to TMLR / ICLR)", s_h1))
    story.append(Paragraph(
        "To move from an audited research branch to a reviewer-proof paper (targeting <b>arXiv + TMLR</b> first, or "
        "<b>ICLR / ICML / NeurIPS</b> main track), four targeted Phase 4 hardening steps are underway:",
        s_body,
    ))

    road_tbl = [
        ["Phase 4 Workstream", "Target Gap Addressed", "Concrete Deliverable & Falsifiable Criterion"],
        ["4A. Ensembled 2-WL GNN\n(Dense Graphs, 5 seeds)", "Wall 5: 2nd-wave SGD variance on\ndense graphs (currently F1=0.57)",
         "3-seed ensembled D5_GraphMPNN2WL (40 ep + cosine LR) across 5 seeds;\nCriterion: F1 >= 0.85, >= 4/5 forbidden 3-cycle & shoulder recovery."],
        ["4B. External Published\nBaselines + Music Ablations", "Reviewer requirement: compare vs\nstandard published sparse/EBM baselines",
         "Head-to-head 5-seed benchmark on Synthetic & Music vs: (1) L1-Sparse\nCausal CRF, (2) NCE-EBM, (3) Sequitur/BPE grammar + real-domain ablations."],
        ["4C. 2-Voice Polyphonic\nMusic (Vln1 + Cello + Key)", "Wall 2: tabular maxAUC ~0.87 vs\n570k-bit Transformer 0.73-0.75",
         "Joint Vln1+Cello counterpoint & harmonic-state tokenization on the exact\nsame >=95-yr Mozart/Haydn quartets; Criterion: maxAUC < 0.79, ID >= 0.88."],
        ["4D. Honest Vision Scope\n& Reproducible Release", "Wall 1 (Omniglot 0.951 vs 0.598)\n& statistical power (3 -> 5-10 seeds)",
         "Either add multi-segment cubic motor splines OR present Omniglot cleanly\nas a representation-ceiling study; add Wilcoxon tests & one-command repo."],
    ]
    story.append(make_table(road_tbl, [1.58 * inch, 2.02 * inch, 3.66 * inch], font_size=7.4))
    story.append(Spacer(1, 7))

    story.append(make_box(
        "Reproducibility, Provenance & Verification Index (Commit c90c157)",
        "<b>Core Engine:</b> <font face='Courier'>adversarial_self_extraction/core/</font> "
        "(<font face='Courier'>engine.py, rule_ebm.py, discriminators.py, residuals.py, lifecycle.py, self_abstraction.py, "
        "autoseed_graph_bridge.py, evaluation.py</font>) &bull; <b>Unit Tests:</b> 8/8 passing "
        "(<font face='Courier'>pytest adversarial_self_extraction/tests/</font>, including strict Omniglot trajectory "
        "firewall, batch-vs-step rule exactness, autoseed_graph C-core bridge, and 1e-5 GNN permutation invariance).<br/>"
        "<b>Provenance:</b> <font face='Courier'>DATA_MANIFEST.json</font> logs SHA-256 hashes for Omniglot and verifies "
        "100% &ge;95-year public-domain editions for Mozart (Breitkopf &amp; Hartel 1881–82, 82 mvts) and Haydn "
        "(1772–1843 editions, 182 mvts; 27 Dover/Eulenburg movements excluded). All raw JSON checkpoints, logs, and "
        "6 publication-resolution figures (<font face='Courier'>figures/fig1..fig6.png</font>) are preserved on branch "
        "<font face='Courier'>adversarial-self-extraction</font> (<font face='Courier'>main</font> untouched).",
        bg=AMBER_BG, bd=AMBER_BD,
    ))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(f"Built {OUT_PDF} ({os.path.getsize(OUT_PDF):,} bytes)")


if __name__ == "__main__":
    build_pdf()
