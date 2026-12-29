"""Build a crisp, publication-grade PDF report for Inderpreet Sur summarizing all comparative
genomics, motifscan (1,987 PWMs + de novo autoseed), cross-phyla conservation, mitochondrial
subfunctionalization, E-box-free MYC target dissection, PGLS scaling audit, and GEX checks
relevant to Sur, Yu, Zielke, ..., Taipale (bioRxiv Dec 3, 2026).

Output PDF:
  - /home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity/visionary_creativity/results/inderpreet_pprc1_report/PPRC1_Comparative_Genomics_Report_Inderpreet.pdf
  - Copied to artifact directory for immediate viewing.
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage,
    PageBreak, HRFlowable, KeepTogether
)

# Register Matplotlib's bundled DejaVuSans TTFs so all Unicode (č, α, β, ρ, λ, →) renders cleanly!
_TTF_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DV",   os.path.join(_TTF_DIR, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DVB",  os.path.join(_TTF_DIR, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DVI",  os.path.join(_TTF_DIR, "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DVBI", os.path.join(_TTF_DIR, "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVBI")

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
RES_ROOT  = os.path.join(REPO_ROOT, "visionary_creativity", "results")
OUT_DIR   = os.path.join(RES_ROOT, "inderpreet_pprc1_report")
ART_DIR   = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(OUT_DIR, exist_ok=True)


def build_polished_figures():
    """Regenerate polished Fig 1 (Mito + Paralog Subfunctionalization, no empty ESRRA col)
    and Fig 2 (Cross-Phyla PPRC1/Srl E-Box Conservation + 3-Arm MYC Target Dissection)."""
    d6f = json.load(open(os.path.join(RES_ROOT, "stage6f_mito_pgc1_subfunc", "stage6f_mito_pgc1_subfunc.json")))
    d6e = json.load(open(os.path.join(RES_ROOT, "stage6e_cross_phyla_myc", "stage6e_cross_phyla_myc.json")))

    # --- FIGURE 1: Mitochondrial & Paralog Subfunctionalization ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=220)
    fig.suptitle("Subfunctionalization of Ancestral Myc–Srl: RP (PPRC1) vs. RiBi (MYC) vs. Mitochondria (PGC-1α/β)",
                 fontsize=11.5, fontweight="bold", y=0.98)

    ax = axes[0]
    cls_stats = d6f["human_class_stats"]
    row_cls = ["RP", "RiBi", "Mito_OXPHOS", "Mito_Ribo_Biog", "Mito_FAO_TCA", "Control"]
    row_lbl = ["RP (n=24)", "RiBi (n=20)", "Mito OXPHOS (n=17)", "Mito Ribo/mtDNA (n=17)", "Mito FAO/TCA (n=14)", "Housekeeping Ctrl (n=19)"]
    col_feats = ["TCT%", "CACGTG%", "MYC", "NRF1", "YY1", "GABPA", "BANP", "CREB1", "SP1", "NFYA"]
    M = np.zeros((len(row_cls), len(col_feats)))
    for i, rc in enumerate(row_cls):
        for j, cf in enumerate(col_feats):
            if cf == "TCT%": M[i, j] = cls_stats[rc]["tct_pct"]
            elif cf == "CACGTG%": M[i, j] = cls_stats[rc]["cacgtg_pct"]
            else: M[i, j] = cls_stats[rc]["tfs"][cf]
    M_norm = M / (M.max(axis=0, keepdims=True) + 1e-6)
    ax.imshow(M_norm, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=1.0)
    for i in range(len(row_cls)):
        for j in range(len(col_feats)):
            v = M[i, j]
            txt = f"{v:.0f}%" if col_feats[j].endswith("%") else f"{v:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.6,
                    color=("white" if M_norm[i, j] > 0.62 else "black"), fontweight="bold")
    ax.set_xticks(np.arange(len(col_feats))); ax.set_xticklabels(col_feats, rotation=30, ha="right", fontsize=8.4)
    ax.set_yticks(np.arange(len(row_cls))); ax.set_yticklabels(row_lbl, fontsize=8.3)
    ax.set_title("A. Human Core Promoter & TF Grammar (-350..+150 bp)", fontweight="bold", fontsize=9.8)

    ax = axes[1]
    ps = d6f["paralog_subfunctionalization"]
    pkeys = [
        ("drosophila_melanogaster__srl", "Fly Srl\n(Ancestral)"),
        ("homo_sapiens__PPRC1",          "Human\nPPRC1"),
        ("mus_musculus__Pprc1",          "Mouse\nPprc1"),
        ("homo_sapiens__PPARGC1A",       "Human\nPPARGC1A"),
        ("mus_musculus__Ppargc1a",       "Mouse\nPpargc1a"),
        ("homo_sapiens__PPARGC1B",       "Human\nPPARGC1B"),
        ("mus_musculus__Ppargc1b",       "Mouse\nPpargc1b"),
    ]
    x = np.arange(len(pkeys)); w = 0.27
    e15  = [len(ps[k]["dn_1500_cacgtg"]) for k, _ in pkeys]
    znf  = [ps[k]["prox_tf_hits"].get("ZNF143", 0) for k, _ in pkeys]
    atf  = [ps[k]["prox_tf_hits"].get("ATF4", 0) for k, _ in pkeys]
    ax.bar(x - w, e15, width=w, color="#c62828", alpha=0.92, label="Intron 1 (+0..1.5 kb) CACGTG")
    ax.bar(x,     znf, width=w, color="#1565c0", alpha=0.90, label="Promoter ZNF143 (Growth/CGI)")
    ax.bar(x + w, atf, width=w, color="#2e7d32", alpha=0.90, label="Promoter ATF4 (Metabolic/Stress)")
    for xi, (ev, zv, av) in enumerate(zip(e15, znf, atf)):
        ax.text(xi - w, ev + 0.12, str(ev), ha="center", fontsize=8.0, fontweight="bold", color="#8e0000")
        if zv > 0: ax.text(xi, zv + 0.12, str(zv), ha="center", fontsize=8.0, fontweight="bold", color="#0d47a1")
        if av > 0: ax.text(xi + w, av + 0.12, str(av), ha="center", fontsize=8.0, fontweight="bold", color="#1b5e20")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in pkeys], fontsize=8.0)
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("Canonical Motif Count", fontsize=8.8)
    ax.set_title("B. Paralog Cis-Regulatory Split (Srl → PPRC1 / PGC-1α / PGC-1β)", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig1_path = os.path.join(OUT_DIR, "fig1_mito_and_paralog_subfunc.png")
    fig.savefig(fig1_path, dpi=220)
    plt.close(fig)

    # --- FIGURE 2: Cross-Phyla Conservation of PM1-5 + 3-Arm Dissection of Conserved MYC Targets ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=220)
    fig.suptitle("Cross-Phyla Conservation of PPRC1/Srl Intron-1 E-Boxes & Three-Arm Architecture of MYC Targets",
                 fontsize=11.5, fontweight="bold", y=0.98)

    # Panel A: Cross-phyla Intron 1 CACGTG positions across 600 Myr!
    ax = axes[0]
    phyla_show = [r for r in d6e["phyla_pprc1"] if r["species"] not in ("ornithorhynchus_anatinus", "monodelphis_domestica")]
    y_lbls = []
    for yi, r in enumerate(phyla_show):
        y_lbls.append(r["label"].replace(" (", "\n("))
        ax.axhline(yi, color="#d8d8d8", lw=1.2, zorder=1)
        ax.plot([0, 1500], [yi, yi], color="#bdbdbd", lw=2.2, zorder=1)
        # Mark Exon 1 -> Intron 1 boundary
        ax.scatter([r["ex1_len"]], [yi], marker="|", s=140, color="#555555", lw=1.8, zorder=2)
        if r["dn_cacgtg"]:
            ax.scatter(r["dn_cacgtg"], [yi] * len(r["dn_cacgtg"]), s=75, color="#c62828",
                       edgecolors="black", linewidths=0.5, zorder=4, label=("Intron 1 / Exon 1 CACGTG" if yi == 0 else None))
        ax.text(1530, yi, f"n={len(r['dn_cacgtg'])}", va="center", fontsize=8.0, fontweight="bold", color="#8e0000")
    ax.axvline(0, color="black", lw=1.2, ls="--")
    ax.set_yticks(np.arange(len(phyla_show))); ax.set_yticklabels(y_lbls, fontsize=8.0)
    ax.set_xlim(-60, 1720)
    ax.set_xlabel("Position Downstream of Canonical TSS (bp; vertical tick = Exon 1 / Intron 1 splice)", fontsize=8.4)
    ax.set_title("A. 600-Myr Conservation of PPRC1/Srl Proximal E-Box Cluster\n(+ 43/50 [86%] Placentals Retain All 5 PM1–5 Sites)",
                 fontweight="bold", fontsize=9.4)
    ax.grid(axis="x", alpha=0.22)

    # Panel B: 3-Arm Dissection of 132 Conserved Human MYC GEX Targets (Stacked % Bars by Module!)
    ax = axes[1]
    mods = ["RiBi", "Metab_Nuc", "Mito_Trans", "RP", "CellCycle_Rep", "Chaperone_Prot", "Translation", "Splicing_RNA"]
    mod_lbl = ["RiBi\n(n=20)", "Metab/Nuc\n(n=14)", "Mito Imp.\n(n=10)", "RP\n(n=24)",
               "Cell Cycle\n(n=12)", "Chap/Prot\n(n=18)", "Translation\n(n=16)", "Splicing\n(n=18)"]
    hu = d6e["human_myc_targets"]
    p_ebox, p_entp, p_entn = [], [], []
    for m in mods:
        sub = [r for r in hu if r["module"] == m]
        n = len(sub)
        p_ebox.append(sum(r["has_can_ebox"] == 1 for r in sub) / n * 100)
        p_entp.append(sum(r["has_can_ebox"] == 0 and r["has_tct"] == 1 for r in sub) / n * 100)
        p_entn.append(sum(r["has_can_ebox"] == 0 and r["has_tct"] == 0 for r in sub) / n * 100)
    x = np.arange(len(mods))
    ax.bar(x, p_ebox, color="#c62828", alpha=0.90, label="Arm 1: Direct Canonical CACGTG (E-box+)")
    ax.bar(x, p_entp, bottom=p_ebox, color="#2e7d32", alpha=0.90, label="Arm 2: E-box− & TCT+ (PPRC1/TCT Relay)")
    ax.bar(x, p_entn, bottom=np.array(p_ebox) + np.array(p_entp), color="#5c6bc0", alpha=0.88,
           label="Arm 3: E-box− & TCT− (TF Relays / Degenerate E-box / CGI)")
    ax.set_xticks(x); ax.set_xticklabels(mod_lbl, fontsize=7.8)
    ax.set_ylim(0, 118)
    ax.set_ylabel("% of Conserved Human MYC Targets", fontsize=8.8)
    ax.set_title("B. Three-Arm Architecture of 132 Human MYC GEX Targets", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.3, loc="upper right", framealpha=0.94)
    ax.grid(axis="y", alpha=0.22)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig2_path = os.path.join(OUT_DIR, "fig2_cross_phyla_and_3arm_myc.png")
    fig.savefig(fig2_path, dpi=220)
    plt.close(fig)

    return fig1_path, fig2_path


def build_pdf():
    fig1_path, fig2_path = build_polished_figures()
    fig3_path = os.path.join(RES_ROOT, "stage6d_pprc1_scaling", "stage6d_pprc1_mammalian_scaling.png")
    fig4_path = os.path.join(RES_ROOT, "stage6c_motifscan_promoters", "stage6c_motifscan_rp_ribi_pprc1.png")

    pdf_path = os.path.join(OUT_DIR, "PPRC1_Comparative_Genomics_Report_Inderpreet.pdf")
    doc = SimpleDocTemplate(
        pdf_path, pagesize=A4,
        leftMargin=16*mm, rightMargin=16*mm, topMargin=16*mm, bottomMargin=16*mm,
        title="Comparative Genomics & Cis-Regulatory Architecture of the MYC-PPRC1 Axis",
        author="Comparative Promoter Audit (motifscan v1.11.0 / Ensembl / AnAge / GSE190756)",
    )

    styles = getSampleStyleSheet()
    NAVY  = colors.HexColor("#13294b")
    SLATE = colors.HexColor("#334155")
    TEAL  = colors.HexColor("#0f766e")
    RED   = colors.HexColor("#b91c1c")
    BG_LT = colors.HexColor("#f1f5f9")
    BG_YL = colors.HexColor("#fef3c7")
    BDR   = colors.HexColor("#cbd5e1")

    s_title = ParagraphStyle("TitleCustom", parent=styles["Title"], fontName="DVB",
                             fontSize=14.5, leading=18.5, textColor=NAVY, alignment=0, spaceAfter=4)
    s_sub   = ParagraphStyle("SubCustom", parent=styles["Normal"], fontName="DVI",
                             fontSize=8.4, leading=11.5, textColor=SLATE, spaceAfter=7)
    s_h1    = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontName="DVB",
                             fontSize=10.8, leading=13.8, textColor=NAVY, spaceBefore=8, spaceAfter=4)
    s_body  = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontName="DV",
                             fontSize=8.2, leading=11.6, textColor=colors.HexColor("#1e293b"), spaceAfter=4.5)
    s_bul   = ParagraphStyle("BulCustom", parent=s_body, leftIndent=11, firstLineIndent=-7, spaceAfter=3.0)
    s_cap   = ParagraphStyle("CapCustom", parent=styles["Normal"], fontName="DVI",
                             fontSize=7.4, leading=9.8, textColor=SLATE, spaceBefore=2, spaceAfter=6)
    s_box   = ParagraphStyle("BoxCustom", parent=s_body, fontSize=7.2, leading=9.8, spaceAfter=0)

    def make_callout(title_txt, body_txt, bg=BG_LT, border_col=NAVY):
        t = Table([[Paragraph(f"<b>{title_txt}</b><br/>{body_txt}", s_box)]], colWidths=[178*mm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), bg),
            ("LINEBEFORE", (0, 0), (0, -1), 3.0, border_col),
            ("TOPPADDING", (0, 0), (-1, -1), 5.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ]))
        return t

    def styled_table(data, col_widths, font_size=7.0):
        s_th = ParagraphStyle("TH", parent=styles["Normal"], fontName="DVB", fontSize=font_size,
                              leading=font_size + 2.0, textColor=colors.white)
        s_td = ParagraphStyle("TD", parent=styles["Normal"], fontName="DV", fontSize=font_size,
                              leading=font_size + 2.0, textColor=colors.HexColor("#1e293b"))
        wrapped = []
        for ri, row in enumerate(data):
            st = s_th if ri == 0 else s_td
            wrapped.append([Paragraph(str(c).replace("\n", "<br/>"), st) for c in row])
        tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("GRID", (0, 0), (-1, -1), 0.35, BDR),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        return tbl

    def fit_img(path, width_mm=176):
        from PIL import Image as PILImage
        w_px, h_px = PILImage.open(path).size
        w_pt = width_mm * mm
        h_pt = w_pt * (h_px / float(w_px))
        return RLImage(path, width=w_pt, height=h_pt)

    story = []

    # =========================================================================
    # PAGE 1: TITLE, ATTRIBUTION, EXECUTIVE SUMMARY & MANUSCRIPT RECOMMENDATIONS
    # =========================================================================
    story.append(Paragraph("Comparative Genomics & Cis-Regulatory Audit of the MYC–PPRC1 Axis", s_title))
    story.append(Paragraph(
        "Prepared for Inderpreet Sur by Antigravity AI Research Agent (with Jussi Taipale) — Companion Analysis to "
        "Sur, Yu, Zielke, Dong, Zhao, Pilström, Palin, Yan, Varjosalo &amp; Taipale "
        "(bioRxiv 2026.12.01.770473: <i>MYC–PPRC1 axis drives ribosome biogenesis and cancer</i>) | December 29, 2026", s_sub))
    story.append(HRFlowable(width="100%", thickness=1.2, color=NAVY, spaceAfter=6))

    story.append(make_callout(
        "Attribution Note (Mechanistic Context):",
        "All analyses below are original comparative sequence, motifscan (<i>tss_motif</i> v1.11.0; 1,987 experimental HT-SELEX/CAP-SELEX/JASPAR PWMs + de novo <i>autoseed</i>), "
        "phylogenetic (PGLS), and RNA-seq (GSE190756) audits on Ensembl genomes. Where PPRC1's nascent-RNA binding and TCT-promoter-specific transcriptional activation mechanism "
        "is referenced to interpret our promoter findings, it is explicitly attributed to <b>Sabath, Vojtek, Nemčko et al. (bioRxiv 2026, Plaschka &amp; Stark groups)</b>, "
        "as cited in Sur et al. (2026).",
        bg=BG_YL, border_col=colors.HexColor("#b45309")
    ))
    story.append(Spacer(1, 6))

    story.append(Paragraph("1. Executive Summary & Actionable Takeaways for the Manuscript", s_h1))
    bullets = [
        ("<b>Strongest conservation result for the paper (Extended Data Fig. 3 PM1–5):</b> The exact 5-E-box proximal Intron 1 cluster mutated in mouse <i>Pprc1</i> "
         "(+308..+736 bp; Human +240..+674 bp) is an ancient ~600 Myr bilaterian regulatory module (3–5 sites from <i>Drosophila srl</i> through Zebrafish, <i>Xenopus</i>, Chicken, and Mammals). "
         "Across <b>50 verified-TSS placental mammals</b> spanning all 11 orders, <b>43/50 (86%) conserve all 5 exact canonical CACGTG E-boxes</b> and <b>49/50 (98%) conserve 4–5</b> (0/50 have &lt;3)."),
        ("<b>Clean cis-regulatory subfunctionalization of ancestral <i>Srl</i> → <i>PPRC1</i> vs. <i>PPARGC1A/B</i> (explaining your fly-vs-mammal divergence):</b> "
         "Among the three mammalian <i>Srl</i> paralogs, <b>only <i>PPRC1</i></b> expanded/locked in the 5-site Intron 1 MYC cluster plus a mammalian-specific triple ZNF143/THAP11 + BANP growth promoter. "
         "Conversely, <i>PPARGC1A</i> (PGC-1α) shed the Intron 1 MYC cluster (to 1 distant site) and its CpG island (CpG O/E 0.13–0.28), switching to inducible ATF4/CREB1/MEF2 stress control. "
         "Downstream, mammalian <b>mitochondrial OXPHOS &amp; FAO/TCA promoters</b> lack both MYC E-boxes (12–14% vs. 85% in RiBi, <i>p</i>&lt;0.001) and TCT initiators (7–12% vs. 75% in RP), "
         "instead using canonical PGC-1α/β partners: <b>YY1 (15.7×, <i>p</i>=0.0002), NRF1 (1.94/prom), GABPA/NRF2 (<i>p</i>=0.023), and nuclear receptors (RXRG/RARA/ESR2/THRB)</b>."),
        ("<b>Conserved MYC targets without E-boxes split cleanly into two distinct arms:</b> Across 132 conserved Human MYC targets (-500..+1000 bp), 49% carry canonical CACGTG and 51% do not. "
         "Among E-box− targets, <b>TCT initiators explain 91% (10/11) of E-box− Ribosomal Proteins</b> (and 25% of E-box− translation factors — directly fitting the MYC→PPRC1→TCT relay of Sur et al. and Sabath et al.), "
         "whereas the remaining 78% of E-box− targets (splicing/hnRNPs 0% TCT, chaperonins/proteasome 6% TCT, MCM/cell-cycle 0% TCT) rely on <b>DRE/M1BP in flies (71%)</b> and "
         "<b>secondary TF relays (E2F1/NFYA/MYBL2, NRF1), degenerate bHLH E-boxes (MSC/BHLHE22), and active CpG-island tethering (SP1/GABPA/CREB1)</b> in humans."),
        ("<b>What NOT to claim in the paper (Phylogenetic PGLS audit of body-size/lifespan scaling):</b> An upstream promoter CACGTG (-30 bp before ZNF143 #1) looks strongly correlated with mammalian body mass "
         "under naive OLS (<i>p</i>=8.0×10<super>-8</super>), but collapses under strict Brownian-motion PGLS (<b><i>p</i>=0.103</b>; MLE PGLS λ=0.92, <b><i>p</i>=0.041</b>; lifespan <i>p</i>=0.55) because it reflects only ~2–3 clade transitions "
         "(0/27 Euarchontoglires incl. Human/Gorilla vs. 16/20 Fereuungulata incl. 0.8 kg mink/polecat). Similarly, PM1–5 Intron 1 shows no significant mass (<i>p</i>=0.43) or lifespan (<i>p</i>=0.063) scaling under PGLS."),
    ]
    for b in bullets:
        story.append(Paragraph(f"• {b}", s_bul))

    story.append(PageBreak())
    story.append(Paragraph("2. Subfunctionalization: Drosophila Srl → Mammalian PPRC1, PPARGC1A &amp; PPARGC1B", s_h1))
    story.append(Paragraph(
        "In <i>Drosophila</i>, mutating E-boxes in single-copy <i>Spargel (Srl)</i> strongly alters mitochondrial respiration/translation alongside growth, whereas in mouse intestinal stem cells and "
        "human COV362 cancer cells, <i>PPRC1</i> perturbation predominantly collapses cytosolic ribosome biogenesis / ribosomal proteins with a subtler mitochondrial effect (Sur et al., Figs. 1 &amp; 4). "
        "Comparing cis-regulatory architecture across the paralogs and across 67 Human mitochondrial/control promoters (vs. 24 RP and 20 RiBi promoters; <i>motifscan</i> 1,987 PWMs) reveals a clean two-level evolutionary split:", s_body))

    t_sub = styled_table([
        ["Gene / Target Class", "Core Promoter & CpG", "Intron 1 / Prox. MYC", "Dominant Enriched TF Partners (motifscan)", "Primary Coactivator Arm"],
        ["Fly Srl (Ancestral)", "CpG=1.30; CREB1/MEF2A", "3 CACGTG (+34..+1127)", "MYC + CREB1 + MEF2A + YY1 (dual-input)", "Ancestral Dual (Growth + Mito)"],
        ["Human / Mouse PPRC1", "CpG=0.90 / 0.61; 0 ATF4", "5 CACGTG (PM1–5!)", "ZNF143 (3×) + THAP11 (3×) + BANP + YY1", "MYC → Growth / TCT RP Relay"],
        ["Human / Mouse PPARGC1A", "Non-CGI (CpG=0.28/0.13)", "1 distant (+1233/+1270)", "ATF4 (4×, 38× vs Ctrl) + CREB1 (3–4×) + MEF2A", "Inducible Metabolic / Stress"],
        ["Human / Mouse PPARGC1B", "CGI (CpG=0.88 / 0.53)", "2–3 (+503..+899 bp)", "Intermediate (0 ZNF143, 0 BANP, 0 ATF4)", "Constitutive Mito / OXPHOS"],
        ["Human RP (n=24)", "TCT=75%; low SP1 (2.1)", "54% CACGTG (MYC=0.54)", "TCT initiator + BANP (0.92) + GABPA (2.58) + YY1", "PPRC1-Relayed (TCT / 5'TOP)"],
        ["Human RiBi (n=20)", "TCT=25%; high SP1 (4.2)", "85% CACGTG (MYC=1.90)", "Direct MYC/USF (+27..+38 bp 5'UTR) + NRF1 + SP1", "Direct MYC Target Core"],
        ["Human Mito OXPHOS (n=17)", "TCT=12%; CpG=0.86", "11.8% CACGTG (p=5e-4)", "YY1 (15.7×, p=2e-4) + NRF1 (1.94) + ESR2 + SP1", "PGC-1α / PGC-1β (YY1/NRF1/ERR)"],
        ["Human Mito Ribo/mtDNA (17)", "TCT=0%; CpG=0.87", "47.1% CACGTG (MYC=0.76)", "GABPA/NRF2 (2.59, p=0.023) + NRF1 + YY1 + THRB", "Mixed PGC-1α/β + Residual MYC"],
        ["Human Mito FAO/TCA (n=14)", "TCT=7%; CpG=0.76", "14.3% CACGTG (p=0.001)", "RXRG (z=+15 vs RP) + RARA + YY1 + BANP + SP1", "PGC-1α / PGC-1β (PPAR/RXR/ERR)"],
    ], col_widths=[34*mm, 31*mm, 32*mm, 49*mm, 32*mm], font_size=7.0)
    story.append(t_sub)
    story.append(Spacer(1, 5))
    story.append(fit_img(fig1_path, width_mm=176))
    story.append(Paragraph(
        "<b>Figure 1.</b> (A) Human core promoter and TF grammar across cytosolic RP, RiBi, three nuclear-encoded mitochondrial arms, and housekeeping controls "
        "(<i>motifscan</i> frac=0.85, -350..+150 bp; CACGTG in -500..+1000 bp; column-normalized shading). Mitochondrial OXPHOS and FAO/TCA genes lack both TCT initiators (7–12% vs. 75% RP) "
        "and canonical MYC E-boxes (12–14% vs. 85% RiBi), relying instead on PGC-1α/β partner motifs (YY1, NRF1, GABPA/NRF2, RXRG/RARA/ESR2, SP1). "
        "(B) Cis-regulatory subfunctionalization of the <i>Srl</i> paralogs: only <i>PPRC1</i> expanded the ancestral Intron 1 CACGTG cluster to 5 sites and gained the triple ZNF143 growth promoter, "
        "while <i>PPARGC1A</i> shed both and gained ATF4/CREB1 stress elements.", s_cap))

    # =========================================================================
    # PAGE 2: CROSS-PHYLA PM1-5 CONSERVATION & THREE-ARM MYC TARGET ARCHITECTURE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("3. Cross-Phyla Conservation of PM1–5 &amp; Three-Arm Dissection of E-Box-Free MYC Targets", s_h1))
    story.append(Paragraph(
        "<b>Ancient 600-Myr Conservation of the Intron 1 E-Box Cluster:</b> Scanning -1000..+1500 bp around the canonical TSS of <i>PPRC1/Srl</i> across metazoan classes shows that "
        "proximal downstream / Intron 1 canonical CACGTG clustering predates vertebrates: <i>Drosophila srl</i> carries 3 canonical CACGTG sites (+34, +589, +1127 bp), "
        "Zebrafish <i>pprc1</i> carries 5 (+51..+1408 bp), <i>Xenopus</i> carries 3 (+230..+938 bp), Chicken carries 3 (+192..+813 bp), and placental mammals lock in the exact 5-site PM1–5 cluster "
        "(Mouse +308, +585, +660, +711, +736 bp; Human +240, +529, +604, +649, +674 bp — identical inter-site spacings of ~280, 75, 45–51, and 25 bp). "
        "Across <b>50 verified-TSS placental mammals</b>, <b>43/50 (86%)</b> preserve all 5 exact CACGTG sites and <b>49/50 (98%)</b> preserve 4–5 (100% of 12 Primates, 6 Artiodactyla, 4 Cetacea, "
        "2 Perissodactyla, and 2 Lagomorpha carry 5/5). Meanwhile, the triple ZNF143/THAP11 promoter array is absent in invertebrates, fish, amphibians, and reptiles (0 sites), appears at 1 site in Chicken, "
        "and expands to 3 sites in placental mammals.", s_body))

    story.append(Paragraph(
        "<b>What Drives Conserved MYC GEX Targets Without Canonical E-Boxes?</b> Auditing <b>132 conserved Human MYC targets</b> (core MSigDB Hallmark MYC_TARGETS_V1 across 8 functional modules) "
        "and <b>46 <i>Drosophila</i> orthologs</b> (-500..+1000 bp) shows that <b>TCT promoters explain nearly all E-box-free Ribosomal Proteins, while a third distinct mechanism class drives the remaining 78%</b>:", s_body))

    t_3arm = styled_table([
        ["MYC Target Arm", "Human (N=132)", "Fly (N=46)", "Dominant Modules", "Primary Cis-Regulatory Mechanism"],
        ["Arm 1: Direct E-box+\n(Canonical CACGTG)", "65 / 132\n(49.2%)", "31 / 46\n(67.4%)",
         "RiBi (85% Hu, 100% Fly);\nMetab/Nuc (64%/100%);\nMito-Import (60%)",
         "Direct MYC:MAX binding to proximal / 5'-UTR / Intron 1 CACGTG E-boxes (peaks +27..+38 bp in RiBi)"],
        ["Arm 2: E-box− & TCT+\n(PPRC1/TCT Relay)", "15 / 67 E-box−\n(22.4%)", "1 / 15 E-box−\n(6.7%)*",
         "Ribosomal Proteins (10/11 =\n91% of E-box− RP are TCT+);\nTranslation eEF/PABPC1 (25%)",
         "MYC → PPRC1 → TCT-promoter nascent-RNA activation (Sur et al. 2026; mechanism: Sabath, Vojtek, Nemčko et al. bioRxiv 2026)"],
        ["Arm 3: E-box− & TCT−\n(Non-TCT Indirect / Tethered)", "52 / 67 E-box−\n(77.6%)", "14 / 15 E-box−\n(93.3%)",
         "Splicing/hnRNPs (14/18, 0% TCT);\nChap/Proteasome (11/18, 6% TCT);\nCell Cycle/MCM (6/12, 0% TCT)",
         "Fly: DRE/DREF (10/14 = 71%) + M1BP (21%). Human: active CpG islands (CpG=0.88) via secondary TF relays (E2F1/NFYA/MYBL2, NRF1), degenerate bHLH E-boxes (MSC/BHLHE22; 0.75/prom), & WDR5/Pol II pause-release tethering"],
    ], col_widths=[34*mm, 21*mm, 20*mm, 42*mm, 61*mm], font_size=7.2)
    story.append(t_3arm)
    story.append(Paragraph(
        "<i>*In Drosophila, 6/11 RP promoters are TCT+, and 5 of those 6 also retain a canonical CACGTG within -500..+1000 bp; similarly in Human, 8/24 RP genes carry BOTH CACGTG and TCT, "
        "indicating cooperative dual-input regulation on many RP promoters and full PPRC1/TCT handoff on the 46% of Human RP genes lacking CACGTG.</i>", s_cap))

    story.append(fit_img(fig2_path, width_mm=176))
    story.append(Paragraph(
        "<b>Figure 2.</b> (A) Exact coordinates of canonical CACGTG E-boxes downstream of the canonical TSS (0..+1500 bp; vertical tick = Exon 1 / Intron 1 splice junction) across 7 metazoan classes "
        "from <i>Drosophila srl</i> to Human <i>PPRC1</i>. (B) Stacked breakdown of 132 conserved Human MYC targets into Arm 1 (E-box+), Arm 2 (E-box− &amp; TCT+, heavily concentrated in RP and translation), "
        "and Arm 3 (E-box− &amp; TCT−, dominating splicing, chaperonin/proteasome, and cell-cycle modules).", s_cap))

    # =========================================================================
    # PAGE 3: STRICT PHYLOGENETIC PGLS AUDIT OF PPRC1 SCALING & GEX CHECK
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("4. Mammalian Size/Lifespan Scaling Audit (PGLS) &amp; Cross-Species RNA-Seq GEX", s_h1))
    story.append(Paragraph(
        "Because reduced <i>Myc</i> extends lifespan in mice (Hofmann et al. 2015) and <i>Pprc1</i> E-box mutation reduces intestinal tumor burden in <i>Apc<super>Min/+</super></i> mice (Sur et al. 2026), "
        "we tested across <b>68 Ensembl mammals</b> (50 verified-TSS placentals matched to AnAge body mass, maximum lifespan, and Kleiber lifetime cell-division load M<super>0.75</super>×L) "
        "whether cis-regulatory elements in either the <i>PPRC1</i> proximal promoter or the Intron 1 PM1–5 cluster scale with body size or longevity. "
        "Crucially, we tested every feature under <b>Phylogenetic Generalized Least Squares (PGLS)</b> using TimeTree/Meredith 2011 divergence times to guard against phylogenetic pseudoreplication:", s_body))

    t_pgls = styled_table([
        ["PPRC1 Feature (N=50 verified placentals)", "Naive OLS (λ=0)\nvs. log10(Mass)", "Strict BM PGLS (λ=1)\nvs. log10(Mass)", "MLE PGLS (λ_MLE)\nvs. log10(Mass)", "BM PGLS\nvs. Lifespan", "Statistical Verdict"],
        ["Intron 1 PM1–5 CACGTG count\n(Extended Data Fig. 3)", "b=-0.018\np=0.625", "b=-0.049, t=-0.80\np=0.430", "λ=0.44\np=0.277", "b=-0.489, t=-1.90\np=0.063 (ns)", "Ultra-conserved (86% 5/5);\nno significant scaling"],
        ["Promoter exact CACGTG\n(-30 bp before ZNF143 #1)", "b=+0.184\np=8.0×10<super>-8</super>", "b=+0.061, t=+1.66\np=0.103 (ns)", "λ=0.92\np=0.041", "b=+0.098\np=0.549 (ns)", "Borderline / Clade-driven\n(DO NOT claim in paper)"],
        ["Promoter syntenic MYC\n(-30 bp PWM hit)", "b=+0.163\np=2.9×10<super>-5</super>", "b=+0.020, t=+0.49\np=0.628 (ns)", "λ=0.97\np=0.543", "b=-0.063\np=0.714 (ns)", "Not significant after PGLS"],
        ["Promoter syntenic BANP\n(+18 bp after ZNF143 #1)", "b=+0.069\np=0.108", "b=+0.117, t=+2.36\np=0.022", "λ=0.99\np=0.022", "b=+0.147\np=0.512 (ns)", "Exploratory only\n(fails multiple-test corr.)"],
        ["Promoter CpG O/E", "b=+0.011\np=0.232", "b=+0.022, t=+1.28\np=0.208 (ns)", "λ=0.27\np=0.226", "b=+0.020\np=0.785 (ns)", "Not significant"],
    ], col_widths=[41*mm, 24*mm, 29*mm, 23*mm, 27*mm, 34*mm], font_size=6.8)
    story.append(t_pgls)
    story.append(Spacer(1, 4))

    story.append(Paragraph(
        "<b>Why the dramatic naive <i>p</i>=8.0×10<super>-8</super> for promoter CACGTG disappears under PGLS:</b> Phylogenetically, the -30 bp promoter CACGTG represents only ~2–3 independent "
        "transitions: it is <b>0/27 (0%) across all Euarchontoglires</b> (including 62 kg Human and 140 kg Gorilla), <b>16/20 (80%) across Fereuungulata</b> (including small 0.81 kg polecat and 0.93 kg mink, "
        "pointing to one ancestral gain ~79 Mya with secondary losses in canids and horse; within-Carnivora ρ=+0.17, <i>p</i>=0.69), and 1/2 in Afrotheria (Elephant 4.8 t vs. sister Rock Hyrax 3.6 kg). "
        "Meanwhile, scanning the entire <b>Intron 1 (3.1–5.2 kb) across 11 mammals</b> (including the distal Ensembl regulatory peaks ENSR10_85245K and ENSR10_93HJKH) confirmed zero scaling of intron length "
        "(ρ=-0.11), CpG (ρ=-0.26), or TF density (all |ρ|≤0.31, <i>p</i>&gt;0.35). Likewise, in <b>real cross-species mammalian RNA-seq (GSE190756, Lu et al. 2022; 522 samples, 20 mammals × 6 adult tissues)</b>, "
        "<i>PPRC1</i> tightly co-varies with <i>MYC</i> (<b>ρ=+0.584, <i>p</i>=3.9×10<super>-49</super></b>) and housekeeping-relative <i>PPRC1</i> shows only a modest positive trend across 6/6 adult tissues "
        "(6-tissue mean ρ_mass=+0.345, <i>p</i>=0.14; lifespan ρ=+0.137, <i>p</i>=0.56) — consistent with Sur et al.'s finding that bulk adult tissue <i>Pprc1</i> expression is buffered by MYC-independent baseline transcription "
        "while MYC-driven induction acts specifically in proliferating stem/progenitor compartments.", s_body))

    story.append(fit_img(fig3_path, width_mm=136))
    story.append(Paragraph(
        "<b>Figure 3.</b> Stage 6D phylogenetic audit of the <i>PPRC1</i> promoter across 63 placental mammals (50–52 verified-TSS placentals). "
        "(A) CpG O/E vs. lifetime division load colored by superclade. (B) Size-vs-phylogeny comparison showing why naive correlation is driven by clade contrast (0% in rodents/primates vs. 72% in Fereuungulata/Elephant giants). "
        "(C–D) Within-clade correlations and cassette map ordered by adult body mass.", s_cap))

    # =========================================================================
    # PAGE 4: 7-MAMMAL MOTIFSCAN PROMOTER ATLAS (RP vs RiBi vs PPRC1)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("5. Reference Atlas: RP vs. RiBi vs. PPRC1 Promoter Architecture Across 7 Mammals", s_h1))
    story.append(Paragraph(
        "For reference in manuscript revisions and follow-up experiments, Figure 4 summarizes the full <b><i>motifscan</i> (1,987 experimental PWMs + de novo <i>autoseed</i> + base-pair <i>scan_tss</i>)</b> "
        "audit across <b>335 canonical Ensembl promoters</b> (18 RP, 18 RiBi, <i>PPRC1</i>, <i>PPARGC1A/B</i>, and 12 matched housekeeping controls across Human, Mouse, Little Brown Bat, Naked Mole-Rat, "
        "Cow, African Elephant, and Blue Whale). Key validated gene-level contrasts (averaged across 7 mammals per gene, avoiding species pseudoreplication):", s_body))

    atlas_b = [
        "<b>RiBi vs. RP &amp; Control:</b> Direct MYC/MAX/USF E-boxes are the #1–#5 enriched motifs across all 1,987 PWMs (MYC <i>z</i>=+18.0, 3.41×; gene-level MWU <i>p</i>=0.0001 vs. Ctrl, <i>p</i>=0.0012 vs. RP), peaking sharply at <b>+27 bp (MYC) and +38 bp (USF1)</b> in the proximal 5'-UTR. De novo <i>autoseed</i> on RiBi vs. RP blindly recovered the exact 10-bp NRF1 palindrome (<b>GCGCATGCGC</b>, 2.9×) and SP1 GC-box (<b>GGGGCGG</b>, 2.3×).",
        "<b>RP vs. RiBi &amp; Control:</b> Blind de novo <i>autoseed</i> recovered the exact 10-bp BANP CGCG-element (<b>TCTCGCGAGA</b>, 3.5×; #1 in 1,987 PWMs, <i>z</i>=+23.5, MWU <i>p</i>=0.034, peaking at -41 bp), alongside TCT initiators (75% in Human RP), GABPA/ETS (+5 bp), downstream YY1 (+53 bp, <i>p</i>=0.050), and TP53 (<i>p</i>=0.040 vs. RiBi), while SP1/KLF GC-boxes are strongly depleted (<i>p</i>=0.0008 vs. RiBi).",
        "<b><i>PPRC1</i> promoter uniqueness:</b> Across all 7 mammals, <i>PPRC1</i> is hyper-enriched in the base-pair-locked triple ZNF143/THAP11 array (0, +66, +93 bp spacing; 42.6× vs. RiBi, 27.6× vs. RP) + YY1 (1.00/prom vs. 0.00 in <i>PPARGC1A/B</i>) while strongly depleted in GABPA/ETS (0.08× RP).",
    ]
    for b in atlas_b:
        story.append(Paragraph(f"• {b}", s_bul))

    story.append(Spacer(1, 4))
    story.append(fit_img(fig4_path, width_mm=122))
    story.append(Paragraph(
        "<b>Figure 4.</b> Stage 6C <i>motifscan</i> (1,987 experimental PWMs + exact <i>scan_tss</i>) comparative promoter atlas across 7 mammals (335 promoters). "
        "(A) Direct 1,987-PWM contrast of RP (+) vs. RiBi (−). (B) Base-pair TSS positional profiles (-240..+160 bp) showing the +27 bp RiBi MYC peak, -41 bp RP BANP peak, and -91/-64 bp <i>PPRC1</i> ZNF143 array. "
        "(C) Mean motif density across classes. (D) Exact <i>PPRC1</i> promoter motif coordinates across 7 mammals ordered by body mass.", s_cap))

    story.append(Spacer(1, 2))
    story.append(make_callout(
        "Provenance — Prompts, Repositories &amp; Data Sources Used (Signed: Antigravity AI Research Agent, with Jussi Taipale, 2026-12-29):",
        "<b>User Prompts Guiding This Audit:</b> "
        "(1) <i>\"find differences in promoters for ribosome biogenesis factors, ribosomal proteins or PPRC1\"</i> (+ <i>\"you can run motifscan if needed\"</i>); "
        "(2) <i>\"can you see any correlation to animal size or lifespan, number of stem cell divisions etc?\"</i>; "
        "(3) <i>\"write short report on the PPRC1 scaling\"</i> + <i>\"look also at the intronic enhancer, or are you talking about that? give clear prediction, does increased or decreased PPRC1 expression scale, and is that visible from GEX?\"</i>; "
        "(4) <i>\"is this statistically significant, it could be relevant to our paper in BioRxiv... Alex Stark also has biorxiv that explains the mechanism, be careful not to take things from there without attribution\"</i>; "
        "(5) <i>\"compare across phyla, including invertebrates? there are conserved MYC GEX targets that do not have E-boxes, are they TCT promoter driven? or is there another mechanism?\"</i>; "
        "(6) <i>\"write PDF report for Inderpreet; before writing, look also the mitochondrial targets, do they have different promoter set in mammals? so Srl to PGCa and PGCb instead of PPRC1.\"</i><br/>"
        "<b>Repositories &amp; Software:</b> "
        "<b>github.com/jutaipal/self-abstracting-networks</b> (branch <i>visionary-creativity</i>, commits 9fb1d32–190d024; scripts <i>run_stage6b</i> through <i>run_stage6f</i> &amp; <i>build_inderpreet_pprc1_pdf_report.py</i>); "
        "<b>github.com/jutaipal/motifscan</b> (<i>tss_motif</i> v1.11.0; 1,987 HT-SELEX/CAP-SELEX/JASPAR PWMs, <i>scan_tss</i>, <i>known_motifs</i>, de novo <i>autoseed</i>); "
        "<b>github.com/jutaipal/autoseed_graph</b> (<i>kmer_nd</i> signed contrastive discovery).<br/>"
        "<b>External Public Datasets:</b> Ensembl REST API (canonical TSS promoters &amp; Intron 1 sequences across 68 mammals &amp; 9 metazoan classes); "
        "AnAge HAGR (mammalian body mass &amp; longevity); Vincze et al. 2022 (<i>Nature</i>, mammalian cancer mortality risk); "
        "NCBI GEO GSE190756 (Lu et al. 2022, <i>Cell Metabolism</i>; 522 mammalian RNA-seq samples across 20 species × 6 tissues).",
        bg=BG_LT, border_col=TEAL
    ))

    def add_page_num(canvas, doc_):
        canvas.saveState()
        canvas.setFont("DV", 7.2)
        canvas.setFillColor(SLATE)
        canvas.drawString(16*mm, 9.5*mm, "MYC–PPRC1 Comparative Genomics Audit  |  Prepared for Inderpreet Sur (Antigravity AI Agent w/ Jussi Taipale, 2026-12-29)")
        canvas.drawRightString(A4[0] - 16*mm, 9.5*mm, f"Page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=add_page_num, onLaterPages=add_page_num)
    shutil.copy2(pdf_path, os.path.join(ART_DIR, "PPRC1_Comparative_Genomics_Report_Inderpreet.pdf"))
    shutil.copy2(fig1_path, os.path.join(ART_DIR, "fig1_mito_and_paralog_subfunc.png"))
    shutil.copy2(fig2_path, os.path.join(ART_DIR, "fig2_cross_phyla_and_3arm_myc.png"))
    print(f"Built PDF -> {pdf_path}", flush=True)
    print(f"Copied PDF -> {os.path.join(ART_DIR, 'PPRC1_Comparative_Genomics_Report_Inderpreet.pdf')}", flush=True)


if __name__ == "__main__":
    build_pdf()
