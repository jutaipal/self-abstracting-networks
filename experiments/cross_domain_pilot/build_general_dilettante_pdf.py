"""Build an airy, jargon-free 4-page Nature/Science-style PDF for a curious general scientist.

Covers the complete cross-domain journey (Physics, Quantum, Astronomy, Chess, Go,
Gravity from Planets to Spinning Galaxies, Galileo / Dark Matter / Dark Energy MDL Tribunal,
the new Red Plenty / Kantorovich-Novozhilov release, and the 4 real engine bugs fixed + verified).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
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

ROOT = Path(__file__).resolve().parents[2]
PRE_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/san-cross-domain-pilot/results")
POST_ROOT = ROOT / "results"
FIG_DIR = ROOT / "figures" / "general_reader"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PDF_OUT = ROOT / "SAN_General_Reader_Report.pdf"

C_PRE = "#94A3B8"
C_POST = "#047857"
C_TEAL = "#0E7490"
C_MLP = "#D97706"
C_RED = "#DC2626"
C_DARK = "#1E293B"
C_STAR = "#F59E0B"
C_INK = "#111827"
C_GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8,
    "xtick.color": C_INK,
    "ytick.color": C_INK,
    "text.color": C_INK,
})


def _rar_curve(log10_gb: np.ndarray, log10_a0: float = -9.843) -> np.ndarray:
    gb = 10.0 ** log10_gb
    a0 = 10.0 ** log10_a0
    x = np.sqrt(np.maximum(gb / a0, 1e-12))
    return np.log10(gb / np.maximum(1.0 - np.exp(-x), 1e-12))


def make_figures() -> tuple[Path, Path]:
    # Rebuild post-fix combined summary cleanly in memory from per-domain JSONs
    post_pilot = {}
    for dom in ("physics", "quantum", "astronomy", "chess", "go"):
        d = json.load(open(POST_ROOT / "cross_domain_pilot" / f"{dom}_results.json"))
        for t in d["tasks"]:
            post_pilot[t["task_id"]] = t
    pre_pilot = {
        t["task_id"]: t
        for t in json.load(open(PRE_ROOT / "cross_domain_pilot" / "pilot_all_domains_summary.json"))["tasks"]
    }
    rp_post = {
        t["task"]: t
        for t in json.load(open(POST_ROOT / "red_plenty_cross_domain" / "red_plenty_kn_post_fix_v2.json"))["tasks"]
    }
    grav_post = {
        t["task_id"]: t
        for t in json.load(open(POST_ROOT / "gravity_galaxies" / "gravity_galaxies_results.json"))["tasks"]
    }
    hinge = json.load(open(PRE_ROOT / "gravity_galaxies" / "hinge_knee_probe.json"))

    # =========================================================================
    # FIGURE 1: How Fixing 4 Engine Bugs Transformed Real-World Performance + Red Plenty/KN
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.45), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel a: Before Bug Fixes vs. After Bug Fixes vs. Neural Network (Blind SAN, zero hints!)
    comp_rows = [
        ("Quantum Magnets\n(6-Qubit Ising)", pre_pilot["qm_a_ising_gs"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["qm_a_ising_gs"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["qm_a_ising_gs"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Real Chess Endgames*\n(UCI King-Rook)", pre_pilot["chess_a_krk_depth"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["chess_a_krk_depth"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["chess_a_krk_depth"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Chess Endgames (New File)*\n(Out-of-Sample Test)", pre_pilot["chess_a_krk_depth"]["summary"]["SAN_Default_ASA"]["ood"]["r2"], post_pilot["chess_a_krk_depth"]["summary"]["SAN_Default_ASA"]["ood"]["r2"], post_pilot["chess_a_krk_depth"]["summary"]["f_BB_MLP"]["ood"]["r2"]),
        ("Newtonian Forces\n(Springs, Drag & Ramp)", pre_pilot["phys_a_mechanics"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["phys_a_mechanics"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["phys_a_mechanics"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Real Galaxies Distance*\n(SDSS Telescope)", pre_pilot["astro_a_sdss_photoz"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["astro_a_sdss_photoz"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["astro_a_sdss_photoz"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("2-Body Gravity (Raw)\n(Inverse-Square Wall)", pre_pilot["phys_b_gravity"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["phys_b_gravity"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["phys_b_gravity"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Mini-Go 5×5 Winner\n(Fixed Binary Crash!)", 2 * pre_pilot["go_b_minigo_win"]["summary"]["SAN_Default_ASA"]["id"]["auroc"] - 1, 2 * post_pilot["go_b_minigo_win"]["summary"]["SAN_Default_ASA"]["id"]["auroc"] - 1, 2 * post_pilot["go_b_minigo_win"]["summary"]["f_BB_MLP"]["id"]["auroc"] - 1),
    ]
    yp = np.arange(len(comp_rows))[::-1]
    for i, (lbl, v0, v1, vm) in enumerate(comp_rows):
        if v1 > v0 + 0.01:
            ax1.annotate("", xy=(v1, yp[i]), xytext=(v0, yp[i]),
                         arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.35", color=C_POST, lw=2.0), zorder=3)
    ax1.scatter([r[1] for r in comp_rows], yp, s=48, color=C_PRE, edgecolor="#334155", linewidth=0.7, zorder=4, label="Before bug fixes")
    ax1.scatter([r[2] for r in comp_rows], yp, s=56, marker="s", color=C_POST, edgecolor="white", linewidth=0.7, zorder=5, label="After bug fixes (blind)")
    ax1.scatter([r[3] for r in comp_rows], yp, s=48, marker="D", color=C_MLP, edgecolor="white", linewidth=0.7, zorder=4, label="Standard Neural Net")

    for i, (_, v0, v1, vm) in enumerate(comp_rows):
        delta = v1 - v0
        x_txt = max(v1, vm) + 0.03
        ax1.text(min(x_txt, 1.03), yp[i], f"{delta:+.2f}", va="center", ha="left", fontsize=7.5, fontweight="bold", color=C_POST)

    ax1.set_yticks(yp)
    ax1.set_yticklabels([r[0] for r in comp_rows], fontsize=7.6)
    ax1.set_xlim(-0.04, 1.15)
    ax1.set_xlabel("Accuracy Score ($R^2$, or Skill for Go; higher is better)", fontsize=8.1)
    ax1.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.1)
    ax1.set_title("Impact of Fixing 4 Engine Bugs (* = Real Data)", fontsize=8.9, fontweight="bold", pad=9)
    ax1.text(-0.26, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # Panel b: New Red Plenty & Reversible Planner vs Fixed Simple Rules on 4 Binary Real-World Tests
    rp_items = [
        ("SPARC Galaxies*\n(Dark Matter)", rp_post["RP1_SPARC_DM_Dominated"]),
        ("Chess KRK*\n(Win vs. Draw)", rp_post["RP2_UCI_Chess_KRK_Draw"]),
        ("SDSS Galaxies*\n(Distant vs. Near)", rp_post["RP3_SDSS_HighZ_Galaxies"]),
        ("Mini-Go 5×5\n(Who Wins?)", rp_post["RP4_Go5x5_Midgame_Win"]),
    ]
    xr = np.arange(len(rp_items))
    w = 0.21
    v_h0 = [x[1]["H0_Logistic"]["id"]["auroc"] for x in rp_items]
    v_kn = [x[1]["KantorovichNovozhilov"]["id"]["auroc"] for x in rp_items]
    v_rp = [x[1]["RedPlenty_ScopedAbstractor"]["red_plenty_id"]["auroc"] for x in rp_items]
    v_sn = [x[1]["SANSession_Native_Binary"]["id"]["auroc"] for x in rp_items]

    ax2.bar(xr - 1.5 * w, v_h0, width=w, color=C_PRE, label="Simple Linear Baseline", zorder=3)
    ax2.bar(xr - 0.5 * w, v_kn, width=w, color=C_TEAL, label="Reversible Planner (KN)", zorder=3)
    ax2.bar(xr + 0.5 * w, v_rp, width=w, color=C_MLP, label="Red Plenty Ceiling (Few-Shot)", zorder=3)
    ax2.bar(xr + 1.5 * w, v_sn, width=w, color=C_POST, label="Fixed SAN Rules (1–4 rules!)", zorder=3)

    for i in range(len(rp_items)):
        ax2.text(xr[i] + 1.5 * w, v_sn[i] + 0.015, f"{v_sn[i]:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_POST)

    ax2.annotate("Was CRASHING!\nNow 0.96 with 2 rules", xy=(1 + 1.5 * w, 0.96), xytext=(1.05, 0.72),
                 ha="center", fontsize=7.0, fontweight="bold", color=C_POST,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#A7F3D0", alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=C_POST, lw=1.0))

    ax2.set_xticks(xr)
    ax2.set_xticklabels([x[0] for x in rp_items], fontsize=7.0)
    ax2.set_ylim(0.42, 1.07)
    ax2.set_ylabel("Classification Accuracy (AUROC; 0.5 = coin flip)", fontsize=8.1)
    ax2.grid(axis="y", color=C_GRID, linewidth=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.9)
    ax2.set_title("New Red Plenty & Fixed SAN on 4 Real-World Tests", fontsize=8.9, fontweight="bold", pad=9)
    ax2.text(-0.16, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="bottom")

    plt.tight_layout(w_pad=2.2)
    f1 = FIG_DIR / "fig_gen_1_bugfix_and_red_plenty.png"
    fig.savefig(f1, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: 14-Decade Gravity Curve (Planets -> Galaxies) + Occam's Razor Scorecard
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.35), gridspec_kw={"width_ratios": [1.15, 1.05]})
    fig.patch.set_facecolor("white")

    # Panel a: Real Planets to Spinning Galaxies
    c4 = grav_post["g4_unified_planets_to_galaxies"]["curve_seed0"]
    h4 = hinge["g4_unified_planets_to_galaxies"]
    gb_id = np.asarray(c4["id_log10_gbar"])
    go_id = np.asarray(c4["id_log10_gobs"])
    gb_ood = np.asarray(c4["ood_log10_gbar"])
    go_ood = np.asarray(c4["ood_log10_gobs"])
    gb_ss = np.asarray(c4["ss_log10_gbar"])
    go_ss = np.asarray(c4["ss_log10_gobs"])
    is_p = gb_id > -7.0

    ax1.scatter(gb_id[is_p], go_id[is_p], s=8, alpha=0.45, color="#38BDF8", label="Real Exoplanets (NASA)", zorder=2)
    ax1.scatter(gb_id[~is_p], go_id[~is_p], s=9, alpha=0.40, color="#6366F1", label="Real Spiral Galaxies (SPARC)", zorder=2)
    ax1.scatter(gb_ood, go_ood, s=10, alpha=0.42, color=C_RED, label="Faint Dwarf Galaxies (Unseen)", zorder=2)
    ax1.scatter(gb_ss, go_ss, s=52, marker="*", color=C_STAR, edgecolor=C_INK, linewidth=0.5, label="Our 8 Solar System Planets", zorder=6)

    gx = np.asarray(h4["grid_log10_gbar"])
    gy_h = np.asarray(h4["grid_pred"])
    ax1.plot(gx, gx, linestyle="--", color="#64748B", linewidth=1.2, label="Visible-Matter Newton Only", zorder=3)
    ax1.plot(gx, _rar_curve(gx, -9.843), linestyle=":", color=C_DARK, linewidth=1.5, label="Astronomers' RAR Curve", zorder=4)
    ax1.plot(gx, gy_h, color=C_POST, linewidth=2.2, label="SAN's 3-Rule Discovered Curve", zorder=5)

    ax1.axvline(-9.92, color="#94A3B8", linestyle="-.", linewidth=0.8, zorder=1)
    ax1.text(-7.0, -1.7, "Planets obey Newton\n(SAN slope = 0.99)", fontsize=7.3, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.95))
    ax1.text(-12.4, -8.5, "Galaxies spin faster!\n(SAN slope = 0.56)", fontsize=7.3, fontweight="bold", color=C_RED,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#FECACA", alpha=0.95))
    ax1.annotate("The famous bend\n(10⁻¹⁰ m/s²)", xy=(-9.92, -9.6), xytext=(-7.7, -11.7),
                 fontsize=7.1, fontweight="bold", color=C_POST,
                 arrowprops=dict(arrowstyle="->", color=C_POST, lw=1.0))

    ax1.set_xlim(-12.7, 0.8)
    ax1.set_ylim(-12.4, 0.8)
    ax1.set_xlabel("Expected Gravity from Visible Matter Only (log scale)", fontsize=8.0)
    ax1.set_ylabel("Actual Measured Orbital Gravity (log scale)", fontsize=8.0)
    ax1.grid(color=C_GRID, linewidth=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.8)
    ax1.set_title("One Unlabeled Table: Planets to Spinning Galaxies", fontsize=8.9, fontweight="bold", pad=9)
    ax1.text(-0.15, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # Panel b: Occam's Razor Scorecard (Galileo, Dark Matter, Dark Energy)
    trials = [
        ("Galileo vs. Pope\n(1 planet: Mars alone)", 0.0, C_PRE, "0 bits (Exact tie!)"),
        ("Galileo vs. Pope\n(5 planets: shared Earth)", 39.86, C_POST, "+40 bits (Galileo)"),
        ("Galileo's Telescope\n(Phases of Venus, 1610)", 9428.7, C_POST, "+9,429 bits (Knockout)"),
        ("153 Spinning Galaxies*\n(Beyond Visible Newton)", 5298.0, C_POST, "+5,298 bits"),
        ("Individual Galaxy Halos*\n(Inside 153 Galaxies)", 1061.4, C_TEAL, "+1,061 bits (Extra scatter)"),
        ("1,473 Supernovae*\n(Dark Energy vs. Matter)", 419.9, C_POST, "+420 bits (Dark Energy!)"),
        ("1,473 Supernovae*\n(Dark Energy vs. Empty)", 22.65, C_POST, "+23 bits (Dark Energy!)"),
        ("1,473 Supernovae*\n(Fancier Evolving DE?)", -10.11, C_RED, "-10 bits (Rejected!)"),
    ]
    yp2 = np.arange(len(trials))[::-1]
    v_disp = [np.sign(x[1]) * np.log10(1.0 + abs(x[1])) for x in trials]
    ax2.barh(yp2, v_disp, height=0.58, color=[x[2] for x in trials], alpha=0.90, zorder=3)
    ax2.axvline(0.0, color=C_INK, linewidth=0.9, zorder=4)
    for i, (_, rv, col, txt) in enumerate(trials):
        vd = v_disp[i]
        if vd >= 0:
            ax2.text(vd + 0.08, yp2[i], txt, va="center", ha="left", fontsize=6.9, fontweight="bold", color=C_INK)
        else:
            ax2.text(0.10, yp2[i], txt, va="center", ha="left", fontsize=6.9, fontweight="bold", color=C_RED)

    ax2.set_yticks(yp2)
    ax2.set_yticklabels([x[0] for x in trials], fontsize=7.2)
    ax2.set_xlim(-1.6, 6.2)
    ax2.set_xticks([-1, 0, 1, 2, 3, 4])
    ax2.set_xticklabels(["-10", "0", "+10", "+100", "+1k", "+10k"], fontsize=7.4)
    ax2.set_xlabel("Occam's Razor Evidence in Bits (log scale; >0 = supported)", fontsize=7.9)
    ax2.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("What Would Occam Say? Real-Data Verdicts", fontsize=8.9, fontweight="bold", pad=9)
    ax2.text(-0.26, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="bottom")

    plt.tight_layout(w_pad=2.2)
    f2 = FIG_DIR / "fig_gen_2_gravity_and_occam.png"
    fig.savefig(f2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return f1, f2


def build_pdf(f1: Path, f2: Path) -> None:
    INK = colors.HexColor("#111827")
    BODY = colors.HexColor("#1F2937")
    SLATE = colors.HexColor("#4B5563")
    MUTED = colors.HexColor("#6B7280")
    TEAL = colors.HexColor("#0E7490")
    TBL_HDR = colors.HexColor("#1E293B")
    KPI_BG = colors.HexColor("#F4F7FA")
    BOX_BG = colors.HexColor("#EDF5FA")
    PROMPT_BG = colors.HexColor("#F8FAFC")
    LINE = colors.HexColor("#DCE3EA")
    ROW_ALT = colors.HexColor("#F8FAFC")
    ROW_HI = colors.HexColor("#ECFEFF")

    st = {
        "kicker": ParagraphStyle("kicker", fontName="Helvetica-Bold", fontSize=8.0, leading=10.5, textColor=TEAL, spaceAfter=4),
        "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=19.2, leading=23.2, textColor=INK, spaceAfter=6),
        "deck": ParagraphStyle("deck", fontName="Helvetica", fontSize=9.8, leading=13.8, textColor=SLATE, spaceAfter=9),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5, leading=14.6, textColor=INK, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.4, leading=13.4, textColor=BODY, spaceAfter=5.5),
        "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=9.0, leading=12.8, textColor=BODY, leftIndent=12, firstLineIndent=-8, spaceAfter=3.8),
        "kpi_num": ParagraphStyle("kpi_num", fontName="Helvetica-Bold", fontSize=15.0, leading=18.2, textColor=TEAL),
        "kpi_sub": ParagraphStyle("kpi_sub", fontName="Helvetica", fontSize=8.1, leading=10.8, textColor=SLATE),
        "box_hdr": ParagraphStyle("box_hdr", fontName="Helvetica-Bold", fontSize=8.2, leading=10.8, textColor=TEAL, spaceAfter=2.5),
        "box_body": ParagraphStyle("box_body", fontName="Helvetica", fontSize=8.4, leading=11.6, textColor=BODY, spaceAfter=2.5),
        "cap": ParagraphStyle("cap", fontName="Helvetica", fontSize=8.1, leading=11.2, textColor=SLATE, spaceBefore=4, spaceAfter=6),
        "tbl_hdr": ParagraphStyle("tbl_hdr", fontName="Helvetica-Bold", fontSize=7.9, leading=10.0, textColor=colors.white),
        "tbl_cell": ParagraphStyle("tbl_cell", fontName="Helvetica", fontSize=7.9, leading=10.4, textColor=BODY),
        "tbl_bold": ParagraphStyle("tbl_bold", fontName="Helvetica-Bold", fontSize=7.9, leading=10.4, textColor=INK),
        "prompt": ParagraphStyle("prompt", fontName="Helvetica-Oblique", fontSize=8.1, leading=11.1, textColor=SLATE),
        "foot": ParagraphStyle("foot", fontName="Helvetica", fontSize=7.4, leading=9.8, textColor=MUTED),
    }

    def _callout(title: str, bullets: list[str], width: float) -> Table:
        content = [Paragraph(title, st["box_hdr"])]
        for b in bullets:
            content.append(Paragraph(f"&bull; {b}", st["box_body"]))
        t = Table([[content]], colWidths=[width])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BOX_BG),
            ("LINEBEFORE", (0, 0), (0, -1), 3.0, TEAL),
            ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        return t

    def _footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.75 * inch, 0.42 * inch, "Self-Abstracting Networks (SAN)  |  A General Reader's Guide to Cross-Domain Discovery")
        canvas.drawRightString(letter[0] - 0.75 * inch, 0.42 * inch, f"Page {doc.page} of 4")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.63 * inch,
        bottomMargin=0.60 * inch,
        title="Teaching Machines to Find Simple Laws — From Chess and Magnets to Spinning Galaxies",
    )
    W = letter[0] - 1.50 * inch
    story = []

    # =========================================================================
    # PAGE 1: Clean White Masthead, KPI Strip, Plain-English Explainer, Figure 1
    # =========================================================================
    story.append(Paragraph("GENERAL SCIENCE BRIEF  |  SELF-ABSTRACTING NETWORKS", st["kicker"]))
    story.append(Paragraph("Teaching Machines to Find Simple Laws — From Chess and Magnets to Spinning Galaxies", st["title"]))
    story.append(Paragraph(
        "Most modern AI behaves like a brilliant student who memorizes millions of flashcards but cannot write down a simple rule. "
        "We tested a different kind of AI—a Self-Abstracting Network (SAN)—broadly across physics, quantum magnets, real telescopes, "
        "chess, and Go: fixing four hidden bugs it exposed along the way and watching it rediscover natural laws from scratch.",
        st["deck"],
    ))

    kpi = Table([
        [Paragraph("0 False Alarms", st["kpi_num"]), Paragraph("4 Bugs Fixed", st["kpi_num"]), Paragraph("14 Decades of Gravity", st["kpi_num"])],
        [
            Paragraph("Across 42 shuffled-noise traps, the engine accepted zero fake rules (90/90 tests green).", st["kpi_sub"]),
            Paragraph("Testing unfamiliar domains caught real flaws—fixing them beat neural nets on real Chess & SDSS.", st["kpi_sub"]),
            Paragraph("From Mercury to 153 spinning galaxies, SAN spotted the exact bend where visible matter falls short.", st["kpi_sub"]),
        ],
    ], colWidths=[W / 3.0] * 3)
    kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), KPI_BG),
        ("LINEBEFORE", (1, 0), (1, -1), 0.7, LINE),
        ("LINEBEFORE", (2, 0), (2, -1), 0.7, LINE),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("TOPPADDING", (0, 1), (-1, 1), 1),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(kpi)
    story.append(Spacer(1, 6))

    story.append(Paragraph("How Self-Abstraction Works (in Plain English)", st["h2"]))
    story.append(Paragraph(
        "The idea blends three timeless scientific principles into one automated loop. "
        "<b>1. Occam's Razor priced in bits:</b> Every candidate rule has to pay rent—it is only kept if the surprises it removes on "
        "untouched confirmation data outweigh the cost of writing the rule down. "
        "<b>2. A skeptical watchdog:</b> A standard neural network inspects whatever the simple rules got <i>wrong</i>. If the watchdog "
        "finds nothing left, the simple law is complete; if it still spots a pattern, our simple math vocabulary is missing a word. "
        "<b>3. The \"Red Plenty\" ceiling:</b> Inspired by Nobel laureate Leonid Kantorovich's optimal-planning math—memorably summarized as "
        "<i>\"don't round 8.888 up to 9\"</i>—the latest version knows when to stop over-generalizing and when to reversibly split a rule if the world changes.",
        st["body"],
    ))

    img1 = Image(str(f1), width=W, height=W * (4.45 / 10.8))
    story.append(Spacer(1, 2))
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | Why broad testing beats narrow polishing.</b> "
        "<b>a</b>, Running one blind engine across unfamiliar fields immediately exposed hidden blind spots (gray circles). Fixing four concrete "
        "bugs lifted accuracy sharply (green squares)—beating a 9,000-parameter neural network (amber diamonds) on real chess endgames and "
        "real SDSS telescope distances while matching it on Newtonian forces. "
        "<b>b</b>, Testing the new Red Plenty ceiling and Reversible Planner alongside fixed SAN on four real-world yes/no problems: the new "
        "planner beat linear baselines on galaxies and Go, Red Plenty rejected corrupted priors 4/4 times, and fixed SAN jumped from crashing "
        "to 0.96 accuracy on chess King-Rook draws using just two rules.",
        st["cap"],
    ))

    # =========================================================================
    # PAGE 2: Plain-English Tour of Five Worlds + How Bug-Hunting Helped
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Five New Worlds Tested in Five Minutes of Compute", st["h2"]))
    story.append(Paragraph(
        "Earlier studies tested SAN on DNA, music, handwritten digits, and protein folding. To see how broadly it transfers without "
        "burning supercomputer budgets, we ran small datasets across five brand-new arenas—using real public astronomy and chess catalogs "
        "alongside exact physics and Go engines. Every single time the true pattern lay inside the engine's vocabulary, SAN found a tiny, "
        "readable formula and ignored noise completely:",
        st["body"],
    ))

    tour_rows = [
        [
            Paragraph("Domain", st["tbl_hdr"]),
            Paragraph("What We Asked It to Learn", st["tbl_hdr"]),
            Paragraph("What SAN Found All by Itself (Zero Hints)", st["tbl_hdr"]),
            Paragraph("Honest Limit Found", st["tbl_hdr"]),
        ],
        [
            Paragraph("<b>Telescopes &<br/>Stars (Real)</b>", st["tbl_bold"]),
            Paragraph("Galaxy distances (6,000 SDSS galaxies) & exoplanet temperatures (6,041 NASA planets).", st["tbl_cell"]),
            Paragraph("Rediscovered optical star color (green minus red light) in 3 rules, beating a 10,000-parameter neural net even on dimmer unseen galaxies.", st["tbl_cell"]),
            Paragraph("Needed a log-scale transform to recover exact power-law temperatures (2.2x better than neural net once unlocked).", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>Classical<br/>Physics</b>", st["tbl_bold"]),
            Paragraph("Forces on moving bodies (springs, drag, ramps), planet orbits, and 2-body gravity.", st["tbl_cell"]),
            Paragraph("Recovered all 4 force laws & exact 1/r^2 gravity on real exoplanets; 10.7x more accurate than a neural net on our 8 unseen Solar System planets.", st["tbl_cell"]),
            Paragraph("Raw Cartesian 1/r^2 gravity is hard for polynomials until switched to log-scale (then 13.6x better OOD!).", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>Quantum<br/>Mechanics</b>", st["tbl_bold"]),
            Paragraph("Ground energy of a 6-atom quantum magnet & entangled Bell-singlet wave correlations.", st["tbl_cell"]),
            Paragraph("Caught a silent blind spot (missing x^2); once fixed, jumped from 2% to 95% accuracy and whitened 99% of the watchdog's residual.", st["tbl_cell"]),
            Paragraph("Needs sine/cosine wave primitives for quantum interference; quadratic energy diverges at very high fields.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>Chess<br/>(Real & 8x8)</b>", st["tbl_bold"]),
            Paragraph("Exact moves-to-checkmate (28,056 UCI King-Rook endgames) & 8x8 tactical evals.", st["tbl_cell"]),
            Paragraph("After bug fixes, 8 rules beat the neural net on real endgames and cut error 29% on unseen board files; 2 rules solved Draw vs. Win (0.96 AUROC).", st["tbl_cell"]),
            Paragraph("Cannot yet do deep multi-move tactical calculation; still shines when paired with a neural net for safety.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>Mini-Go<br/>(5x5 Board)</b>", st["tbl_bold"]),
            Paragraph("Counting breathing spaces (liberties) of stone chains & predicting midgame winners.", st["tbl_cell"]),
            Paragraph("From 25 raw grid squares, discovered 1-step and 2-step chain breathing rules, beating a standard neural net with just 14 rules.", st["tbl_cell"]),
            Paragraph("Long snakes (4+ connected stones) broke BOTH SAN and a 2D image-recognition CNN—an open frontier.", st["tbl_cell"]),
        ],
    ]
    t1 = Table(tour_rows, colWidths=[0.95 * inch, 1.65 * inch, 2.22 * inch, W - 4.82 * inch])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
        ("BACKGROUND", (0, 1), (-1, 1), ROW_HI),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(t1)
    story.append(Spacer(1, 7))

    story.append(_callout(
        "FOUR REAL ENGINE BUGS CAUGHT BY BROAD TESTING -- AND NOW FIXED",
        [
            "<b>1. Yes/No Crash Fixed:</b> On yes/no tasks (like Go wins or Chess draws), the engine's linear estimates could drift slightly past 100% (e.g., 1.001) and crash. Adding a built-in probability model turned 3/4 crashes into clean wins (including 0.96 accuracy on Chess draws).",
            "<b>2. Blind to Squares & Distances Fixed:</b> The engine already knew how to compute squares (x^2) and distances (|x - y|), but forgot to ever propose them! Wiring them in unlocked Galileo's falling-stone law (t^2), quantum magnets (2% -> 95%), and real Chess endgames (beating the neural net).",
            "<b>3. Smooth Bends & Unit Sanity Fixed:</b> Adding gentle bent-line hinges (applied only *after* a straight line is already in place, so predictions never flat-line out of range) unlocked the galaxy gravity bend, while an optional physical-units guard stopped the AI from subtracting galaxy shape numbers from star brightness.",
            "<b>4. Reversible Planner Unseen-World Fix:</b> The new Kantorovich-Novozhilov planner crashed if handed a brand-new unseen environment at test time; now it automatically routes new environments to the closest known rule and splits cleanly only if the data genuinely demand a new law.",
        ],
        W,
    ))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Net score after all fixes:</b> Across all 14 benchmarks, fixing these bugs produced <b>10 wins, 4 ties, and 0 regressions</b> "
        "on standard test sets—and <b>10 wins out of 14</b> on harder out-of-distribution tests—while keeping false alarms on shuffled "
        "noise strictly at zero.",
        st["body"],
    ))

    # =========================================================================
    # PAGE 3: Occam's Razor on Trial — Galileo, Dark Matter, and Dark Energy + Figure 2
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Occam's Razor on Trial: Galileo, Dark Matter, and Dark Energy", st["h2"]))
    story.append(Paragraph(
        "Because SAN measures simplicity and accuracy in the same currency (<b>bits</b>), we can ask it three famous questions from the "
        "history of physics—using real telescope measurements of planets, spinning galaxies, and exploding stars:",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>1. Galileo vs. the Pope:</b> If you only watch <i>one</i> planet (Mars) cross the night sky, Earth-centered epicycles and "
        "Sun-centered orbits tie to the exact bit (0-bit difference—Occam stays silent!). Watch <i>five</i> planets together and the "
        "Sun-centered model wins by <b>40 bits</b> because one shared Earth orbit deletes four duplicate loops. Add Galileo's 1610 telescope "
        "view of the full phases of Venus, and Galileo wins by a knockout <b>9,429 bits</b>.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>2. Spinning Galaxies & Dark Matter (153 Real SPARC Galaxies):</b> Put real planets and real spinning galaxies into one "
        "unlabeled table spanning 14 orders of magnitude in gravity. Pure visible-matter Newton fails by 4.5x in faint dwarf galaxies "
        "(rejected by <b>5,298 bits</b>). All by itself, SAN found a single bent curve: slope <b>0.99</b> (pure Newton) for all planets, "
        "bending near <b>10^-10 m/s^2</b> to slope <b>0.56</b> for spinning galaxies—rediscovering the famous Radial Acceleration Relation! "
        "Yet Occam also stays subtle: to predict a <i>brand-new</i> galaxy, one universal curve beats 153 uncoupled dark-matter halos; "
        "to explain <i>measured</i> galaxies in detail, individual halos still save over 1,000 bits—showing why astronomers need galaxy "
        "clusters and the Big Bang's afterglow (CMB) to settle dark matter vs. modified gravity.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>3. Dark Energy (1,473 Real Exploding Stars, Pantheon+):</b> People often think Occam's Razor would hate \"Dark Energy\" as "
        "an invisible extra ingredient. In bits, the exact opposite happens: adding a single Cosmological Constant costs just <b>5 bits</b> "
        "and erases <b>425 bits</b> of error across 10 billion years of cosmic expansion (an 80-to-1 win!). At the same time, Occam "
        "<i>rejects</i> adding fancier evolving dark energy (-10 bits) on supernovae alone—it doesn't pay its rent without extra data.",
        st["bullet"],
    ))

    img2 = Image(str(f2), width=W, height=W * (4.35 / 10.8))
    story.append(Spacer(1, 3))
    story.append(img2)
    story.append(Paragraph(
        "<b>Figure 2 | Real-universe discovery and Occam's Razor in bits.</b> "
        "<b>a</b>, Combining real NASA exoplanets, our 8 Solar System planets (gold stars), and 153 real SPARC spinning galaxies with zero "
        "labels: SAN's 3-rule curve tracks Newton across 10 decades of planetary gravity, then bends right around 10^-10 m/s^2 where outer "
        "galaxies spin faster than visible stars can explain. "
        "<b>b</b>, Exact Occam/MDL evidence across Galileo, Dark Matter, and Dark Energy: big ideas earn their keep only when they erase "
        "far more surprise than they cost to describe.",
        st["cap"],
    ))

    # =========================================================================
    # PAGE 4: What Still Stumps the Machine, Next Steps, Credits, Provenance
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("What Still Stumps the Machine — and Where to Go Next", st["h2"]))
    story.append(Paragraph(
        "Equally valuable to the wins is a crisp map of what <i>still</i> breaks today's engine. Across all nine domains tested so far "
        "(adding earlier DNA, music, image, and protein studies to these five), every remaining limitation falls into just three clear frontiers:",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>1. Choosing the right \"lens\" automatically (logs & waves):</b> In raw units, inverse-square gravity (1/r^2), starlight "
        "temperatures, and quantum wave interference (cosines) are awkward for polynomials. Adding an automatic \"lens picker\" that tries "
        "log-scale and wave bases—and keeps them only when untouched test data improve—turned 1/r^2 gravity into a 13.6x win over neural nets.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>2. Seeing the forest, not just one tree (diffuse patterns):</b> On a 5x5 Go board, no single square decides who wins—the "
        "signal is spread lightly across all 25 squares. Greedy one-rule-at-a-time search stops too early, whereas the new Reversible Planner "
        "and symmetry-aware pooling over board rings can gather diffuse patterns together.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>3. Unbounded chains & lookahead (long Go snakes & deep Chess):</b> Counting breathing spaces on a 4-stone Go chain after "
        "training only on 1-to-3-stone chains broke <i>both</i> SAN and a 40,000-parameter image CNN. Solving arbitrary chain lengths "
        "requires teaching SAN simple repeating loop rules (\"keep walking to neighboring same-color stones until you stop\").",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>4. Next great real-world tests:</b> Galaxy clusters & wide binary stars (the decisive tie-breakers for dark matter vs. modified "
        "gravity at 10^-10 m/s^2), combined Supernovae + DESI galaxy maps for evolving dark energy, real chaotic double pendulums, and "
        "a fast 30-second \"torture-test\" suite (outliers, Simpson's paradox, hidden 3-way switches) logged automatically to <b>BUGS.md</b>.",
        st["bullet"],
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("Standing on Shoulders (Prior Science)", st["h2"]))
    story.append(Paragraph(
        "This is an empirical progress report, not a claim of theoretical novelty. Minimum Description Length and anytime statistical "
        "testing build on Rissanen, Grunwald, Ville, and Kraft; symbolic law discovery builds on Schmidt & Lipson, SINDy, and AI Feynman; "
        "the Red Plenty / reversible planning modules draw directly on Kantorovich, Novozhilov, and Dudkin-Ershov. Real telescope and game "
        "catalogs come from SDSS DR17, the NASA Exoplanet Archive, the SPARC galaxy team (Lelli, McGaugh & Schombert 2016), the Pantheon+ "
        "Supernova collaboration (Brout et al. 2022), and Bain & Muggleton's UCI Chess KRK tablebase.",
        st["body"],
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("The Conversation That Guided This Exploration", st["h2"]))
    p_tbl = Table([[Paragraph(
        "\"try SAN on some small datasets, physics (measurements to learn newtonian physics), quantum mech, astronomy and some game type "
        "datasets like chess and go? broadly, not deeply...\"  ->  \"OK, how about gravity from movement of planets and spinning of galaxies?\"  ->  "
        "\"can it do Galileo, or will it side with Pope, and what is its MDL opinion on dark matter? and dark energy?\"  ->  "
        "\"can you check the new version and rerun (is there a new version with the red plenty?). lets then bug fix\"  ->  "
        "\"OK, fix those, rerun and give report of the new findings in .pdf. human readable one in the favored style, general scientist, not specialist. dilettante like me\"",
        st["prompt"],
    )]], colWidths=[W])
    p_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PROMPT_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
    ]))
    story.append(p_tbl)

    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.7, color=LINE))
    story.append(Spacer(1, 4))

    prov = Table([[
        Paragraph(
            "<b>Reproducibility & Verification</b><br/>"
            "Branch: san-red-plenty-bugfix (off Red Plenty / KN release f08de11)<br/>"
            "Tests: 90/90 passing + bit-for-bit legacy default invariance verified<br/>"
            "Compute: Desktop RTX 3060 + i9 (~5 min total) | Paid API spend: $0.00",
            st["foot"],
        ),
        Paragraph(
            "<b>Public Catalogs (SHA-256 prefix) & Companion Files</b><br/>"
            "SDSS DR17: a07159193bce6b6f | NASA Exoplanets: c188655ec4367b4a<br/>"
            "SPARC Galaxies: 9108994b12cc401b | Pantheon+ SNe: 1cb0fc379ef066af<br/>"
            "UCI Chess KRK: 497b61d20d3d9e2c | Bug Ledger: BUGS.md",
            st["foot"],
        ),
    ]], colWidths=[W * 0.52, W * 0.48])
    prov.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(prov)

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print("Built General Reader PDF:", PDF_OUT)


def main() -> None:
    f1, f2 = make_figures()
    build_pdf(f1, f2)


if __name__ == "__main__":
    main()
