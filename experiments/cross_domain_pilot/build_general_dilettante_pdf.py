"""Build the consolidated, airy 4-page Nature/Science-style PDF for a curious general scientist.

Covers the complete 4-wave cross-domain journey (~20 worlds: Physics, Quantum, Astronomy,
Chess, Go, Gravity/SPARC, Galileo/Dark Matter/Dark Energy, Red Plenty/KN, Real RDKit
Molecules & FDA Drugs, World Bank Economics, Chaos & Lambert W, QM+Gravity, Math-as-a-Game,
S&amp;P 500 Finance, D.C. Bike Traffic, NOAA Mauna Loa CO2, USGS Quakes, Fog-of-Beaten-Path
Odd Primitives, Neptune vs. Vulcan, Conservation Laws, Active Lab, and Sparse Wolfram CAs).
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
    "font.size": 8.2,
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
    post_pilot = {}
    for dom in ("physics", "quantum", "astronomy", "chess", "go"):
        d = json.load(open(POST_ROOT / "cross_domain_pilot" / f"{dom}_results.json"))
        for t in d["tasks"]:
            post_pilot[t["task_id"]] = t
    pre_pilot = {
        t["task_id"]: t
        for t in json.load(open(PRE_ROOT / "cross_domain_pilot" / "pilot_all_domains_summary.json"))["tasks"]
    }
    grav_post = {
        t["task_id"]: t
        for t in json.load(open(POST_ROOT / "gravity_galaxies" / "gravity_galaxies_results.json"))["tasks"]
    }
    rich_post = {
        t["task_id"]: t
        for t in json.load(open(POST_ROOT / "rich_primitives" / "wall_benchmark_results.json"))["tasks"]
    }
    w3_raw = json.load(open(POST_ROOT / "wave3_messy" / "wave3_and_graph_results.json"))
    w3 = {t["task_id"]: t for t in w3_raw["part_a_graph_walks"] + w3_raw["part_b_messy_real_world"]}
    fog = {t["trap_id"]: t for t in json.load(open(POST_ROOT / "visionary_odd_primitives" / "fog_of_beaten_path_results.json"))["traps"]}
    wf = {t["task"]: t for t in json.load(open(POST_ROOT / "wave4_hidden_world" / "wolfram_last_resort_results.json"))["results"]}
    hinge = json.load(open(PRE_ROOT / "gravity_galaxies" / "hinge_knee_probe.json"))

    # =========================================================================
    # FIGURE 1: Consolidated Gains (Bugs + New Lenses) & Breaking Non-Smooth/Wolfram Walls
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.45), gridspec_kw={"width_ratios": [1.14, 1.06]})
    fig.patch.set_facecolor("white")

    comp_rows = [
        ("Quantum Magnets\n(6-Qubit Ising ID)", pre_pilot["qm_a_ising_gs"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["qm_a_ising_gs"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["qm_a_ising_gs"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Quantum Bell-Singlet\n(3D Wave Interference)", pre_pilot["qm_b_bell_interference"]["summary"]["SAN_Default_ASA"]["id"]["r2"], rich_post["qm_b_bell_interference"]["rich_san_id_r2"], rich_post["qm_b_bell_interference"]["mlp_id_r2"]),
        ("2-Body Gravity (Raw)\n(Inverse-Square 1/r²)", pre_pilot["phys_b_gravity"]["summary"]["SAN_Default_ASA"]["id"]["r2"], rich_post["phys_b_gravity"]["rich_san_id_r2"], rich_post["phys_b_gravity"]["mlp_id_r2"]),
        ("NASA Exoplanets*\n(Real T_eq Power Law)", pre_pilot["astro_b_exoplanet_eqt"]["summary"]["SAN_Default_ASA"]["id"]["r2"], rich_post["astro_b_exoplanet_eqt"]["rich_san_id_r2"], rich_post["astro_b_exoplanet_eqt"]["mlp_id_r2"]),
        ("NOAA Mauna Loa CO₂*\n(12-Yr Future OOD)", 0.0, w3["climate_noaa_keeling_co2"]["san_r2_ood"], 0.0),
        ("Real Chess Endgames*\n(UCI King-Rook)", pre_pilot["chess_a_krk_depth"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["chess_a_krk_depth"]["summary"]["SAN_Default_ASA"]["id"]["r2"], post_pilot["chess_a_krk_depth"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Chess (Unseen File)*\n(Out-of-Sample Test)", pre_pilot["chess_a_krk_depth"]["summary"]["SAN_Default_ASA"]["ood"]["r2"], post_pilot["chess_a_krk_depth"]["summary"]["SAN_Default_ASA"]["ood"]["r2"], post_pilot["chess_a_krk_depth"]["summary"]["f_BB_MLP"]["ood"]["r2"]),
        ("SDSS Galaxies*\n(Telescope Distance)", pre_pilot["astro_a_sdss_photoz"]["summary"]["SAN_Default_ASA"]["id"]["r2"], rich_post["astro_a_sdss_photoz"]["rich_san_id_r2"], rich_post["astro_a_sdss_photoz"]["mlp_id_r2"]),
    ]
    yp = np.arange(len(comp_rows))[::-1]
    for i, (lbl, v0, v1, vm) in enumerate(comp_rows):
        if v1 > v0 + 0.01:
            ax1.annotate("", xy=(v1, yp[i]), xytext=(v0, yp[i]),
                         arrowprops=dict(arrowstyle="->,head_width=0.23,head_length=0.33", color=C_POST, lw=1.9), zorder=3)
    ax1.scatter([r[1] for r in comp_rows], yp, s=44, color=C_PRE, edgecolor="#334155", linewidth=0.7, zorder=4, label="Before fixes")
    ax1.scatter([r[2] for r in comp_rows], yp, s=52, marker="s", color=C_POST, edgecolor="white", linewidth=0.7, zorder=5, label="Consolidated SAN")
    ax1.scatter([r[3] for r in comp_rows], yp, s=44, marker="D", color=C_MLP, edgecolor="white", linewidth=0.7, zorder=4, label="Neural Net (MLP)")

    for i, (_, v0, v1, vm) in enumerate(comp_rows):
        lbl_txt = f"{v1:.2f}" if v0 == 0.0 else f"{v1 - v0:+.2f}"
        x_txt = max(v1, vm) + 0.03
        ax1.text(min(x_txt, 1.02), yp[i], lbl_txt, va="center", ha="left", fontsize=7.2, fontweight="bold", color=C_POST)

    ax1.set_yticks(yp)
    ax1.set_yticklabels([r[0] for r in comp_rows], fontsize=7.3)
    ax1.set_xlim(-0.05, 1.16)
    ax1.set_xlabel("Accuracy Score ($R^2$, clipped at 0; 1.0 = exact)", fontsize=7.9)
    ax1.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.9)
    ax1.set_title("Bug Fixes + Universal Lenses (* = Real Data)", fontsize=8.7, fontweight="bold", pad=9)
    ax1.text(-0.27, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # Panel b: Breaking Non-Smooth, Graph, & Wolfram Irreducibility Walls (OOD!)
    walls = [
        ("Sawtooth\nAliasing", max(0.0, fog["trap2_sawtooth_aliasing"]["mlp_ood_r2"]), max(0.0, fog["trap2_sawtooth_aliasing"]["std_san_ood_r2"]), fog["trap2_sawtooth_aliasing"]["odd_visionary_ood_r2"]),
        ("4-Way\nParity", max(0.0, fog["trap5_f34_4way_xor_parity"]["mlp_ood_r2"]), max(0.0, fog["trap5_f34_4way_xor_parity"]["std_san_ood_r2"]), fog["trap5_f34_4way_xor_parity"]["odd_visionary_ood_r2"]),
        ("Ising\nOOD Wall", max(0.0, fog["trap6_real_6qubit_ising_ood"]["mlp_ood_r2"]), max(0.0, fog["trap6_real_6qubit_ising_ood"]["std_san_ood_r2"]), fog["trap6_real_6qubit_ising_ood"]["odd_visionary_ood_r2"]),
        ("Go 4+\nSnakes", 0.39, 0.0, w3["graph_go_4stone_snakes"]["san_r2_ood"]),
        ("Rule 30\n(T=24)", wf["wolfram_rule30_chaos"]["mlp_acc"], wf["wolfram_rule30_chaos"]["flat_san_acc"], wf["wolfram_rule30_chaos"]["wolfram_ood_acc"]),
        ("Conway\nLife (T=6)", wf["wolfram_2d_conway_life_T3"]["mlp_acc"], wf["wolfram_2d_conway_life_T3"]["flat_san_acc"], wf["wolfram_2d_conway_life_T3"]["wolfram_ood_acc"]),
    ]
    xr = np.arange(len(walls))
    bw = 0.25
    v_mlp = [w[1] for w in walls]
    v_std = [w[2] for w in walls]
    v_new = [w[3] for w in walls]

    ax2.bar(xr - bw, v_mlp, width=bw, color=C_MLP, label="Neural Net (MLP)", zorder=3)
    ax2.bar(xr, v_std, width=bw, color=C_PRE, label="Conventional SAN", zorder=3)
    ax2.bar(xr + bw, v_new, width=bw, color=C_POST, label="Odd / Graph / Wolfram SAN", zorder=3)

    for i in range(len(walls)):
        ax2.text(xr[i] + bw, v_new[i] + 0.018, f"{v_new[i]:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_POST)

    ax2.set_xticks(xr)
    ax2.set_xticklabels([w[0] for w in walls], fontsize=6.9)
    ax2.set_ylim(0.0, 1.13)
    ax2.set_ylabel("Out-of-Sample Score ($R^2$ or Exact Acc.)", fontsize=7.9)
    ax2.grid(axis="y", color=C_GRID, linewidth=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.7)
    ax2.set_title("Breaking Off-Beaten-Path, Graph & Wolfram Walls", fontsize=8.7, fontweight="bold", pad=9)
    ax2.text(-0.15, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="bottom")

    plt.tight_layout(w_pad=2.0)
    f1 = FIG_DIR / "fig_gen_1_bugfix_and_red_plenty.png"
    fig.savefig(f1, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: 14-Decade Gravity Curve + Complete Occam's Razor Scorecard (incl. Neptune vs Vulcan!)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.35), gridspec_kw={"width_ratios": [1.12, 1.08]})
    fig.patch.set_facecolor("white")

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
    ax1.text(-7.0, -1.7, "Planets obey Newton\n(SAN slope = 0.99)", fontsize=7.2, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.95))
    ax1.text(-12.4, -8.5, "Galaxies spin faster!\n(SAN slope = 0.56)", fontsize=7.2, fontweight="bold", color=C_RED,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#FECACA", alpha=0.95))
    ax1.annotate("The famous bend\n(10⁻¹⁰ m/s²)", xy=(-9.92, -9.6), xytext=(-7.7, -11.7),
                 fontsize=7.0, fontweight="bold", color=C_POST,
                 arrowprops=dict(arrowstyle="->", color=C_POST, lw=1.0))

    ax1.set_xlim(-12.7, 0.8)
    ax1.set_ylim(-12.4, 0.8)
    ax1.set_xlabel("Expected Gravity from Visible Matter Only (log scale)", fontsize=7.9)
    ax1.set_ylabel("Actual Measured Orbital Gravity (log scale)", fontsize=7.9)
    ax1.grid(color=C_GRID, linewidth=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.7)
    ax1.set_title("One Unlabeled Table: Planets to Spinning Galaxies", fontsize=8.7, fontweight="bold", pad=9)
    ax1.text(-0.15, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # Panel b: Complete Occam's Razor Scorecard (Galileo, Dark Matter, QM+Gravity, Neptune vs Vulcan, Dark Energy)
    trials = [
        ("Galileo vs. Pope\n(1 planet: Mars)", 0.0, C_PRE, "0 bits (Tie!)"),
        ("Galileo vs. Pope\n(5 planets + Venus)", 9428.7, C_POST, "+9,429 bits (Galileo)"),
        ("153 Spinning Galaxies*\n(Beyond Visible Newton)", 5298.0, C_POST, "+5,298 bits"),
        ("QM & Gravity (No Bridge)\n(2 Pieces vs. 1 Forced)", 1759.9, C_TEAL, "+1,760 bits (2 pieces ok)"),
        ("Hawking Black Hole\n(Must Unite ħ and G!)", 1772.1, C_POST, "+1,772 bits (Unite!)"),
        ("Uranus Wobble\n(Invent Unseen Neptune!)", 375.9, C_POST, "+376 bits (29.94 AU!)"),
        ("Mercury Precession\n(Fake Planet Vulcan?)", -642.3, C_RED, "-642 bits (Reject -> GR!)"),
        ("1,473 Supernovae*\n(Dark Energy Constant)", 419.9, C_POST, "+420 bits (Dark Energy)"),
        ("1,473 Supernovae*\n(Fancier Evolving DE?)", -10.11, C_RED, "-10 bits (Rejected!)"),
    ]
    yp2 = np.arange(len(trials))[::-1]
    v_disp = [np.sign(x[1]) * np.log10(1.0 + abs(x[1])) for x in trials]
    ax2.barh(yp2, v_disp, height=0.58, color=[x[2] for x in trials], alpha=0.90, zorder=3)
    ax2.axvline(0.0, color=C_INK, linewidth=0.9, zorder=4)
    for i, (_, rv, col, txt) in enumerate(trials):
        vd = v_disp[i]
        if vd >= 0:
            ax2.text(vd + 0.08, yp2[i], txt, va="center", ha="left", fontsize=6.7, fontweight="bold", color=C_INK)
        else:
            ax2.text(0.10, yp2[i], txt, va="center", ha="left", fontsize=6.7, fontweight="bold", color=C_RED)

    ax2.set_yticks(yp2)
    ax2.set_yticklabels([x[0] for x in trials], fontsize=6.9)
    ax2.set_xlim(-3.2, 6.4)
    ax2.set_xticks([-3, -2, -1, 0, 1, 2, 3, 4])
    ax2.set_xticklabels(["-1k", "-100", "-10", "0", "+10", "+100", "+1k", "+10k"], fontsize=7.0)
    ax2.set_xlabel("Occam's Razor Evidence in Bits (log scale; >0 = supported)", fontsize=7.8)
    ax2.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("What Would Occam Say? Real-Data & Physics Verdicts", fontsize=8.6, fontweight="bold", pad=9)
    ax2.text(-0.26, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="bottom")

    plt.tight_layout(w_pad=2.0)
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
        "kicker": ParagraphStyle("kicker", fontName="Helvetica-Bold", fontSize=8.0, leading=10.4, textColor=TEAL, spaceAfter=3.5),
        "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=18.6, leading=22.4, textColor=INK, spaceAfter=5.5),
        "deck": ParagraphStyle("deck", fontName="Helvetica", fontSize=9.6, leading=13.4, textColor=SLATE, spaceAfter=8),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.3, leading=14.2, textColor=INK, spaceBefore=7, spaceAfter=3.5),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.2, leading=13.0, textColor=BODY, spaceAfter=5),
        "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=8.7, leading=12.1, textColor=BODY, leftIndent=11, firstLineIndent=-8, spaceAfter=3.1),
        "kpi_num": ParagraphStyle("kpi_num", fontName="Helvetica-Bold", fontSize=14.6, leading=17.6, textColor=TEAL),
        "kpi_sub": ParagraphStyle("kpi_sub", fontName="Helvetica", fontSize=7.9, leading=10.5, textColor=SLATE),
        "box_hdr": ParagraphStyle("box_hdr", fontName="Helvetica-Bold", fontSize=8.0, leading=10.5, textColor=TEAL, spaceAfter=2),
        "box_body": ParagraphStyle("box_body", fontName="Helvetica", fontSize=8.1, leading=11.1, textColor=BODY, spaceAfter=2),
        "cap": ParagraphStyle("cap", fontName="Helvetica", fontSize=7.9, leading=10.9, textColor=SLATE, spaceBefore=3.5, spaceAfter=5),
        "tbl_hdr": ParagraphStyle("tbl_hdr", fontName="Helvetica-Bold", fontSize=7.6, leading=9.6, textColor=colors.white),
        "tbl_cell": ParagraphStyle("tbl_cell", fontName="Helvetica", fontSize=7.5, leading=9.8, textColor=BODY),
        "tbl_bold": ParagraphStyle("tbl_bold", fontName="Helvetica-Bold", fontSize=7.5, leading=9.8, textColor=INK),
        "prompt": ParagraphStyle("prompt", fontName="Helvetica-Oblique", fontSize=7.9, leading=10.8, textColor=SLATE),
        "foot": ParagraphStyle("foot", fontName="Helvetica", fontSize=7.2, leading=9.5, textColor=MUTED),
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
            ("TOPPADDING", (0, 0), (-1, -1), 5.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ]))
        return t

    def _footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.4)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.75 * inch, 0.40 * inch, "Self-Abstracting Networks (SAN)  |  Consolidated General-Science Report (Waves 1-4)")
        canvas.drawRightString(letter[0] - 0.75 * inch, 0.40 * inch, f"Page {doc.page} of 4")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.56 * inch,
        title="Teaching Machines to Find Simple Laws — From Stock Crashes and Molecules to Neptune and Rule 30",
    )
    W = letter[0] - 1.50 * inch
    story = []

    # =========================================================================
    # PAGE 1: Masthead, KPI Strip, Plain-English Explainer, Figure 1
    # =========================================================================
    story.append(Paragraph("GENERAL SCIENCE BRIEF  |  SELF-ABSTRACTING NETWORKS (CONSOLIDATED EDITION)", st["kicker"]))
    story.append(Paragraph("Teaching Machines to Find Simple Laws — From Molecules and Stock Crashes to Neptune and Rule 30", st["title"]))
    story.append(Paragraph(
        "Most modern AI memorizes millions of flashcards without ever writing down a rule. We stress-tested a Self-Abstracting Network "
        "(SAN) broadly across ~20 worlds—real telescopes, molecules, FDA drugs, stock crashes, city traffic, climate CO2, chaos, games, "
        "black holes, and Wolfram automata—fixing nine real bugs along the way and teaching it when to step off the beaten path.",
        st["deck"],
    ))

    kpi = Table([
        [Paragraph("0 False Alarms", st["kpi_num"]), Paragraph("9 Bugs Fixed", st["kpi_num"]), Paragraph("~20 Worlds Tested", st["kpi_num"])],
        [
            Paragraph("103/103 tests green + zero fake rules across 100+ noise traps & 20 years of S&amp;P 500 daily returns.", st["kpi_sub"]),
            Paragraph("Broad testing caught 9 real flaws; adding 5 opt-in universal lenses beat neural nets across physics & climate.", st["kpi_sub"]),
            Paragraph("From FDA drugs, Mauna Loa CO2 & Go snakes to inventing Neptune, rejecting Vulcan & cracking Rule 30.", st["kpi_sub"]),
        ],
    ], colWidths=[W / 3.0] * 3)
    kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), KPI_BG),
        ("LINEBEFORE", (1, 0), (1, -1), 0.7, LINE),
        ("LINEBEFORE", (2, 0), (2, -1), 0.7, LINE),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, 0), 6.5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("TOPPADDING", (0, 1), (-1, 1), 1),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 6.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(kpi)
    story.append(Spacer(1, 5))

    story.append(Paragraph("How Self-Abstraction Works (and When It Steps Off the Beaten Path)", st["h2"]))
    story.append(Paragraph(
        "SAN blends four scientific safeguards into one loop. "
        "<b>1. Occam's Razor priced in bits:</b> Every candidate rule must pay rent on untouched confirmation data—if it removes less "
        "surprise than it costs to describe, it is rejected. "
        "<b>2. The \"Red Plenty\" ceiling:</b> Inspired by Leonid Kantorovich's planning math—and the cautionary tale of an LLM declaring "
        "<i>8.888... = 9 as an exact identity</i> by over-generalizing from <i>0.999... = 1</i> (rounding is fine in practice, false "
        "identities are not!)—SAN knows when to stop abstracting and when to reversibly split a rule if the world changes. "
        "<b>3. Watchdog & Neural Pioneer:</b> A neural critic inspects leftover errors using exact derivatives to point SAN toward hidden "
        "interactions. "
        "<b>4. Visionary Escape & Sparse Wolfram Fallback:</b> When smooth textbook curves stall, opt-in odd primitives (sharp peaks, "
        "sawtooths, hyperbolas, 4-way parities), graph-walks, and pruned cellular-automaton rollouts break out of the fog.",
        st["body"],
    ))

    img1 = Image(str(f1), width=W, height=W * (4.45 / 10.8))
    story.append(Spacer(1, 1))
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | Broad testing turns hidden walls into general wins.</b> "
        "<b>a</b>, Fixing 9 bugs and adding an automatic Log Lens, 1-step composition, and continuous waves lifted SAN (green squares) "
        "above neural networks (amber diamonds) on real NASA exoplanets (exact Kepler -1/3 law), 3D quantum Bell interference, raw 1/r^2 "
        "gravity, 12-year future Mauna Loa CO2 (72x better than MLP!), real Chess endgames, and SDSS galaxy distances. "
        "<b>b</b>, Out-of-sample breakthroughs when stepping off the smooth beaten path: odd primitives cracked sawtooth aliasing, 4-way "
        "secret parity, and 6-qubit Ising OOD (-2.36 -> +0.94); graph-walks solved 4+ stone Go snakes (1.00); and pruned Sparse Wolfram "
        "rollouts solved 24-step Rule 30 chaos and 6-step Conway's Life with zero intermediate frames.",
        st["cap"],
    ))

    # =========================================================================
    # PAGE 2: Consolidated Tour Table of ~20 Worlds + 9 Bugs Fixed Callout
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Twenty Worlds Tested on a Desktop PC (Zero Supercomputers, Zero False Alarms)", st["h2"]))
    story.append(Paragraph(
        "Extending earlier DNA, music, image, and protein studies, we ran four broad waves across real public catalogs, chaotic physics, "
        "messy human markets, and discrete computation—each paired with linear & neural baselines and shuffled-noise traps:",
        st["body"],
    ))

    tour_rows = [
        [
            Paragraph("Arena", st["tbl_hdr"]),
            Paragraph("Real Data / Challenge", st["tbl_hdr"]),
            Paragraph("What Consolidated SAN Found (Zero Hints)", st["tbl_hdr"]),
            Paragraph("Honest Limit / Lesson", st["tbl_hdr"]),
        ],
        [
            Paragraph("<b>Telescopes &<br/>Climate (Real)</b>", st["tbl_bold"]),
            Paragraph("6k SDSS galaxies, 6k NASA exoplanets, 68 yrs NOAA Mauna Loa CO2, USGS quakes.", st["tbl_cell"]),
            Paragraph("Beat MLP on SDSS & NASA exoplanets (exact P^-0.333); extrapolated 2014-2026 CO2 to 2.05 ppm (72x better than MLP!) via quadratic drift + annual sine breathing.", st["tbl_cell"]),
            Paragraph("Live global USGS quakes below M 4.0 show real seismic station incompleteness rolloff.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>Physics, Chaos<br/>& Lambert W</b>", st["tbl_bold"]),
            Paragraph("Raw 1/r^2 gravity, Lorenz, double pendulum, SIR, Lotka-Volterra & Lambert W.", st["tbl_cell"]),
            Paragraph("Exact SIR (6x better OOD), Lotka-Volterra (33x better OOD), raw 1/r^2 (39% better OOD), exact pendulum & Kepler conservation laws (R^2=1.000), and 1-term implicit Lambert W (19x better OOD!).", st["tbl_cell"]),
            Paragraph("Explicit Lambert W is transcendental; double pendulum's depth-3 denominator exceeds depth-2 compose.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>Quantum &<br/>QM + Gravity</b>", st["tbl_bold"]),
            Paragraph("6-qubit Ising, 3D Bell-Singlet, COW neutrons & Hawking black holes.", st["tbl_cell"]),
            Paragraph("Bell-Singlet 2.7x better than MLP on 2*pi OOD; odd hyperbolic sqrt(1+(s*h)^2) jumped Ising OOD R^2 from -2.36 -> +0.94; exact 3-decimal COW & Hawking exponents.", st["tbl_cell"]),
            Paragraph("Familiar h^2 beats hyperbola on weak ID fields—classic first-story local-trap fog.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>Chess, Go &<br/>Wolfram CAs</b>", st["tbl_bold"]),
            Paragraph("28k UCI Chess KRK, 5x5 Go 4+ stone snakes, Rule 30/110 & Conway's Life.", st["tbl_cell"]),
            Paragraph("Beat MLP on Chess ID/OOD (Neural Pioneer Hessian found King radial/Chebyshev distance); Graph-Walks solved Go 4+ snakes to 1.000; pruned Wolfram solved Rule 30/110 & Life OOD (1.000) with no middle frames!", st["tbl_cell"]),
            Paragraph("Iterated discrete CAs are noise-sensitive and strictly last-resort for discrete/grid worlds.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>Molecules &<br/>Drugs (Real)</b>", st["tbl_bold"]),
            Paragraph("Delaney ESOL (1,128), BBBP drugs (2,050), FDA ClinTox (1,484) via RDKit.", st["tbl_cell"]),
            Paragraph("1 rule (H-bond donors) matched MLP on blood-brain drugs (0.83 OOD); 1 pure graph-topology rule (leaves x hetero_edges, zero chemistry!) beat MLP (0.814 OOD); refused fake FDA toxicity rules.", st["tbl_cell"]),
            Paragraph("Clinical trial toxicity depends on 3D biological targets beyond bulk 2D descriptors.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>Markets, Econ<br/>& Traffic (Real)</b>", st["tbl_bold"]),
            Paragraph("20 yrs S&amp;P 500 (5,030 days), World Bank GDP, 17,379 hrs D.C. bike traffic.", st["tbl_cell"]),
            Paragraph("Refused to gamble on S&amp;P 500 daily returns (0 rules!) while rediscovering real ARCH volatility clustering (1 rule); 1 rule beat MLP on World Bank GDP; KN split weekday vs. weekend traffic (0.956 OOD).", st["tbl_cell"]),
            Paragraph("Sharp double-peaked commuter rush hour still favors MLP slightly over 10 smooth rules.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>Math Games &<br/>Active Lab</b>", st["tbl_bold"]),
            Paragraph("Matrix det, [A,B], derivative, primes, 6 Fog-of-Path traps & 80-shot active lab.", st["tbl_cell"]),
            Paragraph("Exact R^2=1.000 on det(A), [A,B], triangular sum; 1 rule found Sieve of Eratosthenes (0.88); active SAN jumped 80-shot resonance lab from 0.66 (random) -> 0.997!", st["tbl_cell"]),
            Paragraph("Full primality and multi-step theorem proofs remain genuine algorithmic walls.", st["tbl_cell"]),
        ],
    ]
    t1 = Table(tour_rows, colWidths=[0.96 * inch, 1.44 * inch, 2.68 * inch, W - 5.08 * inch])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TBL_HDR),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
        ("BACKGROUND", (0, 1), (-1, 1), ROW_HI),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.2),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(t1)
    story.append(Spacer(1, 5))

    story.append(_callout(
        "NINE REAL ENGINE BUGS FIXED (BUG-001 TO BUG-009) + FIVE OPT-IN UNIVERSAL CAPABILITIES",
        [
            "<b>Core Fixes (BUG-001 to 004):</b> Fixed binary {0,1} probability crash (0.96 Chess draws), wired missing squares & distances, added marginality-safe hinges + physical-unit checks, and fixed unseen-context routing in the Kantorovich-Novozhilov planner.",
            "<b>New-Primitive Hardening (BUG-005 to 009):</b> Banned super-exponential exp(x^2) in log-chart (NASA OOD 2150 -> 0.22); added pole-safe denominators (Chess OOD 175 -> 1.85); blocked constant-column ridge gaming (Go rule now pure 1.0*liberties); fixed exponential log-lens gating; and cached design columns for ~10x faster prune/swap.",
            "<b>Five Opt-In Modules (100% Legacy-Invariant):</b> (1) Jacobian-exact Log Lens, (2) Depth-2 Composition + Waves + Prune/Swap, (3) Tabular Neural Pioneer (autograded Hessians), (4) Universal Graph-Walks, and (5) Toggleable Odd Primitives + Pruned Sparse Wolfram Fallback—all with <b>0 false alarms</b>.",
        ],
        W,
    ))

    # =========================================================================
    # PAGE 3: Occam's Razor on Trial — Galileo, Dark Matter, QM+Gravity, Neptune vs Vulcan, Dark Energy
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Occam's Razor on Trial: From Galileo and Dark Matter to Neptune vs. Vulcan", st["h2"]))
    story.append(Paragraph(
        "Because SAN prices simplicity and prediction error in the same currency (<b>bits</b>), we ran five famous trials from the history "
        "of science—asking when Occam invents an unseen object, when it changes the law of nature, and when it says \"not enough evidence\":",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>1. Galileo vs. the Pope:</b> Watching Mars alone, Earth-centered epicycles and Sun-centered orbits tie to the exact bit (0 bits). "
        "Watch five planets together and Sun-centered wins by <b>40 bits</b>; add Galileo's 1610 phases of Venus and Galileo wins by <b>9,429 bits</b>.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>2. Spinning Galaxies & Dark Matter (153 Real SPARC Galaxies):</b> Put real planets and 153 spinning galaxies into one unlabeled "
        "table spanning 14 decades of gravity. Visible-matter Newton fails by <b>5,298 bits</b>. SAN autonomously discovered the exact bend "
        "near <b>10^-10 m/s^2</b> (slope 0.99 for planets -> 0.56 for galaxies—rediscovering the Radial Acceleration Relation!).",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>3. Can the Universe Come in Two Pieces (Quantum + Gravity)?</b> Far from black holes, Occam happily keeps quantum atoms and "
        "classical orbits in <b>two separate pieces</b> (saving <b>1,760 bits</b>, KN clusters = 2). The instant bridge measurements arrive "
        "(1975 COW neutron interferometry or Hawking radiation), SAN locks hbar and G into one law to 3 decimals and penalizes dropping either by <b>+1,772 bits</b>.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>4. Neptune vs. Vulcan (Invent an Unseen Actor or Modify Gravity?):</b> Handed only Uranus's anomalous wobble (zero Neptune column!), "
        "Occam <b>invented an unseen outer planet</b> over modified gravity by <b>+376 bits</b>—predicting Neptune's orbit at <b>29.94 AU</b> "
        "(true: 30.10 AU, 0.5% error, future OOD R^2 = 0.966!). On Mercury's precession, the <i>exact same tribunal</i> <b>rejected fake planet "
        "Vulcan by -642 bits</b> and picked General Relativity's 1/r^4 law (OOD R^2 = 0.994)!",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>5. Dark Energy (1,473 Real Supernovae, Pantheon+):</b> A single Cosmological Constant costs 5 bits and erases 425 bits of cosmic "
        "error (<b>+420 net bits</b>), while Occam <i>rejects</i> fancier evolving dark energy (<b>-10 bits</b>) on supernovae alone.",
        st["bullet"],
    ))

    img2 = Image(str(f2), width=W, height=W * (4.35 / 10.8))
    story.append(Spacer(1, 2))
    story.append(img2)
    story.append(Paragraph(
        "<b>Figure 2 | Real-universe discovery and Occam's Razor across five historic trials.</b> "
        "<b>a</b>, Real NASA exoplanets, our 8 Solar System planets (gold stars), and 153 real SPARC galaxies in one unlabeled table: "
        "SAN's 3-rule curve tracks Newton across 10 decades, then bends cleanly at 10^-10 m/s^2. "
        "<b>b</b>, Exact Occam/MDL verdicts in bits: Occam knows when to keep 2 pieces, when to unite them, when to invent an unseen planet "
        "(Neptune), and when to reject a fake one (Vulcan) or premature extra parameters (evolving dark energy).",
        st["cap"],
    ))

    # =========================================================================
    # PAGE 4: What Still Stumps SAN, Next 2D/Medical Frontiers, Credits, Provenance
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("What Still Stumps the Machine — and Where to Go Next", st["h2"]))
    story.append(Paragraph(
        "Across ~20 worlds, we have likely uncovered most of the common tabular and local-grid primitives. The remaining unsolved walls "
        "point toward four genuinely deeper frontiers—where solutions look quite different from textbook equations:",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>1. Blind implicit & latent-world discovery:</b> Our Neptune tribunal already knew to test an orbiting mass, and our energy "
        "conservation test knew which kinetic term to isolate. Fully unsupervised discovery of implicit invariants F(x_1,...,x_d) = 0 and "
        "arbitrary unobserved latent actors—without hinting at their functional form—remains a wide-open frontier.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>2. Real 2D scientific & medical imaging (strictly de-identified public benchmarks):</b> Earlier image work focused on digits, "
        "Omniglot characters, and painterly flowers/pets. Testing SAN + Graph-Walks + Odd Primitives on strictly anonymized, open-access "
        "2D biomedical benchmarks (such as MedMNIST pathology tissue patches or chest X-ray pneumonia thumbnails, zero PII) asks whether "
        "compact, readable morphological rules can complement black-box medical CNNs.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>3. U-shaped biological risk & treatment-selection confounders:</b> In real clinical medicine (strictly de-identified public "
        "tables), healthy physiology sits in the <i>middle</i> (both too low and too high vitals are dangerous—a natural fit for odd "
        "lorentzian/hyperbolic primitives) while observational treatment bias often inverts naive correlations.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>4. Multi-step algorithmic & proof search:</b> While pruned Sparse Wolfram fallbacks crack 1-rule iterated CAs (Rule 30, "
        "Rule 110, Conway's Life), learning arbitrary multi-step symbolic programs, deep tactical Chess lookahead, and full mathematical "
        "proofs requires composable search over state-transforming operators.",
        st["bullet"],
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("Standing on Shoulders (Prior Science)", st["h2"]))
    story.append(Paragraph(
        "This is an empirical progress report, not a claim of theoretical novelty. Minimum Description Length and anytime testing build on "
        "Rissanen, Grunwald, Ville, and Kraft; symbolic law discovery builds on Schmidt & Lipson, SINDy, and AI Feynman; Red Plenty / "
        "reversible planning draws on Kantorovich, Novozhilov, and Dudkin-Ershov; cellular-automaton irreducibility draws on Wolfram & "
        "Conway; reasoning-error audits draw on jutaipal/reasoning_helper. Real public data come from SDSS DR17, NASA Exoplanet Archive, "
        "SPARC galaxies (Lelli et al. 2016), Pantheon+ SNe (Brout et al. 2022), UCI Chess KRK & Bike Sharing, MoleculeNet/RDKit (ESOL, "
        "BBBP, ClinTox), World Bank Open Data, Yahoo Finance S&amp;P 500, NOAA GML Mauna Loa CO2, and the USGS Earthquake Feed.",
        st["body"],
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("The Conversation That Guided This Exploration", st["h2"]))
    p_tbl = Table([[Paragraph(
        "\"try SAN on physics, quantum mech, astronomy, chess and go...\" -> \"gravity from planets and spinning galaxies? Galileo vs Pope? "
        "dark matter & dark energy?\" -> \"check red plenty, fix bugs, do we need new primitives?\" -> \"generalise neural pioneer, small "
        "molecules & drugs, economics, chaos (product log!), QM+gravity, math as a game\" -> \"noisy real data like stock prices & traffic, "
        "graph primitives, odd primitives to escape the fog of the path well travelled, and a sparse Wolfram grid of last resort\"",
        st["prompt"],
    )]], colWidths=[W])
    p_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PROMPT_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.2),
    ]))
    story.append(p_tbl)

    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.7, color=LINE))
    story.append(Spacer(1, 3.5))

    prov = Table([[
        Paragraph(
            "<b>Reproducibility & Verification</b><br/>"
            "Branch: san-primitives-lens-compose (off san-red-plenty-bugfix)<br/>"
            "Tests: 103/103 passing + bit-for-bit legacy default invariance verified<br/>"
            "Compute: Desktop RTX 3060 + i9 | Paid API spend: $0.00 | Ledger: BUGS.md",
            st["foot"],
        ),
        Paragraph(
            "<b>Real Public Datasets (SHA-256 prefix8)</b><br/>"
            "SDSS: a0715919 | NASA Exo: c188655e | SPARC: 9108994b | Pantheon+: 1cb0fc37<br/>"
            "UCI Chess: 497b61d2 | ESOL: 8c06a76f | BBBP: d07a3848 | ClinTox: 7324a84a<br/>"
            "WorldBank: 877e0557 | S&P500: 1926e359 | Bike: b70182d0 | NOAA CO2: 6b9fb4b2 | USGS: 614cfcc9",
            st["foot"],
        ),
    ]], colWidths=[W * 0.47, W * 0.53])
    prov.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(prov)

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print("Built Consolidated General Reader PDF:", PDF_OUT)


def main() -> None:
    f1, f2 = make_figures()
    build_pdf(f1, f2)


if __name__ == "__main__":
    main()
