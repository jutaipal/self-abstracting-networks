"""Generate unified general-domain figures and airy 4-page Nature/Science Synthesis PDF.

Covers the entire SAN cross-domain scientific landscape generally (DNA, Music, Images,
Protein Stability + Physics/Orbits, Quantum Mechanics, Astronomy/SPARC/Pantheon+,
Chess, and Go) including the Occam/MDL Tribunal (Galileo, Dark Matter, Dark Energy)
and the general taxonomy of SAN's wins, walls, and engine debugging lessons.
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
RES_PILOT = ROOT / "results" / "cross_domain_pilot"
RES_GRAV = ROOT / "results" / "gravity_galaxies"
RES_MDL = ROOT / "results" / "galileo_cosmology"
FIG_DIR = ROOT / "figures" / "synthesis"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PDF_OUT = ROOT / "SAN_Cross_Domain_Synthesis_Report.pdf"

# Palette
C_SAN = "#0E7490"
C_UNLOCK = "#047857"
C_MLP = "#D97706"
C_NEG = "#DC2626"
C_SLATE = "#64748B"
C_RAR = "#1E293B"
C_STAR = "#F59E0B"
C_INK = "#111827"
C_GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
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


def generate_synthesis_figures() -> tuple[Path, Path]:
    p2 = json.load(open(RES_PILOT / "pilot_all_domains_summary.json"))
    p3 = json.load(open(RES_PILOT / "phase3_wall_probes.json"))["probes"]
    grav = json.load(open(RES_GRAV / "gravity_galaxies_results.json"))
    hinge = json.load(open(RES_GRAV / "hinge_knee_probe.json"))

    p2m = {t["task_id"]: t for t in p2["tasks"]}
    gm = {t["task_id"]: t for t in grav["tasks"]}

    # =========================================================================
    # FIGURE 1: General Cross-Domain Skill (Blind -> Unlocked vs MLP) & 9-Domain Heatmap
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.7), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel a: 12 representative cross-domain tasks (Blind SAN -> Wall-Unlocked SAN vs MLP)
    rows = [
        ("Physics: Mechanics", p2m["phys_a_mechanics"]["summary"]["SAN_Default_ASA"]["id"]["r2"], None, p2m["phys_a_mechanics"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Physics: Gravity 1/r²", p2m["phys_b_gravity"]["summary"]["SAN_Default_ASA"]["id"]["r2"], p3["wall_B1_gravity_loglink"]["ablation"]["id"]["r2"], p2m["phys_b_gravity"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Orbits: Real Exoplanets*", gm["g1_planets_real_kepler"]["summary"]["SAN_Default_ASA"]["id"]["r2"], gm["g1_planets_real_kepler"]["summary"]["SAN_Plus_SquareHinge"]["id"]["r2"], gm["g1_planets_real_kepler"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Quantum: 6-Qubit Ising", p2m["qm_a_ising_gs"]["summary"]["SAN_Default_ASA"]["id"]["r2"], p3["wall_A1_ising_square"]["ablation"]["id"]["r2"], p2m["qm_a_ising_gs"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Quantum: Bell Singlet", p2m["qm_b_bell_interference"]["summary"]["SAN_Default_ASA"]["id"]["r2"], p3["wall_C_bell_periodic"]["ablation"]["id"]["r2"], p2m["qm_b_bell_interference"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Astro: SDSS Photo-z*", p2m["astro_a_sdss_photoz"]["summary"]["SAN_Default_ASA"]["id"]["r2"], None, p2m["astro_a_sdss_photoz"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Astro: NASA Exoplanet T_eq*", p2m["astro_b_exoplanet_eqt"]["summary"]["SAN_Default_ASA"]["id"]["r2"], p3["wall_B2_exoplanet_loglink"]["ablation"]["id"]["r2"], p2m["astro_b_exoplanet_eqt"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Galaxies: 153 SPARC*", gm["g3_galaxies_sparc_rar"]["summary"]["SAN_Default_ASA"]["id"]["r2"], gm["g3_galaxies_sparc_rar"]["summary"]["Crystal_Plus_Fluid"]["id"]["r2"], gm["g3_galaxies_sparc_rar"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Chess: Real UCI KRK*", p2m["chess_a_krk_depth"]["summary"]["SAN_Default_ASA"]["id"]["r2"], p3["wall_A2_krk_abs_diff"]["ablation"]["id"]["r2"], p2m["chess_a_krk_depth"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Chess: 8×8 Tactical Eval", p2m["chess_b_tactical_eval"]["summary"]["SAN_Default_ASA"]["id"]["r2"], p3["wall_D2_chess_h0_warmstart"]["ablation"]["id"]["r2"], p2m["chess_b_tactical_eval"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Go: 5×5 Chain Liberties", p2m["go_a_liberties_chain"]["summary"]["SAN_Default_ASA"]["id"]["r2"], p2m["go_a_liberties_chain"]["summary"]["HASA_Symmetry_SAN"]["id"]["r2"], p2m["go_a_liberties_chain"]["summary"]["f_BB_MLP"]["id"]["r2"]),
        ("Go: 5×5 Win (Gini)", 2 * p2m["go_b_minigo_win"]["summary"]["SAN_Default_ASA"]["id"]["auroc"] - 1, 2 * p3["wall_D1_go_d4_pool"]["ablation"]["id"]["auroc"] - 1, 2 * p2m["go_b_minigo_win"]["summary"]["f_BB_MLP"]["id"]["auroc"] - 1),
    ]
    y_pos = np.arange(len(rows))[::-1]
    for i, (lbl, s0, s1, m0) in enumerate(rows):
        if s1 is not None and abs(s1 - s0) > 0.015:
            col = C_UNLOCK if s1 > s0 else C_NEG
            ax1.annotate("", xy=(s1, y_pos[i]), xytext=(s0, y_pos[i]),
                         arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.32", color=col, lw=1.7), zorder=3)
    ax1.scatter([r[1] for r in rows], y_pos, s=42, color=C_SAN, edgecolor="white", linewidth=0.6, zorder=4, label="Blind SAN (default)")
    un_x = [r[2] for r in rows if r[2] is not None]
    un_y = [y_pos[i] for i, r in enumerate(rows) if r[2] is not None]
    ax1.scatter(un_x, un_y, s=46, marker="s", color=C_UNLOCK, edgecolor="white", linewidth=0.6, zorder=5, label="Unlocked / Sym / C+F")
    ax1.scatter([r[3] for r in rows], y_pos, s=44, marker="D", color=C_MLP, edgecolor="white", linewidth=0.6, zorder=4, label="Black-Box MLP")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax1.set_xlim(-0.04, 1.08)
    ax1.set_xlabel("In-Distribution Skill ($R^2$, or Gini for Go Win; * = real data)", fontsize=8.1)
    ax1.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.0)
    ax1.set_title("Blind SAN vs. Unlocked SAN & MLP (12 Benchmarks)", fontsize=8.9, fontweight="bold", pad=9)
    ax1.text(-0.26, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # Panel b: Unified 9-Domain Capability Matrix (Prior 4 + New 5 Domains)
    # Scores: 2 = Clean Win / Strong, 1 = Partial / Orthogonal / Needs 1 Unlock, 0 = Honest Wall / Negative
    doms = [
        "DNA Sequence (prior)",
        "Music MIDI (prior)",
        "Images / CNN (prior)",
        "Protein Stability (prior)",
        "Physics & Orbits",
        "Quantum Mechanics",
        "Astronomy & Cosmology*",
        "Chess (KRK & 8×8)",
        "Go (5×5 Lattice)",
    ]
    cols_lbl = ["Compact\nLaws", "Beats/Ties\nE2E ID", "OOD /\nExtrap.", "CatRes &\nSigma", "Null\nFWER"]
    mat = np.array([
        [2, 2, 2, 2, 2],  # DNA
        [2, 1, 1, 1, 2],  # Music
        [1, 1, 1, 1, 2],  # Images
        [2, 1, 2, 2, 2],  # Protein
        [2, 2, 2, 2, 2],  # Physics/Orbits (w/ log-link)
        [1, 1, 1, 1, 2],  # Quantum (walls isolated)
        [2, 2, 2, 2, 2],  # Astronomy/SPARC/Pantheon+
        [2, 1, 2, 2, 2],  # Chess (C+F OOD, exact sym)
        [1, 1, 0, 2, 2],  # Go (beats MLP liberties; k>=4 & diffuse wall)
    ], dtype=float)

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#FCA5A5", "#FDE68A", "#6EE7B7"])
    ax2.imshow(mat, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    txt_map = {2.0: "Win", 1.0: "Mixed", 0.0: "Wall"}
    col_map = {2.0: "#065F46", 1.0: "#92400E", 0.0: "#991B1B"}
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax2.text(c, r, txt_map[v], ha="center", va="center", fontsize=7.3, fontweight="bold", color=col_map[v])

    ax2.set_xticks(np.arange(len(cols_lbl)))
    ax2.set_xticklabels(cols_lbl, fontsize=7.4)
    ax2.set_yticks(np.arange(len(doms)))
    ax2.set_yticklabels(doms, fontsize=7.6)
    ax2.set_xticks(np.arange(-0.5, len(cols_lbl), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(doms), 1), minor=True)
    ax2.grid(which="minor", color="white", linewidth=1.8)
    ax2.tick_params(which="minor", bottom=False, left=False)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.set_title("Nine-Domain SAN Programme Synthesis", fontsize=8.9, fontweight="bold", pad=9)
    ax2.text(-0.28, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="bottom")

    plt.tight_layout(w_pad=2.4)
    f1 = FIG_DIR / "fig_synth_1_general_landscape.png"
    fig.savefig(f1, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Occam/MDL Tribunal in Bits + 14-Decade Real Gravity Discovery Curve
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("white")

    # Panel a: Occam's Razor Priced in Exact Two-Part MDL Bits (log-scaled signed bars)
    trials = [
        ("Galileo: 1 Planet (Mars)\nHelio vs. Ptolemy", 0.0, C_SLATE, "0.0 bits (tie)"),
        ("Galileo: 5 Planets Joint\nShared Earth Orbit", 39.86, C_UNLOCK, "+39.9 bits"),
        ("Galileo: 1610 Venus Phases\nHelio vs. Ptolemy", 9428.7, C_UNLOCK, "+9,429 bits"),
        ("SPARC 153 Galaxies*\n1p RAR vs. Pure Newton", 5298.0, C_UNLOCK, "+5,298 bits"),
        ("SPARC Within-Galaxy*\n153 NFW vs. 1p RAR", 1061.4, C_SAN, "+1,061 bits\n(halos or Upsilon*)"),
        ("Pantheon+ 1,473 SNe*\nFlat LCDM vs. EdS", 419.9, C_UNLOCK, "+420 bits"),
        ("Pantheon+ 1,473 SNe*\nFlat LCDM vs. Open (No DE)", 22.65, C_UNLOCK, "+22.7 bits"),
        ("Pantheon+ 1,473 SNe*\nDynamic w0wa vs. LCDM", -10.11, C_NEG, "-10.1 bits\n(REJECTED)"),
    ]
    yp = np.arange(len(trials))[::-1]
    # Symlog display magnitude: sign(v) * log10(1 + |v|)
    vals_disp = [np.sign(x[1]) * np.log10(1.0 + abs(x[1])) for x in trials]
    cols_t = [x[2] for x in trials]
    ax1.barh(yp, vals_disp, height=0.58, color=cols_t, alpha=0.9, zorder=3)
    ax1.axvline(0.0, color=C_INK, linewidth=0.9, zorder=4)
    for i, (_, raw_v, col, txt) in enumerate(trials):
        vd = vals_disp[i]
        if vd >= 0:
            ax1.text(vd + 0.08, yp[i], txt, va="center", ha="left", fontsize=7.0, fontweight="bold", color=C_INK)
        else:
            ax1.text(vd - 0.08, yp[i], txt, va="center", ha="right", fontsize=7.0, fontweight="bold", color=C_NEG)

    ax1.set_yticks(yp)
    ax1.set_yticklabels([x[0] for x in trials], fontsize=7.3)
    ax1.set_xlim(-3.0, 5.6)
    ax1.set_xticks([-1, 0, 1, 2, 3, 4])
    ax1.set_xticklabels(["-10", "0", "+10", "+10²", "+10³", "+10⁴"], fontsize=7.5)
    ax1.set_xlabel("Two-Part MDL Evidence (signed log scale, bits; >0 supports hypothesis)", fontsize=7.9)
    ax1.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("Occam's Razor Priced in Bits (MDL Tribunal)", fontsize=8.9, fontweight="bold", pad=9)
    ax1.text(-0.28, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # Panel b: 14-Decade Real Gravity Curve (Planets -> SPARC Galaxies)
    c4 = gm["g4_unified_planets_to_galaxies"]["curve_seed0"]
    h4 = hinge["g4_unified_planets_to_galaxies"]
    gb_id = np.asarray(c4["id_log10_gbar"])
    go_id = np.asarray(c4["id_log10_gobs"])
    gb_ood = np.asarray(c4["ood_log10_gbar"])
    go_ood = np.asarray(c4["ood_log10_gobs"])
    gb_ss = np.asarray(c4["ss_log10_gbar"])
    go_ss = np.asarray(c4["ss_log10_gobs"])
    is_p = gb_id > -7.0

    ax2.scatter(gb_id[is_p], go_id[is_p], s=8, alpha=0.45, color="#38BDF8", label="NASA Exoplanets*", zorder=2)
    ax2.scatter(gb_id[~is_p], go_id[~is_p], s=9, alpha=0.40, color="#6366F1", label="SPARC Galaxies*", zorder=2)
    ax2.scatter(gb_ood, go_ood, s=10, alpha=0.42, color=C_NEG, label="SPARC LSB Dwarfs (OOD)*", zorder=2)
    ax2.scatter(gb_ss, go_ss, s=50, marker="*", color=C_STAR, edgecolor=C_INK, linewidth=0.5, label="8 Solar System Planets*", zorder=6)

    gx = np.asarray(h4["grid_log10_gbar"])
    gy_h = np.asarray(h4["grid_pred"])
    ax2.plot(gx, gx, linestyle="--", color=C_SLATE, linewidth=1.2, label="Pure Newton", zorder=3)
    ax2.plot(gx, _rar_curve(gx, -9.843), linestyle=":", color=C_RAR, linewidth=1.5, label="McGaugh+2016 RAR", zorder=4)
    ax2.plot(gx, gy_h, color=C_UNLOCK, linewidth=2.1, label="SAN 3-Hinge Law", zorder=5)

    ax2.axvline(-9.92, color="#94A3B8", linestyle="-.", linewidth=0.8, zorder=1)
    ax2.text(-6.9, -1.8, "Newtonian regime\nSAN slope = 0.991", fontsize=7.2, fontweight="bold", color=C_SAN,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.95))
    ax2.text(-12.4, -8.5, "Spinning galaxies\nSAN slope = 0.555", fontsize=7.2, fontweight="bold", color=C_NEG,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#FECACA", alpha=0.95))
    ax2.annotate("Knee $a_0 \\approx 10^{-10}\\,\\mathrm{m/s^2}$", xy=(-9.92, -9.6), xytext=(-7.9, -11.7),
                 fontsize=7.1, fontweight="bold", color=C_UNLOCK,
                 arrowprops=dict(arrowstyle="->", color=C_UNLOCK, lw=1.0))

    ax2.set_xlim(-12.7, 0.8)
    ax2.set_ylim(-12.4, 0.8)
    ax2.set_xlabel("$\\log_{10} g_{\\mathrm{bar}}$ (Newtonian baryonic, $\\mathrm{m/s^2}$)", fontsize=8.1)
    ax2.set_ylabel("$\\log_{10} g_{\\mathrm{obs}}$ (Observed orbital, $\\mathrm{m/s^2}$)", fontsize=8.1)
    ax2.grid(color=C_GRID, linewidth=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.8)
    ax2.set_title("14-Decade Gravity Discovery (Planets to Galaxies)", fontsize=8.9, fontweight="bold", pad=9)
    ax2.text(-0.15, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="bottom")

    plt.tight_layout(w_pad=2.2)
    f2 = FIG_DIR / "fig_synth_2_mdl_tribunal_and_gravity.png"
    fig.savefig(f2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return f1, f2


def build_general_pdf(f1: Path, f2: Path) -> None:
    INK = colors.HexColor("#111827")
    BODY = colors.HexColor("#1F2937")
    SLATE = colors.HexColor("#4B5563")
    MUTED = colors.HexColor("#6B7280")
    TEAL = colors.HexColor("#0E7490")
    TBL_HDR = colors.HexColor("#1E293B")
    KPI_BG = colors.HexColor("#F4F7FA")
    SPEC_BG = colors.HexColor("#EDF5FA")
    PROMPT_BG = colors.HexColor("#F8FAFC")
    LINE = colors.HexColor("#DCE3EA")
    ROW_ALT = colors.HexColor("#F8FAFC")
    ROW_HI = colors.HexColor("#ECFEFF")

    st = {
        "kicker": ParagraphStyle("kicker", fontName="Helvetica-Bold", fontSize=8.0, leading=10.5, textColor=TEAL, spaceAfter=4),
        "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=19.2, leading=23.2, textColor=INK, spaceAfter=6),
        "deck": ParagraphStyle("deck", fontName="Helvetica", fontSize=9.7, leading=13.6, textColor=SLATE, spaceAfter=9),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.4, leading=14.4, textColor=INK, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.2, leading=13.1, textColor=BODY, spaceAfter=5.2),
        "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=8.9, leading=12.6, textColor=BODY, leftIndent=12, firstLineIndent=-8, spaceAfter=3.6),
        "kpi_num": ParagraphStyle("kpi_num", fontName="Helvetica-Bold", fontSize=15.0, leading=18.2, textColor=TEAL),
        "kpi_sub": ParagraphStyle("kpi_sub", fontName="Helvetica", fontSize=8.0, leading=10.7, textColor=SLATE),
        "spec_hdr": ParagraphStyle("spec_hdr", fontName="Helvetica-Bold", fontSize=8.1, leading=10.6, textColor=TEAL, spaceAfter=2.5),
        "spec_body": ParagraphStyle("spec_body", fontName="Helvetica", fontSize=8.2, leading=11.4, textColor=BODY, spaceAfter=2.5),
        "cap": ParagraphStyle("cap", fontName="Helvetica", fontSize=8.0, leading=11.0, textColor=SLATE, spaceBefore=4, spaceAfter=6),
        "tbl_hdr": ParagraphStyle("tbl_hdr", fontName="Helvetica-Bold", fontSize=7.7, leading=9.8, textColor=colors.white),
        "tbl_cell": ParagraphStyle("tbl_cell", fontName="Helvetica", fontSize=7.7, leading=10.0, textColor=BODY),
        "tbl_bold": ParagraphStyle("tbl_bold", fontName="Helvetica-Bold", fontSize=7.7, leading=10.0, textColor=INK),
        "prompt": ParagraphStyle("prompt", fontName="Helvetica-Oblique", fontSize=8.0, leading=11.0, textColor=SLATE),
        "foot": ParagraphStyle("foot", fontName="Helvetica", fontSize=7.4, leading=9.8, textColor=MUTED),
    }

    def _spec_box(title: str, bullets: list[str], width: float) -> Table:
        content = [Paragraph(title, st["spec_hdr"])]
        for b in bullets:
            content.append(Paragraph(f"&bull; {b}", st["spec_body"]))
        t = Table([[content]], colWidths=[width])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), SPEC_BG),
            ("LINEBEFORE", (0, 0), (0, -1), 3.0, TEAL),
            ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 5.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        return t

    def _footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.75 * inch, 0.42 * inch, "Self-Abstracting Networks (SAN)  |  General Cross-Domain Scientific Synthesis")
        canvas.drawRightString(letter[0] - 0.75 * inch, 0.42 * inch, f"Page {doc.page} of 4")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.63 * inch,
        bottomMargin=0.60 * inch,
        title="Self-Abstracting Networks Across Nine Scientific & Strategic Domains",
    )
    W = letter[0] - 1.50 * inch
    story = []

    # =========================================================================
    # PAGE 1: Clean White Masthead, 3-Column KPI Strip, General Thesis, Figure 1
    # =========================================================================
    story.append(Paragraph("CROSS-DOMAIN RESEARCH BRIEF  |  SELF-ABSTRACTING NETWORKS", st["kicker"]))
    story.append(Paragraph("Where Self-Abstracting Networks Discover Laws — and Where Their Language Ends", st["title"]))
    story.append(Paragraph(
        "To evaluate whether Self-Abstracting Networks (SAN) generalize beyond biology, we tested one lightweight, "
        "Kraft-gated engine across nine domains spanning genomics, biophysics, music, vision, classical & quantum physics, "
        "real astronomy and cosmology catalogs, chess, and Go. Across 42 null controls SAN produced zero false discoveries, "
        "rediscovered compact scientific laws that beat neural networks out-of-distribution, and exposed four general mathematical walls plus three actionable engine bugs.",
        st["deck"],
    ))

    kpi = Table([
        [Paragraph("9 Domains | 0/42", st["kpi_num"]), Paragraph("10x - 13.6x OOD", st["kpi_num"]), Paragraph("4 Walls, 3 Bugs", st["kpi_num"])],
        [
            Paragraph("Prior DNA, music, images & proteins + new physics, quantum, astronomy, chess & Go; 0 false discoveries.", st["kpi_sub"]),
            Paragraph("Compact 3-4 rule laws beat 10k-param MLPs on real SDSS faint galaxies, Solar System, comets & gravity.", st["kpi_sub"]),
            Paragraph("Broad testing exposed exact code bugs (binary crash, unwired square/abs_diff) and 4 general math limits.", st["kpi_sub"]),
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

    story.append(Paragraph("The General Scientific Principle: Occam's Razor Plus an Adversary", st["h2"]))
    story.append(Paragraph(
        "Standard machine learning optimizes a single loss on black-box parameters; classical symbolic search often overfits finite data. "
        "SAN combines two domain-independent ideas: <b>(1) Two-Part Minimum Description Length (MDL) with anytime Kraft gating</b>—an exact "
        "mathematical Occam's Razor that accepts a new rule only when the surprise bits it eliminates on untouched confirmation data exceed "
        "the bits required to encode and search for it—and <b>(2) an adversarial residual black-box hunter (r_BB)</b>. "
        "Whenever MDL stops while r_BB still finds structured signal, SAN diagnoses a <i>vocabulary wall</i> rather than mistaking its own "
        "blind spot for simplicity. Running one shared harness broadly across small datasets (~5 minutes total compute) maps both sides cleanly.",
        st["body"],
    ))

    img1 = Image(str(f1), width=W, height=W * (4.7 / 10.8))
    story.append(Spacer(1, 2))
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | General cross-domain SAN capability landscape.</b> "
        "<b>a</b>, In-distribution predictive skill (R^2, or Gini for Go Win; * = real public catalogs) comparing blind default SAN (teal), "
        "single-unlock / symmetry / Crystal+Fluid SAN (green squares), and black-box MLP (amber diamonds) across 12 new benchmarks. "
        "<b>b</b>, Synthesis of all nine domains tested across the SAN programme on five universal criteria: compact law discovery, "
        "in-distribution accuracy, OOD extrapolation, catastrophic-error resistance / calibrated uncertainty, and null-control false-discovery rate.",
        st["cap"],
    ))

    # =========================================================================
    # PAGE 2: Figure 2 (Occam Tribunal & 14-Decade Gravity) + General Mechanism Narrative
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Occam's Razor Priced in Bits: From Galileo to Galaxies and Dark Energy", st["h2"]))
    story.append(Paragraph(
        "Because MDL prices every hypothesis in bits of <i>model description + data surprise</i>, the exact same criterion applies seamlessly "
        "to historical debates in astronomy and modern cosmology as well as biology and games. On planetary sky motion, a single planet "
        "gives an exact 0-bit tie between Ptolemy and Copernicus; across five planets, factoring out <b>one shared Earth orbit</b> saves "
        "<b>39.9 bits</b> (64.8 with Kepler's 3rd law), and Galileo's 1610 phases of Venus knock out geocentrism by <b>9,429 bits</b>. "
        "On 1,473 real Pantheon+ Type Ia supernovae, adding a single Cosmological Constant (Dark Energy, 5.3 bits) eliminates <b>425 bits</b> "
        "of matter-only error and wins high-redshift OOD prediction—while MDL rejects extra spatial curvature (+4.9 bits) and evolving dark energy "
        "w_0 w_a (+10.1 bits) on supernovae alone.",
        st["body"],
    ))
    story.append(Paragraph(
        "On 153 real SPARC spinning galaxies (3,069 radial measurements), MDL exposes the exact empirical tension behind Dark Matter vs. MOND: "
        "visible Newtonian baryons fail catastrophically (+5,298 bits, 4.5x error in dwarf galaxies). For <i>unseen</i> galaxies, a 1-parameter "
        "universal Radial Acceleration law (a_0 ~ 10^-10 m/s^2, 5.8 bits) beats unconstrained per-galaxy Dark Matter halos; yet <i>within</i> "
        "measured galaxies, 153 NFW halos still beat fixed-mass-to-light 1-parameter RAR by 1,061-2,231 bits—proving genuine per-galaxy "
        "structure (halo diversity or stellar mass-to-light/inclination nuisances) that demands clusters and CMB data to resolve.",
        st["body"],
    ))

    img2 = Image(str(f2), width=W, height=W * (4.3 / 10.8))
    story.append(Spacer(1, 2))
    story.append(img2)
    story.append(Paragraph(
        "<b>Figure 2 | Two-Part MDL across historic physics debates and 14 orders of magnitude in gravity.</b> "
        "<b>a</b>, Exact bit evidence (signed log scale) across Galileo vs. Ptolemy, real SPARC 153 galaxies (Newton vs. 1p RAR vs. NFW halos), "
        "and real Pantheon+ 1,473 Type Ia supernovae (Flat LCDM wins; evolving w_0 w_a rejected by 10.1 bits). "
        "<b>b</b>, Merging real NASA exoplanets, the 8 Solar System planets, and 153 SPARC galaxies with zero labels: SAN's 3-hinge law "
        "recovers slope 0.991 across 10 Newtonian decades, bending near a_0 ~ 10^-10 m/s^2 to slope 0.555 in spinning galaxies.",
        st["cap"],
    ))
    story.append(Spacer(1, 4))

    story.append(_spec_box(
        "FOR SPECIALISTS -- THREE ACTIONABLE ENGINE BUGS CAUGHT BY CROSS-DOMAIN TESTING (LOGGED IN BUGS.md)",
        [
            "<b>BUG-001 (P0 Crash, san/session/engine.py:1432):</b> SANSession.step() calls evaluate_predictor_f45(task='auto'), crashing with ValueError whenever linear ridge outputs on binary {0,1} targets slightly exceed [0,1] (caught on 5x5 Go Win at 1.001).",
            "<b>BUG-002 (P1 Silent Blindspot, engine.py:1015-1065):</b> square(x_j) and abs_diff(x_i, x_j) exist in VALID_FEATURE_KINDS and eval_feature_spec yet are never proposed autonomously—causing even-symmetry blindness on 6-qubit Ising (R^2 0.02->0.95), Galileo's t^2 law, and UCI Chess KRK OOD (2.70->2.14).",
            "<b>BUG-003 (P2 Primitive Gap):</b> SANSession has discontinuous step thresholds and quadratic hinges, but lacks continuous 1D hinges max(0, x - t) and |x|, blocking autonomous discovery of smooth scale breaks (galaxy knee a_0, strong-field Ising -|h_x|).",
        ],
        W,
    ))

    # =========================================================================
    # PAGE 3: General Architectural Taxonomy (Win Zones vs. 4 Universal Walls) + Verdict Table
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("General Taxonomy: Where SAN Wins vs. Four Universal Mathematical Walls", st["h2"]))
    story.append(Paragraph(
        "Looking across all nine domains, performance does not depend on the scientific discipline—it depends cleanly on the "
        "<b>mathematical operator class</b> governing the data. Whenever the true mechanism involves local sparse interactions, "
        "exact coordinate/band differences, low-order algebraic laws, or heteroscedastic physical risk, SAN delivers compact models "
        "that rival or beat deep networks and sharply improve OOD extrapolation and catastrophic-error resistance. Conversely, "
        "every failure we observed collapsed into just <b>four domain-general mathematical walls</b>:",
        st["body"],
    ))

    wall_rows = [
        [
            Paragraph("Regime / Wall", st["tbl_hdr"]),
            Paragraph("Verdict", st["tbl_hdr"]),
            Paragraph("Observed Across Multiple Domains", st["tbl_hdr"]),
            Paragraph("General Unlock (Domain-Agnostic)", st["tbl_hdr"]),
        ],
        [
            Paragraph("<b>1. Local Sparse, Color/Diff & Calibrated Risk</b>", st["tbl_bold"]),
            Paragraph("<font color='#047857'><b>Clean win</b></font>", st["tbl_cell"]),
            Paragraph("DNA motifs; Protein CatRes/sigma (+0.7% on ESM3dG); Real SDSS photo-z (3-rule g-r beats MLP ID & OOD); Planetary orbits (10.7x Solar System win); 2-hop Go liberties (beats MLP).", st["tbl_cell"]),
            Paragraph("Already solved by default SANSession + Kraft MDL + Crystal+Fluid uncertainty.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>2. Even Symmetry, Distances & Scale Knees</b>", st["tbl_bold"]),
            Paragraph("<font color='#0E7490'><b>Engine bug /<br/>easy unlock</b></font>", st["tbl_cell"]),
            Paragraph("6-qubit Ising (R^2 0.02->0.95); Galileo d=gt^2/2; UCI Chess KRK OOD (2.70->2.14); Unified 14-decade galaxy knee a_0 ~ 10^-10 m/s^2.", st["tbl_cell"]),
            Paragraph("Fix BUG-002 & BUG-003: wire square, abs_diff, abs, and continuous hinge_pos into proposer.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>3. Multiplicative Ratios & Periodic Waves</b>", st["tbl_bold"]),
            Paragraph("<font color='#B45309'><b>Primitive<br/>ceiling</b></font>", st["tbl_cell"]),
            Paragraph("Newtonian 1/r^2 gravity (13.6x OOD win once log-linked); real NASA Exoplanet T_eq (2.2x beat over MLP); Quantum Bell cos(dphi) interference (OOD R^2 0.96).", st["tbl_cell"]),
            Paragraph("Auto-gated FormulationSpecialist (log-link + Euclidean r^2 + sin/cos basis) on val_confirm.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>4. Distributed Low-SNR Fields (Diffuse Orbits)</b>", st["tbl_bold"]),
            Paragraph("<font color='#B91C1C'><b>Negative<br/>result</b></font>", st["tbl_cell"]),
            Paragraph("5x5 Go Win: greedy 1-cell Kraft stalled at AUROC 0.64 vs. Ridge 0.87; uniform D_4 sum FAILED (0.54) because alternating moves balance raw counts while radial orbits matter.", st["tbl_cell"]),
            Paragraph("Automatic group-orbit pooling (D_4 radial shells / permutation orbits) + block Kraft taxes.", st["tbl_cell"]),
        ],
        [
            Paragraph("<b>5. Unbounded Graph Recursion & Lookahead</b>", st["tbl_bold"]),
            Paragraph("<font color='#B91C1C'><b>Hard open<br/>wall</b></font>", st["tbl_cell"]),
            Paragraph("Go chains k<=3 -> k>=4 OOD defeated BOTH polynomial SAN (RMSE 2.30) and 3-layer CNN (1.85); Chess KRK multi-ply mate depth; long-range DNA enhancer syntax.", st["tbl_cell"]),
            Paragraph("Iterative fixed-point / message-passing operators inside FeatureProposer (open frontier).", st["tbl_cell"]),
        ],
    ]
    tw = Table(wall_rows, colWidths=[1.35 * inch, 0.82 * inch, 2.55 * inch, W - 4.72 * inch])
    tw.setStyle(TableStyle([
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
    story.append(tw)
    story.append(Spacer(1, 7))

    story.append(Paragraph("Why Orthogonal Crystal + Fluid Matters Across Every Field", st["h2"]))
    story.append(Paragraph(
        "Even where a large neural backbone retains higher in-distribution accuracy (e.g., 1.4B-parameter protein PLMs, 8x8 chess, or "
        "SPARC galaxies), pairing a tiny 3-40 rule SAN model with the neural model repeatedly delivered large, domain-independent gains "
        "in <b>probabilistic calibration, catastrophic-error resistance, and OOD stability</b>: cutting MLP NLL from 103.6 to 7.4 bits "
        "on 8x8 Chess, cutting UCI KRK OOD error by 26% (-1.74 bits NLL), lifting SDSS catastrophic-detection AUROC to 0.97, and beating "
        "both 1-parameter MOND/RAR and MLP on OOD faint SPARC dwarf galaxies (0.218 vs. 0.230 / 0.234 dex, -0.54 bits NLL).",
        st["body"],
    ))

    # =========================================================================
    # PAGE 4: General Debugging Protocol, Future Directions, Prior Art, Provenance
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("Systematic Stress-Testing & Future Directions", st["h2"]))
    story.append(Paragraph(
        "Broad, low-compute testing across unfamiliar domains proved far more diagnostic than polishing a single benchmark: three real "
        "engine bugs (BUG-001..003) surfaced in under 5 minutes only because Ising had zero linear marginals, Go had binary {0,1} "
        "targets and diffuse orbits, and SPARC spanned a continuous acceleration knee. We therefore added an automatic bug-logging "
        "protocol to <b>AGENTS.md</b> (backed by <b>BUGS.md</b>) and prioritize four general next steps:",
        st["body"],
    ))
    story.append(Paragraph(
        "<b>1. Core engine fixes first (zero research risk, highest leverage):</b> Resolve BUG-001 (native binary {0,1} readout/clamping), "
        "BUG-002 (autonomous square and abs_diff proposals), and BUG-003 (univariate abs and continuous hinge_pos knees), with strict "
        "bit-for-bit legacy default invariance and multi-seed null FWER regression tests.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>2. Canonical cross-domain debugging suite (fast unit-level litmus tests):</b> Maintain a 30-second synthetic + tiny-real "
        "stress suite probing every structural failure mode: pure even symmetry, exact cancellation/XOR, collinear confounders, heavy-tailed "
        "Cauchy/Pareto outliers, periodic aliasing, log-ratio singularities, scale invariance, group-equivariant diffuse signals, and "
        "adversarial label-shift / Simpson's paradox traps.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>3. Highest-leverage real scientific datasets next:</b> Galaxy clusters + Gaia DR3 wide binaries (decisive discriminators at "
        "a_0 ~ 10^-10 m/s^2); joint Pantheon+ SNe + DESI BAO + Planck CMB (testing dynamic dark energy under MDL); real motion-capture "
        "chaotic pendulums & QM7/QM9 molecules; and real Lichess FENs + 9x9 Go life-and-death.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "<b>4. Over-the-horizon algorithmic breakthroughs:</b> Automatic symmetry-group orbit pooling prior to Kraft gating (breaking "
        "diffuse-signal stalls) and iterative fixed-point / message-passing operators inside FeatureProposer (breaking unbounded graph "
        "connectivity walls where both flat SAN and fixed-depth CNNs fail).",
        st["bullet"],
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("Credit to Prior Science (Collegial Attribution)", st["h2"]))
    story.append(Paragraph(
        "No novelty or breakthrough claims are made. SAN builds on foundational work in Minimum Description Length and anytime sequential "
        "testing (Rissanen 1978; Grunwald 2007; Ville 1939; Kraft 1949), symbolic equation discovery (Schmidt & Lipson 2009; Brunton et al. "
        "2016; Udrescu & Tegmark 2020), galaxy rotation curves and the Radial Acceleration Relation (Rubin et al. 1978; Milgrom 1983; "
        "Lelli, McGaugh & Schombert 2016), Type Ia supernova cosmology (Riess et al. 1998; Perlmutter et al. 1999; Brout et al. 2022 "
        "Pantheon+), SDSS DR17 extragalactic photometry, the NASA Exoplanet Archive, and the UCI KRK endgame benchmark (Bain & Muggleton 1994).",
        st["body"],
    ))

    story.append(Spacer(1, 5))
    story.append(Paragraph("Relevant User Prompts (Provenance)", st["h2"]))
    p_tbl = Table([[Paragraph(
        "\"can we try the self-abstracting-networks mission? try SAN on some small datasets, physics (measurements to learn newtonian physics), "
        "quantum mech, astronomy and some game type datasets like chess and go? broadly, not deeply so limited comp power...\" | "
        "\"OK, how about gravity from movement of planets and spinning of galaxies?\" | "
        "\"can it do Galileo, or will it side with Pope, and what is its MDL opinion on dark matter? and dark energy?\" | "
        "\"can you write prompt to fix the bugs you found, and agents.md to automatically log them to bug thread. also, write 4 page pdf in the style, keep general as there are many domains. then think of other good debugging cases\"",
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
            "<b>Execution & Reproducibility</b><br/>"
            "Repo: jutaipal/self-abstracting-networks (branch: san-cross-domain-pilot)<br/>"
            "Hardware: RTX 3060 12 GB + i9-13900KS | Seeds: [42, 137, 2026]<br/>"
            "Total compute: ~5.1 min (all 14 tasks + 7 wall probes + 3 MDL trials) | Paid API: $0.00",
            st["foot"],
        ),
        Paragraph(
            "<b>Public Data SHA-256 (prefix-16) & Ledgers</b><br/>"
            "SDSS DR17: a07159193bce6b6f | NASA Exoplanets: c188655ec4367b4a<br/>"
            "SPARC (175 gal): 9108994b12cc401b | Pantheon+ (1,701 SNe): 1cb0fc379ef066af<br/>"
            "UCI KRK: 497b61d20d3d9e2c | Bug Ledger: BUGS.md",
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
    print("Built General Synthesis PDF:", PDF_OUT)


def main() -> None:
    f1, f2 = generate_synthesis_figures()
    build_general_pdf(f1, f2)


if __name__ == "__main__":
    main()
