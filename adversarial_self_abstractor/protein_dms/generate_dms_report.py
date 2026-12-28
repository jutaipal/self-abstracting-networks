"""Generate an airy, 4-page two-layer (General Reader + Specialist) PDF research brief with Nature-style figures.

Follows the repository report standard in AGENTS.md:
  - 3-4 page layout with generous whitespace and zero dense walls of prose
  - Plain-English leads for general readers + compact tables and "For Specialists" boxes for experts
  - Nature-style figures: bold lowercase panel labels (a, b), open 0.75 pt axes, outward ticks,
    colorblind-safe Nature/Okabe-Ito palette, crisp direct labels, zero visual clutter
  - Collegial prior-art credits, relevant verbatim user prompts, data provenance, and signature block
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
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

_SAN_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.protein_dms.encoding import load_pdb_distance_matrix


# Nature / Okabe-Ito colorblind-safe muted scientific palette
N_INK = "#1B2430"       # primary dark slate
N_BLUE = "#0072B2"      # Nature blue
N_TEAL = "#009E73"      # bluish-green (winning biophysical model)
N_TEAL_DK = "#00664B"   # deep teal (compressed winner)
N_VERM = "#D55E00"      # vermilion (residual / attention baseline)
N_AMBER = "#E69F00"     # amber (warning / naive baseline)
N_GRAY = "#64748B"      # secondary text / neutral bars
N_SILVER = "#CBD5E1"    # subtle lines / borders
N_TINT = "#F4F7FA"      # clean specialist box tint
N_WARM = "#FDF6F0"      # soft warm accent tint


def _nature_ax(ax, panel_letter: str, title: str, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.spines["left"].set_color(N_INK)
    ax.spines["bottom"].set_color(N_INK)
    ax.tick_params(direction="out", length=3.2, width=0.8, colors=N_INK, labelsize=8.0)
    if grid_axis in ("x", "y"):
        ax.grid(axis=grid_axis, color="#E6ECF2", linestyle="-", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
    ax.text(-0.15, 1.07, panel_letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=N_INK, va="bottom", ha="left")
    ax.set_title(title, fontsize=9.0, fontweight="normal", color=N_INK, loc="left", pad=10)


def make_nature_figures(runs_dir: Path, pdb_2vwf: Path, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    syn = json.loads((runs_dir / "protein_dms_track1_v2/protein_dms_track1_summary.json").read_text())
    grb1 = json.loads((runs_dir / "protein_dms_grb2_sh3/grb2_sh3_summary.json").read_text())
    grb2 = json.loads((runs_dir / "protein_dms_grb2_sh3_v2/grb2_sh3_summary.json").read_text())
    dom = json.loads((runs_dir / "protein_dms_domainome_pf00046_v2/domainome_pf00046_summary.json").read_text())
    r3 = json.loads((runs_dir / "protein_dms_round3_general_principle/round3_general_principle_summary.json").read_text())
    r3a = r3["exp3a_grb2_sh3_mdl_nll_eig"]
    r3b = r3["exp3b_domainome_pf00046_blindspot_h6"]
    prog = r3a["mdl_and_nll_progression"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.labelcolor": N_INK,
        "text.color": N_INK,
        "pdf.fonttype": 42,
    })

    # ------------------------------------------------------------------ FIG 1 (Nature style: a, b)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.15), dpi=300)
    fig.patch.set_facecolor("white")

    stages = ["Additive\n(H1)", "2-state\nfold (H2)", "3-state\n(H3)", "Expanded\n(+12 pairs)", "Pruned\n(MDL)"]
    r_vals = [
        prog["H1_additive"]["test_r"],
        prog["H2_two_state_boltzmann"]["test_r"],
        prog["H3_three_state_fold_bind"]["test_r"],
        prog["H5_expanded"]["test_r"],
        prog["H5_mdl_compressed"]["test_r"],
    ]
    v_left = [
        100.0 * grb2["portfolio"]["H1_additive"]["residual_hunter"]["blackbox_var_fraction_remaining"],
        100.0 * grb2["portfolio"]["H2_two_state_boltzmann"]["residual_hunter"]["blackbox_var_fraction_remaining"],
        100.0 * grb2["portfolio"]["H3_three_state_fold_bind"]["residual_hunter"]["blackbox_var_fraction_remaining"],
        0.96,
        100.0 * r3a["escalated_rbb_audit"]["esc_var_fraction_remaining"],
    ]
    x = np.arange(len(stages))
    bar_cols = ["#94A3B8", "#56B4E9", "#0072B2", "#009E73", N_TEAL_DK]
    bars = ax1.bar(x, r_vals, width=0.54, color=bar_cols, zorder=3)
    ax1.axhline(0.9014, color=N_GRAY, ls="--", lw=1.0, label="CNN baseline (0.901)")
    ax1.axhline(0.9133, color=N_VERM, ls=":", lw=1.3, label="Transformer baseline (0.913)")
    for b, rv in zip(bars, r_vals):
        ax1.text(b.get_x() + b.get_width() / 2, rv + 0.0035, f"{rv:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_ylim(0.80, 0.945)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=7.5)
    ax1.set_ylabel("Accuracy on unseen doubles (r)", fontsize=8.3)
    _nature_ax(ax1, "a", "Real human GRB2-SH3: whitening & pruning")
    ax1.set_title("Real human GRB2-SH3: whitening & pruning", fontsize=9.0, loc="left", pad=32)

    ax1b = ax1.twinx()
    ax1b.plot(x, v_left, color=N_VERM, marker="o", lw=1.8, markersize=4.8, zorder=5, label="Left in AI black box (%)")
    for xi, vl in zip(x, v_left):
        txt = f"{vl:.1f}%" if vl >= 1.0 else f"{vl:.2f}%"
        ax1b.text(xi + 0.08, vl + 0.55, txt, fontsize=7.0, fontweight="bold", color=N_VERM)
    ax1b.set_ylim(0, 13.5)
    ax1b.set_ylabel("Unexplained signal in AI (%)", fontsize=8.0, color=N_VERM)
    ax1b.tick_params(axis="y", direction="out", length=3.0, width=0.8, colors=N_VERM, labelsize=7.8)
    ax1b.spines["top"].set_visible(False)
    ax1b.spines["right"].set_linewidth(0.8)
    ax1b.spines["right"].set_color(N_VERM)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, fontsize=6.7, frameon=False, columnspacing=0.9, handlelength=1.8, borderpad=0.15)

    # Panel b: Synthetic 56-aa triple-mutant extrapolation
    models_b = ["CNN", "Transf.", "Additive", "3-state", "Composed\nphysics"]
    d2_vals = [
        syn["black_box_baselines"]["f_BB1_dilated_cnn"]["unseen_doubles_r"],
        syn["black_box_baselines"]["f_BB2_attention"]["unseen_doubles_r"],
        syn["portfolio"]["H1_additive"]["unseen_doubles_r"],
        syn["portfolio"]["H3_three_state_fold_bind"]["unseen_doubles_r"],
        syn["compose_history"][0]["test_metrics"]["unseen_doubles_r"],
    ]
    d3_vals = [
        syn["black_box_baselines"]["f_BB1_dilated_cnn"]["unseen_triples_r"],
        syn["black_box_baselines"]["f_BB2_attention"]["unseen_triples_r"],
        syn["portfolio"]["H1_additive"]["unseen_triples_r"],
        syn["portfolio"]["H3_three_state_fold_bind"]["unseen_triples_r"],
        syn["compose_history"][0]["test_metrics"]["unseen_triples_r"],
    ]
    xb = np.arange(len(models_b))
    w = 0.35
    b1 = ax2.bar(xb - w / 2, d2_vals, width=w, color=N_BLUE, label="Unseen doubles (n = 1,120)", zorder=3)
    b2 = ax2.bar(xb + w / 2, d3_vals, width=w, color=N_VERM, label="Unseen triples (n = 800)", zorder=3)
    for b in list(b1) + list(b2):
        val = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.004, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2.set_ylim(0.82, 1.005)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(models_b, fontsize=7.6)
    ax2.set_ylabel("Accuracy on held-out mutants (r)", fontsize=8.3)
    _nature_ax(ax2, "b", "Synthetic benchmark: predicting unseen triple mutants")
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", edgecolor=N_SILVER)

    plt.tight_layout(w_pad=2.6)
    f1_path = fig_dir / "fig1_nature.png"
    fig.savefig(f1_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ FIG 2 (Nature style: a, b)
    dist = load_pdb_distance_matrix(pdb_2vwf, chain="A")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.15), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.2]})
    fig.patch.set_facecolor("white")

    contact_img = np.where(dist <= 8.0, 1.0, 0.0)
    ax1.imshow(contact_img, cmap="Greys", alpha=0.20, origin="lower", extent=[158.5, 214.5, 158.5, 214.5])
    ax1.plot([159, 214], [159, 214], color=N_SILVER, lw=0.7)
    coups = grb2["top_learned_couplings"]
    for idx_c, c in enumerate(coups):
        p1, p2 = c["pair_grb2_1idx"]
        norm = c["norm"]
        d_a = c["cb_dist_A"]
        col = N_VERM if d_a <= 8.0 else N_AMBER
        sz = 26 + 1.05 * norm
        ax1.scatter([p1, p2], [p2, p1], s=sz, color=col, alpha=0.88, edgecolors="white", linewidths=0.8, zorder=5)
        if idx_c < 4:
            dx = 2.8 if p1 <= 162 else 1.8
            dy = 1.6 if p1 <= 162 else -1.5
            ax1.annotate(f"{p1}–{p2}", (p1 + dx, p2 + dy), fontsize=6.9, fontweight="bold", color=N_INK)
    ax1.scatter([], [], s=42, color="#CBD5E1", label="3D contact ≤ 8 Å (2VWF)")
    ax1.scatter([], [], s=42, color=N_VERM, edgecolors="white", label="AI-flagged core pair (7/8)")
    ax1.scatter([], [], s=42, color=N_AMBER, edgecolors="white", label="Long-range pair (1/8)")
    ax1.set_xlabel("Residue position in GRB2-SH3", fontsize=8.2)
    ax1.set_ylabel("Residue position in GRB2-SH3", fontsize=8.2)
    _nature_ax(ax1, "a", "3D crystal contacts flagged by residual AI", grid_axis="none")
    ax1.spines["top"].set_visible(True)
    ax1.spines["right"].set_visible(True)
    ax1.spines["top"].set_color(N_SILVER)
    ax1.spines["right"].set_color(N_SILVER)
    ax1.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor=N_SILVER)

    # Panel b: Probabilistic accuracy (NLL) & parameter pruning
    m_names = ["Additive\n(H1)", "2-state\n(H2)", "3-state\n(H3)", "Expanded\n(+12 pairs)", "Pruned\n(MDL)"]
    nll_het = [prog[k]["test_nll_bits"] for k in ("H1_additive", "H2_two_state_boltzmann", "H3_three_state_fold_bind", "H5_expanded", "H5_mdl_compressed")]
    nll_hom = [prog[k]["test_homo_nll_bits"] for k in ("H1_additive", "H2_two_state_boltzmann", "H3_three_state_fold_bind", "H5_expanded", "H5_mdl_compressed")]
    k_effs = [prog[k]["k_eff"] for k in ("H1_additive", "H2_two_state_boltzmann", "H3_three_state_fold_bind", "H5_expanded", "H5_mdl_compressed")]
    xm = np.arange(len(m_names))
    ax2.plot(xm, nll_hom, color=N_GRAY, ls="--", marker="s", lw=1.4, markersize=4.5, label="Constant noise model")
    ax2.plot(xm, nll_het, color=N_TEAL, marker="o", lw=2.2, markersize=6.0, label="Adaptive noise model (better)")
    for xi, nh, ke in zip(xm, nll_het, k_effs):
        if xi == 0:
            ax2.text(xi + 0.16, nh + 0.005, f"+{nh:.2f} ({ke:,})", ha="left", va="bottom", fontsize=6.7, color=N_INK)
        else:
            ax2.text(xi, nh - 0.048, f"{nh:.2f}\n({ke:,} params)", ha="center", va="top", fontsize=6.7, color=N_INK)
    ax2.annotate(
        "Pruning removed 784 params\n& sharpened predictions",
        xy=(4, nll_het[4] + 0.015),
        xytext=(1.85, -0.11),
        arrowprops=dict(arrowstyle="->", color=N_VERM, lw=1.3, connectionstyle="arc3,rad=-0.16"),
        fontsize=7.3,
        fontweight="bold",
        color=N_VERM,
    )
    ax2.set_ylim(-0.56, 0.14)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_names, fontsize=7.5)
    ax2.set_ylabel("Held-out surprise (bits / mutant; lower = better)", fontsize=8.0)
    _nature_ax(ax2, "b", "Simpler physics gives sharper probabilistic forecasts")
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white", edgecolor=N_SILVER)

    plt.tight_layout(w_pad=2.6)
    f2_path = fig_dir / "fig2_nature.png"
    fig.savefig(f2_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ FIG 3 (Nature style: a, b)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.10), dpi=300)
    fig.patch.set_facecolor("white")

    act_labels = ["Start\n(400 dbl)", "Naive\ndisagree", "Random\n(+600)", "Fisher+\ndiv.", "Batch EIG\n(+600)"]
    act_r = [
        r3a["batch_eig_active_cycle"]["base_undersampled"]["bio_test_r"],
        grb1["active_design_cycle"]["plus600_designed_real"]["bio_test_r"],
        r3a["batch_eig_active_cycle"]["plus600_random_real"]["bio_test_r"],
        grb2["active_design_cycle"]["plus600_designed_real"]["bio_test_r"],
        r3a["batch_eig_active_cycle"]["plus600_batch_eig_real"]["bio_test_r"],
    ]
    act_cols = ["#94A3B8", N_AMBER, N_BLUE, N_TEAL, N_TEAL_DK]
    xa = np.arange(len(act_labels))
    ba = ax1.bar(xa, act_r, width=0.54, color=act_cols, zorder=3)
    ax1.axhline(0.9001, color=N_VERM, ls="--", lw=1.0, label="2-state model w/ 4,400 doubles")
    deltas = ["base", "+0.006", "+0.015", "+0.033", "+0.032\n(2.2× rnd)"]
    for b, rv, dl in zip(ba, act_r, deltas):
        ax1.text(b.get_x() + b.get_width() / 2, rv + 0.0018, f"{rv:.3f}\n{dl}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax1.set_ylim(0.855, 0.922)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(act_labels, fontsize=7.5)
    ax1.set_ylabel("Accuracy on unseen doubles (r)", fontsize=8.3)
    _nature_ax(ax1, "a", "Choosing +600 real lab mutants (GRB2-SH3)")
    ax1.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white", edgecolor=N_SILVER)

    # Panel b: Domainome 1.0 unseen human homeodomains vs noise ceiling
    dom_ids = sorted(dom["portfolio"]["H1_additive"]["per_domain_r"].keys())
    short_ids = [d.split("_")[0] for d in dom_ids]
    r_cnn = [dom["black_box_baselines"]["f_BB1_cnn"]["per_domain_r"][d] for d in dom_ids]
    r_trn = [dom["black_box_baselines"]["f_BB2_transformer"]["per_domain_r"][d] for d in dom_ids]
    r_h1 = [dom["portfolio"]["H1_additive"]["per_domain_r"][d] for d in dom_ids]
    xd = np.arange(len(short_ids))
    wd = 0.25
    ax2.bar(xd - wd, r_cnn, width=wd, color="#94A3B8", label="CNN (r = 0.720)", zorder=3)
    ax2.bar(xd, r_trn, width=wd, color=N_VERM, alpha=0.85, label="Transformer (r = 0.737)", zorder=3)
    ax2.bar(xd + wd, r_h1, width=wd, color=N_TEAL, label="Simple physics (r = 0.743)", zorder=3)
    r_ceil = math.sqrt(r3b["bayes_r2_ceiling"])
    ax2.axhline(r_ceil, color=N_INK, ls="--", lw=1.2, label=f"Lab measurement ceiling (r ≈ {r_ceil:.2f})")
    ax2.set_ylim(0.55, 0.91)
    ax2.set_xticks(xd)
    ax2.set_xticklabels(short_ids, fontsize=7.6, rotation=12)
    ax2.set_ylabel("Accuracy per unseen protein (r)", fontsize=8.3)
    _nature_ax(ax2, "b", "Domainome 1.0: 6 unseen human homeodomains")
    ax2.legend(loc="lower left", fontsize=6.7, frameon=True, facecolor="white", edgecolor=N_SILVER)

    plt.tight_layout(w_pad=2.6)
    f3_path = fig_dir / "fig3_nature.png"
    fig.savefig(f3_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return f1_path, f2_path, f3_path


def build_pdf(out_pdf: Path, runs_dir: Path, pdb_2vwf: Path, fig_dir: Path):
    f1, f2, f3 = make_nature_figures(runs_dir, pdb_2vwf, fig_dir)

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=letter,
        leftMargin=0.66 * inch,
        rightMargin=0.66 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.56 * inch,
        title="Teaching AI to Empty Itself Into Protein Physics",
        author="Antigravity (Adversarial Self-Abstractor)",
    )

    base = getSampleStyleSheet()
    s_kicker = ParagraphStyle("Kicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.0, textColor=colors.HexColor(N_BLUE), spaceAfter=3)
    s_title = ParagraphStyle("Title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=17.5, leading=21.5, textColor=colors.HexColor(N_INK), alignment=0, spaceAfter=5)
    s_deck = ParagraphStyle("Deck", parent=base["Normal"], fontName="Helvetica", fontSize=10.0, leading=14.5, textColor=colors.HexColor(N_GRAY), spaceAfter=10)
    s_h2 = ParagraphStyle("H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11.8, leading=15.0, textColor=colors.HexColor(N_INK), spaceBefore=10, spaceAfter=4)
    s_body = ParagraphStyle("Body", parent=base["Normal"], fontName="Helvetica", fontSize=9.4, leading=14.0, textColor=colors.HexColor(N_INK), spaceAfter=6)
    s_bul = ParagraphStyle("Bul", parent=s_body, leftIndent=13, firstLineIndent=-9, spaceAfter=4.0)
    s_cap = ParagraphStyle("Cap", parent=base["Normal"], fontName="Helvetica", fontSize=8.0, leading=11.2, textColor=colors.HexColor(N_GRAY), spaceBefore=3, spaceAfter=8)
    s_spec = ParagraphStyle("Spec", parent=base["Normal"], fontName="Helvetica", fontSize=8.4, leading=12.4, textColor=colors.HexColor(N_INK), spaceAfter=3)
    s_kpi_n = ParagraphStyle("KpiN", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=15.0, leading=18.0, textColor=colors.HexColor(N_TEAL_DK), alignment=1)
    s_kpi_t = ParagraphStyle("KpiT", parent=base["Normal"], fontName="Helvetica", fontSize=8.0, leading=10.8, textColor=colors.HexColor(N_GRAY), alignment=1)
    s_prompt = ParagraphStyle("Prompt", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=7.7, leading=10.8, textColor=colors.HexColor("#334155"), leftIndent=6, spaceAfter=3.2)
    s_sig = ParagraphStyle("Sig", parent=base["Normal"], fontName="Helvetica", fontSize=8.1, leading=11.5, textColor=colors.HexColor(N_INK))

    s_th = ParagraphStyle("TH", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.8, leading=10.0, textColor=colors.white)
    s_td = ParagraphStyle("TD", parent=base["Normal"], fontName="Helvetica", fontSize=7.8, leading=10.4, textColor=colors.HexColor(N_INK))
    s_td_r = ParagraphStyle("TDR", parent=s_td, alignment=2)
    s_th_r = ParagraphStyle("THR", parent=s_th, alignment=2)

    W_BODY = 7.18 * inch

    def specialist_box(title_txt: str, bullets: list[str], accent=N_BLUE, bg=N_TINT):
        inner = [Paragraph(f"<font color='{accent}'><b>{title_txt}</b></font>", s_spec)]
        for b in bullets:
            inner.append(Paragraph(f"• {b}", s_spec))
        t = Table([[inner]], colWidths=[W_BODY])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
            ("LINEBEFORE", (0, 0), (0, -1), 2.8, colors.HexColor(accent)),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 11),
            ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ]))
        return t

    def clean_table(data, col_widths, left_cols=(0,)):
        wrapped = []
        for r_i, row in enumerate(data):
            wrow = []
            for c_i, cell in enumerate(row):
                st = (s_th if c_i in left_cols else s_th_r) if r_i == 0 else (s_td if c_i in left_cols else s_td_r)
                wrow.append(Paragraph(str(cell), st))
            wrapped.append(wrow)
        t = Table(wrapped, colWidths=col_widths)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(N_INK)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("LINEBELOW", (0, 0), (-1, -1), 0.45, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        return t

    story = []

    # ================================================================ PAGE 1
    story.append(Paragraph("RESEARCH BRIEF  •  PROTEIN DEEP MUTATIONAL SCANNING  •  SELF-ABSTRACTING NETWORKS", s_kicker))
    story.append(Paragraph("Teaching AI to Empty Itself Into Protein Physics", s_title))
    story.append(Paragraph(
        "Instead of leaving biological knowledge trapped inside opaque neural networks, we pit an AI against simple thermodynamic equations—then prune away unnecessary complexity until the physics model matches or beats the AI on real human proteins.",
        s_deck,
    ))

    # 3-Column Plain-Language KPI Strip
    kpi = Table(
        [[
            [Paragraph("r = 0.914", s_kpi_n), Paragraph("<b>Beats both AI baselines</b><br/>on real human GRB2-SH3", s_kpi_t)],
            [Paragraph("2.2× faster", s_kpi_n), Paragraph("<b>Lab experiment efficiency</b><br/>via information-theoretic design", s_kpi_t)],
            [Paragraph("0.36% left", s_kpi_n), Paragraph("<b>Signal left in AI black box</b><br/>(down 28× from 10.3%)", s_kpi_t)],
        ]],
        colWidths=[W_BODY / 3.0] * 3,
    )
    kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(N_TINT)),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(N_SILVER)),
        ("INNERGRID", (0, 0), (-1, -1), 0.6, colors.HexColor(N_SILVER)),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(kpi)
    story.append(Spacer(1, 8))

    story.append(Paragraph("The Idea, in Plain Terms", s_h2))
    story.append(Paragraph(
        "Modern lab experiments measure how thousands of amino-acid mutations alter a protein's stability or binding. Deep neural networks predict these scores accurately, but rarely tell us <i>why</i>. Our framework—the <b>Adversarial Self-Abstractor</b>—turns that around in three simple steps:",
        s_body,
    ))
    story.append(Paragraph("<b>1. Start with simple physics:</b> Test a small menu of textbook biophysical hypotheses—from simple additive mutation effects to two- and three-state folding-and-binding equilibria.", s_bul))
    story.append(Paragraph("<b>2. Ask an AI what the physics missed:</b> Train a flexible neural network purely on the physics model's mistakes. Wherever the AI still finds a pattern, extract that mechanism back into explicit physical equations.", s_bul))
    story.append(Paragraph("<b>3. Simplify back down (prune):</b> Test whether every added parameter actually earns its keep. Remove redundant terms so we end up with the <i>shortest</i> physical law that leaves the AI empty.", s_bul))

    story.append(Spacer(1, 4))
    story.append(Image(str(f1), width=W_BODY, height=2.46 * inch))
    story.append(Paragraph(
        "<b>Figure 1 | Emptying the AI black box into explicit protein physics.</b> <b>a</b>, Real human GRB2-SH3 protein (2,400 unseen double mutants): accuracy rises from simple additive effects (<i>r</i> = 0.832) through folding-and-binding thermodynamics to a pruned biophysical model (<b><i>r</i> = 0.914</b>) that surpasses both a CNN (0.901) and a Transformer (0.913), while unexplained variance left for the AI drops 28-fold (10.3% → 0.36%). <b>b</b>, On a synthetic 56-residue domain, explicit physics extrapolates far better than neural nets to unseen triple mutants (<i>r</i> = 0.952 vs 0.874–0.892).",
        s_cap,
    ))

    # ================================================================ PAGE 2
    story.append(PageBreak())
    story.append(Paragraph("Inside a Real Human Protein: Why Pruning Made Physics Smarter", s_h2))
    story.append(Paragraph(
        "When two mutations hit the same protein, their effects rarely add up linearly: once a protein falls apart, a second damaging mutation cannot break it much further. On a well-characterized human domain (<b>GRB2 C-SH3</b>; Faure et al., 2022), a simple additive model missed over 10% of the real signal. Adding folding-and-binding thermodynamics closed most of that gap immediately.",
        s_body,
    ))
    story.append(Paragraph(
        "Next came the biggest surprise of our study. Our loop first extracted 3D-contact pairs from the residual AI—recovering real hydrophobic-core contacts in the crystal structure—and then ran a <b>downward compression pass</b> to prune unneeded parameters. Removing 784 redundant weights didn't hurt accuracy; it actually <i>boosted</i> the physics model past both deep neural networks.",
        s_body,
    ))

    story.append(Image(str(f2), width=W_BODY, height=2.46 * inch))
    story.append(Paragraph(
        "<b>Figure 2 | Structural contacts and probabilistic compression on human GRB2-SH3.</b> <b>a</b>, Crystal structure contact map (2VWF, gray ≤ 8 Å): 7 of 8 pairs flagged by the residual AI sit directly on short-range hydrophobic-core contacts (3.9–7.5 Å, including Y160–I183, L175–G203, and W194–R207). <b>b</b>, Measuring held-out surprise (negative log-likelihood; lower is better) shows that an adaptive noise model beats constant noise at every step, and pruning 784 parameters yields our sharpest probabilistic forecast (−0.44 bits/mutant).",
        s_cap,
    ))

    tbl_grb = [
        ["Model on GRB2-SH3 (2,400 unseen doubles)", "Active params", "Held-out r", "Surprise (bits/mut)", "Left in AI"],
        ["Deep CNN baseline (f_BB1)", "—", "0.9014", "—", "—"],
        ["Mutation-set Transformer (f_BB2)", "—", "0.9133", "—", "—"],
        ["Additive physics (H1)", "1,393", "0.8324", "+0.055", "10.3%"],
        ["2-state Boltzmann folding (H2)", "1,400", "0.9001", "−0.303", "2.4%"],
        ["3-state folding + binding (H3)", "2,791", "0.9067", "−0.344", "1.6%"],
        ["Expanded 3-state + 12 AI pairs (H5)", "3,040", "0.9096", "−0.376", "1.0%"],
        ["<b>Pruned 3-state physics (H5-MDL)</b>", "<b>2,256</b>", "<b>0.9143</b>", "<b>−0.440</b>", "<b>0.36%</b>"],
    ]
    story.append(clean_table(tbl_grb, [2.85 * inch, 1.00 * inch, 0.95 * inch, 1.38 * inch, 1.00 * inch]))
    story.append(Spacer(1, 9))

    story.append(specialist_box(
        "FOR SPECIALISTS — MECHANISTIC & MDL DISCOVERIES",
        [
            "<b>Expand → Contract crossed a reachability barrier:</b> Zeroing all 12 pairwise matrices changed validation MSE by &lt;0.00004 (exposing additive bloat in the one-way ratchet), while pruning weak site deviations (|δ| &lt; 0.08) + masked fine-tuning dropped val MSE from 0.0404 → <b>0.0348</b> (+4,572 MDL bits saved; exact 95.4% 2σ calibration). Note that crude two-part Rissanen MDL favored H2 (5,984 bits) over H5-MDL (11,062 bits) at N = 5,279, whereas held-out prequential NLL (−0.440 vs −0.303) decisively selected H5-MDL.",
            "<b>Why a second assay is physically required (2VWF chain B check):</b> Although 3-state H5-MDL reached <i>r</i> = 0.9143, binding-only DMS (bPCA) leaves ΔG<sub>fold</sub> and ΔG<sub>bind</sub> gauge-symmetric (0.53× enrichment at the 15 Gab2 peptide-contacting residues)—independently proving why orthogonal abundance + binding assays (aPCA + bPCA; Faure et al., 2022) are needed to identify binding sites uniquely.",
        ],
    ))

    # ================================================================ PAGE 3
    story.append(PageBreak())
    story.append(Paragraph("Smarter Lab Experiments & Brand-New Human Proteins", s_h2))
    story.append(Paragraph(
        "A good scientific model should do more than explain old data: it should tell biologists <b>which mutants to test next</b> to learn the fastest, and it should <b>transfer to new human proteins</b> it has never seen before.",
        s_body,
    ))
    story.append(Paragraph(
        "On GRB2-SH3, we simulated a real follow-up screen by picking 600 unmeasured double mutants from a held-out experimental pool. An early naive strategy failed because it chased \"dead\" unfolded mutants that carry little physical information. Switching to principled <b>Batch Expected Information Gain (Batch EIG)</b> automatically targeted the sensitive folding transition—delivering <b>2.2× the accuracy gain of random screening</b> and matching a 4.4× larger random dataset.",
        s_body,
    ))

    story.append(Image(str(f3), width=W_BODY, height=2.42 * inch))
    story.append(Paragraph(
        "<b>Figure 3 | Real-data experimental design and generalization to unseen human proteins.</b> <b>a</b>, Starting from 400 GRB2-SH3 doubles (<i>r</i> = 0.867), adding 600 real mutants chosen by Batch EIG jumps accuracy to <b>0.899</b> (+0.032 vs +0.015 random; 2.56× higher theoretical information gain in bits) with zero hand-tuned heuristics. <b>b</b>, On Domainome 1.0 (29 human homeodomains; 6 completely unseen proteins held out), universal amino-acid physics (<i>r</i> = 0.743) beats both neural baselines, while the dashed line marks the lab measurement noise ceiling (<i>r</i> ≈ 0.815).",
        s_cap,
    ))

    story.append(Paragraph("Testing the Expanded Compression Principles: What Worked?", s_h2))
    story.append(Paragraph(
        "Following our repository audit (<font name='Courier'>GENERAL_LEARNING_PRINCIPLE.md</font>), we tested four formal upgrades to basic black-box whitening directly on real DMS data:",
        s_body,
    ))

    tbl_verdict = [
        ["Upgrade Tested", "Verdict", "What Happened on Real Data"],
        ["<b>Downward MDL pruning</b><br/>(Expand → Contract)", "<b>Major win</b>", "Cut 784 redundant weights, saved +4,572 bits, and pushed GRB2-SH3 physics past both CNN &amp; Transformer (<i>r</i> = 0.9143)."],
        ["<b>Adaptive noise (NLL)</b><br/>(Strictly proper scoring)", "<b>Clean win</b>", "Improved probabilistic accuracy by 0.033–0.055 bits/mutant on every model with exact 95.4% 2σ calibration."],
        ["<b>Batch EIG design</b><br/>(Laplace log-det + MI)", "<b>Strong win</b>", "2.18× random gain on real GRB2-SH3 doubles (+0.032 vs +0.015) with zero ad-hoc heuristics, while keeping AI gains intact."],
        ["<b>Noise-floor &amp; escalated AI</b><br/>(Adversary blind-spot test)", "<b>Sharp diagnostic</b>", "Exposed a 12.2% gap above measurement noise on unseen Domainome homeodomains—flagging a real cross-protein shift wall."],
    ]
    story.append(clean_table(tbl_verdict, [1.65 * inch, 1.00 * inch, 4.53 * inch], left_cols=(0, 1, 2)))

    # ================================================================ PAGE 4
    story.append(PageBreak())
    story.append(Paragraph("Open Boundaries & What Comes Next", s_h2))
    story.append(Paragraph(
        "Honest scientific tools should clearly mark where they stop working. Our experiments across synthetic, intra-domain, and cross-protein datasets highlight three clear lessons:",
        s_body,
    ))
    story.append(Paragraph("<b>• Two regimes, detected automatically:</b> Inside one domain with double mutants (GRB2-SH3), nonlinear folding thermodynamics is essential. Across naturally evolved single-mutant homologs (Domainome homeodomains), evolution has already compensated baseline stability—so universal additive amino-acid physics beats both neural networks.", s_bul))
    story.append(Paragraph("<b>• Why an empty AI isn't always the finish line:</b> On 6 unseen Domainome homeodomains, even an escalated AI conditioned on 3D burial and physics features found 0.0% extra signal above our additive model—yet replicate noise measurements prove 12.2% of real biological variance remains. Closing that cross-protein gap will likely require evolutionary sequence alignments (MSAs) or atomic 3D packing energies.", s_bul))
    story.append(Paragraph("<b>• Compression is discovery, not just tidying up:</b> Without a downward pruning step, one-way model expansion accumulates unnecessary complexity. Pairing expansion with pruning and prequential log-loss gave both shorter models and better predictions.", s_bul))

    story.append(Paragraph("Credit to Prior Science (Collegial Attribution)", s_h2))
    story.append(Paragraph(
        "We derived our biophysical models from equilibrium statistical mechanics before consulting published recipes, and every compression/design method rests on established theory. We collegially credit closely related foundational work:",
        s_body,
    ))
    story.append(Paragraph("<b>• Protein DMS &amp; thermodynamics:</b> Beltran et al. (Domainome 1.0, <i>Nature</i> 2025, Zenodo 14356805); Faure et al. (MoCHI / GRB2-SH3, <i>Nature</i> 2022); Tsuboyama et al. (Rocklin lab mega-scale folding, <i>Nature</i> 2023); Otwinowski et al. (<i>PNAS</i> 2018); Tareen et al. (MAVE-NN, 2022); Olson et al. (GB1, 2014); Marks et al. (2011) &amp; Hopf et al. (EVmutation, 2017).", s_bul))
    story.append(Paragraph("<b>• Compression, scoring &amp; experimental design:</b> Rissanen (1978, MDL); Dawid (1984, prequential coding); Gneiting &amp; Raftery (2007, proper scoring); Lindley (1956), Houlsby et al. (2011) &amp; Kirsch et al. (BatchBALD, 2019); Platt (1964, Strong Inference).", s_bul))

    story.append(Paragraph("Relevant User Prompts", s_h2))
    prompts = [
        "1. \"...build generative AI models, and biophysically based generative models in such a way that the AI model tries to: 1) detect errors made by or features lacking in the biophysical model, and then 2) agentically code and improve the biophysical model, and 3) advise which large-scale experiments would optimally improve both models...\"",
        "2. \"...distill from black box model to mechanistic model = whiten the black box and leave it empty (that is the mission here).\"",
        "3. \"...I would think best would be indepedent discovery, with collegial rule, so if it discovers something already known, cite it in the report...\"",
        "4. \"OK, can we now build some early stuff for the DMS on protein domains?\" / \"can you try a simple run using domainome dataset? or some other well structured dataset?\"",
        "5. \"look at the self-abstracting networks repo, is the principle listed under adversarial-self-abstractor the general learning principle, or does it need to be expanded to form a general optimally compressing learner / predictor\"",
        "6. \"can you read the new additions from the other thread and redo 1 more round, report again. here, comment also if it works, and how well if yes\"",
        "7. \"can you write the report in less dense prose, so that a general reader would understand the main points, and a specialist the new discoveries? add this to the repo instructions for reports, I like 3 or 4 page PDF with this structure, figures in Nature style. redo the pdf please\"",
    ]
    p_box = Table([[[Paragraph(p, s_prompt) for p in prompts]]], colWidths=[W_BODY])
    p_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(N_SILVER)),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(p_box)

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor(N_INK), spaceAfter=6))
    sig_tbl = Table(
        [[
            Paragraph(
                "<b>Signed:</b> Antigravity Agent (Google DeepMind) — <i>Adversarial Self-Abstractor</i><br/>"
                "<b>Repository / Branch:</b> <font name='Courier'>self-abstracting-networks</font> / <font name='Courier'>adversarial-self-abstractor</font><br/>"
                "<b>Date:</b> 2026-12-28   •   <b>Hardware:</b> NVIDIA GeForce RTX 3060 (PyTorch 2.8 + CUDA)",
                s_sig,
            ),
            Paragraph(
                "<b>Data Provenance (SHA-256 prefixes):</b><br/>"
                "GRB2-SH3: <font name='Courier'>0a60d0e1855ebe79</font> + 2VWF.pdb<br/>"
                "Domainome 1.0: <font name='Courier'>d51e28772201eb05</font> + 1ENH.pdb",
                s_sig,
            ),
        ]],
        colWidths=[4.32 * inch, 2.86 * inch],
    )
    sig_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(sig_tbl)

    doc.build(story)
    print(f"Built airy Nature-style 4-page PDF report: {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    base = Path("/home/agy/.gemini/antigravity-cli/scratch/self-abstracting-networks/adversarial_self_abstractor")
    data_dir = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data")
    fig_dir = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_report_figs")
    out_pdf = base / "protein_dms/Protein_DMS_Self_Abstraction_Report.pdf"
    build_pdf(out_pdf, base / "runs", data_dir / "2VWF.pdb", fig_dir)
