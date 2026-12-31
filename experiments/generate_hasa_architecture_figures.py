#!/usr/bin/env python3
"""Generate 4 crisp 300-DPI Nature-style figures for the 5-page generalized
H-ASA v0.5.1 Architecture Review PDF (spanning DNA, proteins, text, music,
images, physics/astronomy/quantum, and games).

Outputs in figures/hasa_architecture_v051/:
  - fig1_architecture_overview.png       (Page 1: 4-Tier H-ASA Loop + Core Stack)
  - fig2_theory_and_crossdomain.png      (Page 2: 129 Lean Proofs + Cross-Domain OOD Wins)
  - fig3_modality_map_and_integrity.png  (Page 3: 7-Modality Adapter Map + MegaScale Ablation)
  - fig4_director_and_acquisition.png    (Page 4: Recursive Director + Blinded Acquisition)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "figures" / "hasa_architecture_v051"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Nature / Okabe-Ito architectural palette
C_TEAL = "#0E7C7B"
C_TEAL_LIGHT = "#E6F4F4"
C_NAVY = "#1B365D"
C_NAVY_LIGHT = "#EBF0F7"
C_AMBER = "#D97706"
C_AMBER_LIGHT = "#FEF3E2"
C_CORAL = "#C84B31"
C_CORAL_LIGHT = "#FCECE8"
C_PURPLE = "#6D4C9E"
C_PURPLE_LIGHT = "#F2EDF8"
C_SLATE = "#334155"
C_MUTED = "#64748B"
C_GRID = "#E2E8F0"
C_BG = "#F8FAFC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.edgecolor": C_SLATE,
    "axes.linewidth": 0.8,
    "axes.labelcolor": C_SLATE,
    "xtick.color": C_SLATE,
    "ytick.color": C_SLATE,
    "text.color": "#1E293B",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _box(ax, x, y, w, h, title, subtitle="", fc="white", ec=C_SLATE, lw=1.1,
         title_color="#0F172A", sub_color=C_SLATE, title_size=7.0, sub_size=5.8,
         rounding=0.018, z=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.006,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=z + 1)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, zorder=z + 1, linespacing=1.18)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=z + 1)


def _arrow(ax, x1, y1, x2, y2, color=C_SLATE, lw=1.1, ls="-", rad=0.0, z=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.2,head_width=2.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=z
    )
    ax.add_patch(arr)


def make_fig1() -> Path:
    """Figure 1: (a) External 4-Tier H-ASA Loop; (b) Core Representation & Direction Stack."""
    fig = plt.figure(figsize=(7.1, 3.25), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.26, 1.0], wspace=0.06,
                          left=0.012, right=0.988, top=0.91, bottom=0.025)

    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    ax.text(0.0, 1.02, "a", fontsize=11, fontweight="bold", color="#0F172A", ha="left", va="bottom")
    ax.text(0.045, 1.02, "External 4-Tier H-ASA Loop (Auftragstaktik)",
            fontsize=8.4, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    cx = 0.445
    _box(ax, 0.02, 0.785, 0.85, 0.19,
         "TIER 0 · Immutable Gatekeeper & Untouched Vaults",
         "val_confirm + locked test · Telescoping Kraft MDL · Overfit/Symmetry Veto\n"
         "GIGO Defaults: +2b EKI resistance · Zero-EKI Shadow · Active Doubt",
         fc=C_NAVY_LIGHT, ec=C_NAVY, lw=1.35, title_color=C_NAVY,
         title_size=6.85, sub_size=5.65)

    _box(ax, 0.045, 0.56, 0.80, 0.145,
         "TIER 1 · StrategicMetaAuditor / SelfAbstractingDirector",
         "Reads residual critic r_BB, overfit flags & 2D MaturityPolicy\n"
         "Learns compact symbolic routing rules across episodes",
         fc=C_TEAL_LIGHT, ec=C_TEAL, lw=1.2, title_color=C_TEAL,
         title_size=6.55, sub_size=5.65)

    t2_bg = FancyBboxPatch(
        (0.015, 0.238), 0.86, 0.245,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        facecolor=C_BG, edgecolor="#CBD5E1", linewidth=1.0, linestyle="--", zorder=1
    )
    ax.add_patch(t2_bg)
    ax.text(0.032, 0.460, "TIER 2 · Autonomous Specialists (blind to val_confirm & test)",
            fontsize=5.85, fontweight="bold", color=C_MUTED, ha="left", va="center", zorder=2)

    w = 0.198
    gap = 0.014
    x0 = 0.027
    specs = [
        ("2A · Crystal", "Autoseed / SAN\n+ StatePot", C_TEAL_LIGHT, C_TEAL),
        ("2B · Par. EKI", "F31 Prune +\nLTV Sigma", C_AMBER_LIGHT, C_AMBER),
        ("2C · Symm.", "Formulation &\nDecoy Audit", C_PURPLE_LIGHT, C_PURPLE),
        ("2D · Vision.", "Visionary Vector\n& Warp Escape", C_CORAL_LIGHT, C_CORAL),
    ]
    for i, (t, s, fc, ec) in enumerate(specs):
        bx = x0 + i * (w + gap)
        _box(ax, bx, 0.258, w, 0.175, t, s, fc=fc, ec=ec, lw=1.0,
             title_color=ec, title_size=6.15, sub_size=5.35, rounding=0.014)

    _arrow(ax, cx, 0.560, cx, 0.490, color=C_SLATE, lw=1.25)
    ax.text(cx + 0.015, 0.525, "dispatch + budget", fontsize=5.55, color=C_SLATE, va="center")
    _arrow(ax, cx, 0.236, cx, 0.176, color=C_SLATE, lw=1.25)
    ax.text(cx + 0.015, 0.206, "orthogonal pillars", fontsize=5.55, color=C_SLATE, va="center")

    _box(ax, 0.035, 0.018, 0.82, 0.152,
         "TIER 3 · Crystal ↔ Fluid Consolidator (Pareto + Red Plenty)",
         "Convex · James–Stein Damped · JointRidge · Kantorovich Group-Robust\n"
         "Zero-intercept symmetry preservation + LTV uncertainty propagation",
         fc=C_AMBER_LIGHT, ec=C_AMBER, lw=1.2, title_color="#9A4E04",
         title_size=6.45, sub_size=5.55)

    _arrow(ax, cx, 0.785, cx, 0.710, color=C_NAVY, lw=1.25)
    ax.text(cx + 0.015, 0.748, "MissionSpec + diagnostics", fontsize=5.6, color=C_NAVY, va="center")

    rx = 0.922
    ax.plot([0.858, rx], [0.094, 0.094], color=C_CORAL, lw=1.45, zorder=4)
    ax.plot([rx, rx], [0.094, 0.880], color=C_CORAL, lw=1.45, zorder=4)
    _arrow(ax, rx, 0.880, 0.875, 0.880, color=C_CORAL, lw=1.45)
    ax.text(0.968, 0.485, "Every candidate gated by Tier 0",
            fontsize=5.8, fontweight="bold", color=C_CORAL, ha="center", va="center", rotation=90)

    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.text(0.0, 1.02, "b", fontsize=11, fontweight="bold", color="#0F172A", ha="left", va="bottom")
    ax2.text(0.055, 1.02, "Domain-Agnostic Modeling & Direction Stack",
             fontsize=8.2, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    layers = [
        (0.765, 0.205, "1. Layer-1 First-Principles Duality",
         "Autoseed / Layer-Cake Crystal +\nspectral/continuous Fluid smoothers",
         C_TEAL_LIGHT, C_TEAL),
        (0.520, 0.205, "2. Exact Symmetry & State Potentials",
         "y(A→B) = E(c, B) − E(c, A)  |  SE(d) / D₄\nExact 0.000 self-bias, antisym & cycles",
         C_NAVY_LIGHT, C_NAVY),
        (0.275, 0.205, "3. Residual Nuisance & Confounders",
         "y = f_univ(x) + g_nuis(a) [dropped at test]\nHypersphere shell + R²≤0.75 theft guard",
         C_PURPLE_LIGHT, C_PURPLE),
        (0.020, 0.215, "4. Oblique Experimental Direction Head",
         "Goal-oriented EIG + cross-fitted null cal.\nWeitzman Pandora's Box horizon probes",
         C_AMBER_LIGHT, C_AMBER),
    ]
    for y, h, title, sub, fc, ec in layers:
        _box(ax2, 0.02, y, 0.96, h, title, sub, fc=fc, ec=ec, lw=1.15,
             title_color=ec, title_size=6.85, sub_size=5.8, rounding=0.018)

    for y_top, y_bot in [(0.765, 0.728), (0.520, 0.483), (0.275, 0.238)]:
        _arrow(ax2, 0.50, y_top, 0.50, y_bot, color=C_SLATE, lw=1.1)

    out = OUT_DIR / "fig1_architecture_overview.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig2() -> Path:
    """Figure 2: (a) Complete Lean 4 Proof Suite (129 theorems);
    (b) Cross-Domain OOD Error Reduction vs. Black-Box MLP."""
    fig = plt.figure(figsize=(7.1, 2.82), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[0.96, 1.15], wspace=0.66,
                          left=0.195, right=0.985, top=0.84, bottom=0.18)

    # ---- Panel a: 129 Lean 4 Proofs ----
    ax = fig.add_subplot(gs[0])
    suites = [
        ("RedPlenty / KN", 11, "Shadow/IAD", C_PURPLE),
        ("Autoseed Graph", 31, "Huddinge/shld.", C_AMBER),
        ("Horizon / Layer1", 17, "Weitz./SE(2)", C_TEAL),
        ("ParallelEKI / Dir.", 25, "F31 & V-law", C_TEAL),
        ("Core ASA/Meta/Gen", 45, "Kraft/resid.", C_NAVY),
    ]
    labels = [s[0] for s in suites]
    counts = [s[1] for s in suites]
    notes = [s[2] for s in suites]
    cols = [s[3] for s in suites]

    y = np.arange(len(suites))
    ax.barh(y, counts, height=0.58, color=cols, alpha=0.92, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.7)
    ax.set_xlim(0, 86)
    ax.set_xlabel("Verified Lean 4 theorems (129 total, 0 sorry)", fontsize=6.9)
    ax.grid(axis="x", color=C_GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for yi, c, note in zip(y, counts, notes):
        ax.text(c + 1.4, yi, f"{c} ({note})", va="center", ha="left", fontsize=6.05, color="#1E293B")

    ax.text(-0.56, 1.09, "a", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#0F172A", ha="left", va="bottom")
    ax.text(-0.46, 1.09, "Formal Lean 4 Proof Suite (129 Thms)", transform=ax.transAxes,
            fontsize=7.9, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    # ---- Panel b: Cross-Domain OOD Accuracy Advantage vs. Matched Black-Box MLP ----
    # Exact % RMSE / error reduction of SAN / H-ASA over black-box MLP on strictly OOD / unseen test splits:
    # - Exoplanets -> Solar System (8 unseen planets): 0.0070 vs 0.0745 dex => -90.6% error (10.7x)
    # - NASA Exoplanet T_eq (OOD ultra-hot stars, log-link): 0.164 vs 0.269 => -39.0%
    # - Real Chess KRK (OOD unseen file d, Crystal+Fluid): 1.875 vs 2.531 => -25.9%
    # - Real SDSS DR17 Photo-z (OOD faint galaxies): 0.0529 vs 0.0691 => -23.4%
    # - 5x5 Go Liberties (H-ASA D4 symmetry vs MLP): 0.446 vs 0.577 => -22.7%
    # - MegaScale Proteins (H-ASA StatePot vs Flat MLP): 0.493 vs 0.503 => -2.0% (and 0.000 vs 0.809 antisym)
    ax2 = fig.add_subplot(gs[1])
    tasks = [
        ("Solar System 1/r² (OOD)", 90.6, C_TEAL, "−90.6% (10.7×)"),
        ("Exoplanet T_eq (OOD hot)", 39.0, C_TEAL, "−39.0% (3.7 laws)"),
        ("Chess KRK File-d (OOD)", 25.9, C_NAVY, "−25.9% (Crys.+Flu.)"),
        ("SDSS Photo-z (OOD faint)", 23.4, C_TEAL, "−23.4% (3 laws)"),
        ("5×5 Go Liberties (D₄)", 22.7, C_PURPLE, "−22.7% (14 laws)"),
        ("MegaScale ΔΔG (test0)", 2.0, C_AMBER, "−2.0% (0.000 sym)"),
    ]
    y2 = np.arange(len(tasks))[::-1]
    vals = [t[1] for t in tasks]
    c2 = [t[2] for t in tasks]
    lbls = [t[0] for t in tasks]
    ann = [t[3] for t in tasks]

    ax2.barh(y2, vals, height=0.58, color=c2, alpha=0.92, zorder=3)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(lbls, fontsize=6.6)
    ax2.set_xlim(0, 152)
    ax2.set_xlabel("Error reduction vs. black-box MLP (%)", fontsize=6.9)
    ax2.grid(axis="x", color=C_GRID, lw=0.7, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for yi, v, txt in zip(y2, vals, ann):
        ax2.text(v + 2.0, yi, txt, va="center", ha="left", fontsize=5.95,
                 fontweight="bold" if v > 80 or "sym" in txt else "normal", color="#1E293B")

    ax2.text(0.985, 0.05, "Cross-domain null FWER:\n0 / 42 false discoveries",
             transform=ax2.transAxes, fontsize=5.8, fontweight="bold", color=C_NAVY,
             ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.25", fc=C_TEAL_LIGHT, ec=C_TEAL, lw=0.75))

    ax2.text(-0.46, 1.09, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold",
             color="#0F172A", ha="left", va="bottom")
    ax2.text(-0.37, 1.09, "Cross-Domain OOD Gains vs. MLPs", transform=ax2.transAxes,
             fontsize=7.9, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    out = OUT_DIR / "fig2_theory_and_crossdomain.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig3() -> Path:
    """Figure 3: (a) Seven-Modality Domain Adapter Architecture (DNA -> Physics/Arts);
    (b) MegaScale Protein Ablation (showing every H-ASA layer contributing)."""
    fig = plt.figure(figsize=(7.1, 2.90), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.0], wspace=0.34,
                          left=0.015, right=0.985, top=0.86, bottom=0.17)

    # ---- Panel a: Single Shared Core -> 7 Scientific & Creative Modalities ----
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.0, 1.06, "a", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#0F172A", ha="left", va="bottom")
    ax.text(0.06, 1.06, "One Shared Core Across 7 Modalities", transform=ax.transAxes,
            fontsize=8.0, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    # Left vertical core pillar (explicit crisp top title + body so zero horizontal overflow)
    core_patch = FancyBboxPatch(
        (0.015, 0.06), 0.34, 0.88,
        boxstyle="round,pad=0.006,rounding_size=0.02",
        facecolor=C_NAVY_LIGHT, edgecolor=C_NAVY, linewidth=1.3, zorder=3
    )
    ax.add_patch(core_patch)
    ax.text(0.185, 0.84, "Shared SAN /\nH-ASA Core", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=C_NAVY, zorder=4, linespacing=1.18)
    ax.plot([0.055, 0.315], [0.755, 0.755], color="#CBD5E1", lw=0.8, zorder=4)
    ax.text(0.185, 0.425,
            "Tier 0 Kraft + GIGO\nTier 1 Director\nTier 2A Autoseed / SAN\nTier 2B Parallel EKI\n"
            "Tier 2C/2D Sym & Vision\nTier 3 Kantorovich\n+ Oblique Direction\n\n(0 domain hardcoding)",
            ha="center", va="center", fontsize=5.35, color=C_SLATE, zorder=4, linespacing=1.32)

    domains = [
        ("1. DNA Seq (Origin)", "TF motifs, spacing/ori, PWMs", C_TEAL_LIGHT, C_TEAL),
        ("2. Proteins", "ΔΔG StatePot, LTV, Domainome", C_TEAL_LIGHT, C_TEAL),
        ("3. Text & Prose", "RAID syntax, Austen→Hemingway", C_PURPLE_LIGHT, C_PURPLE),
        ("4. Music", "Quartets, guitar, motif_copy", C_PURPLE_LIGHT, C_PURPLE),
        ("5. Images & Art", "Omniglot, SE(2) Anti-Cat/Vermeer", C_AMBER_LIGHT, C_AMBER),
        ("6. Physics / Astro", "Kepler 1/r², SPARC, SDSS, Ising", C_NAVY_LIGHT, C_NAVY),
        ("7. Games / Graphs", "Chess KRK, 5×5 Go, connectomes", C_CORAL_LIGHT, C_CORAL),
    ]
    n = len(domains)
    y_top = 0.87
    step = 0.128
    bh = 0.108
    for i, (t, s, fc, ec) in enumerate(domains):
        yb = y_top - i * step
        _box(ax, 0.44, yb, 0.545, bh, t, s, fc=fc, ec=ec, lw=0.9,
             title_color=ec, title_size=5.85, sub_size=5.0, rounding=0.014)
        _arrow(ax, 0.36, yb + bh / 2, 0.435, yb + bh / 2, color=ec, lw=0.95)

    # ---- Panel b: Deep-Dive MegaScale Protein Ablation (51 unseen proteins) ----
    ax2 = fig.add_subplot(gs[1])
    arms = [
        ("Zero-Shot ESM-2", 0.628, C_MUTED, "0.628"),
        ("Cold Crystal ASA", 0.622, "#94A3B8", "0.622"),
        ("Warm Crystal ASA", 0.528, "#60A5FA", "0.528"),
        ("Crystal StatePot", 0.527, "#3B82F6", "0.527 (0 sym)"),
        ("Flat MLP (asym.)", 0.503, C_CORAL, "0.503 (0.81 anti)"),
        ("ParallelEKI (LTV)", 0.496, C_AMBER, "0.496"),
        ("H-ASA Full (v0.5)", 0.493, C_TEAL, "0.493 (0 sym)"),
    ]
    y2 = np.arange(len(arms))[::-1]
    vals = [a[1] for a in arms]
    cols = [a[2] for a in arms]
    lbls = [a[0] for a in arms]
    annots = [a[3] for a in arms]

    ax2.barh(y2, vals, height=0.60, color=cols, alpha=0.92, zorder=3)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(lbls, fontsize=6.6)
    ax2.set_xlim(0.42, 0.82)
    ax2.set_xlabel("Per-protein MAE (kcal/mol, lower = better)", fontsize=6.8)
    ax2.grid(axis="x", color=C_GRID, lw=0.7, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for yi, v, txt in zip(y2, vals, annots):
        fw = "bold" if "0.493" in txt else "normal"
        tc = C_TEAL if "0.493" in txt else ("#991B1B" if "anti" in txt else "#1E293B")
        ax2.text(v + 0.004, yi, txt, va="center", ha="left", fontsize=5.9, fontweight=fw, color=tc)

    ax2.text(0.985, 0.05, "LTV NLL: 18.1→1.34b\nDomainome ρ: .36→.49",
             transform=ax2.transAxes, fontsize=5.55, fontweight="bold", color=C_NAVY,
             ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.22", fc=C_TEAL_LIGHT, ec=C_TEAL, lw=0.75))

    ax2.text(-0.42, 1.07, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold",
             color="#0F172A", ha="left", va="bottom")
    ax2.text(-0.33, 1.07, "Protein Deep Dive (MegaScale test0)", transform=ax2.transAxes,
             fontsize=7.9, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    out = OUT_DIR / "fig3_modality_map_and_integrity.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig4() -> Path:
    """Figure 4: (a) 2x2 Recursive Director & Bad-Hint Resilience; (b) Blinded Acquisition."""
    fig = plt.figure(figsize=(7.1, 2.85), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.15], wspace=0.30,
                          left=0.20, right=0.985, top=0.80, bottom=0.18)

    ax = fig.add_subplot(gs[0])
    arms = [
        ("Flat + Bad Hint", 1.189, C_CORAL),
        ("Flat Neutral", 1.036, "#94A3B8"),
        ("Fixed Heuristic", 0.957, C_MUTED),
        ("H-ASA + Bad Hint", 0.615, C_AMBER),
        ("Flat + Good Hint", 0.595, "#60A5FA"),
        ("H-ASA Neutral", 0.593, C_TEAL),
    ]
    y = np.arange(len(arms))[::-1]
    vals = [a[1] for a in arms]
    cols = [a[2] for a in arms]
    lbls = [a[0] for a in arms]

    ax.barh(y, vals, height=0.58, color=cols, alpha=0.92, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=7.0)
    ax.set_xlim(0.0, 1.56)
    ax.set_xlabel("Mean test MAE (120 unseen tasks, lower = better)", fontsize=6.9)
    ax.grid(axis="x", color=C_GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for yi, v, lbl in zip(y, vals, lbls):
        fw = "bold" if "H-ASA" in lbl else "normal"
        extra = " (34b rules)" if lbl == "H-ASA Neutral" else (" (resilient)" if lbl == "H-ASA + Bad Hint" else "")
        ax.text(v + 0.025, yi, f"{v:.3f}{extra}", va="center", ha="left", fontsize=6.3, fontweight=fw,
                color=C_TEAL if lbl == "H-ASA Neutral" else "#1E293B")

    ax.text(-0.50, 1.14, "a", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#0F172A", ha="left", va="bottom")
    ax.text(-0.40, 1.14, "Recursive Director vs. Bad Advice", transform=ax.transAxes,
            fontsize=8.0, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    ax2 = fig.add_subplot(gs[1])
    scenarios = ["Contrast\nSensors", "Enabling\nPairs (C+Z)", "Real Wine\nChemistry", "Narrow-Wins\nRegime"]
    oracle = [90.4, 97.3, 78.5, 96.8]
    adaptive = [75.0, 88.0, 55.9, 96.8]
    naive_raw = [-159.7, -252.3, -561.6, 6.0]
    naive_plot = [max(v, -38.0) for v in naive_raw]

    x = np.arange(len(scenarios))
    bw = 0.25
    ax2.axhline(0, color=C_SLATE, lw=0.9, zorder=2)
    ax2.bar(x - bw, oracle, width=bw, color=C_NAVY, alpha=0.88, label="Oracle Exact", zorder=3)
    ax2.bar(x, adaptive, width=bw, color=C_TEAL, alpha=0.95, label="H-ASA Adaptive", zorder=3)
    ax2.bar(x + bw, naive_plot, width=bw, color=C_CORAL, alpha=0.85, label="Naive Greedy (clipped)", zorder=3)

    for xi, val in zip(x, adaptive):
        ax2.text(xi, val + 3.2, f"+{val:.0f}%", ha="center", va="bottom",
                 fontsize=6.2, fontweight="bold", color=C_TEAL)
    for xi, raw, pl in zip(x, naive_raw, naive_plot):
        if raw < 0:
            ax2.text(xi + bw, pl - 3.0, f"{raw:.0f}%", ha="center", va="top",
                     fontsize=5.8, color="#991B1B", fontweight="bold")
        else:
            ax2.text(xi + bw, pl + 3.0, f"+{raw:.0f}%", ha="center", va="bottom",
                     fontsize=5.8, color="#991B1B")

    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, fontsize=6.7)
    ax2.set_ylim(-58, 118)
    ax2.set_ylabel("Realized test MSE drop (%)", fontsize=7.1)
    ax2.grid(axis="y", color=C_GRID, lw=0.7, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 0.995), frameon=False,
               fontsize=6.1, ncol=3, handlelength=1.1, columnspacing=0.9)

    ax2.text(-0.22, 1.14, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold",
             color="#0F172A", ha="left", va="bottom")
    ax2.text(-0.13, 1.14, "Blinded Acquisition (0% Cat. Error)", transform=ax2.transAxes,
             fontsize=8.0, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    out = OUT_DIR / "fig4_director_and_acquisition.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for fn in (make_fig1, make_fig2, make_fig3, make_fig4):
        print("Wrote:", fn())
