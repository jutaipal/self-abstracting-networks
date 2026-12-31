#!/usr/bin/env python3
"""Generate 4 restrained, scholarly 300-DPI figures for the revised 5-page
H-ASA Architecture Review PDF (for scientists encountering the project for the first time).

Outputs in figures/hasa_architecture_v051/:
  - fig1_architecture_overview.png
  - fig2_theory_and_crossdomain.png
  - fig3_modality_map_and_integrity.png
  - fig4_director_and_acquisition.png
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

C_TEAL = "#0E7C7B"
C_TEAL_LIGHT = "#E6F4F4"
C_NAVY = "#1B365D"
C_NAVY_LIGHT = "#EBF0F7"
C_AMBER = "#B45309"
C_AMBER_LIGHT = "#FEF3E2"
C_CORAL = "#B91C1C"
C_CORAL_LIGHT = "#FCECE8"
C_PURPLE = "#5B4B8A"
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


def _box(ax, x, y, w, h, title, subtitle="", fc="white", ec=C_SLATE, lw=1.05,
         title_color="#0F172A", sub_color=C_SLATE, title_size=6.8, sub_size=5.7,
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
    """Figure 1: (a) External 4-Tier Control Loop; (b) Tracing One Running Example (Protein ΔΔG)."""
    fig = plt.figure(figsize=(7.1, 3.10), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.24, 1.0], wspace=0.06,
                          left=0.012, right=0.988, top=0.90, bottom=0.025)

    # ---- Panel a: Plain-English 4-Tier External Architecture ----
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    ax.text(0.0, 1.02, "a", fontsize=11, fontweight="bold", color="#0F172A", ha="left", va="bottom")
    ax.text(0.045, 1.02, "External Four-Tier Control Loop",
            fontsize=8.3, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    cx = 0.445
    _box(ax, 0.02, 0.785, 0.85, 0.19,
         "Tier 0 · Independent Confirmation Gate",
         "Held-out confirmation split · description-length accounting · symmetry check\n"
         "Prior skepticism penalty · prior-free baseline shadow · subgroup veto",
         fc=C_NAVY_LIGHT, ec=C_NAVY, lw=1.3, title_color=C_NAVY,
         title_size=6.75, sub_size=5.55)

    _box(ax, 0.045, 0.56, 0.80, 0.145,
         "Tier 1 · Diagnostic Director",
         "Distinguishes wrong relationships, missing information & bad representation\n"
         "Routes bounded compute; can learn routing rules across past tasks",
         fc=C_TEAL_LIGHT, ec=C_TEAL, lw=1.15, title_color=C_TEAL,
         title_size=6.6, sub_size=5.55)

    t2_bg = FancyBboxPatch(
        (0.015, 0.238), 0.86, 0.245,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        facecolor=C_BG, edgecolor="#CBD5E1", linewidth=1.0, linestyle="--", zorder=1
    )
    ax.add_patch(t2_bg)
    ax.text(0.032, 0.460, "Tier 2 · Autonomous Specialists (blind to confirmation and test splits)",
            fontsize=5.75, fontweight="bold", color=C_MUTED, ha="left", va="center", zorder=2)

    w = 0.198
    gap = 0.014
    x0 = 0.027
    specs = [
        ("2A · Crystal", "First-principles\nlaws & potentials", C_TEAL_LIGHT, C_TEAL),
        ("2B · External", "Pretrained models\n& uncertainty", C_AMBER_LIGHT, C_AMBER),
        ("2C · Symmetry", "Invariance &\ndecoy checks", C_PURPLE_LIGHT, C_PURPLE),
        ("2D · Escape", "Barrier-crossing\nsearch", C_CORAL_LIGHT, C_CORAL),
    ]
    for i, (t, s, fc, ec) in enumerate(specs):
        bx = x0 + i * (w + gap)
        _box(ax, bx, 0.258, w, 0.175, t, s, fc=fc, ec=ec, lw=0.95,
             title_color=ec, title_size=6.1, sub_size=5.3, rounding=0.014)

    _arrow(ax, cx, 0.560, cx, 0.490, color=C_SLATE, lw=1.2)
    ax.text(cx + 0.015, 0.525, "task & budget", fontsize=5.5, color=C_SLATE, va="center")
    _arrow(ax, cx, 0.236, cx, 0.176, color=C_SLATE, lw=1.2)
    ax.text(cx + 0.015, 0.206, "candidate models", fontsize=5.5, color=C_SLATE, va="center")

    _box(ax, 0.035, 0.018, 0.82, 0.152,
         "Tier 3 · Crystal and Fluid Consolidation",
         "Shrinkage-damped blending · group-robust mixing (Red Plenty)\n"
         "Preserves exact symmetries and propagates total variance",
         fc=C_AMBER_LIGHT, ec=C_AMBER, lw=1.15, title_color=C_AMBER,
         title_size=6.45, sub_size=5.55)

    _arrow(ax, cx, 0.785, cx, 0.710, color=C_NAVY, lw=1.2)
    ax.text(cx + 0.015, 0.748, "objective & residuals", fontsize=5.55, color=C_NAVY, va="center")

    rx = 0.922
    ax.plot([0.858, rx], [0.094, 0.094], color=C_CORAL, lw=1.4, zorder=4)
    ax.plot([rx, rx], [0.094, 0.880], color=C_CORAL, lw=1.4, zorder=4)
    _arrow(ax, rx, 0.880, 0.875, 0.880, color=C_CORAL, lw=1.4)
    ax.text(0.968, 0.485, "All candidates gated by Tier 0",
            fontsize=5.75, fontweight="bold", color=C_CORAL, ha="center", va="center", rotation=90)

    # ---- Panel b: Running Example — Diagnosing Three Failure Modes on Protein ΔΔG ----
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.text(0.0, 1.02, "b", fontsize=11, fontweight="bold", color="#0F172A", ha="left", va="bottom")
    ax2.text(0.055, 1.02, "Running Example: Protein Stability (ΔΔG)",
             fontsize=8.2, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    steps = [
        (0.765, 0.205, "1. Wrong relationships (broken symmetry)",
         "Flat regressors break ΔΔG(A→B) = −ΔΔG(B→A)\nResponse: state potential E(B) − E(A) (0.000 error)",
         C_NAVY_LIGHT, C_NAVY),
        (0.520, 0.205, "2. Missing information (representation wall)",
         "Local physical terms stall at 0.528 kcal/mol MAE\nResponse: blend orthogonal evolutionary priors (0.493)",
         C_TEAL_LIGHT, C_TEAL),
        (0.275, 0.205, "3. Assay confounding (transfer failure)",
         "Proteolysis artifacts hurt Domainome transfer (ρ 0.36)\nResponse: train-only nuisance head dropped at test (0.49)",
         C_PURPLE_LIGHT, C_PURPLE),
        (0.020, 0.215, "4. Remaining ceiling (next experiment)",
         "Residuals diagnose missing 3D inverse-folding cues\nResponse: rank next datasets or measurements obliquely",
         C_AMBER_LIGHT, C_AMBER),
    ]
    for y, h, title, sub, fc, ec in steps:
        _box(ax2, 0.02, y, 0.96, h, title, sub, fc=fc, ec=ec, lw=1.1,
             title_color=ec, title_size=6.55, sub_size=5.65, rounding=0.018)

    for y_top, y_bot in [(0.765, 0.728), (0.520, 0.483), (0.275, 0.238)]:
        _arrow(ax2, 0.50, y_top, 0.50, y_bot, color=C_SLATE, lw=1.05)

    out = OUT_DIR / "fig1_architecture_overview.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig2() -> Path:
    """Figure 2: (a) Cross-Domain Comparison vs. Black-Box MLP (including Go short-chain gain AND long-chain failure!);
    (b) Running Example Ablation on Locked MegaScale test0 (51 unseen proteins)."""
    fig = plt.figure(figsize=(7.1, 2.85), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.56,
                          left=0.23, right=0.985, top=0.84, bottom=0.18)

    # ---- Panel a: Cross-Domain RMSE Change vs. MLP (Positive = lower error; Negative = worse than MLP!) ----
    ax = fig.add_subplot(gs[0])
    # Exact verified numbers:
    # Solar System 1/r^2 OOD: 0.0070 vs 0.0745 => +90.6% reduction
    # Exoplanet T_eq OOD hot: 0.164 vs 0.269 => +39.0% reduction
    # Chess KRK File-d OOD (Crystal+Fluid): 1.875 vs 2.531 => +25.9%
    # SDSS Photo-z OOD faint: 0.0529 vs 0.0691 => +23.4%
    # Go 5x5 short chains (ID): 0.446 vs 0.577 => +22.7%
    # MegaScale ΔΔG (test0): 0.493 vs 0.503 => +2.0% (0.000 vs 0.809 antisym)
    # Go 5x5 long chains (OOD): 2.269 vs 1.799 => -26.1% (WORSE than MLP!)
    tasks = [
        ("Solar System 1/r² (OOD)", 90.6, C_TEAL, "−90.6% (10.7×)"),
        ("Exoplanet T_eq (OOD)", 39.0, C_TEAL, "−39.0%"),
        ("Chess KRK file d (OOD)", 25.9, C_NAVY, "−25.9%"),
        ("SDSS photo-z (OOD)", 23.4, C_TEAL, "−23.4%"),
        ("Go 5×5 short chains (ID)", 22.7, C_PURPLE, "−22.7%"),
        ("MegaScale ΔΔG (test0)", 2.0, C_AMBER, "−2.0% (0 sym)"),
        ("Go 5×5 long chains (OOD)", -26.1, C_CORAL, "+26.1% worse"),
    ]
    y = np.arange(len(tasks))[::-1]
    vals = [t[1] for t in tasks]
    cols = [t[2] for t in tasks]
    lbls = [t[0] for t in tasks]
    ann = [t[3] for t in tasks]

    ax.axvline(0, color=C_SLATE, lw=0.9, zorder=2)
    ax.barh(y, vals, height=0.58, color=cols, alpha=0.92, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=6.55)
    ax.set_xlim(-42, 145)
    ax.set_xlabel("RMSE reduction vs. MLP (% ; negative = worse)", fontsize=6.6)
    ax.grid(axis="x", color=C_GRID, lw=0.65, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for yi, v, txt in zip(y, vals, ann):
        if v >= 0:
            ax.text(v + 2.5, yi, txt, va="center", ha="left", fontsize=5.85,
                    fontweight="bold" if v > 80 else "normal", color="#1E293B")
        else:
            ax.text(3.0, yi, txt, va="center", ha="left", fontsize=5.85,
                    fontweight="bold", color=C_CORAL)

    ax.text(-0.56, 1.09, "a", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#0F172A", ha="left", va="bottom")
    ax.text(-0.46, 1.09, "Cross-Domain Comparison vs. Black-Box MLPs", transform=ax.transAxes,
            fontsize=7.8, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    # ---- Panel b: Running Example Ablation (MegaScale test0, 51 unseen proteins) ----
    ax2 = fig.add_subplot(gs[1])
    arms = [
        ("Zero-shot ESM-2", 0.628, C_MUTED, "0.628"),
        ("Cold Crystal", 0.622, "#94A3B8", "0.622"),
        ("Warm Crystal", 0.528, "#60A5FA", "0.528"),
        ("Crystal state pot.", 0.527, "#3B82F6", "0.527 (0 sym)"),
        ("Flat MLP (asym.)", 0.503, C_CORAL, "0.503 (0.81 anti)"),
        ("External blend", 0.496, C_AMBER, "0.496"),
        ("Full H-ASA", 0.493, C_TEAL, "0.493 (0 sym)"),
    ]
    y2 = np.arange(len(arms))[::-1]
    v2 = [a[1] for a in arms]
    c2 = [a[2] for a in arms]
    l2 = [a[0] for a in arms]
    a2 = [a[3] for a in arms]

    ax2.barh(y2, v2, height=0.58, color=c2, alpha=0.92, zorder=3)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(l2, fontsize=6.55)
    ax2.set_xlim(0.42, 0.91)
    ax2.set_xlabel("Per-protein MAE (kcal/mol, lower is better)", fontsize=6.6)
    ax2.grid(axis="x", color=C_GRID, lw=0.65, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for yi, v, txt in zip(y2, v2, a2):
        fw = "bold" if "0.493" in txt else "normal"
        tc = C_TEAL if "0.493" in txt else (C_CORAL if "anti" in txt else "#1E293B")
        ax2.text(v + 0.004, yi, txt, va="center", ha="left", fontsize=5.7, fontweight=fw, color=tc)

    ax2.text(0.985, 0.05, "LTV NLL: 18.1→1.34b\nDomainome ρ: .36→.49",
             transform=ax2.transAxes, fontsize=5.35, fontweight="bold", color=C_NAVY,
             ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.20", fc=C_TEAL_LIGHT, ec=C_TEAL, lw=0.75))

    ax2.text(-0.46, 1.09, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold",
             color="#0F172A", ha="left", va="bottom")
    ax2.text(-0.36, 1.09, "Running Example: MegaScale test0", transform=ax2.transAxes,
             fontsize=7.8, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    out = OUT_DIR / "fig2_theory_and_crossdomain.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig3() -> Path:
    """Figure 3: (a) Shared Core Across 7 Scientific & Creative Modalities;
    (b) Observed Null-Control Behavior & Compactness."""
    fig = plt.figure(figsize=(7.1, 2.75), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 0.96], wspace=0.44,
                          left=0.015, right=0.985, top=0.82, bottom=0.17)

    # ---- Panel a: Single Shared Core -> 7 Modalities ----
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    ax.text(0.0, 1.10, "a", transform=ax.transAxes, fontsize=11, fontweight="bold", color="#0F172A", ha="left", va="bottom")
    ax.text(0.06, 1.10, "One Shared Core Across Seven Modalities", transform=ax.transAxes,
            fontsize=7.8, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    core_patch = FancyBboxPatch(
        (0.015, 0.05), 0.34, 0.90,
        boxstyle="round,pad=0.006,rounding_size=0.02",
        facecolor=C_NAVY_LIGHT, edgecolor=C_NAVY, linewidth=1.25, zorder=3
    )
    ax.add_patch(core_patch)
    ax.text(0.185, 0.85, "Shared SAN &\nH-ASA Core", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=C_NAVY, zorder=4, linespacing=1.18)
    ax.plot([0.055, 0.315], [0.765, 0.765], color="#CBD5E1", lw=0.8, zorder=4)
    ax.text(0.185, 0.42,
            "Confirmation gate (MDL)\nDiagnostic director\nCrystal & Layer Cake\nExternal model fusion\n"
            "Symmetry & decoys\nGroup-robust mixing\nOblique data planner\n\n(thin adapters only)",
            ha="center", va="center", fontsize=5.35, color=C_SLATE, zorder=4, linespacing=1.30)

    domains = [
        ("1. DNA sequences (origin)", "Binding motifs, spacing, PWMs", C_TEAL_LIGHT, C_TEAL),
        ("2. Proteins (running example)", "ΔΔG state potentials, Domainome", C_TEAL_LIGHT, C_TEAL),
        ("3. Text and prose", "Syntax rules, literary style shifts", C_PURPLE_LIGHT, C_PURPLE),
        ("4. Symbolic music", "Quartets, guitar, motif return", C_PURPLE_LIGHT, C_PURPLE),
        ("5. Images and handwriting", "Omniglot strokes, curvelet geometry", C_AMBER_LIGHT, C_AMBER),
        ("6. Physics and astronomy", "Orbits, exoplanets, SPARC, Ising", C_NAVY_LIGHT, C_NAVY),
        ("7. Board games and graphs", "Chess KRK, 5×5 Go, connectomes", C_CORAL_LIGHT, C_CORAL),
    ]
    y_top = 0.875
    step = 0.130
    bh = 0.108
    for i, (t, s, fc, ec) in enumerate(domains):
        yb = y_top - i * step
        _box(ax, 0.435, yb, 0.55, bh, t, s, fc=fc, ec=ec, lw=0.9,
             title_color=ec, title_size=5.75, sub_size=4.95, rounding=0.014)
        _arrow(ax, 0.36, yb + bh / 2, 0.430, yb + bh / 2, color=ec, lw=0.95)

    # ---- Panel b: Compactness (Active Terms vs. Black-Box Parameters, log10 scale) ----
    ax2 = fig.add_subplot(gs[1])
    benches = [
        ("SDSS photo-z", 3, 10000),
        ("Solar System 1/r²", 4, 9400),
        ("RAID AI text", 4, 448),
        ("Go 5×5 liberties", 14, 11700),
        ("Mozart quartets*", 500, 570496),
    ]
    y2 = np.arange(len(benches))[::-1]
    san_p = [np.log10(b[1]) for b in benches]
    bb_p = [np.log10(b[2]) for b in benches]
    bh2 = 0.32

    ax2.barh(y2 + bh2 / 2, bb_p, height=bh2, color="#CBD5E1", edgecolor=C_SLATE, lw=0.6, label="Black-box baseline", zorder=3)
    ax2.barh(y2 - bh2 / 2, san_p, height=bh2, color=C_TEAL, alpha=0.92, label="SAN / ASE rules", zorder=3)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([b[0] for b in benches], fontsize=6.45)
    ax2.set_xlim(0, 7.2)
    ax2.set_xlabel("Model size  log₁₀(terms or bits*)", fontsize=6.6)
    ax2.grid(axis="x", color=C_GRID, lw=0.65, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 0.995), frameon=False,
               fontsize=5.75, ncol=2, handlelength=1.1, columnspacing=0.9)

    for yi, (_, sp, bp) in zip(y2, benches):
        ax2.text(np.log10(sp) + 0.12, yi - bh2 / 2, f"{sp:,}", va="center", ha="left",
                 fontsize=5.6, fontweight="bold", color=C_TEAL)
        ax2.text(np.log10(bp) + 0.12, yi + bh2 / 2, f"{bp:,}", va="center", ha="left",
                 fontsize=5.45, color=C_SLATE)

    ax2.text(-0.46, 1.12, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold",
             color="#0F172A", ha="left", va="bottom")
    ax2.text(-0.36, 1.12, "Observed Compactness (0/42 Null Runs)", transform=ax2.transAxes,
             fontsize=7.7, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    out = OUT_DIR / "fig3_modality_map_and_integrity.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig4() -> Path:
    """Figure 4: (a) Learned Director & Misleading-Hint Resilience; (b) Blinded Acquisition."""
    fig = plt.figure(figsize=(7.1, 2.75), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.15], wspace=0.30,
                          left=0.20, right=0.985, top=0.80, bottom=0.18)

    ax = fig.add_subplot(gs[0])
    arms = [
        ("Flat + misleading hint", 1.189, C_CORAL),
        ("Flat (no hints)", 1.036, "#94A3B8"),
        ("Fixed heuristic", 0.957, C_MUTED),
        ("H-ASA + misleading hint", 0.615, C_AMBER),
        ("Flat + helpful hint", 0.595, "#60A5FA"),
        ("H-ASA (no test hints)", 0.593, C_TEAL),
    ]
    y = np.arange(len(arms))[::-1]
    vals = [a[1] for a in arms]
    cols = [a[2] for a in arms]
    lbls = [a[0] for a in arms]

    ax.barh(y, vals, height=0.58, color=cols, alpha=0.92, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=6.65)
    ax.set_xlim(0.0, 1.56)
    ax.set_xlabel("Mean test MAE (120 unseen tasks, lower is better)", fontsize=6.6)
    ax.grid(axis="x", color=C_GRID, lw=0.65, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for yi, v, lbl in zip(y, vals, lbls):
        fw = "bold" if "H-ASA" in lbl else "normal"
        extra = " (34b policy)" if "no test hints" in lbl else ""
        ax.text(v + 0.025, yi, f"{v:.3f}{extra}", va="center", ha="left", fontsize=6.1, fontweight=fw,
                color=C_TEAL if "no test hints" in lbl else "#1E293B")

    ax.text(-0.54, 1.14, "a", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#0F172A", ha="left", va="bottom")
    ax.text(-0.44, 1.14, "Learned Director Under Helpful & Bad Hints", transform=ax.transAxes,
            fontsize=7.8, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    ax2 = fig.add_subplot(gs[1])
    scenarios = ["Contrast\nsensors", "Enabling\npairs", "Real wine\nchemistry", "Narrow-wins\nregime"]
    oracle = [90.4, 97.3, 78.5, 96.8]
    adaptive = [75.0, 88.0, 55.9, 96.8]
    naive_raw = [-159.7, -252.3, -561.6, 6.0]
    naive_plot = [max(v, -38.0) for v in naive_raw]

    x = np.arange(len(scenarios))
    bw = 0.25
    ax2.axhline(0, color=C_SLATE, lw=0.9, zorder=2)
    ax2.bar(x - bw, oracle, width=bw, color=C_NAVY, alpha=0.88, label="Exact oracle", zorder=3)
    ax2.bar(x, adaptive, width=bw, color=C_TEAL, alpha=0.95, label="H-ASA adaptive", zorder=3)
    ax2.bar(x + bw, naive_plot, width=bw, color=C_CORAL, alpha=0.85, label="Naive greedy (clipped)", zorder=3)

    for xi, val in zip(x, adaptive):
        ax2.text(xi, val + 3.2, f"+{val:.0f}%", ha="center", va="bottom",
                 fontsize=6.1, fontweight="bold", color=C_TEAL)
    for xi, raw, pl in zip(x, naive_raw, naive_plot):
        if raw < 0:
            ax2.text(xi + bw, pl - 3.0, f"{raw:.0f}%", ha="center", va="top",
                     fontsize=5.7, color=C_CORAL, fontweight="bold")
        else:
            ax2.text(xi + bw, pl + 3.0, f"+{raw:.0f}%", ha="center", va="bottom",
                     fontsize=5.7, color=C_CORAL)

    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, fontsize=6.6)
    ax2.set_ylim(-58, 118)
    ax2.set_ylabel("Realized test MSE reduction (%)", fontsize=6.8)
    ax2.grid(axis="y", color=C_GRID, lw=0.65, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 0.995), frameon=False,
               fontsize=6.0, ncol=3, handlelength=1.1, columnspacing=0.9)

    ax2.text(-0.22, 1.14, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold",
             color="#0F172A", ha="left", va="bottom")
    ax2.text(-0.13, 1.14, "Blinded Acquisition (0% Catastrophic Rate)", transform=ax2.transAxes,
             fontsize=7.8, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    out = OUT_DIR / "fig4_director_and_acquisition.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for fn in (make_fig1, make_fig2, make_fig3, make_fig4):
        print("Wrote:", fn())
