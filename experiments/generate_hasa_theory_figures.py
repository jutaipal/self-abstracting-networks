#!/usr/bin/env python3
"""Generate 4 crisp 300-DPI conceptual & geometric Nature-style figures for the
5-page SAN & H-ASA v0.5.1 Theoretical Foundations PDF.

Outputs in figures/hasa_theory_v051/:
  - fig1_autoseed_and_primitives.png   (Page 1: Autoseed PSF/Shoulders + Layer-1 Crystal/Fluid)
  - fig2_layercake_and_wormhole.png    (Page 2: Hierarchical Layer Cake + MDL/Feature-Injection Wormhole)
  - fig3_eki_and_directing.png         (Page 3: Parallel EKI Sub-Min Geometry + Value of Directing)
  - fig4_weitzman_and_kantorovich.png  (Page 4: Weitzman Pandora's Box + Kantorovich Risk Dominance)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "figures" / "hasa_theory_v051"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Nature / Okabe-Ito palette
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


def _box(ax, x, y, w, h, title, sub="", fc="white", ec=C_SLATE, lw=1.05,
         tc="#0F172A", sc=C_SLATE, ts=6.6, ss=5.55, r=0.022, z=3):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.006,rounding_size={r}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(patch)
    if sub:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=ts, fontweight="bold", color=tc, zorder=z + 1)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=ss, color=sc, zorder=z + 1, linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=ts, fontweight="bold", color=tc, zorder=z + 1)


def _arrow(ax, x1, y1, x2, y2, color=C_SLATE, lw=1.15, ls="-", rad=0.0, z=4):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle="-|>,head_length=4.2,head_width=2.5",
                          connectionstyle=f"arc3,rad={rad}",
                          color=color, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(arr)


def make_fig1() -> Path:
    """Figure 1: (a) Autoseed PSF Deconvolution & Calibrated Shoulders (Nitta et al. 2015 -> autoseed_graph);
    (b) Layer-1 Crystal + Fluid Duality (Lean periodicity & chiral SE(2) counterexamples)."""
    fig = plt.figure(figsize=(7.1, 2.75), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.22,
                          left=0.075, right=0.985, top=0.86, bottom=0.17)

    # ---- Panel a: Autoseed Huddinge-1 PSF & Calibrated Shoulder ----
    ax = fig.add_subplot(gs[0])
    # Discrete neighborhood positions around primary peak M* at x=0:
    # -2 (2-shift/edit), -1 (1-shift shadow), 0 (True Peak M*), +1 (Rare genuine motif on 1-edit shoulder), +2 (2-edit flank)
    pos = np.array([-2, -1, 0, 1, 2])
    psf_skirt = np.array([10, 34, 100, 34, 10])      # Multiplicative PSF skirt from M*
    observed = np.array([11, 35, 100, 62, 12])       # Genuine rare motif adds +28 excess on +1 shoulder!

    ax.bar(pos, psf_skirt, width=0.52, color=C_NAVY_LIGHT, edgecolor=C_NAVY, lw=0.9,
           label="Collateral PSF skirt (1-shift / 1-edit)", zorder=2)
    # Highlight M* peak and genuine shoulder excess
    ax.bar([0], [100], width=0.52, color=C_TEAL, alpha=0.92, edgecolor=C_TEAL, lw=0.9,
           label="Autoseed Huddinge-1 local max (M*)", zorder=3)
    ax.bar([1], [observed[3] - psf_skirt[3]], bottom=[psf_skirt[3]], width=0.52,
           color=C_AMBER, alpha=0.92, edgecolor="#9A4E04", lw=0.9,
           label="Calibrated shoulder (rare 1-edit motif)", zorder=4)

    # Smooth dashed skirt envelope
    xs = np.linspace(-2.2, 2.2, 120)
    env = 100 * np.exp(-1.08 * np.abs(xs))
    ax.plot(xs, env, color=C_SLATE, ls="--", lw=1.0, zorder=3)

    ax.text(0, 44, "Peak M*\n(kept)", ha="center", va="center",
            fontsize=5.5, fontweight="bold", color="white", zorder=5)
    ax.text(-1, 38.5, "1-shift\nshadow\n(pruned)", ha="center", va="bottom",
            fontsize=5.6, color=C_NAVY)
    ax.text(1.06, 65.5, "Rare motif\nabove skirt!\n(recovered)", ha="center", va="bottom",
            fontsize=5.75, fontweight="bold", color="#9A4E04")

    ax.set_xticks(pos)
    ax.set_xticklabels(["2-step", "1-shift\n(Hud.=1)", "Center\nM*", "1-edit\n(Hud.=1)", "2-edit"], fontsize=6.2)
    ax.set_xlim(-2.55, 2.55)
    ax.set_ylim(0, 136)
    ax.set_ylabel("Excess count  O(w) − E[N(w)]", fontsize=7.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=C_GRID, lw=0.65, zorder=0)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=5.3)

    ax.text(-0.14, 1.07, "a", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#0F172A", ha="left", va="bottom")
    ax.text(-0.05, 1.07, "Autoseed PSF Deconvolution & Shoulders", transform=ax.transAxes,
            fontsize=8.0, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    # ---- Panel b: Layer-1 Crystal + Fluid Duality (Lean Counterexamples) ----
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")

    ax2.text(0.0, 1.07, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold",
             color="#0F172A", ha="left", va="bottom")
    ax2.text(0.08, 1.07, "Why Layer 1 Needs Crystal + Fluid", transform=ax2.transAxes,
             fontsize=8.0, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    top_box = FancyBboxPatch((0.02, 0.52), 0.96, 0.45,
                             boxstyle="round,pad=0.01,rounding_size=0.03",
                             facecolor=C_NAVY_LIGHT, edgecolor=C_NAVY, lw=1.0, zorder=1)
    ax2.add_patch(top_box)
    ax2.text(0.06, 0.90, "1. Local k-mers are blind to global periodicity",
             fontsize=6.5, fontweight="bold", color=C_NAVY, va="center")

    seq_per = [1, 0, 0, 0, 1, 0, 0, 0]
    seq_ape = [1, 0, 0, 1, 0, 0, 0, 0]
    for lbl, seq, y0, col in [
        ("Period-4:", seq_per, 0.77, C_TEAL),
        ("Aperiodic:", seq_ape, 0.65, C_CORAL),
    ]:
        ax2.text(0.06, y0, lbl, fontsize=5.9, fontweight="bold", color=C_SLATE, va="center")
        for j, bit in enumerate(seq):
            cx = 0.30 + j * 0.056
            fc = col if bit == 1 else "white"
            tc = "white" if bit == 1 else C_MUTED
            cell = FancyBboxPatch((cx - 0.021, y0 - 0.038), 0.042, 0.076,
                                  boxstyle="round,pad=0.002,rounding_size=0.01",
                                  facecolor=fc, edgecolor=col if bit else "#CBD5E1", lw=0.8, zorder=3)
            ax2.add_patch(cell)
            ax2.text(cx, y0, str(bit), ha="center", va="center", fontsize=5.7,
                     fontweight="bold", color=tc, zorder=4)
    ax2.text(0.76, 0.77, "Spec = 2", fontsize=6.0, fontweight="bold", color=C_TEAL, va="center")
    ax2.text(0.76, 0.65, "Spec = 0", fontsize=6.0, fontweight="bold", color=C_CORAL, va="center")
    ax2.text(0.50, 0.56, "Identical 1-, 2-, 3-mer counts  |  Fourier separates (2 ≠ 0)",
             fontsize=5.3, color=C_SLATE, ha="center", va="center")

    bot_box = FancyBboxPatch((0.02, 0.02), 0.96, 0.44,
                             boxstyle="round,pad=0.01,rounding_size=0.03",
                             facecolor=C_TEAL_LIGHT, edgecolor=C_TEAL, lw=1.0, zorder=1)
    ax2.add_patch(bot_box)
    ax2.text(0.06, 0.40, "2. Radial distances miss chiral SE(2) orientation",
             fontsize=6.4, fontweight="bold", color=C_TEAL, va="center")

    t1 = np.array([[0.15, 0.14], [0.34, 0.14], [0.21, 0.30]])
    ax2.add_patch(Polygon(t1, closed=True, facecolor="white", edgecolor=C_TEAL, lw=1.2, zorder=3))
    ax2.text(0.23, 0.195, "+1", fontsize=6.8, fontweight="bold", color=C_TEAL, ha="center", va="center", zorder=4)
    ax2.text(0.49, 0.22, "mirror\n(same d_ij)", fontsize=5.7, color=C_MUTED, ha="center", va="center")

    t2 = np.array([[0.64, 0.14], [0.83, 0.14], [0.77, 0.30]])
    ax2.add_patch(Polygon(t2, closed=True, facecolor="white", edgecolor=C_CORAL, lw=1.2, zorder=3))
    ax2.text(0.75, 0.195, "−1", fontsize=6.8, fontweight="bold", color=C_CORAL, ha="center", va="center", zorder=4)

    ax2.text(0.50, 0.065, "Identical pairwise d_ij  |  Signed cross-product (+1 ≠ −1)",
             fontsize=5.3, color=C_SLATE, ha="center", va="center")

    out = OUT_DIR / "fig1_autoseed_and_primitives.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig2() -> Path:
    """Figure 2: (a) Hierarchical Layer Cake & Residual Unmasking;
    (b) MDL Compression Barrier, Warp Homotopy & Feature-Injection Wormhole."""
    fig = plt.figure(figsize=(7.1, 2.78), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.10], wspace=0.20,
                          left=0.02, right=0.985, top=0.86, bottom=0.15)

    # ---- Panel a: Hierarchical Layer Cake Stack ----
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.01, 1.06, "a", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#0F172A", ha="left", va="bottom")
    ax.text(0.09, 1.06, "Hierarchical Layer Cake & Unmasking", transform=ax.transAxes,
            fontsize=8.0, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    _box(ax, 0.03, 0.77, 0.76, 0.20,
         "Layer 1 · Autoseed Shards → Soft PWM (M₁)",
         "Huddinge-1 peaks + shoulders · hypersphere noise push-out",
         fc=C_TEAL_LIGHT, ec=C_TEAL, tc=C_TEAL, ts=6.35, ss=5.3)

    _arrow(ax, 0.14, 0.77, 0.14, 0.685, color=C_NAVY, lw=1.2)
    ax.text(0.165, 0.728, "Subtract r⁽¹⁾ = y − M₁  [SNR × (1−R₁²)⁻¹]",
            fontsize=5.3, fontweight="bold", color=C_NAVY, va="center")

    _box(ax, 0.03, 0.48, 0.76, 0.20,
         "Layer 2 · Oriented Dyadic Epistasis (M₂)",
         "Main-effect bleed annihilated (r⁽¹⁾ ⊥ m₁) · spaced & SE(d) pairs",
         fc=C_NAVY_LIGHT, ec=C_NAVY, tc=C_NAVY, ts=6.35, ss=5.3)

    _arrow(ax, 0.14, 0.48, 0.14, 0.395, color=C_PURPLE, lw=1.2)
    ax.text(0.165, 0.438, "Peel residuals + confounder subtraction",
            fontsize=5.3, fontweight="bold", color=C_PURPLE, va="center")

    _box(ax, 0.03, 0.19, 0.76, 0.20,
         "Layer L · Joint Back-Solve & 1-Bit MDL Gate",
         "Re-fit (M₁…M_L) jointly · Crystal vs. Fluid phase boundary",
         fc=C_AMBER_LIGHT, ec=C_AMBER, tc="#9A4E04", ts=6.35, ss=5.3)

    # Clean bottom badge: plugs into inner ASA / ITSA / external H-ASA
    _box(ax, 0.08, 0.015, 0.66, 0.115,
         "Feeds Inner ASA / ITSA & External H-ASA",
         "", fc=C_BG, ec=C_MUTED, lw=0.85, tc=C_SLATE, ts=5.95, r=0.018)
    _arrow(ax, 0.41, 0.19, 0.41, 0.134, color=C_SLATE, lw=1.05)

    # Right-side backtracking loop arrow
    rx = 0.875
    ax.plot([0.795, rx], [0.29, 0.29], color=C_CORAL, lw=1.35, zorder=4)
    ax.plot([rx, rx], [0.29, 0.87], color=C_CORAL, lw=1.35, zorder=4)
    _arrow(ax, rx, 0.87, 0.798, 0.87, color=C_CORAL, lw=1.35)
    ax.text(0.945, 0.58, "Backtrack / revise early PWM", fontsize=5.55,
            fontweight="bold", color=C_CORAL, ha="center", va="center", rotation=90)

    # ---- Panel b: MDL Landscape, Warp Homotopy & Feature-Injection Wormhole ----
    ax2 = fig.add_subplot(gs[1])
    x = np.linspace(0.0, 1.0, 400)
    unwarped = (
        0.58
        - 0.24 * np.exp(-((x - 0.22) / 0.13) ** 2)
        + 0.26 * np.exp(-((x - 0.50) / 0.12) ** 2)
        - 0.44 * np.exp(-((x - 0.80) / 0.14) ** 2)
    )
    warped = 0.46 - 0.26 * (1 / (1 + np.exp(-7.5 * (x - 0.48)))) + 0.03 * np.exp(-((x - 0.22) / 0.16) ** 2)

    ax2.plot(x, unwarped, color=C_NAVY, lw=2.0, label="Unwarped MDL  J = L + R", zorder=3)
    ax2.plot(x, warped, color=C_TEAL, lw=1.6, ls="--", label="Warp homotopy (relaxed L)", zorder=3)

    i0 = np.argmin(np.abs(x - 0.22))
    im = np.argmin(np.abs(x - 0.50))
    is_ = np.argmin(np.abs(x - 0.80))
    ax2.scatter([x[i0], x[im], x[is_]], [unwarped[i0], unwarped[im], unwarped[is_]],
                s=[34, 30, 44], c=[C_AMBER, C_CORAL, C_TEAL], zorder=5, edgecolors="white", lw=0.8)

    ax2.annotate("", xy=(x[im], unwarped[im] - 0.015), xytext=(x[im], unwarped[i0] + 0.01),
                 arrowprops=dict(arrowstyle="<->", color=C_CORAL, lw=1.05))
    ax2.text(x[im] + 0.025, 0.56, "Stiff barrier\nH > 0", fontsize=6.0,
             color=C_CORAL, fontweight="bold", va="center")

    # Wormhole / Expand-Rewrite-Contract tunnel arc
    arc = FancyArrowPatch((x[i0] + 0.018, unwarped[i0] + 0.025),
                          (x[is_] - 0.022, unwarped[is_] + 0.035),
                          connectionstyle="arc3,rad=-0.42",
                          arrowstyle="-|>,head_length=4.5,head_width=2.7",
                          color=C_PURPLE, lw=1.45, ls="-", zorder=4)
    ax2.add_patch(arc)
    ax2.text(0.50, 0.905, "Feature-Injection Wormhole / Expand→Rewrite→Contract",
             ha="center", va="bottom", fontsize=5.85, fontweight="bold", color=C_PURPLE)

    ax2.text(x[i0], unwarped[i0] - 0.055, "Local basin\n(L₀, R₀)", ha="center", va="top",
             fontsize=5.95, color="#9A4E04", fontweight="bold")
    ax2.text(x[is_], unwarped[is_] - 0.05, "Global optimum\n(L*, R*)", ha="center", va="top",
             fontsize=5.95, color=C_TEAL, fontweight="bold")

    ax2.set_xlim(0.02, 0.98)
    ax2.set_ylim(-0.09, 1.04)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_xlabel("Model size / structure trajectory", fontsize=7.0)
    ax2.set_ylabel("Total code length (bits)", fontsize=7.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=5.6)

    ax2.text(-0.10, 1.06, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold",
             color="#0F172A", ha="left", va="bottom")
    ax2.text(-0.02, 1.06, "MDL Local Minima & Injection Wormhole", transform=ax2.transAxes,
             fontsize=8.0, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    out = OUT_DIR / "fig2_layercake_and_wormhole.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig3() -> Path:
    """Figure 3: (a) Residual-Space Geometry of Parallel EKI Sub-Min Dominance;
    (b) Finite-Resource Value of Directing Phase Diagram."""
    fig = plt.figure(figsize=(7.1, 2.75), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.28,
                          left=0.06, right=0.985, top=0.86, bottom=0.17)

    ax = fig.add_subplot(gs[0])
    ax.set_aspect("equal")
    ax.set_xlim(-0.22, 1.32)
    ax.set_ylim(-0.18, 1.08)

    e1 = np.array([1.00, 0.15])
    e2 = np.array([0.22, 0.90])
    d = e2 - e1
    t_star = -np.dot(e1, d) / np.dot(d, d)
    e_star = e1 + t_star * d
    r_min = min(np.linalg.norm(e1), np.linalg.norm(e2))

    theta = np.linspace(-0.2, np.pi / 2 + 0.25, 200)
    ax.plot(r_min * np.cos(theta), r_min * np.sin(theta), color=C_MUTED, lw=1.0, ls=":", zorder=1)
    ax.fill_between(r_min * np.cos(theta), 0, r_min * np.sin(theta), color=C_TEAL_LIGHT, alpha=0.45, zorder=0)
    ax.plot([e1[0], e2[0]], [e1[1], e2[1]], color=C_AMBER, lw=1.6, ls="--", zorder=2)

    for vec, col, lbl, offset in [
        (e1, C_NAVY, "Pillar 1 error e₁", (0.04, -0.09)),
        (e2, C_PURPLE, "Pillar 2 error e₂", (-0.08, 0.06)),
        (e_star, C_TEAL, "Parallel blend e*", (0.04, 0.04)),
    ]:
        arr = FancyArrowPatch((0, 0), tuple(vec), arrowstyle="-|>,head_length=4.5,head_width=2.6",
                              color=col, lw=1.8 if col == C_TEAL else 1.4, zorder=4)
        ax.add_patch(arr)
        ax.text(vec[0] + offset[0], vec[1] + offset[1], lbl, fontsize=6.4,
                fontweight="bold" if col == C_TEAL else "normal", color=col)

    u = d / np.linalg.norm(d)
    v = -e_star / np.linalg.norm(e_star)
    sq = 0.06
    ax.plot([e_star[0] + sq * u[0], e_star[0] + sq * (u[0] + v[0]), e_star[0] + sq * v[0]],
            [e_star[1] + sq * u[1], e_star[1] + sq * (u[1] + v[1]), e_star[1] + sq * v[1]],
            color=C_TEAL, lw=0.9, zorder=4)

    ax.scatter([0], [0], s=30, color="#0F172A", zorder=5)
    ax.text(-0.02, -0.09, "0 (exact truth)", fontsize=6.0, color="#0F172A")
    ax.text(0.32, 0.15, "Strictly inside\nmin(‖e₁‖, ‖e₂‖)\ncircle!", fontsize=5.85,
            color=C_TEAL, fontweight="bold", ha="left", va="bottom")
    ax.text(0.65, 0.68, "Diversity chord\n‖e₁ − e₂‖ > 0", fontsize=5.9, color="#9A4E04",
            ha="left", va="bottom")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Residual subspace coordinate 1", fontsize=7.0)
    ax.set_ylabel("Residual coordinate 2", fontsize=7.0)

    ax.text(-0.14, 1.07, "a", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#0F172A", ha="left", va="bottom")
    ax.text(-0.04, 1.07, "Parallel EKI Sub-Min Dominance", transform=ax.transAxes,
            fontsize=8.1, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    ax2 = fig.add_subplot(gs[1])
    V = np.linspace(0, 1.0, 200)
    ax2.fill_between(V, 0, V, color=C_TEAL_LIGHT, alpha=0.85, zorder=1)
    ax2.fill_between(V, V, 1.0, color=C_CORAL_LIGHT, alpha=0.75, zorder=1)
    ax2.plot(V, V, color=C_NAVY, lw=2.0, zorder=3)

    ax2.text(0.70, 0.38, "H-ASA Strictly Wins\nc_dir + ε(π) < V\n(heterogeneous regimes)",
             ha="center", va="center", fontsize=6.55, fontweight="bold", color=C_TEAL)
    ax2.text(0.32, 0.77, "Fixed Policy Wins\nc_dir + ε(π) > V\n(homogeneous / high cost)",
             ha="center", va="center", fontsize=6.55, fontweight="bold", color=C_CORAL)
    ax2.text(0.56, 0.61, "Exact boundary: c_dir + ε = V", rotation=32,
             ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_NAVY)

    ax2.scatter([0.11, 0.78], [0.24, 0.16], s=36, c=[C_CORAL, C_TEAL],
                edgecolors="white", lw=0.9, zorder=5)
    ax2.text(0.05, 0.30, "Single-mode\n(V ≈ 0)", fontsize=5.7, color="#991B1B", ha="left", va="bottom")
    ax2.text(0.78, 0.11, "Multi-family 2×2 tasks", fontsize=5.7, color=C_TEAL, ha="center", va="top")

    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.set_xlabel("Ideal Value of Directing  V  (task heterogeneity)", fontsize=7.1)
    ax2.set_ylabel("Overhead + regret  c_dir + ε(π)", fontsize=7.1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(color="white", lw=0.7, alpha=0.7, zorder=2)

    ax2.text(-0.16, 1.07, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold",
             color="#0F172A", ha="left", va="bottom")
    ax2.text(-0.07, 1.07, "Finite-Resource Directing Threshold", transform=ax2.transAxes,
             fontsize=8.1, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    out = OUT_DIR / "fig3_eki_and_directing.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig4() -> Path:
    """Figure 4: (a) Weitzman Pandora's Box Phase Boundary (Rare / Visionary Probes);
    (b) Kantorovich Optimal Risk Dominance."""
    fig = plt.figure(figsize=(7.1, 2.75), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.04], wspace=0.30,
                          left=0.085, right=0.98, top=0.86, bottom=0.17)

    ax = fig.add_subplot(gs[0])
    p = np.linspace(0.08, 0.52, 300)
    v_weitz = 0.875 + 0.10 / p
    v_ev = 0.80 / p

    ax.fill_between(p, 1.0, np.minimum(v_weitz, 5.0), color=C_BG, zorder=1)
    ax.fill_between(p, np.minimum(v_weitz, 5.0), np.minimum(v_ev, 5.0),
                    color=C_AMBER_LIGHT, alpha=0.95, zorder=1)
    ax.fill_between(p, np.minimum(v_ev, 5.0), 5.0, color=C_TEAL_LIGHT, alpha=0.9, zorder=1)

    ax.plot(p, v_weitz, color=C_AMBER, lw=1.9, label="Weitzman boundary (z_rare = z_safe)", zorder=3)
    ax.plot(p, v_ev, color=C_NAVY, lw=1.7, ls="--", label="Standalone EV boundary (EV_rare = EV_safe)", zorder=3)

    ax.text(0.39, 4.15, "Rare / visionary wins\non both EV & z", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=C_TEAL)
    ax.text(0.20, 2.22, "Weitzman Paradox Wedge\nLower standalone EV,\nyet probe RARE first!",
            ha="center", va="center", fontsize=5.75, fontweight="bold", color="#9A4E04")
    ax.text(0.095, 1.13, "Safe box first", ha="left", va="center",
            fontsize=5.85, color=C_MUTED, fontweight="bold")

    ax.set_xlim(0.08, 0.52)
    ax.set_ylim(1.0, 5.0)
    ax.set_xlabel("Success probability of rare / visionary probe  p_rare", fontsize=6.8)
    ax.set_ylabel("Payoff ratio  v_rare / v_safe", fontsize=7.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=5.45)

    ax.text(-0.15, 1.07, "a", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#0F172A", ha="left", va="bottom")
    ax.text(-0.06, 1.07, "Weitzman Reservation-Index Boundary", transform=ax.transAxes,
            fontsize=8.0, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    ax2 = fig.add_subplot(gs[1])
    V_var, B_bias = 1.0, 0.55
    alpha = np.linspace(0.0, 1.0, 300)
    risk = (1 - alpha) ** 2 * V_var + alpha ** 2 * B_bias
    a_star = V_var / (V_var + B_bias)
    r_star = (V_var * B_bias) / (V_var + B_bias)

    ax2.plot(alpha, risk, color=C_NAVY, lw=2.0, zorder=3)
    ax2.axhline(min(V_var, B_bias), color=C_CORAL, lw=1.1, ls=":", zorder=2)
    ax2.axhline(r_star, color=C_TEAL, lw=1.1, ls="--", zorder=2)
    ax2.scatter([0.0, 1.0, a_star], [V_var, B_bias, r_star],
                s=[32, 32, 48], c=[C_MUTED, C_CORAL, C_TEAL], edgecolors="white", lw=0.8, zorder=5)

    ax2.text(0.03, V_var + 0.035, "Pure data\nR(0) = V", fontsize=6.0, color=C_SLATE, va="bottom")
    ax2.text(0.97, B_bias + 0.04, "Pure prior\nR(1) = B", fontsize=6.0, color=C_CORAL, ha="right", va="bottom")
    ax2.annotate("Kantorovich opt.\nα* = V/(V+B)\nR* < min(V, B)",
                 xy=(a_star, r_star + 0.015), xytext=(a_star - 0.36, 0.14),
                 fontsize=6.1, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.1))

    ax2.text(0.98, 0.94, "Additive precision:\n1/R* = 1/V + 1/B",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.0,
             fontweight="bold", color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.25", fc=C_NAVY_LIGHT, ec=C_NAVY, lw=0.7))

    ax2.set_xlim(-0.04, 1.04)
    ax2.set_ylim(0.08, 1.22)
    ax2.set_xlabel("Prior mixing weight  α  (0 = blank slate, 1 = pure prior)", fontsize=6.9)
    ax2.set_ylabel("Mean squared error  R(α)", fontsize=7.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", color=C_GRID, lw=0.65, zorder=0)

    ax2.text(-0.16, 1.07, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold",
             color="#0F172A", ha="left", va="bottom")
    ax2.text(-0.07, 1.07, "Kantorovich Variance–Bias Dominance", transform=ax2.transAxes,
             fontsize=8.0, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    out = OUT_DIR / "fig4_weitzman_and_kantorovich.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for fn in (make_fig1, make_fig2, make_fig3, make_fig4):
        print("Wrote:", fn())
