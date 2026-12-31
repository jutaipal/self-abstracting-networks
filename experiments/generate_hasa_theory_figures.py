#!/usr/bin/env python3
"""Generate 300-DPI conceptual & geometric Nature-style figures for the 4-page
H-ASA v0.5.1 Theoretical Foundations PDF.

Outputs:
  - figures/hasa_theory_v051/fig1_mdl_and_layer1.png
  - figures/hasa_theory_v051/fig2_eki_and_directing.png
  - figures/hasa_theory_v051/fig3_weitzman_and_oblique.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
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


def make_fig1() -> Path:
    """Figure 1: (a) MDL Compression Barrier & Warp Homotopy Escape;
    (b) Layer-1 Crystal vs. Fluid Periodicity & Chirality Counterexamples."""
    fig = plt.figure(figsize=(7.1, 2.75), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.22,
                          left=0.075, right=0.985, top=0.86, bottom=0.16)

    # ---- Panel a: MDL Landscape, Barrier & Warp Homotopy ----
    ax = fig.add_subplot(gs[0])
    x = np.linspace(0.0, 1.0, 400)
    # Two-basin MDL curve: local basin around x=0.22, barrier at x=0.50, global basin at x=0.80
    unwarped = (
        0.58
        - 0.24 * np.exp(-((x - 0.22) / 0.13) ** 2)
        + 0.26 * np.exp(-((x - 0.50) / 0.12) ** 2)
        - 0.44 * np.exp(-((x - 0.80) / 0.14) ** 2)
    )
    # Warped landscape flattens barrier into monotone descent
    warped = 0.46 - 0.26 * (1 / (1 + np.exp(-7.5 * (x - 0.48)))) + 0.03 * np.exp(-((x - 0.22) / 0.16) ** 2)

    ax.plot(x, unwarped, color=C_NAVY, lw=2.0, label="Unwarped MDL  J = L + R", zorder=3)
    ax.plot(x, warped, color=C_TEAL, lw=1.7, ls="--", label="Warp homotopy (relaxed L)", zorder=3)

    # Key points
    i0 = np.argmin(np.abs(x - 0.22))
    im = np.argmin(np.abs(x - 0.50))
    is_ = np.argmin(np.abs(x - 0.80))

    ax.scatter([x[i0], x[im], x[is_]], [unwarped[i0], unwarped[im], unwarped[is_]],
               s=[36, 32, 46], c=[C_AMBER, C_CORAL, C_TEAL], zorder=5, edgecolors="white", lw=0.8)

    # Barrier height double arrow
    ax.annotate("", xy=(x[im], unwarped[im] - 0.015), xytext=(x[im], unwarped[i0] + 0.01),
                arrowprops=dict(arrowstyle="<->", color=C_CORAL, lw=1.1))
    ax.text(x[im] + 0.025, 0.56, "Barrier H > 0\n(greedy stalls)", fontsize=6.2,
            color=C_CORAL, fontweight="bold", va="center")

    # Over-the-horizon Expand -> Rewrite -> Contract arc
    arc = FancyArrowPatch((x[i0] + 0.015, unwarped[i0] + 0.03),
                          (x[is_] - 0.02, unwarped[is_] + 0.04),
                          connectionstyle="arc3,rad=-0.42",
                          arrowstyle="-|>,head_length=4.5,head_width=2.8",
                          color=C_TEAL, lw=1.35, ls="-", zorder=4)
    ax.add_patch(arc)
    ax.text(0.50, 0.905, "Expand → Rewrite → Contract", ha="center", va="bottom",
            fontsize=6.4, fontweight="bold", color=C_TEAL)

    ax.text(x[i0], unwarped[i0] - 0.06, "Local basin\n(L₀, R₀)", ha="center", va="top",
            fontsize=6.2, color="#9A4E04", fontweight="bold")
    ax.text(x[is_], unwarped[is_] - 0.055, "Global optimum\n(L*, R*)", ha="center", va="top",
            fontsize=6.2, color=C_TEAL, fontweight="bold")

    ax.set_xlim(0.02, 0.98)
    ax.set_ylim(-0.09, 1.03)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Model structure space (abstraction trajectory)", fontsize=7.2)
    ax.set_ylabel("Total code length (bits)", fontsize=7.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=6.0)

    ax.text(-0.10, 1.06, "a", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#0F172A", ha="left", va="bottom")
    ax.text(-0.02, 1.06, "MDL Local Minima & Warp Homotopy", transform=ax.transAxes,
            fontsize=8.2, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    # ---- Panel b: Layer-1 Crystal + Fluid Duality (Lean Counterexamples) ----
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")

    ax2.text(0.0, 1.06, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold",
             color="#0F172A", ha="left", va="bottom")
    ax2.text(0.08, 1.06, "Why Layer 1 Needs Crystal + Fluid", transform=ax2.transAxes,
             fontsize=8.2, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    # Top card: Global periodicity counterexample (FirstPrinciplesLayer1Theory.lean)
    top_box = FancyBboxPatch((0.02, 0.52), 0.96, 0.45,
                             boxstyle="round,pad=0.01,rounding_size=0.03",
                             facecolor=C_NAVY_LIGHT, edgecolor=C_NAVY, lw=1.0, zorder=1)
    ax2.add_patch(top_box)
    ax2.text(0.06, 0.90, "1. Local k-mers are blind to global periodicity",
             fontsize=6.65, fontweight="bold", color=C_NAVY, va="center")

    seq_per = [1, 0, 0, 0, 1, 0, 0, 0]
    seq_ape = [1, 0, 0, 1, 0, 0, 0, 0]
    for row_i, (lbl, seq, y0, col) in enumerate([
        ("Period-4:", seq_per, 0.77, C_TEAL),
        ("Aperiodic:", seq_ape, 0.65, C_CORAL),
    ]):
        ax2.text(0.06, y0, lbl, fontsize=6.0, fontweight="bold", color=C_SLATE, va="center")
        for j, bit in enumerate(seq):
            cx = 0.30 + j * 0.056
            fc = col if bit == 1 else "white"
            tc = "white" if bit == 1 else C_MUTED
            cell = FancyBboxPatch((cx - 0.021, y0 - 0.038), 0.042, 0.076,
                                  boxstyle="round,pad=0.002,rounding_size=0.01",
                                  facecolor=fc, edgecolor=col if bit else "#CBD5E1", lw=0.8, zorder=3)
            ax2.add_patch(cell)
            ax2.text(cx, y0, str(bit), ha="center", va="center", fontsize=5.8,
                     fontweight="bold", color=tc, zorder=4)
    ax2.text(0.76, 0.77, "Spec = 2", fontsize=6.1, fontweight="bold", color=C_TEAL, va="center")
    ax2.text(0.76, 0.65, "Spec = 0", fontsize=6.1, fontweight="bold", color=C_CORAL, va="center")
    ax2.text(0.50, 0.56, "Identical 1-, 2-, 3-mer counts  |  Fourier separates (2 ≠ 0)",
             fontsize=5.35, color=C_SLATE, ha="center", va="center")

    # Bottom card: Chiral SE(2) triangles
    bot_box = FancyBboxPatch((0.02, 0.02), 0.96, 0.44,
                             boxstyle="round,pad=0.01,rounding_size=0.03",
                             facecolor=C_TEAL_LIGHT, edgecolor=C_TEAL, lw=1.0, zorder=1)
    ax2.add_patch(bot_box)
    ax2.text(0.06, 0.40, "2. Radial distances miss chiral SE(2) orientation",
             fontsize=6.4, fontweight="bold", color=C_TEAL, va="center")

    # Left triangle (+1 orientation)
    t1 = np.array([[0.15, 0.14], [0.34, 0.14], [0.21, 0.30]])
    ax2.add_patch(Polygon(t1, closed=True, facecolor="white", edgecolor=C_TEAL, lw=1.2, zorder=3))
    ax2.text(0.23, 0.195, "+1", fontsize=6.8, fontweight="bold", color=C_TEAL, ha="center", va="center", zorder=4)
    ax2.text(0.49, 0.22, "mirror\n(same d_ij)", fontsize=5.8, color=C_MUTED, ha="center", va="center")

    # Right triangle (-1 mirrored orientation)
    t2 = np.array([[0.64, 0.14], [0.83, 0.14], [0.77, 0.30]])
    ax2.add_patch(Polygon(t2, closed=True, facecolor="white", edgecolor=C_CORAL, lw=1.2, zorder=3))
    ax2.text(0.75, 0.195, "−1", fontsize=6.8, fontweight="bold", color=C_CORAL, ha="center", va="center", zorder=4)

    ax2.text(0.50, 0.065, "Identical pairwise d_ij  |  Signed cross-product (+1 ≠ −1)",
             fontsize=5.35, color=C_SLATE, ha="center", va="center")

    out = OUT_DIR / "fig1_mdl_and_layer1.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig2() -> Path:
    """Figure 2: (a) Residual-Space Geometry of Parallel EKI Sub-Min Dominance;
    (b) Finite-Resource Value of Directing Phase Diagram."""
    fig = plt.figure(figsize=(7.1, 2.75), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.28,
                          left=0.06, right=0.985, top=0.86, bottom=0.17)

    # ---- Panel a: Residual-Vector Geometry of Parallel EKI ----
    ax = fig.add_subplot(gs[0])
    ax.set_aspect("equal")
    ax.set_xlim(-0.22, 1.32)
    ax.set_ylim(-0.18, 1.08)

    # Origin (truth y, zero error)
    e1 = np.array([1.00, 0.15])
    e2 = np.array([0.22, 0.90])
    # Optimal convex combination on segment e1 -> e2
    d = e2 - e1
    t_star = -np.dot(e1, d) / np.dot(d, d)
    e_star = e1 + t_star * d
    r_min = min(np.linalg.norm(e1), np.linalg.norm(e2))

    # Circle of radius min(||e1||, ||e2||)
    theta = np.linspace(-0.2, np.pi / 2 + 0.25, 200)
    ax.plot(r_min * np.cos(theta), r_min * np.sin(theta), color=C_MUTED, lw=1.0, ls=":", zorder=1)
    ax.fill_between(r_min * np.cos(theta), 0, r_min * np.sin(theta), color=C_TEAL_LIGHT, alpha=0.45, zorder=0)

    # Segment between e1 and e2
    ax.plot([e1[0], e2[0]], [e1[1], e2[1]], color=C_AMBER, lw=1.6, ls="--", zorder=2)

    # Vectors from origin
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

    # Right angle marker at e_star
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

    # ---- Panel b: Finite-Resource Value of Directing Phase Diagram ----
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

    # Mark two example points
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

    out = OUT_DIR / "fig2_eki_and_directing.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig3() -> Path:
    """Figure 3: (a) Weitzman Pandora's Box Phase Boundary (Rare High-Impact Paradox);
    (b) Kantorovich Optimal Risk Dominance & Oblique Target Projection."""
    fig = plt.figure(figsize=(7.1, 2.75), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.04], wspace=0.30,
                          left=0.085, right=0.98, top=0.86, bottom=0.17)

    # ---- Panel a: Weitzman Pandora's Box Phase Boundary ----
    # Safe box: p_s = 0.8, v_s = 1.0, c_s = 0.10 => EV_s = 0.70, z_s = 1.0 - 0.125 = 0.875
    # Rare box: cost c_r = 0.10, prob p_r in [0.05, 0.55], payoff v_r in [1.0, 5.0]
    # EV_r > EV_s  <=>  p_r * v_r > 0.80  <=> v_r > 0.80 / p_r
    # z_r  > z_s   <=>  v_r - 0.10 / p_r > 0.875  <=>  v_r > 0.875 + 0.10 / p_r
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

    ax.text(0.39, 4.15, "Rare wins on\nboth EV & z", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=C_TEAL)
    ax.text(0.20, 2.22, "Weitzman Paradox Wedge\nLower standalone EV,\nyet probe RARE first!",
            ha="center", va="center", fontsize=5.75, fontweight="bold", color="#9A4E04")
    ax.text(0.095, 1.13, "Safe box first", ha="left", va="center",
            fontsize=5.85, color=C_MUTED, fontweight="bold")

    ax.set_xlim(0.08, 0.52)
    ax.set_ylim(1.0, 5.0)
    ax.set_xlabel("Success probability of rare discovery  p_rare", fontsize=7.0)
    ax.set_ylabel("Payoff ratio  v_rare / v_safe", fontsize=7.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=5.55)

    ax.text(-0.15, 1.07, "a", transform=ax.transAxes, fontsize=11, fontweight="bold",
            color="#0F172A", ha="left", va="bottom")
    ax.text(-0.06, 1.07, "Weitzman Reservation-Index Boundary", transform=ax.transAxes,
            fontsize=8.0, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    # ---- Panel b: Kantorovich Risk Dominance R(alpha) = (1-a)^2 V + a^2 B ----
    ax2 = fig.add_subplot(gs[1])
    V_var, B_bias = 1.0, 0.55
    alpha = np.linspace(0.0, 1.0, 300)
    risk = (1 - alpha) ** 2 * V_var + alpha ** 2 * B_bias
    a_star = V_var / (V_var + B_bias)
    r_star = (V_var * B_bias) / (V_var + B_bias)

    ax2.plot(alpha, risk, color=C_NAVY, lw=2.0, zorder=3, label="Mixed risk R(α) = (1−α)²V + α²B")
    ax2.axhline(min(V_var, B_bias), color=C_CORAL, lw=1.1, ls=":", zorder=2)
    ax2.axhline(r_star, color=C_TEAL, lw=1.1, ls="--", zorder=2)

    ax2.scatter([0.0, 1.0, a_star], [V_var, B_bias, r_star],
                s=[32, 32, 48], c=[C_MUTED, C_CORAL, C_TEAL], edgecolors="white", lw=0.8, zorder=5)

    ax2.text(0.03, V_var + 0.035, "Pure data\nR(0) = V", fontsize=6.0, color=C_SLATE, va="bottom")
    ax2.text(0.97, B_bias + 0.04, "Pure prior\nR(1) = B", fontsize=6.0, color=C_CORAL, ha="right", va="bottom")
    ax2.annotate(f"Kantorovich opt.\nα* = V/(V+B)\nR* < min(V, B)",
                 xy=(a_star, r_star + 0.015), xytext=(a_star - 0.36, 0.14),
                 fontsize=6.1, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.1))

    # Small clean inset note on Fisher precision additivity
    ax2.text(0.98, 0.94, "Additive precision:\n1/R* = 1/V + 1/B",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.0,
             fontweight="bold", color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.25", fc=C_NAVY_LIGHT, ec=C_NAVY, lw=0.7))

    ax2.set_xlim(-0.04, 1.04)
    ax2.set_ylim(0.08, 1.22)
    ax2.set_xlabel("Prior mixing weight  α  (0 = blank slate, 1 = pure prior)", fontsize=7.0)
    ax2.set_ylabel("Mean squared error  R(α)", fontsize=7.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", color=C_GRID, lw=0.65, zorder=0)

    ax2.text(-0.16, 1.07, "b", transform=ax2.transAxes, fontsize=11, fontweight="bold",
             color="#0F172A", ha="left", va="bottom")
    ax2.text(-0.07, 1.07, "Kantorovich Variance–Bias Dominance", transform=ax2.transAxes,
             fontsize=8.0, fontweight="bold", color=C_NAVY, ha="left", va="bottom")

    out = OUT_DIR / "fig3_weitzman_and_oblique.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for fn in (make_fig1, make_fig2, make_fig3):
        p = fn()
        print("Wrote:", p)
