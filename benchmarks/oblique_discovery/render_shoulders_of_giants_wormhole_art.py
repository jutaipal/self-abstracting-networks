#!/usr/bin/env python3
"""
Render Gallery Art Poster:
  "Through the Wormhole on the Shoulders of Giants (With Gold in the Cracks)"

Visualizes the Two Banks of Intellectual Giants flanking a luminous Einstein-Rosen
Two-Language Wormhole, converging into the Unified Kintsugi D=3 Sphere at the base
— deliberately preserving its blazing golden Kintsugi crack (never sterile perfection!).
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

OUT_PNG = Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217/shoulders_of_giants_wormhole_kintsugi_art.png")


def _bezier(p0, p1, c0, c1=None, n=90):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, c0 = np.array(p0), np.array(p1), np.array(c0)
    if c1 is None:
        return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c0 + t ** 2 * p1
    c1 = np.array(c1)
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t ** 2 * c1 + t ** 3 * p1


def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(18, 11.2), dpi=240, facecolor="#060912")

    # Deep cosmic starfield + dual-nebula glow underlay
    bg = fig.add_axes([0, 0, 1, 1], facecolor="#060912", zorder=-10)
    bg.axis("off")
    gx, gy = np.meshgrid(np.linspace(-1.8, 1.8, 480), np.linspace(-1.1, 1.1, 300))
    neb_l = np.exp(-((gx + 1.05) ** 2 / 0.75 + (gy - 0.15) ** 2 / 0.85))
    neb_r = np.exp(-((gx - 1.05) ** 2 / 0.75 + (gy - 0.15) ** 2 / 0.85))
    neb_c = np.exp(-(gx ** 2 / 0.28 + (gy + 0.35) ** 2 / 0.35))
    rgb = np.zeros((*gx.shape, 3))
    rgb[:, :, 0] = np.clip(0.03 + 0.24 * neb_r + 0.36 * neb_c, 0, 1)
    rgb[:, :, 1] = np.clip(0.05 + 0.18 * neb_l + 0.14 * neb_r + 0.26 * neb_c, 0, 1)
    rgb[:, :, 2] = np.clip(0.10 + 0.32 * neb_l + 0.20 * neb_r + 0.12 * neb_c, 0, 1)
    bg.imshow(rgb, extent=[-1.8, 1.8, -1.1, 1.1], aspect="auto", origin="lower")

    rng = np.random.default_rng(1984)
    sx, sy = rng.uniform(-1.78, 1.78, 220), rng.uniform(-1.05, 1.05, 220)
    ss = rng.uniform(0.4, 3.5, 220)
    bg.scatter(sx, sy, s=ss, color="#E2E8F0", alpha=0.45, edgecolors="none")

    # Header
    fig.text(0.50, 0.955, "THROUGH THE WORMHOLE ON THE SHOULDERS OF GIANTS", color="#FDE68A", fontsize=19, fontweight="bold", ha="center")
    fig.text(0.50, 0.922, "One Foot on Smooth Global Continuity (L2)  ·  One Foot on Discrete Bits & Seams (L1)  ·  United With Gold in the Cracks", color="#CBD5E1", fontsize=10.8, ha="center")

    # Main Canvas
    ax = fig.add_axes([0.020, 0.195, 0.96, 0.705], facecolor="none")
    ax.set_xlim(-2.36, 2.36)
    ax.set_ylim(-1.32, 1.22)
    ax.set_aspect("equal")
    ax.axis("off")

    # =========================================================================
    # 1. CENTRAL HYPERBOLIC WORMHOLE THROAT (x = ±(0.18 + 0.42 * y^2))
    # =========================================================================
    ys = np.linspace(-0.72, 1.05, 220)
    throat = 0.17 + 0.50 * ((ys - 0.18) ** 2)
    # Concentric wormhole spacetime rings
    for y_r in np.linspace(-0.55, 0.98, 15):
        rx = 0.17 + 0.50 * ((y_r - 0.18) ** 2)
        ry = 0.055 + 0.04 * abs(y_r - 0.18)
        t = np.linspace(0, 2 * np.pi, 160)
        alp = 0.18 + 0.32 * math.exp(-((y_r - 0.18) ** 2) / 0.18)
        col = "#FBBF24" if abs(y_r - 0.18) < 0.20 else "#38BDF8"
        ax.plot(rx * np.cos(t), y_r + ry * np.sin(t), color=col, lw=1.1, alpha=alp, zorder=2)

    # Outer glowing wormhole throat boundaries
    for sgn in (-1.0, 1.0):
        for lw, alp, col in [(9.0, 0.08, "#F59E0B"), (3.2, 0.35, "#38BDF8"), (1.3, 0.85, "#FDE68A")]:
            ax.plot(sgn * throat, ys, color=col, lw=lw, alpha=alp, zorder=3)

    ax.text(0.0, 1.13, "THE TWO-LANGUAGE WORMHOLE  (D = 3 TRIPLE POINT)", color="#FDE68A", fontsize=9.8, fontweight="bold", ha="center")
    ax.text(0.0, 0.18, "SEAM\nTHROAT\n#G{...}", color="#FEF3C7", fontsize=8.5, fontweight="bold", ha="center", va="center", family="DejaVu Sans Mono",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#1E1B2E", edgecolor="#FBBF24", lw=1.1, alpha=0.88), zorder=8)

    # =========================================================================
    # 2. THE TWO BANKS OF GIANTS (3 LEFT BANK, 3 RIGHT BANK)
    # =========================================================================
    ax.text(-1.58, 1.13, "LEFT BANK · CONTINUITY & GLOBAL INTENT (L2)", color="#38BDF8", fontsize=9.5, fontweight="bold", ha="center")
    ax.text( 1.58, 1.13, "RIGHT BANK · DISCRETE GRAPHS, BITS & AGENCY (L1)", color="#FB923C", fontsize=9.5, fontweight="bold", ha="center")

    giants_left = [
        ("EULER & RIEMANN", "Smooth Geometry, Symmetries\n& Spectral Zeta Harmonics", (-1.58, 0.78), "#38BDF8", "0:00"),
        ("MOLTKE (Auftragstaktik)", "Low-Bandwidth Global Intent\nSurviving Contact With Friction", (-1.68, 0.22), "#22D3EE", "0:12"),
        ("WILSON & EIGEN", "Renormalization Coarse-Graining\n& Finite Error Thresholds", (-1.54, -0.34), "#818CF8", "0:22"),
    ]
    giants_right = [
        ("SHANNON & RISSANEN", "Finite-Bit Information & MDL\nEvery Claim Pays Its Bit-Cost", (1.58, 0.78), "#FBBF24", "0:30"),
        ("TURING, McCARTHY & RAMANUJAN", "Discrete Rules, Homoiconic GraphLan\n& Sparse Symbolic Identities", (1.68, 0.22), "#FB923C", "0:40"),
        ("PEARL & BRAESS (+ ASTRA)", "Oblique Interventions, Decoy Pruning\n& Dimension-Free Countermodels", (1.54, -0.34), "#F472B6", "0:50"),
    ]

    # Unified Kintsugi Sphere center at bottom of wormhole!
    u_xy = (0.0, -0.84)

    # Streamlines flowing from EVERY giant -> through the wormhole throat -> into the Unified Kintsugi Sphere!
    for name, desc, (gx, gy), col, ts in giants_left:
        p_in = (-0.16, 0.18 + 0.12 * gy)
        c1 = _bezier((gx + 0.36, gy), p_in, (gx + 0.85, gy + 0.05), (-0.52, 0.22), 70)
        c2 = _bezier(p_in, (u_xy[0] - 0.12, u_xy[1] + 0.22), (-0.06, -0.18), (-0.20, -0.45), 60)
        for pts in (c1, c2):
            ax.plot(pts[:, 0], pts[:, 1], color=col, lw=5.5, alpha=0.14, zorder=4)
            ax.plot(pts[:, 0], pts[:, 1], color=col, lw=1.9, alpha=0.88, zorder=5)
        # Giant Plaque
        box = patches.FancyBboxPatch((gx - 0.56, gy - 0.18), 1.12, 0.36, boxstyle="round,pad=0.03,rounding_size=0.07",
                                     facecolor="#0B1324", edgecolor=col, lw=1.8, alpha=0.94, zorder=7)
        ax.add_patch(box)
        ax.text(gx, gy + 0.075, f"[{ts}]  {name}", color=col, fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=8)
        ax.text(gx, gy - 0.065, desc, color="#E2E8F0", fontsize=7.6, ha="center", va="center", zorder=8)

    for name, desc, (gx, gy), col, ts in giants_right:
        p_in = (0.16, 0.18 + 0.12 * gy)
        c1 = _bezier((gx - 0.36, gy), p_in, (gx - 0.85, gy + 0.05), (0.52, 0.22), 70)
        c2 = _bezier(p_in, (u_xy[0] + 0.12, u_xy[1] + 0.22), (0.06, -0.18), (0.20, -0.45), 60)
        for pts in (c1, c2):
            ax.plot(pts[:, 0], pts[:, 1], color=col, lw=5.5, alpha=0.14, zorder=4)
            ax.plot(pts[:, 0], pts[:, 1], color=col, lw=1.9, alpha=0.88, zorder=5)
        box = patches.FancyBboxPatch((gx - 0.58, gy - 0.18), 1.16, 0.36, boxstyle="round,pad=0.03,rounding_size=0.07",
                                     facecolor="#141020", edgecolor=col, lw=1.8, alpha=0.94, zorder=7)
        ax.add_patch(box)
        ax.text(gx, gy + 0.075, f"[{ts}]  {name}", color=col, fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=8)
        ax.text(gx, gy - 0.065, desc, color="#F1F5F9", fontsize=7.5, ha="center", va="center", zorder=8)

    # =========================================================================
    # 3. THE UNIFIED BEAUTIFUL KINTSUGI SPHERE (WITH DELIBERATE GOLDEN CRACK!)
    # =========================================================================
    cx, cy = u_xy
    for rad, alp, col in [(0.48, 0.10, "#FBBF24"), (0.39, 0.18, "#38BDF8"), (0.33, 0.96, "#0B1222")]:
        ax.add_patch(patches.Circle((cx, cy), rad, facecolor=col, edgecolor="#FDE68A" if rad < 0.35 else "none", lw=2.2, alpha=alp, zorder=7))

    # Inner harmonic D=3 triple-ring braid inside the sphere
    ang = np.linspace(0, 2 * np.pi, 200)
    for k_r, (rot, col) in enumerate([(0.0, "#38BDF8"), (2.094, "#FB923C"), (4.188, "#C084FC")]):
        rx_e, ry_e = 0.27, 0.11
        ex = rx_e * np.cos(ang)
        ey = ry_e * np.sin(ang)
        xr = cx + ex * math.cos(rot) - ey * math.sin(rot)
        yr = cy + ex * math.sin(rot) + ey * math.cos(rot)
        ax.plot(xr, yr, color=col, lw=1.6, alpha=0.78, zorder=8)

    # THE DELIBERATE GOLDEN KINTSUGI CRACK RUNNING STRAIGHT THROUGH THE UNIFIED SPHERE!
    crack_x = np.array([-0.28, -0.15, -0.05, 0.04, 0.16, 0.29]) + cx
    crack_y = np.array([ 0.16,  0.07,  0.11, -0.06, -0.02, -0.17]) + cy
    # Branching gold hairlines
    br1_x = np.array([-0.05, -0.02, 0.08]) + cx
    br1_y = np.array([ 0.11,  0.22, 0.27]) + cy
    br2_x = np.array([ 0.04, -0.09, -0.18]) + cx
    br2_y = np.array([-0.06, -0.17, -0.23]) + cy
    for (kx, ky) in [(crack_x, crack_y), (br1_x, br1_y), (br2_x, br2_y)]:
        ax.plot(kx, ky, color="#F59E0B", lw=7.0, alpha=0.28, zorder=9)
        ax.plot(kx, ky, color="#FDE68A", lw=2.3, alpha=0.98, zorder=10)

    ax.text(cx, cy - 0.42, "THE UNIFIED KINTSUGI ENGINE  ·  META-MOLTKE · D=3 · 395 BITS · JTSOFT-1984", color="#FDE68A", fontsize=9.6, fontweight="bold", ha="center", zorder=11)
    ax.text(cx, cy - 0.505, "\"Not sterile perfection — alive because gold runs through the seam between Continuity and Code.\"", color="#CBD5E1", fontsize=8.4, style="italic", ha="center", zorder=11)

    # =========================================================================
    # 4. BOTTOM TIMELINE FOR THE 102-SECOND GRAND CONCERTO
    # =========================================================================
    ax_t = fig.add_axes([0.032, 0.040, 0.936, 0.115], facecolor="#0B1221")
    for sp in ax_t.spines.values():
        sp.set_color("#1E293B")
    ax_t.set_xlim(0, 102)
    ax_t.set_ylim(0, 1)
    ax_t.set_yticks([])
    ax_t.set_xticks([0, 12, 22, 30, 40, 50, 58, 70, 88, 102])
    ax_t.set_xticklabels(["0:00", "0:12", "0:22", "0:30", "0:40", "0:50", "0:58", "1:10", "1:28", "1:42"], color="#CBD5E1", fontsize=8.5, family="DejaVu Sans Mono")
    ax_t.set_title("Grand Concerto Map:  \"Through the Wormhole on the Shoulders of Giants (With Gold in the Cracks)\"  —  102 s Stereo Master", color="#FDE68A", fontsize=9.8, fontweight="bold", pad=5)

    segs = [
        (0, 12, "#0369A1", "Euler &\nRiemann\n(L2 Choir)"),
        (12, 22, "#0E7490", "Moltke\n(Global\nIntent)"),
        (22, 30, "#4338CA", "Wilson &\nEigen\n(RG Scale)"),
        (30, 40, "#B45309", "Shannon &\nRissanen\n(MDL SID)"),
        (40, 50, "#C2410C", "Turing &\nRamanujan\n(GraphLan)"),
        (50, 58, "#9D174D", "Pearl &\nBraess\n(Oblique)"),
        (58, 70, "#6D28D9", "THE WORMHOLE\nTRAVERSAL\n(All 6 Collide!)"),
        (70, 88, "#D97706", "UNIFIED KINTSUGI SYMPHONY\n(D-Major · All Giants Together\n+ Drop-D Metal & Solo Cello)"),
        (88, 102, "#0F766E", "THE GOLDEN CRACK\n(G#→A Blue Seam\n& $87 SID Sparkle)"),
    ]
    for s0, s1, col, txt in segs:
        rect = patches.FancyBboxPatch((s0 + 0.35, 0.12), (s1 - s0) - 0.70, 0.76, boxstyle="round,pad=0.02,rounding_size=0.05",
                                      facecolor=col, edgecolor="#F8FAFC", lw=0.65, alpha=0.84)
        ax_t.add_patch(rect)
        ax_t.text(0.5 * (s0 + s1), 0.50, txt, color="#F8FAFC", ha="center", va="center", fontsize=7.0, fontweight="bold")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=240, facecolor="#060912")
    plt.close(fig)
    print(f"Rendered Shoulders of Giants art poster -> {OUT_PNG}")


if __name__ == "__main__":
    main()
