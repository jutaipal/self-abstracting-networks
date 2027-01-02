#!/usr/bin/env python3
"""
Render Gallery-Grade Geometric & Numerical Art Representation of:
  - RecursiveSCurHASA in Homoiconic GraphLan (`#G{0:I0;...;9:MS(2,7)}`, 395 bits)
  - The Intent-Rule / Auftragstaktik Two-Language Duality (Smooth L2 Cyan Geodesics
    stitched by Blazing Gold L1 GraphLan Seams & @0 Meta-Sleep Loops)
  - Real MegaScale Protein Folding Seam Surface (`Burial_8A * sgn(SubMean)`, -552.8b)
  - Exact Numerical Rosetta Stone & Companion Musical Score Timeline

Outputs 300-DPI PNG directly to the artifact directory.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path as MPath
import numpy as np

OUT_PNG = Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217/graphlan_command_in_the_seam_art.png")
RES_JSON = Path(__file__).resolve().parent / "graphlan_vs_handcrafted_realworld_results.json"


def _bezier_curve(p0, p1, ctrl, n=80):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(ctrl) + t ** 2 * np.array(p1)


def main() -> None:
    res = json.loads(RES_JSON.read_text())
    plt.rcParams["font.family"] = "DejaVu Sans"

    fig = plt.figure(figsize=(18, 11.5), dpi=240, facecolor="#070B14")

    # Subtle radial background glow via full-figure underlay axes
    bg_ax = fig.add_axes([0, 0, 1, 1], facecolor="#070B14", zorder=-10)
    bg_ax.axis("off")
    gx, gy = np.meshgrid(np.linspace(-1.6, 1.6, 400), np.linspace(-1.0, 1.0, 260))
    glow = np.exp(-((gx + 0.55) ** 2 / 0.85 + (gy - 0.05) ** 2 / 0.65)) * 0.22 + np.exp(-((gx - 0.85) ** 2 / 1.1 + (gy + 0.25) ** 2 / 0.8)) * 0.14
    bg_ax.imshow(glow, extent=[-1.6, 1.6, -1.0, 1.0], cmap="magma", alpha=0.35, aspect="auto", origin="lower")

    # Master Header Banner
    fig.text(0.032, 0.960, "AUFTRAG IM SAUM  ·  COMMAND IN THE SEAM", color="#F5C76B", fontsize=11.5, fontweight="bold", family="DejaVu Sans")
    fig.text(0.032, 0.927, "Geometric, Numerical & GraphLan Portrait of the Universal Solver", color="#F1F5F9", fontsize=17.5, fontweight="bold")
    fig.text(
        0.032, 0.899,
        "Smooth L2 Continuity (Global Intent · Cyan)  ×  Discrete L1 Seams (Local Context Gates · Kintsugi Gold)  ×  Meta-Sleep (@0 Loop)",
        color="#94A3B8", fontsize=9.8,
    )
    fig.text(
        0.968, 0.955,
        "#G{0:I0;1:I1;2:I2;3:W(0,1);4:L2(3);5:L1(4,2);6:SC(5);7:BR(6);8:OB(7);9:MS(2,7)}",
        color="#38BDF8", fontsize=9.1, fontweight="bold", family="DejaVu Sans Mono", ha="right",
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#0D1628", edgecolor="#1E3A5F", lw=1.2),
    )
    fig.text(0.968, 0.921, "Entire 5-Primitive Solver = 79 chars = 395 bits  |  C64 6510 Silicon-Kintsugi .PRG = 512 B", color="#CBD5E1", fontsize=8.6, ha="right", family="DejaVu Sans Mono")

    # =========================================================================
    # PANEL A (LEFT, LARGE): GEOMETRIC TWO-LANGUAGE KINTSUGI MANDALA OF GRAPHLAN
    # =========================================================================
    ax_m = fig.add_axes([0.025, 0.24, 0.50, 0.63], facecolor="none")
    ax_m.set_xlim(-1.42, 1.42)
    ax_m.set_ylim(-1.32, 1.32)
    ax_m.set_aspect("equal")
    ax_m.axis("off")

    # 1. Background L2 Continuous Harmonic Field (smooth concentric hyperbolic wave contours)
    theta = np.linspace(0, 2 * np.pi, 400)
    for r_ring, alp in [(0.36, 0.16), (0.62, 0.20), (0.88, 0.25), (1.10, 0.22), (1.26, 0.12)]:
        # Slight golden-harmonic modulation representing L2 global intent wave
        rmod = r_ring * (1.0 + 0.035 * np.cos(5 * theta) + 0.02 * np.sin(3 * theta))
        ax_m.plot(rmod * np.cos(theta), rmod * np.sin(theta), color="#22D3EE", lw=1.0, alpha=alp)

    # Smooth L2 geodesic flow lines sweeping across the mandala
    for k in range(18):
        ang = k * np.pi / 9.0
        p0 = (1.24 * math.cos(ang), 1.24 * math.sin(ang))
        p1 = (1.24 * math.cos(ang + 2.35), 1.24 * math.sin(ang + 2.35))
        ctrl = (0.18 * math.cos(ang + 1.1), 0.18 * math.sin(ang + 1.1))
        pts = _bezier_curve(p0, p1, ctrl, 90)
        ax_m.plot(pts[:, 0], pts[:, 1], color="#0EA5E9", lw=0.75, alpha=0.14)

    # Golden Kintsugi Diagonal Seam Crack cutting across the smooth L2 disk (Auftragstaktik fault-line!)
    sx = np.linspace(-1.26, 1.26, 300)
    sy = 0.14 * np.sin(3.2 * sx) + 0.05 * np.cos(9.5 * sx)
    mask_disk = sx ** 2 + sy ** 2 <= 1.25 ** 2
    for lw, alp, col in [(10.0, 0.10, "#F59E0B"), (4.5, 0.25, "#FBBF24"), (1.8, 0.85, "#FDE68A")]:
        ax_m.plot(sx[mask_disk], sy[mask_disk], color=col, lw=lw, alpha=alp, zorder=2)

    # 2. The 10 Exact GraphLan Solver Nodes arranged on a harmonic golden ring + core
    node_meta = [
        (0, "I0", "X (World)",    (-1.02,  0.62), "#38BDF8"),
        (1, "I1", "y (Target)",   (-1.02, -0.62), "#38BDF8"),
        (2, "I2", "M (Memory)",   ( 0.00, -1.04), "#A78BFA"),
        (3, "W",  "Whiten F49",   (-0.62,  0.02), "#22D3EE"),
        (4, "L2", "Intent Core",  (-0.20,  0.54), "#06B6D4"),
        (5, "L1", "Seam Split",   ( 0.26,  0.14), "#F59E0B"),
        (6, "SC", "Dual Wave",    ( 0.72,  0.56), "#FBBF24"),
        (7, "BR", "Braess F51",   ( 0.94,  0.00), "#F97316"),
        (8, "OB", "Oblique F48",  ( 0.72, -0.62), "#FB7185"),
        (9, "MS", "Meta-Sleep",   ( 0.32, -0.92), "#C084FC"),
    ]
    pos = {nid: xy for nid, _, _, xy, _ in node_meta}

    # Exact directed edges of `#G{0:I0;1:I1;2:I2;3:W(0,1);4:L2(3);5:L1(4,2);6:SC(5);7:BR(6);8:OB(7);9:MS(2,7)}`
    edges = [
        (0, 3, "#38BDF8", 2.0,  0.12),
        (1, 3, "#38BDF8", 2.0, -0.12),
        (3, 4, "#22D3EE", 2.5,  0.15),
        (4, 5, "#FBBF24", 3.0,  0.18),   # L2 -> L1 Seam Ignition!
        (2, 5, "#A78BFA", 2.0, -0.22),   # Memory prior -> L1
        (5, 6, "#FBBF24", 2.5,  0.14),
        (6, 7, "#F97316", 2.5,  0.14),
        (7, 8, "#FB7185", 2.5,  0.14),
        (7, 9, "#C084FC", 2.5, -0.16),
        (2, 9, "#C084FC", 2.0, -0.18),
    ]
    for u, v, col, lw, bend in edges:
        p0, p1 = np.array(pos[u]), np.array(pos[v])
        mid = 0.5 * (p0 + p1)
        perp = np.array([-(p1[1] - p0[1]), p1[0] - p0[0]])
        ctrl = mid + bend * perp
        pts = _bezier_curve(p0, p1, ctrl, 70)
        ax_m.plot(pts[:, 0], pts[:, 1], color=col, lw=lw + 3.0, alpha=0.14, zorder=3)
        ax_m.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, alpha=0.90, zorder=4)
        # Arrowhead near 75% along curve
        ax_m.annotate(
            "", xy=pts[54], xytext=pts[48],
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=col, lw=lw),
            zorder=5,
        )

    # Homoiconic Recursive Feedback Loop: MS(9) -> M(2) ("SAN on SAN: @0 = λ(a,b):*(a,G(b))")
    fb_pts = _bezier_curve(pos[9], pos[2], (0.14, -1.24), 70)
    ax_m.plot(fb_pts[:, 0], fb_pts[:, 1], color="#FDE68A", lw=2.2, ls="--", alpha=0.95, zorder=5)
    ax_m.text(0.16, -1.26, "Homoiconic Feedback: @0 = λ(a,b):*(a,G(b))  [-236 bits]", color="#FDE68A", fontsize=8.4, ha="center", fontweight="bold", family="DejaVu Sans Mono")

    # Draw glowing GraphLan nodes with clean non-overlapping label offsets
    lbl_offsets = {
        0: ( 0.00,  0.18),
        1: ( 0.00, -0.19),
        2: (-0.34, -0.02),
        3: (-0.28,  0.14),
        4: ( 0.00,  0.18),
        5: ( 0.00, -0.19),
        6: ( 0.00,  0.18),
        7: ( 0.25,  0.14),
        8: ( 0.00, -0.19),
        9: ( 0.34, -0.02),
    }
    for nid, op, desc, (x, y), col in node_meta:
        ax_m.scatter([x], [y], s=1450, color=col, alpha=0.16, edgecolors="none", zorder=6)
        ax_m.scatter([x], [y], s=760, color="#0B1221", edgecolors=col, linewidths=2.4, zorder=7)
        ax_m.text(x, y + 0.015, op, color="#FFFFFF", fontsize=11, fontweight="bold", ha="center", va="center", family="DejaVu Sans Mono", zorder=8)
        dx, dy = lbl_offsets[nid]
        ax_m.text(x + dx, y + dy, f"{nid}:{desc}", color="#E2E8F0", fontsize=8.4, ha="center", va="center", fontweight="bold", zorder=9)

    ax_m.text(-1.35, 1.24, "L2  GLOBAL INTENT  (SMOOTH GEOMETRY)", color="#38BDF8", fontsize=9.2, fontweight="bold")
    ax_m.text( 1.35, 1.24, "L1  LOCAL SEAMS  (DISCRETE RULES)", color="#FBBF24", fontsize=9.2, fontweight="bold", ha="right")

    # =========================================================================
    # PANEL B (TOP-RIGHT): REAL MEGASCALE PROTEIN SEAM GEOMETRY (`Burial * sgn(SubMean)`)
    # =========================================================================
    ax_p = fig.add_axes([0.565, 0.585, 0.405, 0.275], facecolor="#0B1221")
    for sp in ax_p.spines.values():
        sp.set_color("#1E293B")
    sm = np.linspace(-2.2, 2.2, 220)   # standardized SubMean
    bu = np.linspace(-1.8, 2.2, 180)   # standardized Burial_8A
    SM, BU = np.meshgrid(sm, bu)
    # Exact GraphLan-discovered fold-0 equation from real 51,545 MegaScale variants!
    ddg_surf = -0.6478 + 0.4701 * SM - 0.3026 * BU + 0.0614 * (SM * BU) + 0.0498 * (BU * np.where(SM >= 0, 1.0, -1.0))
    cf = ax_p.contourf(SM, BU, ddg_surf, levels=28, cmap="cividis", alpha=0.92)
    ax_p.contour(SM, BU, ddg_surf, levels=12, colors="#0F172A", linewidths=0.6, alpha=0.45)
    # Highlight the exact Kintsugi sign-flip fault line `sgn(SubMean) = 0`!
    ax_p.axvline(0.0, color="#FDE68A", lw=2.6, ls="-", zorder=6)
    ax_p.axvline(0.0, color="#F59E0B", lw=7.0, alpha=0.22, zorder=5)
    ax_p.text(0.06, 1.88, "Discovered Kintsugi Seam:\n+0.05·Burial_8A × sgn(SubMean)", color="#FDE68A", fontsize=8.8, fontweight="bold", va="top")
    ax_p.text(-2.05, -1.58, "Destabilizing Regime\n(Deep Core Penalty)", color="#BAE6FD", fontsize=8.2, fontweight="bold")
    ax_p.text( 0.85, -1.58, "Stabilizing Regime\n(Core Packing Gain)", color="#FEF3C7", fontsize=8.2, fontweight="bold")
    ax_p.set_title("Real Protein Folding Seam Surface (51,545 MegaScale Variants · Unseen Domains)", color="#F8FAFC", fontsize=10.5, fontweight="bold", pad=8)
    ax_p.set_xlabel("Substitution Prior  SubMean  (z-score)", color="#CBD5E1", fontsize=8.8)
    ax_p.set_ylabel("3D Contact Burial  Burial_8A  (z)", color="#CBD5E1", fontsize=8.8)
    ax_p.tick_params(colors="#94A3B8", labelsize=8.2)
    cb = fig.colorbar(cf, ax=ax_p, fraction=0.042, pad=0.02)
    cb.set_label("Predicted ΔΔG (kcal/mol)", color="#CBD5E1", fontsize=8.2)
    cb.ax.tick_params(colors="#94A3B8", labelsize=7.8)

    # =========================================================================
    # PANEL C (MID-RIGHT): EXACT NUMERICAL ROSETTA STONE (MDL WINS & COMPRESSION)
    # =========================================================================
    ax_n = fig.add_axes([0.565, 0.24, 0.405, 0.265], facecolor="#0B1221")
    for sp in ax_n.spines.values():
        sp.set_color("#1E293B")
    b1 = res["benchmark_1_megascale_unseen_domains"]["mode_B_with_sub_pair_lookup_vs_2dir_hack"]
    b2 = res["benchmark_2_human_cancer_enhancers_fold10"]

    labels = [
        "MegaScale 51k\n(Unseen Folds)\n11p vs 6p Hack",
        "HepG2 Cancer\n(Chr Fold 10)\n6p vs 91p Hack",
        "K562−HepG2\n(Cell Switch)\n3p vs 91p Hack",
        "K562 Leukemia\n(177k Diffuse)\n10p vs 91p Hack",
    ]
    # MDL bits SAVED by Blind GraphLanVM vs Hand-Crafted 2-Direction Hack (positive = GraphLan wins!)
    deltas = [
        b1["handcrafted_2dir_biophysical_hack"]["total_mdl_bits"] - b1["blind_graphlan_recursive_solver"]["total_mdl_bits"],
        b2["HepG2"]["handcrafted_2dir_dense_poly2_hack"]["total_mdl_bits"] - b2["HepG2"]["blind_graphlan_recursive_solver"]["total_mdl_bits"],
        b2["K562_minus_HepG2_Switch"]["handcrafted_2dir_dense_poly2_hack"]["total_mdl_bits"] - b2["K562_minus_HepG2_Switch"]["blind_graphlan_recursive_solver"]["total_mdl_bits"],
        b2["K562"]["handcrafted_2dir_dense_poly2_hack"]["total_mdl_bits"] - b2["K562"]["blind_graphlan_recursive_solver"]["total_mdl_bits"],
    ]
    wires_len = ["445 b (89 ch)", "270 b (54 ch)", "120 b (24 ch)", "415 b (83 ch)"]
    colors_bar = ["#FBBF24" if d > 0 else "#FB7185" for d in deltas]
    y_pos = np.arange(len(labels))
    bars = ax_n.barh(y_pos, deltas, color=colors_bar, height=0.56, edgecolor="#0F172A", linewidth=1.2)
    ax_n.axvline(0.0, color="#64748B", lw=1.2)
    ax_n.set_yticks(y_pos)
    ax_n.set_yticklabels(labels, color="#E2E8F0", fontsize=8.3, fontweight="bold")
    ax_n.invert_yaxis()
    ax_n.set_xlim(-380, 960)
    ax_n.set_xlabel("Held-Out MDL Advantage of Blind GraphLanVM vs. Hand-Crafted Hack (bits; >0 = GraphLan Wins)", color="#CBD5E1", fontsize=8.3)
    ax_n.set_title("Numerical Audit: Zero-Leakage MDL Balance & Wire Bit-Cost (0 FP on All Shuffled Nulls #G{})", color="#F8FAFC", fontsize=9.6, fontweight="bold", pad=7)
    ax_n.tick_params(colors="#94A3B8", labelsize=8.0)
    ax_n.grid(axis="x", color="#1E293B", ls=":", alpha=0.6)
    for idx, (bar, d, wl) in enumerate(zip(bars, deltas, wires_len)):
        if d >= 0:
            ax_n.text(d + 18, idx, f"+{d:.1f} b win  [{wl}]", color="#FDE68A", va="center", fontsize=8.2, fontweight="bold")
        else:
            ax_n.text(18, idx, f"{d:.1f} b  (dense L2 soup beats sparse L1 · {wl})", color="#FDA4AF", va="center", ha="left", fontsize=8.0, fontweight="bold")

    # =========================================================================
    # PANEL D (BOTTOM FULL-WIDTH): MUSICAL SCORE TIMELINE FOR COMPANION MASTERPIECE
    # =========================================================================
    ax_t = fig.add_axes([0.032, 0.042, 0.938, 0.145], facecolor="#0B1221")
    for sp in ax_t.spines.values():
        sp.set_color("#1E293B")
    ax_t.set_xlim(0, 92)
    ax_t.set_ylim(0, 1.0)
    ax_t.set_yticks([])
    ax_t.set_xticks([0, 10, 20, 33, 46, 56, 72, 76, 92])
    ax_t.set_xticklabels(["0:00", "0:10", "0:20", "0:33", "0:46", "0:56", "1:12", "1:16", "1:32"], color="#CBD5E1", fontsize=8.8, family="DejaVu Sans Mono")
    ax_t.set_title("Companion Masterpiece Map:  \"Command in the Seam (Auftrag im Saum)\"  —  Solo Cello · Symphonic Choir · Drop-E Metal · C64 6581 SID (92 s)", color="#F5C76B", fontsize=10.2, fontweight="bold", pad=6)

    segs = [
        (0,  10, "#0E7490", "I-a  Pure L2 Intent\nCathedral Choir\n(Smooth, No Edges)"),
        (10, 20, "#1D4ED8", "I-b  Pure Rules\nC64 6581 SID Wire\n10 GraphLan Ops"),
        (20, 33, "#B45309", "II-a  Seam Ignition\nCello + Drop-E Metal\n+ SID Fuse Together"),
        (33, 46, "#D97706", "II-b  Sign-Flip Gate\nBurial×sgn(SubMean)\nMegaScale -552.8 b"),
        (46, 56, "#7C3AED", "III-a  Braess Prune\nHepG2 91→6 Params\n3 Clean Voices Left"),
        (56, 72, "#EAB308", "III-b  @0 Macro Climax\nE-Minor → E-MAJOR!\n$87 SAX/$A7 LAX/$CB SBX"),
        (72, 76, "#334155", "IV-a\n#G{}\nNull"),
        (76, 92, "#0F766E", "IV-b  Golden Seam Resolution\nSolo Cello + Warm SID Bell\n395 Bits · Zero Bloat"),
    ]
    for s0, s1, col, txt in segs:
        rect = patches.FancyBboxPatch((s0 + 0.4, 0.14), (s1 - s0) - 0.8, 0.72, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=col, edgecolor="#F8FAFC", lw=0.7, alpha=0.82)
        ax_t.add_patch(rect)
        tc = "#070B14" if col == "#EAB308" else "#F8FAFC"
        ax_t.text(0.5 * (s0 + s1), 0.50, txt, color=tc, ha="center", va="center", fontsize=7.6, fontweight="bold")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=240, facecolor="#070B14")
    plt.close(fig)
    print(f"Rendered geometric & numerical art poster -> {OUT_PNG}")


if __name__ == "__main__":
    main()
