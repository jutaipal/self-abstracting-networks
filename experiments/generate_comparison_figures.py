"""Generate 3 airy 2-panel 300-DPI Nature-style figures for SAN_vs_Manual_ZeroShot_Comparison_Report.pdf."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_AMBER = "#E69F00"
C_PURPLE = "#7C3AED"
C_SLATE = "#64748B"
C_INK = "#1E293B"
C_GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.9,
    "axes.titlesize": 9.6,
    "axes.labelsize": 8.8,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.85,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 7.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _panel_label(ax, letter: str, x: float = -0.15, y: float = 1.06) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12.0, fontweight="bold", color=C_INK, va="bottom", ha="left")


def make_cmp_fig1(d: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.60),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.40},
    )

    # --- Panel a: 18 Strictly Cluster-Disjoint Proteins (19,784 mutants, unseen by BOTH stacks!) ---
    disj = d["scoreboard_strict_disjoint_20_proteins"]
    order = [
        ("SAN_PureBiophys_ASA", "SAN 40p\n(auto)", C_SKY),
        ("f_BB_NoASA", "f_BB\n(228k)", C_SLATE),
        ("Published_SaProtdG", "SaProtdG\n(650M)", C_AMBER),
        ("Published_ThermoMPNN", "Thermo-\nMPNN", C_AMBER),
        ("Published_ESM3dG", "ESM3dG\n(1.4B)", C_AMBER),
        ("ThermoStack_A2_3D", "TStack\nA2 (3D)", C_BLUE),
        ("ThermoStack_Grand", "TStack\nGrand", C_GREEN),
    ]
    x = np.arange(len(order))
    maes = [disj[k]["prot_mae"] for k, _, _ in order]
    rhos = [disj[k]["prot_rho"] for k, _, _ in order]
    cols = [c for _, _, c in order]
    ax1.yaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    ax1.set_axisbelow(True)
    bars = ax1.bar(x, maes, width=0.58, color=cols, edgecolor="none", zorder=3)
    ax1.set_ylim(0.42, 0.67)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l, _ in order], fontsize=7.4)
    ax1.set_ylabel("Per-protein MAE (kcal/mol; lower = better)")
    ax1.set_title("18 strictly cluster-disjoint proteins (unseen by both)", pad=10, color="#334155")
    _panel_label(ax1, "a", x=-0.16, y=1.06)
    for b, m_v, r_v in zip(bars, maes, rhos):
        ax1.text(
            b.get_x() + b.get_width() / 2, m_v + 0.006,
            f"{m_v:.3f}\nρ={r_v:.2f}",
            ha="center", va="bottom", fontsize=6.9,
            fontweight="bold" if m_v <= 0.515 else "normal", color=C_INK,
        )

    # --- Panel b: Overfit & Memorization Detector Map (StdRat vs Nat-DN Scaffold Gap) ---
    od = d["overfit_memorization_detector"]
    pts = [
        ("ThermoStack_Grand", "TStack Grand\n(0 flags)", C_GREEN, "o", (-10, 34)),
        ("ThermoStack_A2_3D", "TStack A2 3D\n(0 flags)", C_BLUE, "s", (-102, -32)),
        ("Published_ThermoMPNN", "ThermoMPNN\n(0 flags)", "#0F766E", "D", (12, -16)),
        ("SAN_PureBiophys_ASA", "SAN 40p\n(3 flags)", C_SKY, "^", (-66, 16)),
        ("f_BB_NoASA", "f_BB MLP\n(2 flags)", C_SLATE, "v", (-86, -8)),
        ("Published_ESM3dG", "ESM3dG (2 flags)", C_AMBER, "P", (-96, -12)),
        ("Published_SaProtdG", "SaProtdG (2 flags)", C_VERM, "X", (-98, 7)),
        ("Published_ProteinDPO", "ProteinDPO\n(2 flags)", "#B91C1C", "h", (10, -14)),
    ]
    # Shaded "CLEAN physics-faithful zone" (StdRat 0.80..1.05, |Nat-DN| <= 0.04)
    ax2.axhspan(-0.04, 0.04, xmin=0.64, xmax=0.92, color="#ECFDF5", alpha=0.9, zorder=0)
    ax2.axvline(1.0, color="#94A3B8", ls=":", lw=0.9, zorder=1)
    ax2.axhline(0.0, color="#94A3B8", ls=":", lw=0.9, zorder=1)
    ax2.yaxis.grid(True, color=C_GRID, lw=0.6, zorder=0)
    ax2.set_axisbelow(True)

    for k, lbl, col, mk, (dx, dy) in pts:
        xr = od[k]["effect_std_ratio"]
        yr = od[k]["familiarity_mae_gap"]
        ax2.scatter(xr, yr, color=col, marker=mk, s=56, edgecolor="white", linewidth=0.6, zorder=5)
        ax2.annotate(
            lbl, (xr, yr), xytext=(dx, dy), textcoords="offset points", fontsize=6.7, color=C_INK,
            fontweight="bold" if "ThermoStack_Grand" in k else "normal",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6) if abs(dx) > 45 or abs(dy) > 22 else None,
        )

    ax2.text(0.89, 0.030, "CLEAN zone", fontsize=6.8, color=C_GREEN, fontweight="bold", ha="center")
    ax2.set_xlim(0.16, 1.18)
    ax2.set_ylim(-0.068, 0.168)
    ax2.set_xlabel("Effect dynamic range ratio (StdRat; ideal = 1.0)")
    ax2.set_ylabel("Natural − De Novo MAE gap (kcal/mol)")
    ax2.set_title("Overfit & memorization detector map", pad=10, color="#334155")
    _panel_label(ax2, "b", x=-0.18, y=1.06)

    fig.savefig(FIG_DIR / "cmp_fig1_disjoint_and_overfit.png", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def make_cmp_fig2(d: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.55),
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.38},
    )

    # --- Panel a: Strict LOCO Orthogonality (All 28 Proteins: MAE & CatRes progression) ---
    o28 = d["orthogonality_thermostack_vs_san"]["all_28_proteins"]
    sb28 = d["scoreboard_all_28_proteins"]
    lbls = ["SAN 40p\n(auto)", "ESM3dG\n(1.4B)", "ThermoStack\n(LOCO)", "ThermoStack\n+ SAN40", "ThermoStack\n+ ESM3dG"]
    maes = [
        sb28["SAN_PureBiophys_ASA"]["prot_mae"],
        sb28["Published_ESM3dG"]["prot_mae"],
        o28["loco_ts_only"]["prot_mae"],
        o28["loco_ts_plus_san40"]["prot_mae"],
        o28["loco_ts_plus_esm3dg"]["prot_mae"],
    ]
    cres = [
        100.0 * sb28["SAN_PureBiophys_ASA"]["cat_resistance_2kcal"],
        100.0 * sb28["Published_ESM3dG"]["cat_resistance_2kcal"],
        100.0 * o28["loco_ts_only"]["cat_res"],
        100.0 * o28["loco_ts_plus_san40"]["cat_res"],
        100.0 * o28["loco_ts_plus_esm3dg"]["cat_res"],
    ]
    cols = [C_SKY, C_AMBER, C_BLUE, C_GREEN, C_PURPLE]
    x = np.arange(len(lbls))
    ax1.yaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    ax1.set_axisbelow(True)
    bars = ax1.bar(x, maes, width=0.52, color=cols, edgecolor="none", zorder=3)
    ax1.set_ylim(0.40, 0.67)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=7.6)
    ax1.set_ylabel("Per-protein MAE (kcal/mol; lower = better)")
    ax1.set_title("Strict 17-cluster LOCO orthogonality blends", pad=10, color="#334155")
    _panel_label(ax1, "a", x=-0.16, y=1.06)
    for b, m_v, cr in zip(bars, maes, cres):
        ax1.text(
            b.get_x() + b.get_width() / 2, m_v + 0.006,
            f"{m_v:.3f}\n{cr:.2f}%",
            ha="center", va="bottom", fontsize=7.1,
            fontweight="bold" if m_v <= 0.493 else "normal", color=C_INK,
        )
    ax1.text(
        2.5, 0.635,
        "partial r(SAN | TS) = +0.20 (Disj18)\npartial r(ESM | TS) = +0.38",
        ha="center", va="center", fontsize=7.2, color=C_INK,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec=C_GRID, lw=0.8),
    )

    # --- Panel b: Asymmetric Sign Inversion (Stabilizing vs Destabilizing) ---
    od = d["overfit_memorization_detector"]
    m_ord = [
        ("SAN_PureBiophys_ASA", "SAN 40p"),
        ("f_BB_NoASA", "f_BB MLP"),
        ("Published_ThermoMPNN", "ThermoMPNN"),
        ("ThermoStack_Grand", "ThermoStack"),
        ("Published_ESM3dG", "ESM3dG"),
        ("Published_SaProtdG", "SaProtdG"),
    ]
    xb = np.arange(len(m_ord))
    stab = [100.0 * od[k]["pos_sign_inversion_rate"] for k, _ in m_ord]
    dest = [100.0 * od[k]["neg_sign_inversion_rate"] for k, _ in m_ord]
    w = 0.36
    ax2.yaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    ax2.set_axisbelow(True)
    b1 = ax2.bar(xb - w / 2, stab, width=w, color=C_BLUE, label="Stabilizing sign inv. (y≥+0.5)", zorder=3)
    b2 = ax2.bar(xb + w / 2, [v * 10.0 for v in dest], width=w, color=C_VERM, label="Destab. sign inv. ×10 (y≤−1.0)", zorder=3)
    ax2.set_ylim(0, 108)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([l for _, l in m_ord], fontsize=7.5, rotation=18, ha="right")
    ax2.set_ylabel("Sign-inversion rate (%)")
    ax2.set_title("Asymmetric sign inversion (prior vs. over-optimism)", pad=10, color="#334155")
    _panel_label(ax2, "b", x=-0.16, y=1.06)
    for b, v in zip(b1, stab):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.9, color=C_BLUE, fontweight="bold")
    for b, v in zip(b2, dest):
        ax2.text(b.get_x() + b.get_width() / 2, v * 10.0 + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, color=C_VERM, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.1)

    fig.savefig(FIG_DIR / "cmp_fig2_orthogonality_and_symmetry.png", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def make_cmp_fig3_hasa() -> None:
    """Clean Nature-style architectural schematic of HASA (Hierarchical Agentic Self-Abstractor)."""
    fig, ax = plt.subplots(figsize=(10.2, 3.70))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.70)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc=C_INK, lw=1.2):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08", fc=fc, ec=ec, lw=lw, zorder=2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=7.9, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h - 0.34, body, ha="center", va="top", fontsize=6.8, color="#334155", linespacing=1.26, zorder=3)

    def arrow(x1, y1, x2, y2, col="#475569"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.5,head_width=2.8", color=col, lw=1.1, zorder=4)
        ax.add_patch(a)

    # Tier 0 — Auftragstaktik Commander & Inviolable Vaults
    box(
        0.15, 2.90, 9.90, 0.70,
        "TIER 0 · COMMANDER INTENT (Auftragstaktik) & INVIOLABLE GATES",
        "Mission objective + locked multi-vault benchmarks (MegaScale, S669, Ssym, FireProt, Domainome) · Hard invariants (0-leakage, exact antisymmetry)\n"
        "Immutable authorities: Law-2 Kraft Destructor (san.guards) · Overfit/Memorization Detector (san.eval) · 'Nothing below Tier 0 is sacred.'",
        fc="#EEF2FF", ec="#1E3A8A", tc="#1E3A8A", lw=1.35,
    )

    # Tier 1 — Strategic Meta-Auditor (reasoning_helper + Overfit Detector)
    box(
        0.15, 1.94, 9.90, 0.68,
        "TIER 1 · STRATEGIC META-AUDITOR (reasoning_helper F03–F47 + Overfit Detector Router)",
        "Diagnoses bottleneck after every round and dispatches mission-command sub-goals (NOT micro-managed tactics):\n"
        "r_BB > 5% → 2A Symbolic ASA   |   r_BB < 3.5% & high MAE → 2B Prior Scout   |   Symmetry/Overfit Flag → 2C Reformulator   |   Stall/Slop → 2D Visionary",
        fc="#F0FDFA", ec=C_GREEN, tc="#065F46", lw=1.25,
    )
    arrow(5.10, 2.84, 5.10, 2.68, "#1E3A8A")

    # Tier 2 — 4 Autonomous Mission-Command Specialists
    w2 = 2.34
    gap = 0.18
    x0 = 0.15
    specs = [
        ("2A · Symbolic ASA", "SANSession + r_BB critic\nKraft MDL explicit laws\n4p physical σ calibration", "#E0F2FE", C_BLUE),
        ("2B · Cross-Repo Scout", "Recruit 3D atomic/water/\nrotamer/PLM/hypersphere\npillars (ThermoStack)", "#ECFDF5", C_GREEN),
        ("2C · Symmetry & Loss", "Enforce f(mut)−f(wt),\nall-pairs permutations,\nTobit NLL & degron head", "#FEF3C7", "#B45309"),
        ("2D · Visionary & Audit", "san.visionary Warp-11\nAdviceDeviation anti-slop\nExternal vault red-team", "#FCE7F3", "#9D174D"),
    ]
    for i, (t, b, fc, ec) in enumerate(specs):
        xi = x0 + i * (w2 + gap)
        box(xi, 0.86, w2, 0.82, t, b, fc=fc, ec=ec, tc=ec, lw=1.1)
        arrow(xi + w2 / 2, 1.88, xi + w2 / 2, 1.74, ec)
        arrow(xi + w2 / 2, 0.80, xi + w2 / 2, 0.64, "#475569")

    # Tier 3 — Bidirectional Crystal <-> Fluid Consolidator
    box(
        0.15, 0.06, 9.90, 0.52,
        "TIER 3 · BIDIRECTIONAL CRYSTAL ↔ FLUID CONSOLIDATOR  (All proposals return to Tier 0 Kraft + Overfit Gates)",
        "Fuses high-accuracy multi-pillar ensemble (Fluid: ThermoStack-SAN) with compact whitened laws & physical σ (Crystal: SAN 40p) + logs OPEN_WALLS",
        fc="#F8FAFC", ec="#334155", tc=C_INK, lw=1.2,
    )

    fig.savefig(FIG_DIR / "cmp_fig3_hasa_architecture.png", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    d = json.loads((RESULTS_DIR / "san_vs_manual_thermostack_comparison.json").read_text())
    make_cmp_fig1(d)
    make_cmp_fig2(d)
    make_cmp_fig3_hasa()
    print("Generated all 3 comparison + HASA figures in", FIG_DIR)


if __name__ == "__main__":
    main()
