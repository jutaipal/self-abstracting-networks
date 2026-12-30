"""Generate crisp 300-DPI Nature-style 2-panel figures for the 5-Domain SAN Pilot Report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "cross_domain_pilot"
FIG_DIR = ROOT / "figures" / "cross_domain_pilot"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito / Nature palette
C_H0 = "#94A3B8"      # Slate gray (Additive Ridge)
C_SAN = "#0E7490"     # Deep teal (SAN Default)
C_UNLOCK = "#047857"  # Emerald (SAN Wall-Probe Unlocked)
C_MLP = "#D97706"     # Amber (Black-box MLP)
C_CNN = "#7C3AED"     # Violet (2D CNN on Go)
C_NEG = "#DC2626"     # Crimson (Negative / wall)
C_INK = "#111827"
C_GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8,
    "xtick.color": C_INK,
    "ytick.color": C_INK,
    "text.color": C_INK,
})

SHORT_NAMES = {
    "phys_a_mechanics": "1A. Physics: Mechanics",
    "phys_b_gravity": "1B. Physics: Gravity 1/r²",
    "qm_a_ising_gs": "2A. Quantum: 6q Ising",
    "qm_b_bell_interference": "2B. Quantum: Bell Cos",
    "astro_a_sdss_photoz": "3A. Astro: SDSS Photo-z*",
    "astro_b_exoplanet_eqt": "3B. Astro: NASA T_eq*",
    "chess_a_krk_depth": "4A. Chess: UCI KRK*",
    "chess_b_tactical_eval": "4B. Chess: 8×8 Eval",
    "go_a_liberties_chain": "5A. Go: 5×5 Liberties",
    "go_b_minigo_win": "5B. Go: 5×5 Win (Gini)",
}


def _skill_score(task_summary: dict, arm: str, task_type: str, split: str = "id") -> float:
    m = task_summary[arm][split]
    if task_type == "binary":
        return float(2.0 * m["auroc"] - 1.0)  # Gini skill in [-1, 1]
    return float(max(-0.15, m["r2"]))


def make_figure1(p2: dict) -> Path:
    tasks = p2["tasks"]
    labels = [SHORT_NAMES[t["task_id"]] for t in tasks]
    y_pos = np.arange(len(tasks))[::-1]

    h0_vals = [_skill_score(t["summary"], "H0_Additive_Ridge", t["task_type"]) for t in tasks]
    san_vals = [_skill_score(t["summary"], "SAN_Default_ASA", t["task_type"]) for t in tasks]
    mlp_vals = [_skill_score(t["summary"], "f_BB_MLP", t["task_type"]) for t in tasks]
    cnn_vals = [
        _skill_score(t["summary"], "f_BB_CNN", t["task_type"]) if "f_BB_CNN" in t["summary"] else None
        for t in tasks
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # --- Panel a: In-Distribution Skill Score across all 10 benchmarks ---
    bar_h = 0.24
    ax1.barh(y_pos + bar_h, h0_vals, height=bar_h, color=C_H0, label="Additive Ridge (H0)", zorder=3)
    ax1.barh(y_pos, san_vals, height=bar_h, color=C_SAN, label="SAN Default (blind, Kraft)", zorder=3)
    ax1.barh(y_pos - bar_h, mlp_vals, height=bar_h, color=C_MLP, label="Black-Box MLP", zorder=3)
    for idx, cv in enumerate(cnn_vals):
        if cv is not None:
            ax1.scatter([cv], [y_pos[idx] - bar_h], marker="D", s=34, color=C_CNN, edgecolor="white",
                        linewidth=0.6, zorder=5, label="2D-CNN (Go)" if idx == 8 else None)

    for idx, (sv, mv) in enumerate(zip(san_vals, mlp_vals)):
        ax1.text(max(sv, 0.0) + 0.015, y_pos[idx], f"{sv:.2f}", va="center", ha="left", fontsize=7.2,
                 color=C_SAN, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.0)
    ax1.set_xlim(-0.04, 1.13)
    ax1.set_xlabel("In-Distribution Predictive Skill ($R^2$, or Gini $2\\cdot\\mathrm{AUROC}-1$ for 5B)", fontsize=8.3)
    ax1.axvline(0.0, color="#64748B", linewidth=0.7, zorder=2)
    ax1.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, frameon=True,
               facecolor="white", edgecolor="#CBD5E1", fontsize=7.4)
    ax1.set_title("Out-of-the-Box SAN vs. Baselines (* = Real Public Data)", fontsize=9.0, fontweight="bold", pad=10)
    ax1.text(-0.24, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # --- Panel b: Black-Box Residual Whitening & OOD Error Ratio ---
    # Plot % of r_BB residual variance whitened by SAN (for the 9 regression tasks)
    reg_tasks = [t for t in tasks if t["task_type"] == "regression"]
    r_labels = [SHORT_NAMES[t["task_id"]].split(". ", 1)[1] for t in reg_tasks]
    r_pos = np.arange(len(reg_tasks))[::-1]
    rbb_before = [t["summary"]["H0_Additive_Ridge"]["rbb"]["rbb_var_frac_remaining"] * 100.0 for t in reg_tasks]
    rbb_after = [t["summary"]["SAN_Default_ASA"]["rbb"]["rbb_var_frac_remaining"] * 100.0 for t in reg_tasks]
    n_rules = [t["summary"]["SAN_Default_ASA"]["n_active_rules"] for t in reg_tasks]

    for i in range(len(reg_tasks)):
        b, a = rbb_before[i], rbb_after[i]
        col = C_UNLOCK if a < b - 2.0 else (C_NEG if a > 20.0 else C_H0)
        ax2.plot([b, a], [r_pos[i], r_pos[i]], color=col, linewidth=1.8, zorder=3)
    ax2.scatter(rbb_before, r_pos, s=38, color=C_H0, edgecolor="#334155", linewidth=0.7, zorder=4, label="Before SAN (H0 residual)")
    ax2.scatter(rbb_after, r_pos, s=44, color=C_SAN, edgecolor="white", linewidth=0.7, zorder=5, label="After SAN Default")

    for i, (b, a, nr) in enumerate(zip(rbb_before, rbb_after, n_rules)):
        x_txt = max(b, a) + 2.5
        if x_txt > 78:
            x_txt = min(b, a) - 3.0
            ha = "right"
        else:
            ha = "left"
        ax2.text(x_txt, r_pos[i], f"{a:.1f}% ({nr:.0f}r)", va="center", ha=ha, fontsize=7.0, color=C_INK)

    ax2.set_yticks(r_pos)
    ax2.set_yticklabels(r_labels, fontsize=7.8)
    ax2.set_xlim(-3, 105)
    ax2.set_xlabel("Remaining Black-Box Variance $r_{\\mathrm{BB}}$ (% of $\\mathrm{Var}(y)$)", fontsize=8.3)
    ax2.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.14), ncol=2, frameon=True,
               facecolor="white", edgecolor="#CBD5E1", fontsize=7.4)
    ax2.set_title("Adversarial Whitening ($r_{\\mathrm{BB}}$ Left Unexplained)", fontsize=9.0, fontweight="bold", pad=10)
    ax2.text(-0.22, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="bottom")

    plt.tight_layout(w_pad=2.2)
    out = FIG_DIR / "fig1_cross_domain_overview.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_figure2(p2: dict, p3: dict) -> Path:
    p2_map = {t["task_id"]: t for t in p2["tasks"]}
    probes = p3["probes"]

    probe_order = [
        ("wall_B1_gravity_loglink", "1B. Gravity 1/r²\n+ log-link & r²"),
        ("wall_B2_exoplanet_loglink", "3B. NASA T_eq*\n+ log-link"),
        ("wall_A1_ising_square", "2A. 6-Qubit Ising\n+ square(x_j)"),
        ("wall_C_bell_periodic", "2B. Bell Singlet\n+ cos/sin basis"),
        ("wall_A2_krk_abs_diff", "4A. UCI KRK*\n+ abs_diff & sq"),
        ("wall_D2_chess_h0_warmstart", "4B. Chess Eval\n+ H0 warm-start"),
        ("wall_D1_go_d4_pool", "5B. Go 5×5 Win\n+ uniform pool [NEG]"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # --- Panel a: Phase 3 Wall-Probe Skill Jump (Blind SAN -> Wall-Probe SAN vs Raw MLP) ---
    y_pos = np.arange(len(probe_order))[::-1]
    before_s, after_s, mlp_s = [], [], []
    for key, _ in probe_order:
        pr = probes[key]
        tid = pr["task_id"]
        tt = p2_map[tid]["task_type"]
        b_val = _skill_score(p2_map[tid]["summary"], "SAN_Default_ASA", tt, "id")
        m_val = _skill_score(p2_map[tid]["summary"], "f_BB_MLP", tt, "id")
        ab_id = pr["ablation"]["id"]
        a_val = float(2.0 * ab_id["auroc"] - 1.0) if tt == "binary" else float(ab_id["r2"])
        before_s.append(b_val)
        after_s.append(a_val)
        mlp_s.append(m_val)

    for i in range(len(probe_order)):
        col = C_UNLOCK if after_s[i] > before_s[i] + 0.01 else C_NEG
        ax1.annotate(
            "", xy=(after_s[i], y_pos[i]), xytext=(before_s[i], y_pos[i]),
            arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.35", color=col, lw=2.0),
            zorder=3,
        )
    ax1.scatter(before_s, y_pos, s=46, color=C_SAN, edgecolor="white", linewidth=0.7, zorder=4, label="Phase 2: Blind SAN")
    ax1.scatter(after_s, y_pos, s=54, color=C_UNLOCK, marker="s", edgecolor="white", linewidth=0.7, zorder=5, label="Phase 3: Wall-Probe SAN")
    ax1.scatter(mlp_s, y_pos, s=46, color=C_MLP, marker="D", edgecolor="white", linewidth=0.7, zorder=4, label="Phase 2: Raw MLP")

    for i, (b, a) in enumerate(zip(before_s, after_s)):
        delta = a - b
        txt_x = max(a, b, mlp_s[i]) + 0.03
        col = C_UNLOCK if delta > 0 else C_NEG
        ax1.text(min(txt_x, 1.03), y_pos[i], f"{delta:+.2f}", va="center", ha="left", fontsize=7.5, fontweight="bold", color=col)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in probe_order], fontsize=7.7)
    ax1.set_xlim(-0.02, 1.15)
    ax1.set_xlabel("ID Skill ($R^2$, or Gini for 5B)", fontsize=8.3)
    ax1.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=3, frameon=True,
               facecolor="white", edgecolor="#CBD5E1", fontsize=7.2)
    ax1.set_title("Phase 3 Targeted Wall Probes (Isolating Exact Causes)", fontsize=9.0, fontweight="bold", pad=10)
    ax1.text(-0.24, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # --- Panel b: OOD Extrapolation Error Ratio (SAN / Raw MLP, < 1.0 = SAN wins OOD!) ---
    ood_items = [
        ("3A. SDSS Faint Galaxies*\n(Blind 3-rule SAN)", p2_map["astro_a_sdss_photoz"]["summary"]["SAN_Default_ASA"]["ood"]["rmse"] / p2_map["astro_a_sdss_photoz"]["summary"]["f_BB_MLP"]["ood"]["rmse"], C_SAN),
        ("1B. Gravity 2-3× Mass\n(Log-link 3-rule SAN)", probes["wall_B1_gravity_loglink"]["ablation"]["ood"]["rmse"] / p2_map["phys_b_gravity"]["summary"]["f_BB_MLP"]["ood"]["rmse"], C_UNLOCK),
        ("2B. Bell 2π-Shifted\n(Periodic 6-rule SAN)", probes["wall_C_bell_periodic"]["ablation"]["ood"]["rmse"] / p2_map["qm_b_bell_interference"]["summary"]["f_BB_MLP"]["ood"]["rmse"], C_UNLOCK),
        ("3B. NASA Hot Stars*\n(Log-link 4-rule SAN)", probes["wall_B2_exoplanet_loglink"]["ablation"]["ood"]["rmse"] / p2_map["astro_b_exoplanet_eqt"]["summary"]["f_BB_MLP"]["ood"]["rmse"], C_UNLOCK),
        ("4A. UCI KRK File-d*\n(Crystal+Fluid Blend)", p2_map["chess_a_krk_depth"]["summary"]["Crystal_Plus_Fluid"]["ood"]["rmse"] / p2_map["chess_a_krk_depth"]["summary"]["f_BB_MLP"]["ood"]["rmse"], C_SAN),
        ("4A. UCI KRK File-d*\n(+ abs_diff & sq SAN)", probes["wall_A2_krk_abs_diff"]["ablation"]["ood"]["rmse"] / p2_map["chess_a_krk_depth"]["summary"]["f_BB_MLP"]["ood"]["rmse"], C_UNLOCK),
        ("5A. Go Chains k≥4\n(Blind SAN vs MLP)", p2_map["go_a_liberties_chain"]["summary"]["SAN_Default_ASA"]["ood"]["rmse"] / p2_map["go_a_liberties_chain"]["summary"]["f_BB_MLP"]["ood"]["rmse"], C_NEG),
        ("1A. Mechanics 2× Drag\n(Order-2 SAN vs MLP)", p2_map["phys_a_mechanics"]["summary"]["SAN_Default_ASA"]["ood"]["rmse"] / p2_map["phys_a_mechanics"]["summary"]["f_BB_MLP"]["ood"]["rmse"], C_NEG),
    ]
    o_pos = np.arange(len(ood_items))[::-1]
    ratios = [x[1] for x in ood_items]
    cols = [x[2] for x in ood_items]

    ax2.barh(o_pos, ratios, height=0.56, color=cols, alpha=0.90, zorder=3)
    ax2.axvline(1.0, color=C_INK, linestyle="--", linewidth=1.1, zorder=4)
    ax2.text(0.96, len(ood_items) - 0.15, "← SAN beats MLP", ha="right", va="bottom", fontsize=7.3, color=C_UNLOCK, fontweight="bold")
    ax2.text(1.04, len(ood_items) - 0.15, "MLP better →", ha="left", va="bottom", fontsize=7.3, color=C_NEG, fontweight="bold")
    ax2.set_ylim(-0.6, len(ood_items) + 0.35)

    for i, r in enumerate(ratios):
        ax2.text(r + 0.03, o_pos[i], f"{r:.2f}×", va="center", ha="left", fontsize=7.4, fontweight="bold", color=C_INK)

    ax2.set_yticks(o_pos)
    ax2.set_yticklabels([x[0] for x in ood_items], fontsize=7.4)
    ax2.set_xlim(0.0, 1.75)
    ax2.set_xlabel("OOD RMSE Ratio (Model / Raw MLP; lower is better)", fontsize=8.3)
    ax2.grid(axis="x", color=C_GRID, linewidth=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("OOD Extrapolation: Compact Laws vs. Black-Box MLP", fontsize=9.0, fontweight="bold", pad=10)
    ax2.text(-0.24, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="bottom")

    plt.tight_layout(w_pad=2.2)
    out = FIG_DIR / "fig2_wall_probes_and_ood.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    p2 = json.load(open(RES_DIR / "pilot_all_domains_summary.json"))
    p3 = json.load(open(RES_DIR / "phase3_wall_probes.json"))
    f1 = make_figure1(p2)
    f2 = make_figure2(p2, p3)
    print("Generated:", f1, f2)


if __name__ == "__main__":
    main()
