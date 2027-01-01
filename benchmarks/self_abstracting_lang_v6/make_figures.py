"""Generate publication-grade 300-DPI figures for `Self_Abstracting_Lang_V6_Report.pdf`."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_RES_PATH = _THIS_DIR / "results" / "lang_v6_benchmark.json"
_FIG_DIR = _THIS_DIR / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.1,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CBD5E1",
})


def make_fig1(data: dict) -> None:
    """Figure 1: Wall 1 — 12-Ch Electronic Molecular IR + 3-Way MDL Across Lipophilicity, ESOL, FreeSolv."""
    w1 = data["wall1_moleculenet_v6"]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.15))

    arm_specs = [
        ("Pure_MPNN_GNN_12ch_Matched", "Pure MPNN\n(12-ch fair)", "#D97706"),
        ("LangV5_Crystal_6ch_Only", "LangV5\nCrystal (6-ch)", "#14B8A6"),
        ("LangV6_Crystal_12ch_Only", "LangV6\nCrystal (12-ch)", "#0F766E"),
        ("LangV6_3Way_MDL_Hybrid", "LangV6\n3-Way MDL", "#1D4ED8"),
    ]
    ds_titles = [
        ("Lipophilicity", "A. ChEMBL Lipophilicity (4,198)\nlogD pH 7.4 (2,408 Scaffolds)", 0.84),
        ("ESOL", "B. Delaney ESOL (1,128)\nAqueous logS (277 Scaffolds)", 1.02),
        ("FreeSolv", "C. FreeSolv / SAMPL (642)\nHydration ΔG (69 Scaffolds)", 0.96),
    ]

    for ax, (ds, title, ymax) in zip(axes, ds_titles):
        sm = w1[ds]["summary"]
        x = np.arange(len(arm_specs))
        r2s = [sm[k]["r2_mean"] for k, _, _ in arm_specs]
        rmses = [sm[k]["rmse_mean"] for k, _, _ in arm_specs]
        cats = [sm[k]["catast_mean"] * 100.0 for k, _, _ in arm_specs]
        cols = [c for _, _, c in arm_specs]

        bars = ax.bar(x, r2s, width=0.58, color=cols, edgecolor="#1E293B", linewidth=0.65)
        for b, r2v, rmsv, catv in zip(bars, r2s, rmses, cats):
            ax.text(b.get_x() + b.get_width() / 2, r2v + 0.018, f"R²={r2v:.3f}\n({rmsv:.2f})",
                    ha="center", va="bottom", fontsize=7.4,
                    fontweight=("bold" if r2v == max(r2s) else "normal"), color="#0F172A")
            if r2v >= 0.25:
                ax.text(b.get_x() + b.get_width() / 2, r2v * 0.48, f"Cat\n{catv:.1f}%",
                        ha="center", va="center", fontsize=7.1, color="white", fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in arm_specs], fontsize=7.9)
        ax.set_ylim(0.0, ymax)
        ax.set_title(title, fontsize=9.4)
        if ds == "Lipophilicity":
            ax.set_ylabel("Held-Out Murcko Scaffold Test R²\n(RMSE in parentheses; Cat% inside bar)")
        ax.grid(axis="y", linestyle=":", alpha=0.45)

        mc = w1[ds]["mdl_mode_counts"]
        badge = f"Null FD: 0.0% (0/5)\n3-Way MDL: C={mc['Crystal_Only']}, R={mc['Crystal_Plus_ResFluid']}, J={mc['Joint_Injected_Fluid']}"
        ax.text(0.03, 0.96, badge, transform=ax.transAxes, fontsize=7.0, va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=0.8),
                color="#166534")

    fig.tight_layout(pad=1.2)
    fig.savefig(_FIG_DIR / "fig1_moleculenet_v6_3way.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    """Figure 2: Wall 2 (2-Reg Block-Jacobian Nonlinear AST) + Wall 3 (Low-Rank Escalating Polymorphic)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.35), gridspec_kw={"width_ratios": [1.06, 1.0]})

    # --- Panel A: Wall 2 (Gray-Scott uv^2, FitzHugh-Nagumo, Weighted Coupled PDE) ---
    ts = data["wall2_multireg_fixpoint"]["task_summary"]
    order = [
        ("W2_gray_scott_uv2_34node", "Gray–Scott Cubic\nu·v² PDE (34n)"),
        ("W2_fitzhugh_nagumo_34node", "FitzHugh–Nagumo\nExcitable PDE (34n)"),
        ("W2_weighted_coupled_34node", "Weighted Edge\nCoupled PDE (34n)"),
    ]
    labels = [l for _, l in order]
    v5_v = [ts[k]["LangV5_1Reg_CertifiedAST"]["mean_nrmse"] for k, _ in order]
    v6_v = [ts[k]["LangV6_2Reg_SynthesizedAST"]["mean_nrmse"] for k, _ in order]

    y = np.arange(len(labels))
    h = 0.34
    b1 = ax1.barh(y + h / 2, v5_v, height=h, color="#94A3B8", edgecolor="#475569", linewidth=0.7,
                  label="LangV5 1-Reg Certified AST (50% Solve)")
    b2 = ax1.barh(y - h / 2, v6_v, height=h, color="#0F766E", edgecolor="#134E4A", linewidth=0.7,
                  label="LangV6 2-Reg Synthesized AST (100% Solve, 100% Prune)")

    for rect, v in zip(b1, v5_v):
        ax1.text(v + 0.018, rect.get_y() + rect.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=8.3, color="#334155")
    for rect, v in zip(b2, v6_v):
        ax1.text(v + 0.018, rect.get_y() + rect.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=8.3, fontweight="bold", color="#0F766E")

    ax1.axvline(0.12, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.text(0.135, 0.56, "Solve ≤ 0.12", fontsize=7.6, color="#B91C1C", va="center")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 1.22)
    ax1.set_xlabel("Out-of-Size Test NRMSE (16 → 34 nodes; Null FD = 0.0% both)")
    ax1.set_title("A. Wall 2: Block-Jacobian 2-Reg Nonlinear AST Synthesis")
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.49), fontsize=7.4)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # --- Panel B: Wall 3 (Static vs LangV5 vs LangV6 Low-Rank + Escalation) ---
    w3 = data["wall3_polymorphic_v6"]
    rounds = np.arange(1, 6)
    st_c = np.array(w3["Static_Uniform_Router"]["mean_round_curve"]) * 100.0
    v5_c = np.array(w3["PolymorphicOnlineLangV5"]["mean_round_curve"]) * 100.0
    v6_c = np.array(w3["PolymorphicOnlineLangV6"]["mean_round_curve"]) * 100.0

    ax2.plot(rounds, st_c, marker="^", linestyle=":", color="#94A3B8", linewidth=1.5, markersize=5.2,
             label="Static Uniform (78.3% Mean | W/PDE 40.0%)")
    ax2.plot(rounds, v5_c, marker="s", linestyle="--", color="#64748B", linewidth=1.7, markersize=5.4,
             label="LangV5 Flat 10-d (81.1% Mean | W/PDE 51.1%)")
    ax2.plot(rounds, v6_c, marker="o", linestyle="-", color="#1D4ED8", linewidth=2.3, markersize=6.6,
             label="LangV6 4-d + Esc. (86.7% Mean | W/PDE 73.3%)")

    for r_i, val in zip(rounds, v6_c):
        dy = 7.0 if r_i != 3 else -13.0
        ax2.annotate(f"{val:.1f}%", (r_i, val), textcoords="offset points", xytext=(0, dy),
                     ha="center", fontsize=8.1, fontweight="bold", color="#1E3A8A")

    ax2.set_xticks(rounds)
    ax2.set_xticklabels([f"R{i}\n(t={(i-1)*12+1}–{i*12})" for i in rounds], fontsize=8.3)
    ax2.set_ylim(54, 109)
    ax2.set_ylabel("Heterogeneous Multi-Domain Solve Rate (%)")
    ax2.set_xlabel("Online Stream Round (3 × 60 mixed node/PDE/molecule tasks)")
    ax2.set_title("B. Wall 3: Low-Rank 4-Dim + Kraft Anytime Escalation")
    ax2.legend(loc="upper left", fontsize=7.3)
    ax2.grid(True, linestyle=":", alpha=0.45)

    callout = (
        "All 3 Null Types FD: 0.0% (0/36)\n"
        "• Weighted/PDE: 40.0% → 51.1% → 73.3%\n"
        "• Peak Round 4: 94.5% | Esc rate: 42%\n"
        "• Exact +log2(2) Kraft bit | F_setup = 0"
    )
    ax2.text(0.98, 0.04, callout, transform=ax2.transAxes, fontsize=7.4, ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.36", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=0.9),
             color="#1E3A8A")

    fig.tight_layout(pad=1.35)
    fig.savefig(_FIG_DIR / "fig2_wall2_wall3.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    with open(_RES_PATH) as f:
        data = json.load(f)
    make_fig1(data)
    make_fig2(data)
    print(f"Saved figures -> {_FIG_DIR / 'fig1_moleculenet_v6_3way.png'} and {_FIG_DIR / 'fig2_wall2_wall3.png'}")
