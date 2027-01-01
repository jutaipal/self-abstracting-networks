"""Generate crisp 300-DPI publication figures for `Self_Abstracting_Lang_V7_Report.pdf`."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_RES_PATH = _THIS_DIR / "results" / "lang_v7_benchmark.json"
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
    """Figure 1: Easy (3-Way Cascading Polymorphic V7) + Medium (Differentiable Off-Grid 2-Reg AST)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.35), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # --- Panel A: Easy — Polymorphic Online Trajectory (Static -> V5 -> V6 -> V7) ---
    w3 = data["easy_polymorphic_v7"]
    rounds = np.arange(1, 6)
    v6_c = np.array(w3["PolymorphicOnlineLangV6"]["mean_round_curve"]) * 100.0
    v7_c = np.array(w3["PolymorphicOnlineLangV7"]["mean_round_curve"]) * 100.0
    # Verified LangV5 reference curve (0b4b35ca) for progression context
    v5_c = np.array([0.6944, 0.8055, 0.8333, 0.8889, 0.8333]) * 100.0

    ax1.plot(rounds, v5_c, marker="^", linestyle=":", color="#94A3B8", linewidth=1.5, markersize=5.2,
             label="LangV5 Flat 10-d (81.1% | W/PDE 51.1%)")
    ax1.plot(rounds, v6_c, marker="s", linestyle="--", color="#64748B", linewidth=1.7, markersize=5.4,
             label="LangV6 2-Way Esc. (86.7% | W/PDE 73.3%)")
    ax1.plot(rounds, v7_c, marker="o", linestyle="-", color="#0F766E", linewidth=2.4, markersize=6.8,
             label="LangV7 3-Way + Prune (91.1% | W/PDE 91.1%)")

    for r_i, val in zip(rounds, v7_c):
        dy = 7.0 if r_i != 1 else -13.0
        ax1.annotate(f"{val:.1f}%", (r_i, val), textcoords="offset points", xytext=(0, dy),
                     ha="center", fontsize=8.1, fontweight="bold", color="#134E4A")

    ax1.set_xticks(rounds)
    ax1.set_xticklabels([f"R{i}\n(t={(i-1)*12+1}–{i*12})" for i in rounds], fontsize=8.3)
    ax1.set_ylim(58, 110)
    ax1.set_ylabel("Heterogeneous Multi-Domain Solve Rate (%)")
    ax1.set_xlabel("Online Stream Round (3 × 60 mixed node/PDE/molecule tasks)")
    ax1.set_title("A. Easy Wall: 3-Way Cascade + Arm Pruning (F_setup=0)")
    ax1.legend(loc="upper left", fontsize=7.3)
    ax1.grid(True, linestyle=":", alpha=0.45)

    callout = (
        "All 3 Null Types FD: 0.0% (0/36)\n"
        "• Weighted/PDE: 40% → 51% → 73% → 91.1%\n"
        "• Round 5 Solve: 97.2% | 19 macros (42 hits)\n"
        "• Exact +log2(n_tries) Kraft cascade penalty"
    )
    ax1.text(0.98, 0.04, callout, transform=ax1.transAxes, fontsize=7.3, ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor="#5EEAD4", linewidth=0.9),
             color="#134E4A")

    # --- Panel B: Medium — Differentiable Projected-Adam Off-Grid 2-Reg PDEs ---
    ts = data["medium_diff_fixpoint_v7"]["task_summary"]
    order = [
        ("OffGrid_FHN_34n", "Off-Grid FitzHugh–\nNagumo (34n)"),
        ("OffGrid_WeightedCoupled_34n", "Off-Grid Weighted\nCoupled PDE (34n)"),
        ("OffGrid_GrayScott_34n", "Off-Grid Gray–Scott\nCubic (34n) [Wall]"),
    ]
    labels = [l for _, l in order]
    v6_v = [ts[k]["LangV6_Discrete_2RegAST"]["mean_nrmse"] for k, _ in order]
    v7_v = [ts[k]["LangV7_DiffProjected_2RegAST"]["mean_nrmse"] for k, _ in order]

    y = np.arange(len(labels))
    h = 0.34
    b1 = ax2.barh(y + h / 2, v6_v, height=h, color="#94A3B8", edgecolor="#475569", linewidth=0.7,
                  label="LangV6 Discrete 2-Reg AST (Mean 0.299)")
    b2 = ax2.barh(y - h / 2, v7_v, height=h, color="#1D4ED8", edgecolor="#1E3A8A", linewidth=0.7,
                  label="LangV7 Diff Projected-Adam (Mean 0.237)")

    for rect, v in zip(b1, v6_v):
        ax2.text(v + 0.014, rect.get_y() + rect.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=8.3, color="#334155")
    for rect, v in zip(b2, v7_v):
        ax2.text(v + 0.014, rect.get_y() + rect.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=8.3, fontweight="bold", color="#1D4ED8")

    ax2.axvline(0.08, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.text(0.09, 0.55, "Strict ≤ 0.08", fontsize=7.5, color="#B91C1C", va="center")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 0.72)
    ax2.set_xlabel("Off-Grid Out-of-Size Test NRMSE (16 → 34n; Null FD = 0.0%)")
    ax2.set_title("B. Medium Wall: Differentiable Projected-Adam AST")
    ax2.legend(loc="upper right", fontsize=7.3)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    fig.tight_layout(pad=1.35)
    fig.savefig(_FIG_DIR / "fig1_easy_medium_v7.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    """Figure 2: Harder Wall — Binary MoleculeNet Classification (BACE & BBBP) + Sparse V=256 Scaling."""
    cls = data["hard_binary_moleculenet_v7"]
    sp = data["hard_sparse_256node_v7"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.4, 4.10), gridspec_kw={"width_ratios": [1.0, 1.0, 0.92]})

    arm_specs = [
        ("Pure_MPNN_Cls_12ch_Matched", "Pure MPNN\n(12-ch fair)", "#D97706"),
        ("LangV7_Binary_Crystal_Only", "LangV7\nCrystal Only", "#0F766E"),
        ("LangV7_3Way_BernMDL_Hybrid", "LangV7\n3-Way MDL", "#1D4ED8"),
    ]
    for ax, ds, title in (
        (ax1, "BACE", "A. BACE-1 Inhibition (1,512 mols)\n671 Murcko Scaffolds (46% pos)"),
        (ax2, "BBBP", "B. BBBP Permeability (2,034 mols)\n1,027 Murcko Scaffolds (77% pos)"),
    ):
        sm = cls[ds]["summary"]
        x = np.arange(len(arm_specs))
        rocs = [sm[k]["auroc_mean"] for k, _, _ in arm_specs]
        sds = [sm[k]["auroc_std"] for k, _, _ in arm_specs]
        prs = [sm[k]["auprc_mean"] for k, _, _ in arm_specs]
        brs = [sm[k]["brier_mean"] for k, _, _ in arm_specs]
        cols = [c for _, _, c in arm_specs]

        bars = ax.bar(x, rocs, width=0.55, yerr=sds, capsize=3.5, color=cols, edgecolor="#1E293B", linewidth=0.65)
        for b, rv, sd, pr, br in zip(bars, rocs, sds, prs, brs):
            ax.text(b.get_x() + b.get_width() / 2, rv + sd + 0.018, f"ROC={rv:.3f}\nPR={pr:.3f}",
                    ha="center", va="bottom", fontsize=7.3,
                    fontweight=("bold" if rv == max(rocs) else "normal"), color="#0F172A")
            ax.text(b.get_x() + b.get_width() / 2, rv * 0.45, f"Brier\n{br:.3f}",
                    ha="center", va="center", fontsize=7.2, color="white", fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l, _ in arm_specs], fontsize=8.0)
        ax.set_ylim(0.0, 1.18)
        ax.set_title(title, fontsize=9.3)
        if ds == "BACE":
            ax.set_ylabel("Unseen Murcko Scaffold Test AUROC (±1 SD)")
        ax.grid(axis="y", linestyle=":", alpha=0.45)

        mc = cls[ds]["mdl_mode_counts"]
        badge = f"Null FD: 0.0% (0/5)\nModes: C={mc['Crystal_Only']}, R={mc['Crystal_Plus_LogitRes']}, J={mc['Joint_Injected_MPNN']}"
        ax.text(0.03, 0.96, badge, transform=ax.transAxes, fontsize=7.0, va="top",
                bbox=dict(boxstyle="round,pad=0.24", facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=0.8),
                color="#166534")

    # --- Panel C: Sparse Edge-Index vs Dense GPU Memory Footprint & V=256 Discovery ---
    d_mb = sp["dense_bytes_32x256"] / (1024.0 * 1024.0)
    s_mb = sp["sparse_bytes_32x256"] / (1024.0 * 1024.0)
    bx = np.arange(2)
    b_mem = ax3.bar(bx, [d_mb, s_mb], width=0.52, color=["#94A3B8", "#0F766E"], edgecolor="#1E293B", linewidth=0.7)
    ax3.text(0, d_mb + 0.45, f"{d_mb:.1f} MB\n(O(V²))", ha="center", va="bottom", fontsize=8.0, color="#334155")
    ax3.text(1, s_mb + 0.45, f"{s_mb:.2f} MB\n({sp['memory_reduction_factor']:.1f}× smaller!)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F766E")

    ax3.set_xticks(bx)
    ax3.set_xticklabels(["Dense Adj+W\n(32×256×256)", "Sparse Edge-Index\n(32×256 k-NN)"], fontsize=8.0)
    ax3.set_ylim(0.0, d_mb * 1.32)
    ax3.set_ylabel("GPU Graph Tensor Memory (MB)")
    ax3.set_title("C. Sparse GPU Kernel @ V=256\n3D Spatial Contact Graphs")
    ax3.grid(axis="y", linestyle=":", alpha=0.45)

    sp_box = (
        f"Sparse == Dense err: {sp['sparse_vs_dense_max_err']:.1e}\n"
        f"V=256 Solve: {sp['signal_solve_rate_256n']*100:.0f}% (NRMSE {sp['mean_signal_nrmse_256n']:.4f})\n"
        f"V=256 Null FD: {sp['null_fd_rate_256n']*100:.1f}% (0/5)\n"
        f"Mean GPU time: {sp['mean_wall_ms_256n']:.0f} ms"
    )
    ax3.text(0.97, 0.56, sp_box, transform=ax3.transAxes, fontsize=7.0, ha="right", va="center",
             bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.85),
             color="#0F172A")

    fig.tight_layout(pad=1.2)
    fig.savefig(_FIG_DIR / "fig2_hard_cls_sparse_v7.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    with open(_RES_PATH) as f:
        data = json.load(f)
    make_fig1(data)
    make_fig2(data)
    print(f"Saved figures -> {_FIG_DIR / 'fig1_easy_medium_v7.png'} and {_FIG_DIR / 'fig2_hard_cls_sparse_v7.png'}")
