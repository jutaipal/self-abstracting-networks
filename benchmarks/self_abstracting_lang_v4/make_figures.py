"""Generate crisp 300-DPI publication figures for `Self_Abstracting_Lang_V4_Report.pdf`."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_RES_PATH = _THIS_DIR / "results" / "lang_v4_benchmark.json"
_FIG_DIR = _THIS_DIR / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CBD5E1",
})


def make_fig1(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.45), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel A: Frontiers 1 & 3 (Horizontal bar chart of shifted-test NRMSE) ---
    ts = data["frontiers_1_3"]["task_summary"]
    task_order = [
        ("F1_global_centered_pot", "Global Centered\nPotential (30n)"),
        ("F1_global_peak_contrast", "Global Peak\nContrast (30n)"),
        ("F3_coupled_2reg_pde_34node", "Coupled 2-Reg\nPDE (34n)"),
        ("F3_weighted_bellman_32node", "Weighted Bellman-\nFord (32n)"),
        ("F3_weighted_nbr_agg", "Weighted Edge\nAgg (30n)"),
    ]
    labels = [lbl for _, lbl in task_order]
    v3_vals = [ts[k]["LangV3_Local_Unweighted"]["mean_nrmse"] for k, _ in task_order]
    v4_vals = [ts[k]["LangV4_Full"]["mean_nrmse"] for k, _ in task_order]

    y = np.arange(len(labels))
    h = 0.36
    b1 = ax1.barh(y + h / 2, v3_vals, height=h, color="#94A3B8", edgecolor="#475569", linewidth=0.7, label="LangV3 Local/Unweighted (20% Solve)")
    b2 = ax1.barh(y - h / 2, v4_vals, height=h, color="#0F766E", edgecolor="#134E4A", linewidth=0.7, label="LangV4 Full IR (100% Solve)")

    for rect, v in zip(b1, v3_vals):
        ax1.text(v + 0.018, rect.get_y() + rect.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=8.3, color="#334155")
    for rect, v in zip(b2, v4_vals):
        ax1.text(v + 0.018, rect.get_y() + rect.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=8.3, fontweight="bold", color="#0F766E")

    ax1.axvline(0.25, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.text(0.265, 2.55, "Solve threshold (≤ 0.25)", fontsize=7.6, color="#B91C1C", va="center")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 1.15)
    ax1.set_xlabel("Out-of-Size Test NRMSE (lower is better; Null FD = 0.0% both)")
    ax1.set_title("A. Frontiers 1 & 3: Global, Weighted & Coupled-PDE IR")
    ax1.legend(loc="lower right", fontsize=7.7)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # --- Panel B: Frontier 2 (Anytime Telescoping Kraft-MDL Online Bandit, F_setup = 0) ---
    f2 = data["frontier_2_anytime_kraft"]
    rounds = np.arange(1, 6)
    v4_rc = np.array(f2["mean_round_solve_rates"]) * 100.0
    # Reference LangV3 trajectory from verified commit 517edc9d for direct contrast
    v3_rc = np.array([0.750, 0.875, 0.708, 0.833, 0.917]) * 100.0

    ax2.plot(rounds, v3_rc, marker="s", linestyle="--", color="#64748B", linewidth=1.7, markersize=5.5,
             label="LangV3 Online (Mean 81.7%, Null FD = 13.3%)")
    ax2.plot(rounds, v4_rc, marker="o", linestyle="-", color="#1D4ED8", linewidth=2.3, markersize=6.8,
             label="LangV4 Anytime Kraft (Mean 85.0%, Null FD = 0.0%)")

    for r_i, val in zip(rounds, v4_rc):
        dy = 7.0 if r_i != 2 else -13.0
        ax2.annotate(f"{val:.1f}%", (r_i, val), textcoords="offset points", xytext=(0, dy),
                     ha="center", fontsize=8.3, fontweight="bold", color="#1E3A8A")

    ax2.set_xticks(rounds)
    ax2.set_xticklabels([f"R{i}\n(t={(i-1)*8+1}–{i*8})" for i in rounds], fontsize=8.4)
    ax2.set_ylim(54, 108)
    ax2.set_ylabel("Opaque Mixed-Task Solve Rate (%)")
    ax2.set_xlabel("Online Stream Round (3 permutations × 40 tasks, F_setup = 0)")
    ax2.set_title("B. Frontier 2: Anytime Kraft Guard (0% Null FD)")
    ax2.legend(loc="upper left", fontsize=7.8)
    ax2.grid(True, linestyle=":", alpha=0.45)

    # Callout box cleanly placed in open whitespace at bottom-right
    callout = (
        "Online Null FD: 13.3% (2/15) → 0.0% (0/15)\n"
        "Solved @ 537.6k total ops: 22.67 (vs 22.33 V3)\n"
        "Upfront meta-dev setup cost: F_setup = 0"
    )
    ax2.text(0.98, 0.04, callout, transform=ax2.transAxes, fontsize=7.7, ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.38", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=0.9),
             color="#1E3A8A")

    fig.tight_layout(pad=1.4)
    fig.savefig(_FIG_DIR / "fig1_frontiers_1_2_3.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    f4 = data["frontier_4_esol_mol"]
    sm = f4["summary"]
    rows = f4["rows"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.55), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # --- Panel A: Scaffold-Disjoint ESOL MAE & RMSE + R2/Rho annotations ---
    arm_order = [
        ("BagOfAtoms_Linear", "Bag-of-Atoms\nLinear\n(1.0 ms)", "#94A3B8"),
        ("Pure_MPNN_GNN_Matched", "Pure MPNN\nGNN (2-Layer)\n(698 ms)", "#D97706"),
        ("LangV4_Crystal_Only", "LangV4\nCrystal Only\n(58.5 ms)", "#0F766E"),
        ("LangV4_Crystal_Plus_MDL_Fluid", "LangV4 Crystal\n+ MDL Fluid\n(704 ms)", "#1D4ED8"),
    ]
    x = np.arange(len(arm_order))
    w = 0.34
    maes = [sm[k]["mae_mean"] for k, _, _ in arm_order]
    mae_sd = [sm[k]["mae_std"] for k, _, _ in arm_order]
    rmses = [sm[k]["rmse_mean"] for k, _, _ in arm_order]
    rmse_sd = [sm[k]["rmse_std"] for k, _, _ in arm_order]
    r2s = [sm[k]["r2_mean"] for k, _, _ in arm_order]
    rhos = [sm[k]["spearman_mean"] for k, _, _ in arm_order]

    b_mae = ax1.bar(x - w / 2, maes, width=w, yerr=mae_sd, capsize=3, color="#60A5FA", edgecolor="#1E3A8A", linewidth=0.7, label="Test MAE (logS, ±1 SD)")
    b_rms = ax1.bar(x + w / 2, rmses, width=w, yerr=rmse_sd, capsize=3, color="#1E40AF", edgecolor="#172554", linewidth=0.7, label="Test RMSE (logS, ±1 SD)")

    for i in range(len(arm_order)):
        top_y = max(maes[i] + mae_sd[i], rmses[i] + rmse_sd[i])
        ax1.text(x[i], top_y + 0.045, f"R²={r2s[i]:.3f}\nρ={rhos[i]:.3f}", ha="center", va="bottom",
                 fontsize=7.9, fontweight=("bold" if i >= 2 else "normal"),
                 color=("#0F172A" if i < 2 else ("#0F766E" if i == 2 else "#1D4ED8")))
        ax1.text(x[i] - w / 2, maes[i] * 0.5, f"{maes[i]:.2f}", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")
        ax1.text(x[i] + w / 2, rmses[i] * 0.5, f"{rmses[i]:.2f}", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in arm_order], fontsize=8.3)
    ax1.set_ylim(0.0, 1.52)
    ax1.set_ylabel("Unseen-Scaffold Solubility Error (log10 mol/L)")
    ax1.set_title("A. Real ESOL Molecules (1,128 mols, 277 Murcko Scaffolds)")
    ax1.legend(loc="upper right", fontsize=8.0)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    ax1.text(0.02, 0.96, "Zero precomputed descriptors (raw SMILES graphs only)\nShuffled-label real-molecule Null FD: 0.0% (0/5)",
             transform=ax1.transAxes, fontsize=7.6, va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=0.8),
             color="#166534")

    # --- Panel B: Per-Seed Scaffold-Shift RMSE Comparison across Seeds 42..46 ---
    seeds = f4["seeds"]
    sx = np.arange(len(seeds))
    styles = [
        ("BagOfAtoms_Linear", "Bag-of-Atoms Linear", "#94A3B8", ":", "^"),
        ("Pure_MPNN_GNN_Matched", "Pure MPNN GNN", "#D97706", "--", "s"),
        ("LangV4_Crystal_Only", "LangV4 Crystal Only", "#0F766E", "-.", "D"),
        ("LangV4_Crystal_Plus_MDL_Fluid", "LangV4 Crystal + MDL Fluid", "#1D4ED8", "-", "o"),
    ]
    for arm_k, lbl, col, ls, mk in styles:
        vals = [next(r["rmse"] for r in rows if r["seed"] == s and r["arm"] == arm_k) for s in seeds]
        ax2.plot(sx, vals, color=col, linestyle=ls, marker=mk, linewidth=(2.3 if arm_k.endswith("Fluid") else 1.6),
                 markersize=(6.4 if arm_k.endswith("Fluid") else 5.2), label=lbl)

    ax2.set_xticks(sx)
    ax2.set_xticklabels([f"Split\nSeed {s}" for s in seeds], fontsize=8.5)
    ax2.set_ylim(0.58, 1.38)
    ax2.set_ylabel("Held-Out Scaffold Test RMSE (logS)")
    ax2.set_xlabel("Bemis–Murcko Scaffold-Disjoint Split (Zero Shared Scaffolds)")
    ax2.set_title("B. Per-Split Generalization & Discovered Chemistry")
    ax2.legend(loc="upper right", fontsize=7.7)
    ax2.grid(True, linestyle=":", alpha=0.45)

    # Compact chemistry discovery callout at bottom-left
    chem_txt = (
        "Top Discovered Seed-42 Crystal Terms (Raw SMILES):\n"
        "• -0.043·SUM(mass - NBR_SUM(O/N))  [hydrophobic mass]\n"
        "• +1.751·MAX(is_O_or_N)            [polar presence]\n"
        "• +0.944·SUM(O/N · NBR_MEAN(Hs))   [H-bond donor motif]\n"
        "• +0.678·MEAN(mass - W_NBR_SUM(O/N)) [bond-order polar]"
    )
    ax2.text(0.02, 0.03, chem_txt, transform=ax2.transAxes, fontsize=7.1, va="bottom",
             family="monospace",
             bbox=dict(boxstyle="round,pad=0.34", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.85),
             color="#0F172A")

    fig.tight_layout(pad=1.4)
    fig.savefig(_FIG_DIR / "fig2_esol_real_molecules.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    with open(_RES_PATH) as f:
        data = json.load(f)
    make_fig1(data)
    make_fig2(data)
    print(f"Saved figures -> {_FIG_DIR / 'fig1_frontiers_1_2_3.png'} and {_FIG_DIR / 'fig2_esol_real_molecules.png'}")
