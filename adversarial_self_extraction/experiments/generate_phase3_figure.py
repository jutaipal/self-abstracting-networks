"""Generate publication-quality Figure 6 (300 DPI) summarizing Phase 3:
  Panel A: Dense Labelled Graph Wall 5 — One-Shot C_AG vs 2D CNN ASE vs 2-WL GNN ASE (`D5_GraphMPNN2WL`)
  Panel B: Music Stage-2 Recursive Self-Abstraction (`D_v2` -> `D_v3_SelfAbstracted`) on Mozart & Haydn
  Panel C: Omniglot Stage-2 Spatial-Layout Self-Abstraction (`D_v3` -> `D_v4_SpatialLayout`, MDL vs Realism)
  Panel D: Cross-Thread 4th-Domain Transfer — ASE on `Qwen2.5-0.5B` 16-symbol AI-vs-Human `dyn_seqs`
"""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P2_DIR = os.path.join(ROOT, "results", "phase2")
P3_DIR = os.path.join(ROOT, "results", "phase3")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def make_fig6():
    p2_dense = json.load(open(os.path.join(P2_DIR, "exp2a1b_dense_labelled_graph.json")))
    p3_gnn = json.load(open(os.path.join(P3_DIR, "exp3b_dense_graph_gnn2wl.json")))
    p3_music = json.load(open(os.path.join(P3_DIR, "exp3a_music_v3_self_abstracted.json")))
    p3_omni = json.load(open(os.path.join(P3_DIR, "exp3c_omniglot_v4_spatial_layout.json")))

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.2), dpi=300)
    fig.subplots_adjust(hspace=0.38, wspace=0.28, top=0.91, bottom=0.08, left=0.07, right=0.97)
    fig.suptitle(
        "Phase 3: Recursive Self-Abstraction of Best Models (GNN2WL, Music v3, Omniglot v4) & 4th-Domain Text Transfer",
        fontsize=12.0, fontweight="bold", y=0.965,
    )

    # ------------------------------------------------------------------
    # Panel A: Dense Labelled Graph — C_AG vs D_2DCNN vs D_GNN2WL
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    methods = ["C_AutoseedGraph\n(1-Shot Null)", "D_ASE_2DCNN\n(Phase 2)", "D_ASE_GNN2WL\n(Phase 3)"]
    f1s = [
        p2_dense["aggregate"]["C"]["f1_mean"],
        p2_dense["aggregate"]["D"]["f1_mean"],
        p3_gnn["aggregate"]["f1_mean"],
    ]
    nlls = [
        p2_dense["aggregate"]["C"]["excess_nll_mean"],
        p2_dense["aggregate"]["D"]["excess_nll_mean"],
        p3_gnn["aggregate"]["excess_nll_mean"],
    ]
    aucs = [
        p2_dense["aggregate"]["C"]["max_auc_mean"],
        p2_dense["aggregate"]["D"]["max_auc_mean"],
        p3_gnn["aggregate"]["max_auc_mean"],
    ]
    x = np.arange(len(methods))
    w = 0.26
    b1 = ax.bar(x - w, f1s, width=w, color="#2563eb", label="Mechanism F1 (higher better)")
    b2 = ax.bar(x, nlls, width=w, color="#f59e0b", label="Excess NLL bits (lower better)")
    b3 = ax.bar(x + w, aucs, width=w, color="#64748b", label="Fresh maxAUC (lower better)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.4)
    ax.set_ylim(0.0, 1.58)
    ax.set_ylabel("Metric Value")
    ax.set_title("A. Dense Graph (Wall 5): 2D CNN vs Permutation-Equivariant 2-WL GNN")
    for r in list(b1) + list(b2) + list(b3):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.02, f"{r.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.5)
    ax.text(
        0.98, 0.96,
        "GNN2WL Recovery (3 seeds):\n"
        "FFL: 3/3 (100% vs 0/3 CNN)\n"
        "Seed 823: FFL + Forbid-3Cyc\n"
        "(F1=0.80, maxAUC=0.549, -97b MDL)",
        transform=ax.transAxes, va="top", ha="right", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#eff6ff", edgecolor="#93c5fd"),
    )
    ax.legend(loc="upper left", fontsize=7.4, frameon=True)

    # ------------------------------------------------------------------
    # Panel B: Music Stage-2 Self-Abstraction (`D_v2` -> `D_v3_SelfAbstracted`)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    agg_m = p3_music["aggregate"]
    cats_m = ["Mozart\nNLL (b)", "Haydn\nNLL (b)", "Mozart\nNeuralAUC", "Haydn\nNeuralAUC", "8-Phr Pers.\n(NN / LR)"]
    # Plot relative improvements cleanly as 2 grouped sub-bars: NLL gap to 570k Transformer & NeuralAUC
    # Better: direct side-by-side of D_v2 vs D_v3 across 4 clean normalized axes on twin or two clear bars
    # Let's plot exact held-out NLL gap over 570k-bit Transformer (bits/phrase) AND fresh NeuralAUC!
    tr_nll_m, tr_nll_h = 108.89, 109.61
    m_labels = [
        "Mozart Gap\nto 570k Transf.\n(bits, lower)",
        "Haydn Gap\nto 570k Transf.\n(bits, lower)",
        "Haydn\nNeuralAUC\n(lower)",
        "Mozart\nNeuralAUC\n(lower)",
        "8-Phr Comp.\nPersist. LR\n(higher)",
    ]
    v2_vals = [
        agg_m["Mozart"]["D_v2"]["test_nll_mean"] - tr_nll_m,
        agg_m["Haydn"]["D_v2"]["test_nll_mean"] - tr_nll_h,
        agg_m["Haydn"]["D_v2"]["max_neural_auc_mean"],
        agg_m["Mozart"]["D_v2"]["max_neural_auc_mean"],
        0.9216,  # Phase 2B D_v2 8-phrase LR persistence
    ]
    v3_vals = [
        agg_m["Mozart"]["D_v3"]["test_nll_mean"] - tr_nll_m,
        agg_m["Haydn"]["D_v3"]["test_nll_mean"] - tr_nll_h,
        agg_m["Haydn"]["D_v3"]["max_neural_auc_mean"],
        agg_m["Mozart"]["D_v3"]["max_neural_auc_mean"],
        agg_m["pass8_composer_persistence"]["d_v3_lr_mean"],
    ]
    xm = np.arange(len(m_labels))
    w2 = 0.34
    bm2 = ax.bar(xm - w2 / 2, v2_vals, width=w2, color="#94a3b8", edgecolor="#334155", label="D_v2 (Stage-1 Warm Start)")
    bm3 = ax.bar(xm + w2 / 2, v3_vals, width=w2, color="#059669", edgecolor="#064e3b", label="D_v3 (Stage-2 Self-Abstracted)")
    ax.set_xticks(xm)
    ax.set_xticklabels(m_labels, fontsize=7.6)
    ax.set_ylim(0.0, 2.38)
    ax.set_ylabel("Bits Over Transformer / AUROC")
    ax.set_title("B. Music Stage-2 Self-Abstraction (D_v2 -> D_v3, 3 Seeds)")
    for r in list(bm2) + list(bm3):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.03, f"{r.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.4)
    ax.text(
        0.98, 0.96,
        "Haydn D_v3 (638b, 895x smaller):\n"
        "NLL=110.56b (0.95b from Transf.!)\n"
        "Discovered: universal run_cap (2/3),\n"
        "meta-merged classes (3/3), -40b MDL",
        transform=ax.transAxes, va="top", ha="right", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
    )
    ax.legend(loc="upper left", fontsize=7.4, frameon=True)

    # ------------------------------------------------------------------
    # Panel C: Omniglot Spatial-Layout Self-Abstraction (`D_v3` -> `D_v4`)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    seeds_o = [501, 502, 503]
    mdl_v3 = [p["models"]["D_v3"]["test_total_mdl_bits"] / 1000.0 for p in p3_omni["per_seed"]]
    mdl_v4 = [p["models"]["D_v4_MDL"]["test_total_mdl_bits"] / 1000.0 for p in p3_omni["per_seed"]]
    auc_v3 = [p["models"]["D_v3"]["independent_discriminators"]["summary"]["max_auc"] for p in p3_omni["per_seed"]]
    auc_v4 = [p["models"]["D_v4_MDL"]["independent_discriminators"]["summary"]["max_auc"] for p in p3_omni["per_seed"]]
    xo = np.arange(len(seeds_o) + 1)
    mdl_v3_all = mdl_v3 + [float(np.mean(mdl_v3))]
    mdl_v4_all = mdl_v4 + [float(np.mean(mdl_v4))]
    bo1 = ax.bar(xo - 0.18, mdl_v3_all, width=0.34, color="#94a3b8", edgecolor="#334155", label="D_v3 Discrete Only (MDL kb)")
    bo2 = ax.bar(xo + 0.18, mdl_v4_all, width=0.34, color="#7c3aed", edgecolor="#4c1d95", label="D_v4 Spatial-Frame (MDL kb)")
    ax.set_xticks(xo)
    ax.set_xticklabels([f"Seed {s}" for s in seeds_o] + ["3-Seed\nMean"], fontsize=8.4)
    ax.set_ylim(103.5, 111.5)
    ax.set_ylabel("Held-Out Two-Part MDL (kilobits, lower better)")
    ax.set_title("C. Omniglot v4 Spatial Self-Abstraction (3/3 MDL Win vs Realism Wall)")
    for r in list(bo1) + list(bo2):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.09, f"{r.get_height():.2f}k",
                ha="center", va="bottom", fontsize=7.4)
    ax.text(
        0.02, 0.97,
        f"3/3 Seeds Adopted 2 Layout Rules:\n"
        f"  centered (+1.67), bbox_fill (+1.34)\n"
        f"  Mean MDL: 107.15k -> 106.74k (-402b!)\n"
        f"Honest Wall 1 Trade-Off: maxAUC {np.mean(auc_v3):.3f}->{np.mean(auc_v4):.3f}",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#faf5ff", edgecolor="#d8b4fe"),
    )
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)

    # ------------------------------------------------------------------
    # Panel D: Cross-Thread 4th-Domain Transfer — AI Text Detection (`dyn_seqs`, V=16)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    t_cats = [
        "0-AI HC3\nIn-Domain",
        "0-AI Unseen\nMPT Base",
        "HC3\nIn-Domain",
        "RAID\nHeld-Out",
        "Unseen\nMPT-Chat",
        "GPT-4\nParaphrase",
    ]
    # Exact verified numbers reported back by sibling thread `c5532feb` (`results/ase_dynamics_log.txt`)
    prior_1shot = [0.7041, 0.2910, 0.8258, 0.7552, 0.6964, 0.5409]
    ase_transfer = [0.7371, 0.6293, 0.9622, 0.9064, 0.8164, 0.6569]
    xt = np.arange(len(t_cats))
    bt1 = ax.bar(xt - 0.18, prior_1shot, width=0.34, color="#94a3b8", edgecolor="#334155", label="Prior 1-Shot kmer_nd / 0-AI Anomaly")
    bt2 = ax.bar(xt + 0.18, ase_transfer, width=0.34, color="#dc2626", edgecolor="#7f1d1d", label="Our ASE Engine (~166-322 bits, 0 tweaks)")
    ax.axhline(0.50, color="#64748b", ls="--", lw=0.9)
    ax.set_xticks(xt)
    ax.set_xticklabels(t_cats, fontsize=7.6)
    ax.set_ylim(0.20, 1.16)
    ax.set_ylabel("ROC-AUC (higher better)")
    ax.set_title("D. 4th-Domain Transfer: ASE on AI-vs-Human Text (`Qwen2.5` dyn_seqs)")
    for r1, r2 in zip(bt1, bt2):
        ax.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 0.015, f"{r1.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.1, color="#334155")
        ax.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 0.015, f"{r2.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.1, color="#991b1b", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True)

    out_path = os.path.join(FIG_DIR, "fig6_phase3_self_abstraction.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    make_fig6()
