"""Generate publication-quality Figure 5 summarizing Phase 2 (`autoseed_graph` integration,
CA kmer_nd 3/3 exact recovery, XOR true adversary-blindness proof, Music v2 Level-2 hierarchy,
and Omniglot v3 calibrated MAP hidden-stroke recovery)."""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P2_DIR = os.path.join(ROOT, "results", "phase2")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def make_fig5():
    p2a = json.load(open(os.path.join(P2_DIR, "exp2a_phase2_synthetic_autoseed_graph.json")))
    p2a_dense = json.load(open(os.path.join(P2_DIR, "exp2a1b_dense_labelled_graph.json")))
    p2b = json.load(open(os.path.join(P2_DIR, "exp2b_music_v2_graph_hier.json")))
    p2c = json.load(open(os.path.join(P2_DIR, "exp2c_handwriting_v3_graph.json")))
    p1_music = json.load(open(os.path.join(ROOT, "results", "music", "music_mozart_haydn_results.json")))
    p1_hand = json.load(open(os.path.join(ROOT, "results", "handwriting", "handwriting_omniglot_results.json")))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=300)
    fig.subplots_adjust(hspace=0.36, wspace=0.28, top=0.91, bottom=0.08, left=0.07, right=0.97)
    fig.suptitle(
        "Phase 2: Real `autoseed_graph` C-Core Integration, Adversary Blindness, Music v2 & Omniglot v3",
        fontsize=12.5, fontweight="bold", y=0.965,
    )

    # ------------------------------------------------------------------
    # Panel A: Synthetic Phase 2 — Graph World (Sparse & Dense), CA kmer_nd, XOR Blindness
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    cats = [
        "Graph (Sparse)\nC_AG vs D_ASE",
        "Graph (Dense)\nC_AG vs D_ASE",
        "2D CA (kmer_nd)\nPhase1 vs Phase2",
        "XOR-Lag5^6\nD0-Lock vs Escalate",
    ]
    base_auc = [
        p2a["exp2a1_labelled_graph_world"]["aggregate"]["C"]["max_auc_mean"],
        p2a_dense["aggregate"]["C"]["max_auc_mean"],
        0.528,  # Phase 1 CA maxAUC (F1=0.90)
        p2a["exp2a3_true_adversary_blindness"]["summary"]["D_locked_D0_LinearBag"]["fresh_max_auc"],
    ]
    ase_auc = [
        p2a["exp2a1_labelled_graph_world"]["aggregate"]["D"]["max_auc_mean"],
        p2a_dense["aggregate"]["D"]["max_auc_mean"],
        p2a["exp2a2_ca_kmer_nd"]["aggregate"]["max_auc_mean"],
        p2a["exp2a3_true_adversary_blindness"]["summary"]["D_ASE_Escalate"]["fresh_max_auc"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, base_auc, width=w, color="#94a3b8", edgecolor="#334155", label="Baseline / Locked / Phase 1")
    b2 = ax.bar(x + w / 2, ase_auc, width=w, color="#2563eb", edgecolor="#1e3a8a", label="Phase 2 ASE + autoseed_graph")
    ax.axhline(0.50, color="#64748b", ls="--", lw=1.0, label="Indistinguishable (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.2)
    ax.set_ylim(0.42, 1.15)
    ax.set_ylabel("Fresh Independent Critic maxAUC (lower better)")
    ax.set_title("A. Synthetic Phase 2: Graph, CA kmer_nd & XOR Escalation")
    # Annotate F1 / key recovery directly above bars with non-overlapping offsets
    ann_b = ["0/3 FFL", "0/3", "F1=0.90\n(2/3)", "F1=0.00\n(blind!)"]
    ann_a = ["3/3 FFL\n(-0.35b)", "1/3 -Cyc\n(-0.29b)", "F1=1.00\n(3/3!)", "F1=1.00\n(3/3!)"]
    for rect, txt in zip(b1, ann_b):
        ax.text(rect.get_x() + rect.get_width() * 0.45, rect.get_height() + 0.015, txt,
                ha="center", va="bottom", fontsize=7.0, color="#334155")
    for rect, txt in zip(b2, ann_a):
        ax.text(rect.get_x() + rect.get_width() * 0.56, rect.get_height() + 0.015, txt,
                ha="center", va="bottom", fontsize=7.0, color="#1e3a8a", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    # ------------------------------------------------------------------
    # Panel B: Music v2 (Mozart & Haydn) — Fresh Neural AUROC vs Model Bits (log scale)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    # Extract Phase 1 Music aggregates for Mozart & Haydn
    def _p1_m(comp, key):
        v = p1_music["aggregate_by_composer"][comp][key]
        return (
            float(v["model_bits_mean"]),
            float(v["max_neural_auc_mean"]),
            float(v["test_nll_mean"]),
        )

    pts_m = [
        ("C_AG (1-shot)", p2b["aggregate"]["Mozart"]["C_AG"]["model_bits_mean"],
         p2b["aggregate"]["Mozart"]["C_AG"]["max_neural_auc_mean"], "#64748b", "s", (8, -6)),
        ("D_v1 (8 cyc)", *_p1_m("Mozart", "D")[:2], "#60a5fa", "o", (-68, -2)),
        ("D_v2 (+L2 Motif)", p2b["aggregate"]["Mozart"]["D_v2"]["model_bits_mean"],
         p2b["aggregate"]["Mozart"]["D_v2"]["max_neural_auc_mean"], "#1d4ed8", "*", (10, -10)),
        ("E_Transformer", *_p1_m("Mozart", "E")[:2], "#dc2626", "^", (-88, -12)),
    ]
    pts_h = [
        ("C_AG (1-shot)", p2b["aggregate"]["Haydn"]["C_AG"]["model_bits_mean"],
         p2b["aggregate"]["Haydn"]["C_AG"]["max_neural_auc_mean"], "#94a3b8", "s", (8, 5)),
        ("D_v1 (8 cyc)", *_p1_m("Haydn", "D")[:2], "#34d399", "o", (8, 10)),
        ("D_v2 (+L2 Motif)", p2b["aggregate"]["Haydn"]["D_v2"]["model_bits_mean"],
         p2b["aggregate"]["Haydn"]["D_v2"]["max_neural_auc_mean"], "#047857", "*", (10, -2)),
        ("E_Transformer", *_p1_m("Haydn", "E")[:2], "#f97316", "^", (-88, 6)),
    ]
    for name, mb, auc, col, mk, ofs in pts_m:
        sz = 190 if mk == "*" else 85
        ax.scatter(mb, auc, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4)
        ax.annotate(f"M: {name}", (mb, auc), xytext=ofs, textcoords="offset points",
                    fontsize=7.6, color="#1e3a8a", fontweight=("bold" if mk == "*" else "normal"))
    for name, mb, auc, col, mk, ofs in pts_h:
        sz = 190 if mk == "*" else 85
        ax.scatter(mb, auc, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4)
        ax.annotate(f"H: {name}", (mb, auc), xytext=ofs, textcoords="offset points",
                    fontsize=7.6, color="#065f46", fontweight=("bold" if mk == "*" else "normal"))
    ax.axhline(0.50, color="#64748b", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlim(50, 2.0e6)
    ax.set_ylim(0.47, 1.01)
    ax.set_xlabel("Model Description Length L(M) in bits (log scale)")
    ax.set_ylabel("Fresh Independent Neural Critic AUROC")
    ax.set_title("B. Music (Mozart & Haydn): Neural Realism vs MDL Frontier")
    ax.grid(True, which="major", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Music Held-Out NLL & 8-Phrase Composer Persistence
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    m_nlls = [
        p2b["aggregate"]["Mozart"]["C_AG"]["test_nll_mean"],
        _p1_m("Mozart", "D")[2],
        p2b["aggregate"]["Mozart"]["D_v2"]["test_nll_mean"],
        _p1_m("Mozart", "E")[2],
    ]
    h_nlls = [
        p2b["aggregate"]["Haydn"]["C_AG"]["test_nll_mean"],
        _p1_m("Haydn", "D")[2],
        p2b["aggregate"]["Haydn"]["D_v2"]["test_nll_mean"],
        _p1_m("Haydn", "E")[2],
    ]
    labels_m = ["C_AG\n(1-shot)", "D_v1\n(Phase 1)", "D_v2\n(+L2 Motif)", "E_Transf\n(570k bits)"]
    xm = np.arange(len(labels_m))
    bm = ax.bar(xm - 0.18, m_nlls, width=0.34, color="#2563eb", label="Mozart Test NLL")
    bh = ax.bar(xm + 0.18, h_nlls, width=0.34, color="#059669", label="Haydn Test NLL")
    ax.set_xticks(xm)
    ax.set_xticklabels(labels_m, fontsize=8.5)
    ax.set_ylim(104, 129.0)
    ax.set_ylabel("Held-Out Quartet Test NLL (bits / 32-event phrase)")
    ax.set_title("C. Music Held-Out NLL & 8-Phrase Composer Persistence")
    for r in list(bm) + list(bh):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.35, f"{r.get_height():.1f}",
                ha="center", va="bottom", fontsize=7.6)
    pp = p2b["aggregate"]["pass8_composer_persistence"]
    ax.text(
        0.02, 0.96,
        f"8-Phrase Composer Persistence:\n"
        f"Real: NN={pp['real_nn_mean']:.3f}, LR={pp['real_lr_mean']:.3f}\n"
        f"D_v2: NN={pp['d_v2_nn_mean']:.3f}, LR={pp['d_v2_lr_mean']:.3f}",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    # ------------------------------------------------------------------
    # Panel D: Omniglot v3 — Calibrated MAP Hidden Human Stroke Recovery vs v1
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    v1_s = p1_hand["hidden_human_stroke_aggregate"]["D_ASE_DrawingProgram"]
    v3_s = p2c["stroke_aggregate"]["D_v3"]
    v3_r = p2c["stroke_aggregate"]["Rand"]
    metrics = ["Count MAE\n(lower better)", "Exact Count\nAcc", "Within-1\nAcc", "Order Conc.\n(vs Rand)", "Direction\nAgree"]
    v1_vals = [
        v1_s["stroke_count_mae"],
        v1_s["stroke_count_exact_acc"],
        v1_s["stroke_count_within1_acc"],
        v1_s["pairwise_order_concordance"],
        v1_s["direction_agree_rate"],
    ]
    v3_vals = [
        v3_s["stroke_count_mae"],
        v3_s["stroke_count_exact_acc"],
        v3_s["stroke_count_within1_acc"],
        v3_s["pairwise_order_concordance"],
        v3_s["direction_agree_rate"],
    ]
    xo = np.arange(len(metrics))
    bv1 = ax.bar(xo - 0.18, v1_vals, width=0.34, color="#94a3b8", edgecolor="#334155", label="Omniglot v1 (raw pixel MAP)")
    bv3 = ax.bar(xo + 0.18, v3_vals, width=0.34, color="#7c3aed", edgecolor="#4c1d95", label="Omniglot v3 (calibrated MAP, beta=0.08)")
    ax.plot([3 - 0.35, 3 + 0.35], [v3_r["pairwise_order_concordance"]] * 2, color="#dc2626", lw=2.0, ls="--",
            label=f"Random Order Baseline ({v3_r['pairwise_order_concordance']:.3f})")
    ax.set_xticks(xo)
    ax.set_xticklabels(metrics, fontsize=8.3)
    ax.set_ylim(0.0, 1.42)
    ax.set_ylabel("Metric Value (MAE in strokes; others 0-1)")
    ax.set_title("D. Omniglot Post-Hoc Hidden Human Stroke Recovery (Image-Only)")
    for r in list(bv1) + list(bv3):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.02, f"{r.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.6)
    ax.text(
        0.98, 0.96,
        f"Image Realism maxAUC:\n"
        f"A_BPL={p2c['aggregate']['A']['max_auc_mean']:.3f} | C_AG={p2c['aggregate']['C_AG']['max_auc_mean']:.3f}\n"
        f"D_v3={p2c['aggregate']['D_v3']['max_auc_mean']:.3f} (Wall 1 open vs 0.598 ceil)",
        transform=ax.transAxes, va="top", ha="right", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#faf5ff", edgecolor="#d8b4fe"),
    )
    ax.legend(loc="upper left", fontsize=7.2, frameon=True)

    out_path = os.path.join(FIG_DIR, "fig5_phase2_autoseed_graph.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    make_fig5()
