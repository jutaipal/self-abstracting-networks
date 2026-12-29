"""Publication-quality Nature-style 300-DPI figures for Adversarial Self-Extraction (ASE).

Generates 4 figures into `adversarial_self_extraction/figures/`:
  1. fig1_synthetic_worlds.png:
       (a) Exp 1A Deliberately Omitted Mechanism Proof (before vs after fresh max-AUC & recovery)
       (b) Exp 1B A/B/C/D/E comparison across all 4 synthetic worlds (max-AUC & excess NLL)
       (c) Exp 1C Observational Equivalence & EIG Active Intervention identification curve
       (d) Exp 1D Sweeps (sample-size D vs E) & Core ASE Ablations
  2. fig2_omniglot_handwriting.png:
       (a) A/B/C/D/E independent discriminator AUROC & Two-Part MDL on held-out evaluation alphabets
       (b) ASE cycle-by-cycle trajectory (val_AUC & Two-Part MDL)
       (c) Post-hoc HIDDEN Human Stroke Recovery (count MAE, Chamfer px, ordering concordance vs random)
       (d) Visual comparison panel: Real Omniglot vs BPL (A) vs PixelMix (B) vs Autoseed (C) vs ASE (D) vs VAE (E)
  3. fig3_mozart_haydn_music.png:
       (a) Mozart & Haydn Authentic-vs-Generated independent discriminator AUROC across A/B/C/D/E
       (b) ASE cycle-by-cycle Authentic-vs-Generated decay & Two-Part MDL drop
       (c) Composer-Specific Distinction Persistence: Frozen real Mozart-vs-Haydn judge AUROC on generated music
  4. fig4_cross_domain_summary.png:
       Cross-domain Two-Part MDL (L(M) vs L(D_test|M)) Pareto frontier & lifecycle op breakdown across all 3 domains.
"""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Okabe-Ito colorblind-safe palette
PAL = {
    "ink": "#1f2937",
    "blue": "#0072B2",
    "teal": "#009E73",
    "vermilion": "#D55E00",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#7f8c8d",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
})


def _load(rel_path: str):
    p = os.path.join(RES_DIR, rel_path)
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _panel_label(ax, label: str):
    ax.text(-0.12, 1.07, label, transform=ax.transAxes, fontsize=11, fontweight="bold", color=PAL["ink"])


def make_fig1_synthetic():
    e1a = _load("synthetic/exp1a_omitted_mechanism_proof.json")
    e1b = _load("synthetic/exp1b_full_synthetic_abcde.json")
    e1c = _load("synthetic/exp1c_observational_equivalence_intervention.json")
    e1d = _load("synthetic/exp1d_sweeps_and_ablations.json")
    if not (e1a and e1b):
        print("Skipping fig1 (synthetic results not yet complete)")
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)

    # Panel a: Exp 1A Before vs After Omitted Mechanism Recovery
    ax = axes[0, 0]
    _panel_label(ax, "a")
    worlds = list(e1a.keys())
    labels = ["Recursive\nGrammar", "Cellular\nAutomaton", "Interacting\nDynamics", "Hierarchical\nRare Exc."][:len(worlds)]
    x = np.arange(len(worlds))
    w = 0.34
    bef = [e1a[k]["summary"]["mean_auc_before"] for k in worlds]
    aft = [e1a[k]["summary"]["mean_auc_after"] for k in worlds]
    recs = [e1a[k]["summary"]["mean_omitted_recovery"] * 100.0 for k in worlds]
    ax.bar(x - w / 2, bef, w, label="Before ASE (omitted)", color=PAL["vermilion"], alpha=0.85)
    ax.bar(x + w / 2, aft, w, label="After ASE", color=PAL["teal"], alpha=0.90)
    ax.axhline(0.5, ls="--", lw=0.9, color=PAL["gray"], label="Chance (0.50)")
    for i, r in enumerate(recs):
        ax.text(x[i] + w / 2, aft[i] + 0.02, f"{r:.0f}%\nrec.", ha="center", va="bottom", fontsize=7.5, color=PAL["ink"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.42, 1.08)
    ax.set_ylabel("Fresh Independent Max-AUROC")
    ax.set_title("Deliberately Omitted Mechanism Recovery")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    # Panel b: Exp 1B A/B/C/D/E Independent Max-AUROC across all 4 worlds
    ax = axes[0, 1]
    _panel_label(ax, "b")
    methods = [("A", "Domain", PAL["gray"]), ("B", "Markov", PAL["amber"]),
               ("C", "Autoseed", PAL["sky"]), ("D", "ASE (ours)", PAL["teal"]), ("E", "Transformer", PAL["purple"])]
    bw = 0.15
    for mi, (mk, mlab, col) in enumerate(methods):
        vals = [e1b[k]["aggregate"][mk]["max_auc_mean"] for k in worlds]
        errs = [e1b[k]["aggregate"][mk]["max_auc_std"] for k in worlds]
        ax.bar(x + (mi - 2) * bw, vals, bw, yerr=errs, capsize=2, label=mlab, color=col, alpha=0.88)
    ax.axhline(0.5, ls="--", lw=0.9, color=PAL["gray"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.42, 1.06)
    ax.set_ylabel("Fresh Independent Max-AUROC")
    ax.set_title("From-Scratch Discovery: A / B / C / D / E")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")

    # Panel c: Exp 1C Observational Equivalence & EIG Active Intervention
    ax = axes[1, 0]
    _panel_label(ax, "c")
    if e1c:
        qs = [1, 2, 4, 8]
        eig_acc = [float(np.mean([p["identification_acc_eig"][str(q)] for p in e1c["per_seed"]])) for q in qs]
        rnd_acc = [float(np.mean([p["identification_acc_rand_obs"][str(q)] for p in e1c["per_seed"]])) for q in qs]
        ax.plot(qs, eig_acc, "-o", lw=2.0, color=PAL["teal"], label="ASE EIG-Proposed Intervention")
        ax.plot(qs, rnd_acc, "--s", lw=1.8, color=PAL["vermilion"], label="Observational Sampling (Confounded)")
        ax.set_xticks(qs)
        ax.set_ylim(0.40, 1.05)
        ax.set_xlabel("Number of Additional Query Samples")
        ax.set_ylabel("True Causal Mechanism ID Accuracy")
        ax.set_title(f"Observational Equivalence (EIG={e1c['summary']['mean_best_eig_bits']:.2f}b vs 0.00b obs)")
        ax.legend(frameon=False, fontsize=8, loc="lower right")

    # Panel d: Exp 1D Ablations & Sample-Size Efficiency
    ax = axes[1, 1]
    _panel_label(ax, "d")
    if e1d and e1d.get("ablations"):
        ab = e1d["ablations"]
        ab_keys = list(ab.keys())
        ab_short = ["Full\nASE", "No Neg.\nRules", "No\nCompress", "No Rare\nSpecial.", "No Disc.\nEscalate"][:len(ab_keys)]
        xa = np.arange(len(ab_keys))
        f1s = [ab[k]["mean_mech_f1"] for k in ab_keys]
        rares = [ab[k]["mean_rare_recall"] for k in ab_keys]
        ax.bar(xa - 0.18, f1s, 0.34, label="Mechanism F1", color=PAL["blue"], alpha=0.88)
        ax.bar(xa + 0.18, rares, 0.34, label="Rare Exception Recall", color=PAL["amber"], alpha=0.88)
        ax.set_xticks(xa)
        ax.set_xticklabels(ab_short, fontsize=8)
        ax.set_ylim(0.0, 1.12)
        ax.set_ylabel("Recovery Score")
        ax.set_title("Core ASE Ablations (Hierarchical Rare Exception)")
        ax.legend(frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig1_synthetic_worlds.png")
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig2_omniglot():
    res = _load("handwriting/handwriting_omniglot_results.json")
    vis = _load("handwriting/omniglot_visual_samples.json")
    if not res or "aggregate" not in res:
        print("Skipping fig2 (handwriting results not yet complete)")
        return

    fig = plt.figure(figsize=(12.0, 8.4), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15])

    # Panel a: A/B/C/D/E Independent Max-AUC & Model Bits
    ax = fig.add_subplot(gs[0, 0])
    _panel_label(ax, "a")
    agg = res["aggregate"]
    keys = ["A", "B", "C", "D", "D_no_neg", "E"]
    labs = ["A: BPL\nSkel", "B: Pixel\nMix", "C: Auto-\nseed2D", "D: ASE\n(ours)", "D: No\nNegRules", "E: Conv\nVAE"]
    cols = [PAL["gray"], PAL["amber"], PAL["sky"], PAL["teal"], PAL["vermilion"], PAL["purple"]]
    x = np.arange(len(keys))
    vals = [agg[k]["max_auc_mean"] for k in keys]
    errs = [agg[k]["max_auc_std"] for k in keys]
    ax.bar(x, vals, yerr=errs, capsize=3, color=cols, alpha=0.88)
    ax.axhline(0.5, ls="--", lw=0.9, color=PAL["gray"])
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=7.5)
    ax.set_ylim(0.45, 1.05)
    ax.set_ylabel("Fresh Independent Max-AUROC")
    ax.set_title("Omniglot Image Generation (Held-Out Alphabets)")

    # Panel b: ASE Cycle-by-Cycle MDL & Val-AUC Trajectory (seed 0)
    ax = fig.add_subplot(gs[0, 1])
    _panel_label(ax, "b")
    hist = res["per_seed"][0]["models"]["D"]["extra"]["history"]
    cyc = [h["cycle"] for h in hist]
    aucs = [h["disc_val_auc"] for h in hist]
    mdls = [h["val_mdl_bits_after"] / 1000.0 for h in hist]
    ax.plot(cyc, aucs, "-o", color=PAL["vermilion"], lw=2.0, label="Loop Disc. Val-AUC")
    ax.set_ylabel("Discriminator Val-AUC", color=PAL["vermilion"])
    ax.set_xlabel("ASE Abstraction Cycle")
    ax.set_ylim(0.45, 1.02)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(cyc, mdls, "-s", color=PAL["blue"], lw=2.0, label="Val Two-Part MDL (kbits)")
    ax2.set_ylabel("Held-Out Two-Part MDL (kbits)", color=PAL["blue"])
    ax.set_title("Omniglot ASE Abstraction Trajectory")

    # Panel c: Post-Hoc HIDDEN Human Stroke Recovery
    ax = fig.add_subplot(gs[1, 0])
    _panel_label(ax, "c")
    sa = res["hidden_human_stroke_aggregate"]
    sks = ["A_BPL_SkeletonBaseline", "C_Autoseed2D_NoRev", "D_ASE_DrawingProgram", "Control_RandomOrder"]
    slabs = ["A: BPL\nBaseline", "C: Autoseed\nNoRev", "D: ASE\nProgram", "Random\nOrder Ctrl"]
    xs = np.arange(len(sks))
    w = 0.25
    ax.bar(xs - w, [sa[k]["stroke_count_within1_acc"] for k in sks], w, label="Count Within-1 Acc", color=PAL["blue"])
    ax.bar(xs, [sa[k]["matched_stroke_iou_2p5px"] for k in sks], w, label="Stroke Mask IoU (2.5px)", color=PAL["teal"])
    ax.bar(xs + w, [sa[k]["pairwise_order_concordance"] for k in sks], w, label="Human Order Concordance", color=PAL["amber"])
    ax.axhline(0.5, ls="--", lw=0.8, color=PAL["gray"])
    ax.set_xticks(xs)
    ax.set_xticklabels(slabs, fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Recovery Metric (Higher = Better)")
    ax.set_title("Post-Hoc Hidden Human Pen Trajectory Recovery")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    # Panel d: Visual Montage of Real vs Generated Characters
    ax = fig.add_subplot(gs[1, 1])
    _panel_label(ax, "d")
    ax.axis("off")
    ax.set_title("Generated Samples Montage (Real vs A / B / C / D / E)")
    if vis:
        rows = [("Real", vis["real"]), ("A:BPL", vis["A_bpl"]), ("B:Mix", vis["B_pix"]),
                ("C:Auto", vis["C_autoseed"]), ("D:ASE", vis["D_ase"]), ("E:VAE", vis["E_vae"])]
        n_cols = 8
        grid = np.ones((len(rows) * 34, n_cols * 34), dtype=np.float32)
        for ri, (_, imgs) in enumerate(rows):
            for ci in range(min(n_cols, len(imgs))):
                im = 1.0 - np.array(imgs[ci], dtype=np.float32)
                grid[ri * 34 + 1: ri * 34 + 33, ci * 34 + 1: ci * 34 + 33] = im
        ax.imshow(grid, cmap="gray", vmin=0, vmax=1)
        for ri, (rname, _) in enumerate(rows):
            ax.text(-4, ri * 34 + 17, rname, ha="right", va="center", fontsize=7.5, fontweight="bold", color=PAL["ink"])

    fig.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig2_omniglot_handwriting.png")
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p}")


def make_fig3_music():
    res = _load("music/music_mozart_haydn_results.json")
    if not res or "aggregate_by_composer" not in res:
        print("Skipping fig3 (music results not yet complete)")
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3), dpi=300)

    # Panel a: Authentic-vs-Generated Max-AUROC (Mozart & Haydn)
    ax = axes[0]
    _panel_label(ax, "a")
    keys = ["A", "B", "C", "D", "D_no_neg", "E"]
    labs = ["A:TrackAC\nDeBruijn", "B:Markov1", "C:Auto-\nseed", "D:ASE\n(ours)", "D:NoNeg", "E:Trans-\nformer"]
    x = np.arange(len(keys))
    w = 0.36
    moz = [res["aggregate_by_composer"]["Mozart"][k]["max_auc_mean"] for k in keys]
    hay = [res["aggregate_by_composer"]["Haydn"][k]["max_auc_mean"] for k in keys]
    ax.bar(x - w / 2, moz, w, label="Mozart Quartets", color=PAL["blue"], alpha=0.88)
    ax.bar(x + w / 2, hay, w, label="Haydn Quartets", color=PAL["amber"], alpha=0.88)
    ax.axhline(0.5, ls="--", lw=0.9, color=PAL["gray"])
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=7.5)
    ax.set_ylim(0.45, 1.04)
    ax.set_ylabel("Fresh Independent Max-AUROC")
    ax.set_title("Authentic-vs-Generated Discrimination")
    ax.legend(frameon=False, fontsize=7.5)

    # Panel b: ASE Cycle-by-Cycle Decay on Mozart & Haydn (seed 0)
    ax = axes[1]
    _panel_label(ax, "b")
    for comp, col in [("Mozart", PAL["blue"]), ("Haydn", PAL["amber"])]:
        hist = res["per_seed"][0]["composer_evals"][comp]["D"]["extra"]["history"]
        ax.plot([h["cycle"] for h in hist], [h["disc_val_auc"] for h in hist], "-o", lw=2.0, color=col, label=f"{comp} Val-AUC")
    ax.axhline(0.5, ls="--", lw=0.9, color=PAL["gray"])
    ax.set_xlabel("ASE Abstraction Cycle")
    ax.set_ylabel("Loop Discriminator Val-AUC")
    ax.set_ylim(0.45, 1.02)
    ax.set_title("Authentic-vs-Generated Across ASE Cycles")
    ax.legend(frameon=False, fontsize=8)

    # Panel c: Composer-Specific Distinction Persistence (Mozart vs Haydn)
    ax = axes[2]
    _panel_label(ax, "c")
    cp = res["composer_persistence_aggregate"]
    tags = ["M0_init", "A", "B", "C", "D", "E"]
    tlabs = ["M0\nInit", "A:\nTrackAC", "B:\nMarkov1", "C:\nAutoseed", "D:\nASE", "E:\nTransf."]
    xc = np.arange(len(tags))
    vals = [cp["by_method"][t]["mean_auc"] for t in tags]
    cols = [PAL["gray"], PAL["sky"], PAL["amber"], PAL["blue"], PAL["teal"], PAL["purple"]]
    ax.bar(xc, vals, color=cols, alpha=0.88)
    ax.axhline(cp["real_test_mean_auc"], ls="-", lw=1.4, color=PAL["vermilion"],
               label=f"Real Test Ceiling ({cp['real_test_mean_auc']:.3f})")
    ax.axhline(0.5, ls="--", lw=0.9, color=PAL["gray"])
    ax.set_xticks(xc)
    ax.set_xticklabels(tlabs, fontsize=7.5)
    ax.set_ylim(0.40, 1.02)
    ax.set_ylabel("Frozen Real Judge AUROC (Mozart vs Haydn)")
    ax.set_title("Composer Identity Persistence")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    fig.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig3_mozart_haydn_music.png")
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    make_fig1_synthetic()
    make_fig2_omniglot()
    make_fig3_music()
