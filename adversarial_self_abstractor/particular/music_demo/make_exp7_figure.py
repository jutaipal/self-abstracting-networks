"""Generates Figure 5: Experiment 7A (Music) & 7B (Vision) — Clean Layer-Cake Ur-Autoseed
(WITH CMI vs WITHOUT MI, Frozen Peel vs Joint Back-Solve, Stopping at Sampling-Error Limit)."""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def make_fig5():
    e7a = json.load(open(os.path.join(RES_DIR, "exp7a_music_layer_cake_results.json")))
    e7b = json.load(open(os.path.join(RES_DIR, "exp7b_vision_layer_cake_results.json")))
    e6 = json.load(open(os.path.join(RES_DIR, "exp6_music_ur_autoseed_dyadic_results.json")))

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.6,
        "figure.dpi": 180,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.4))

    # ------------------------------------------------------------------
    # Panel A: Music 2x2 Ablation — Standalone Untouched Test MDL Gain (Mozart & Haydn)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    arms = [
        ("Exp6_SingleLayer", "Single-Layer\nExp 6 (16r)"),
        ("1_NoMI_FrozenPeel", "No-MI\nFrozen Peel"),
        ("2_NoMI_JointSolve", "No-MI\nJoint Solve"),
        ("3_CMI_FrozenPeel", "CMI\nFrozen Peel"),
        ("4_CMI_JointSolve", "CMI +\nJoint Solve"),
    ]
    x = np.arange(len(arms))
    bw = 0.36
    moz_s = [e6["Mozart"]["arms"]["B2_UrAutoseed_Dyadic_Full16"]["standalone_mdl_gain_over_unigram_test"]]
    hay_s = [e6["Haydn"]["arms"]["B2_UrAutoseed_Dyadic_Full16"]["standalone_mdl_gain_over_unigram_test"]]
    for k, _ in arms[1:]:
        moz_s.append(e7a["Mozart"]["arms"][k]["standalone_test_mdl_gain"])
        hay_s.append(e7a["Haydn"]["arms"][k]["standalone_test_mdl_gain"])

    ax.bar(x - bw / 2, np.array(moz_s) / 1000.0, width=bw, color="#0d6efd", alpha=0.88, label="Mozart Test (17 mvts)")
    ax.bar(x + bw / 2, np.array(hay_s) / 1000.0, width=bw, color="#198754", alpha=0.88, label="Haydn Test (45 mvts)")
    for i in range(len(arms)):
        ax.text(x[i] - bw / 2, moz_s[i] / 1000.0 + 0.18, f"+{moz_s[i]/1000:.2f}k",
                ha="center", va="bottom", fontsize=7.2, color="#084298", fontweight="bold" if i == 4 else "normal")
        ax.text(x[i] + bw / 2, hay_s[i] / 1000.0 + 0.18, f"+{hay_s[i]/1000:.2f}k",
                ha="center", va="bottom", fontsize=7.2, color="#0f5132", fontweight="bold" if i == 4 else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels([a[1] for a in arms], fontsize=8.0)
    ax.set_ylim(0, 14.8)
    ax.set_ylabel("Standalone untouched Test MDL gain (kilobits)")
    ax.set_title("A. Music Layer-Cake: Both CMI & Joint Back-Solve Stack Additively")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: Layer-by-Layer CMI Decay vs Sampling-Error Floor & Test MDL Gain (Haydn)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    hist_h = e7a["Haydn"]["arms"]["4_CMI_JointSolve"]["layer_history"]
    ls = [h["layer"] for h in hist_h]
    cmis = [h["top_cand_cmi_bits"] for h in hist_h]
    flrs = [h["sampling_floor_bits"] for h in hist_h]
    gains = [h["test_mdl_gain"] / 1000.0 for h in hist_h]

    ax2 = ax.twinx()
    l1, = ax.plot(ls, cmis, "-o", color="#dc3545", lw=2.2, ms=6.0, label="Top residual CMI per layer (bits, left)")
    l2, = ax.plot(ls, flrs, "--s", color="#6c757d", lw=1.6, ms=4.5, label="Search-calibrated sampling floor (bits, left)")
    l3, = ax2.plot(ls, gains, "-^", color="#198754", lw=2.2, ms=6.5, label="Cumulative Haydn Test MDL gain (kb, right)")

    layer_tags = ["L1: Unison\nreturns", "L2: Chrom.\nresolutions", "L3: Dom/5th\nanswers",
                  "L4: Diatonic\nNCT→CT", "L5: Tonic\n1–8b shells", "L6: Dom.\n1–8b shells"]
    ax.set_xticks(ls)
    ax.set_xticklabels(layer_tags, fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(8, 15000)
    ax2.set_ylim(4.5, 14.2)
    ax.set_ylabel("Residual CMI vs Sampling Floor (bits, log scale)", color="#dc3545")
    ax2.set_ylabel("Untouched Haydn Test MDL gain (kilobits)", color="#198754")
    ax.set_title("B. Haydn CMI Layer Peeling: Textbook Musical Hierarchy Above Noise Floor")
    ax.legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()],
              loc="center right", frameon=True, framealpha=0.92, fontsize=7.4)
    ax.grid(alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Full-Lattice Global MDL Gains (Exp 7A vs Exp 6 vs Exp 5A)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    lat_labels = [
        "Exp 5A:\nMelody Law\n(hand-craft)",
        "Exp 6:\nSingle-Layer\nDyadic (16r)",
        "Exp 7A:\nNo-MI\nFrozenPeel",
        "Exp 7A:\nNo-MI\nJointSolve",
        "Exp 7A:\nCMI\nFrozenPeel",
        "Exp 7A:\nCMI +\nJointSolve",
    ]
    moz_l = [
        280.4,
        e6["Mozart"]["arms"]["B2_UrAutoseed_Dyadic_Full16"]["new_global_gain_bits"],
        e7a["Mozart"]["arms"]["1_NoMI_FrozenPeel"]["lattice_wormhole"]["new_global_gain_bits"],
        e7a["Mozart"]["arms"]["2_NoMI_JointSolve"]["lattice_wormhole"]["new_global_gain_bits"],
        e7a["Mozart"]["arms"]["3_CMI_FrozenPeel"]["lattice_wormhole"]["new_global_gain_bits"],
        e7a["Mozart"]["arms"]["4_CMI_JointSolve"]["lattice_wormhole"]["new_global_gain_bits"],
    ]
    hay_l = [
        321.5,
        e6["Haydn"]["arms"]["B2_UrAutoseed_Dyadic_Full16"]["new_global_gain_bits"],
        e7a["Haydn"]["arms"]["1_NoMI_FrozenPeel"]["lattice_wormhole"]["new_global_gain_bits"],
        e7a["Haydn"]["arms"]["2_NoMI_JointSolve"]["lattice_wormhole"]["new_global_gain_bits"],
        e7a["Haydn"]["arms"]["3_CMI_FrozenPeel"]["lattice_wormhole"]["new_global_gain_bits"],
        e7a["Haydn"]["arms"]["4_CMI_JointSolve"]["lattice_wormhole"]["new_global_gain_bits"],
    ]
    x3 = np.arange(len(lat_labels))
    ax.bar(x3 - bw / 2, moz_l, width=bw, color="#0d6efd", alpha=0.88, label="Mozart Test (all 0.0b barrier)")
    ax.bar(x3 + bw / 2, hay_l, width=bw, color="#198754", alpha=0.88, label="Haydn Test (all 0.0b barrier, 7/7)")
    for i in range(len(lat_labels)):
        ax.text(x3[i] - bw / 2, moz_l[i] + 55, f"+{moz_l[i]:.0f}", ha="center", va="bottom", fontsize=7.0, color="#084298")
        ax.text(x3[i] + bw / 2, hay_l[i] + 55, f"+{hay_l[i]:.0f}", ha="center", va="bottom", fontsize=7.0, color="#0f5132")

    ax.set_xticks(x3)
    ax.set_xticklabels(lat_labels, fontsize=7.6)
    ax.set_ylim(0, 4550)
    ax.set_ylabel("Untouched Test Global Lattice MDL Gain (bits)")
    ax.set_title("C. Full Causal Lattice: Layer-Cake Hits +3,991b (Haydn) / +1,477b (Mozart)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel D: Vision Exp 7B (Oxford-IIIT Pets) — Sampling-Floor Stop Prevents Joint Overfitting!
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    for akey, label, col, ls_style in (
        ("1_NoMI_FrozenPeel", "No-MI FrozenPeel (stagewise shrinkage)", "#0d6efd", "-o"),
        ("2_NoMI_JointSolve", "No-MI JointSolve (peels past floor → overfits!)", "#dc3545", "--s"),
        ("4_CMI_JointSolve",  "CMI + JointSolve (stops at L=2, 31 params!)", "#198754", "-^"),
    ):
        hh = e7b["arms"][akey]["layer_history"]
        ax.plot([h["layer"] for h in hh], [h["val_nll"] for h in hh], ls_style,
                color=col, lw=2.1, ms=6.0, label=label)

    mono_nll = e7b["arms"]["0_Monolithic_AllFeatures"]["val_nll"]
    ax.axhline(mono_nll, color="#6c757d", linestyle=":", lw=1.4,
               label=f"Monolithic All-Features (510 params, Val NLL={mono_nll:.3f})")

    # Mark CMI auto-stop point
    cmi_h = e7b["arms"]["4_CMI_JointSolve"]["layer_history"][-1]
    ax.annotate("CMI auto-stops at L=2\n(31 params vs 510!\nVal AUC=0.752)",
                xy=(cmi_h["layer"], cmi_h["val_nll"]), xytext=(2.2, 0.531),
                fontsize=7.8, color="#0f5132", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#0f5132", lw=1.1))

    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Layer-Cake peeling round (16 features / layer)")
    ax.set_ylabel("Unseen-breed Val NLL (lower is better)")
    ax.set_ylim(0.525, 0.595)
    ax.set_title("D. 2D Vision (Oxford Pets): CMI Floor Stops Before Joint Overfit")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Experiment 7: Clean Layer-Cake Ur-Autoseed — CMI vs. No-MI & Joint Back-Solve Across Music & Vision",
        fontsize=12.2, fontweight="bold", y=0.992
    )
    plt.tight_layout(rect=[0, 0, 1, 0.968])
    out_png = os.path.join(FIG_DIR, "astra_layer_cake_cmi.png")
    out_pdf = os.path.join(FIG_DIR, "astra_layer_cake_cmi.pdf")
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    make_fig5()
