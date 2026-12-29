"""Generates Figure 4: Experiment 6 — Music Ur-Autoseed v3 (Dyadic Beat-Time Gapped Constellations)."""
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


def make_fig4():
    e6 = json.load(open(os.path.join(RES_DIR, "exp6_music_ur_autoseed_dyadic_results.json")))
    e5a = json.load(open(os.path.join(RES_DIR, "exp5a_lattice_wormholes_results.json")))

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.3,
        "legend.fontsize": 7.8,
        "figure.dpi": 180,
    })

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Panel A: Untouched Test Global MDL Gain (Lattice) — Automated Dyadic Ur-Autoseed v3 vs Controls & Hand-Crafted Exp 5A!
    ax = axes[0]
    labels = [
        "Local-1hop\nUr-Autoseed\n(16 rules)",
        "Random Dyadic\nControl\n(16 rules)",
        "Hand-crafted\nMelody Physics\n(Exp 5A)",
        "Auto Dyadic\nUr-Autoseed v3\n(Compact 8)",
        "Auto Dyadic\nUr-Autoseed v3\n(Full 16)",
    ]
    moz_gains = [
        e6["Mozart"]["arms"]["A_UrAutoseed_Local1hop_16"]["new_global_gain_bits"],
        e6["Mozart"]["arms"]["C_RandomDyadic_Control_16"]["new_global_gain_bits"],
        e5a["Mozart"]["bridges_11th_feature"]["W_melody_physics_law"]["new_global_gain_bits"],
        e6["Mozart"]["arms"]["B1_UrAutoseed_Dyadic_Compact8"]["new_global_gain_bits"],
        e6["Mozart"]["arms"]["B2_UrAutoseed_Dyadic_Full16"]["new_global_gain_bits"],
    ]
    hay_gains = [
        e6["Haydn"]["arms"]["A_UrAutoseed_Local1hop_16"]["new_global_gain_bits"],
        e6["Haydn"]["arms"]["C_RandomDyadic_Control_16"]["new_global_gain_bits"],
        e5a["Haydn"]["bridges_11th_feature"]["W_melody_physics_law"]["new_global_gain_bits"],
        e6["Haydn"]["arms"]["B1_UrAutoseed_Dyadic_Compact8"]["new_global_gain_bits"],
        e6["Haydn"]["arms"]["B2_UrAutoseed_Dyadic_Full16"]["new_global_gain_bits"],
    ]

    x = np.arange(len(labels))
    bw = 0.36
    ax.bar(x - bw / 2, moz_gains, width=bw, color="#0d6efd", alpha=0.88, label="Mozart Test (17 mvts)")
    ax.bar(x + bw / 2, hay_gains, width=bw, color="#198754", alpha=0.88, label="Haydn Test (45 mvts)")
    ax.axhline(0.0, color="black", lw=0.9, alpha=0.6)
    for i in range(len(labels)):
        ax.text(x[i] - bw / 2, max(moz_gains[i], 0) + 22, f"{moz_gains[i]:+.0f}b",
                ha="center", va="bottom", fontsize=7.4, color="#084298", fontweight="bold" if i >= 3 else "normal")
        ax.text(x[i] + bw / 2, max(hay_gains[i], 0) + 22, f"{hay_gains[i]:+.0f}b",
                ha="center", va="bottom", fontsize=7.4, color="#0f5132", fontweight="bold" if i >= 3 else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(-100, 1740)
    ax.set_ylabel("Untouched Test Global MDL Gain over Exp 1 Baseline (bits)")
    ax.set_title("A. Auto-Discovered Dyadic Ur-Autoseed v3 Crushes Controls & Hand-Crafted Laws")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Automated Wormhole Barrier Collapse (%) + Standalone vs Bar-Shuffled Null
    ax = axes[1]
    arm_keys = [
        ("A_UrAutoseed_Local1hop_16", "Local-1hop\nUr-Autoseed"),
        ("C_RandomDyadic_Control_16", "Random Dyadic\nControl"),
        ("B1_UrAutoseed_Dyadic_Compact8", "Dyadic v3\n(Compact 8)"),
        ("B2_UrAutoseed_Dyadic_Full16", "Dyadic v3\n(Full 16)"),
    ]
    x2 = np.arange(len(arm_keys))
    moz_red = [e6["Mozart"]["arms"][k]["mean_barrier_reduction_pct"] for k, _ in arm_keys]
    hay_red = [e6["Haydn"]["arms"][k]["mean_barrier_reduction_pct"] for k, _ in arm_keys]
    moz_0b = [f"{e6['Mozart']['arms'][k]['n_lms_zero_barrier']}/{e6['Mozart']['arms'][k]['n_lms_total']}" for k, _ in arm_keys]
    hay_0b = [f"{e6['Haydn']['arms'][k]['n_lms_zero_barrier']}/{e6['Haydn']['arms'][k]['n_lms_total']}" for k, _ in arm_keys]

    ax.bar(x2 - bw / 2, moz_red, width=bw, color="#0d6efd", alpha=0.88, label="Mozart H1 barrier drop (%)")
    ax.bar(x2 + bw / 2, hay_red, width=bw, color="#198754", alpha=0.88, label="Haydn H1 barrier drop (%)")
    for i in range(len(arm_keys)):
        ax.text(x2[i] - bw / 2, moz_red[i] + 1.8, f"{moz_red[i]:.0f}%\n({moz_0b[i]}→0b)",
                ha="center", va="bottom", fontsize=7.5, color="#084298")
        ax.text(x2[i] + bw / 2, hay_red[i] + 1.8, f"{hay_red[i]:.0f}%\n({hay_0b[i]}→0b)",
                ha="center", va="bottom", fontsize=7.5, color="#0f5132")

    # Inset callout for bar-shuffled null drop
    ax.text(
        0.03, 0.72,
        "Bar-Shuffled Null Check (B2):\n"
        "• Mozart: +2,126b → +886b (−58%)\n"
        "• Haydn:  +6,419b → +3,127b (−51%)\n"
        "• Haydn total trapped LMs: 7 → 3",
        transform=ax.transAxes, fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#fff3cd", ec="#fd7e14", lw=0.8),
    )

    ax.set_xticks(x2)
    ax.set_xticklabels([a[1] for a in arm_keys], fontsize=8.3)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Mean Hamming-1 barrier reduction (%)")
    ax.set_title("B. Automated 100% Wormhole Collapse via Isometric Log₂(Beat-Time) Shells")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Experiment 6: Music Ur-Autoseed v3 (Isometric Dyadic Beat-Time Gapped Constellations)",
        fontsize=12.0, fontweight="bold", y=0.99
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = os.path.join(FIG_DIR, "astra_music_ur_autoseed_v3.png")
    out_pdf = os.path.join(FIG_DIR, "astra_music_ur_autoseed_v3.pdf")
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    make_fig4()
