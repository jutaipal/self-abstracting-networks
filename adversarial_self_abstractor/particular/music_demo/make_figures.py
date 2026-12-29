"""Generates publication-quality figures for the empirical test of Astra's expanded Kolmogorov theory on music."""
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


def make_fig1():
    exp1 = json.load(open(os.path.join(RES_DIR, "exp1_feature_lattice_results.json")))
    exp2 = json.load(open(os.path.join(RES_DIR, "exp2_motif_dictionary_results.json")))
    exp4 = json.load(open(os.path.join(RES_DIR, "exp4_spring_collapse_results.json")))
    moz_npz = np.load(os.path.join(RES_DIR, "exp1_mozart_lattice.npz"))
    hay_npz = np.load(os.path.join(RES_DIR, "exp1_haydn_lattice.npz"))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 180,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))

    # ------------------------------------------------------------------
    # Panel A: Empirical Kolmogorov Structure Function h_x(k) + Nonconvex Pareto Front (Mozart Test)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    m_b = moz_npz["model_bits"]
    r_b = moz_npz["resid_test"]
    tot = m_b + r_b
    a_moz = exp1["Mozart"]["audits"]["test"]

    ax.scatter(m_b / 1000.0, r_b / 1000.0, s=9, alpha=0.22, color="#6c757d", label="All 1,024 causal models")

    p_pts = a_moz["pareto_points"]
    hull_pts = [p for p in p_pts if p["on_hull"]]
    skip_pts = [p for p in p_pts if not p["on_hull"]]
    ax.plot(
        [p["m"] / 1000.0 for p in hull_pts],
        [p["r"] / 1000.0 for p in hull_pts],
        "-o", color="#0d6efd", lw=1.8, ms=4.8,
        label=f"Lower convex hull ({len(hull_pts)} models)"
    )
    ax.scatter(
        [p["m"] / 1000.0 for p in skip_pts],
        [p["r"] / 1000.0 for p in skip_pts],
        marker="x", s=46, linewidths=1.8, color="#dc3545", zorder=5,
        label=f"Skipped by ALL linear prices λ ({len(skip_pts)}/{len(p_pts)} = {a_moz['skipped_frac']*100:.1f}%)"
    )
    g_i = a_moz["global_mask"]
    ax.scatter(
        [m_b[g_i] / 1000.0], [r_b[g_i] / 1000.0],
        marker="*", s=160, color="#198754", edgecolor="black", lw=0.7, zorder=7,
        label=f"Global MDL min ({tot[g_i]/1000:.2f} kb)"
    )
    for lm in a_moz["trapped_details"]:
        li = lm["mask"]
        ax.scatter(
            [m_b[li] / 1000.0], [r_b[li] / 1000.0],
            marker="^", s=70, color="#6f42c1", edgecolor="black", lw=0.6, zorder=6,
            label=f"Trapped H1 local min (barrier={lm['barrier_to_global_r1']:.0f}b)"
        )
    # Draw slope -1 break-even iso-MDL line through global optimum
    x_line = np.linspace(0, 14, 100)
    y_line = (tot[g_i] / 1000.0) - x_line
    ax.plot(x_line, y_line, "--", color="#198754", alpha=0.55, lw=1.1, label="Slope −1 iso-MDL line (L = m + r)")

    ax.set_xlim(-0.5, 36.0)
    ax.set_ylim(47.5, 68.5)
    ax.set_xlabel("Model description length m(S) (kilobits)")
    ax.set_ylabel("Causal test residual r(S) (kilobits)")
    ax.set_title("A. Mozart Structure Function h_x(k) & Nonconvex Pareto Front (Cutoff.lean)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: Substitution Traps & Minimax Barrier Heights (Haydn Test 7 Trapped Minima)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    a_hay = exp1["Haydn"]["audits"]["test"]
    trapped = sorted(a_hay["trapped_details"], key=lambda x: x["excess_over_global"])
    labels_b = []
    for t in trapped:
        short = []
        for f in t["factors"]:
            if f == "F1_harm_beat":
                short.append("HarmBeat")
            elif f == "F3_meter_dur":
                short.append("MeterDur")
            elif f == "F4_iv1":
                short.append("IV1_full")
        labels_b.append("+".join(short))

    y_pos = np.arange(len(trapped))
    excess_vals = [t["excess_over_global"] for t in trapped]
    bar_r1 = [t["barrier_to_global_r1"] for t in trapped]
    bar_r2 = [t["barrier_to_global_r2"] for t in trapped]

    w_bar = 0.36
    ax.barh(y_pos + w_bar / 2, excess_vals, height=w_bar, color="#fd7e14", alpha=0.85,
            label="Suboptimality L(LM) − L(global) (bits)")
    ax.barh(y_pos - w_bar / 2, bar_r1, height=w_bar, color="#6f42c1", alpha=0.9,
            label="Hamming-1 minimax barrier H(LM, global) (bits)")
    for i, (ex, br) in enumerate(zip(excess_vals, bar_r1)):
        ax.text(max(ex, br) + 90, i, f"H₁={br:.0f}b, H₂=0b", va="center", fontsize=7.8, color="#212529")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b, fontsize=8.3)
    ax.set_xlim(0, max(excess_vals) * 1.28)
    ax.set_xlabel("Bits (untouched Haydn Test: 45 movements, 21,925 notes)")
    ax.set_title("B. Haydn Substitution Traps: 7 Trapped H1 Minima (All Escaped at j=2)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(axis="x", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Real Lossless Motif-Dictionary Local Minima vs Markov-1 Null (Exp 2, 62 Test Mvts)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    cats = ["Mozart\n(top-gain)", "Mozart\n(multiscale)", "Haydn\n(top-gain)", "Haydn\n(multiscale)"]
    real_lms = [
        exp2["Mozart"]["top_gain"]["real_summary"]["mean_n_local_minima_r1"],
        exp2["Mozart"]["multiscale"]["real_summary"]["mean_n_local_minima_r1"],
        exp2["Haydn"]["top_gain"]["real_summary"]["mean_n_local_minima_r1"],
        exp2["Haydn"]["multiscale"]["real_summary"]["mean_n_local_minima_r1"],
    ]
    null_lms = [
        exp2["Mozart"]["top_gain"]["markov1_null_summary"]["mean_n_local_minima_r1"],
        exp2["Mozart"]["multiscale"]["markov1_null_summary"]["mean_n_local_minima_r1"],
        exp2["Haydn"]["top_gain"]["markov1_null_summary"]["mean_n_local_minima_r1"],
        exp2["Haydn"]["multiscale"]["markov1_null_summary"]["mean_n_local_minima_r1"],
    ]
    real_maxbar = [
        exp2["Mozart"]["top_gain"]["real_summary"]["max_lm_barrier_r1"],
        exp2["Mozart"]["multiscale"]["real_summary"]["max_lm_barrier_r1"],
        exp2["Haydn"]["top_gain"]["real_summary"]["max_lm_barrier_r1"],
        exp2["Haydn"]["multiscale"]["real_summary"]["max_lm_barrier_r1"],
    ]
    null_maxbar = [
        exp2["Mozart"]["top_gain"]["markov1_null_summary"]["max_lm_barrier_r1"],
        exp2["Mozart"]["multiscale"]["markov1_null_summary"]["max_lm_barrier_r1"],
        exp2["Haydn"]["top_gain"]["markov1_null_summary"]["max_lm_barrier_r1"],
        exp2["Haydn"]["multiscale"]["markov1_null_summary"]["max_lm_barrier_r1"],
    ]

    x = np.arange(len(cats))
    bw = 0.34
    b1 = ax.bar(x - bw / 2, real_maxbar, width=bw, color="#0d6efd", alpha=0.88,
                label="Real music: max H1 barrier (bits)")
    b2 = ax.bar(x + bw / 2, null_maxbar, width=bw, color="#adb5bd", alpha=0.90,
                label="Matched Markov-1 null: max H1 barrier (bits)")
    for i in range(len(cats)):
        ax.text(x[i] - bw / 2, real_maxbar[i] + 1.2, f"{real_maxbar[i]:.1f}b\n({real_lms[i]:.1f} LMs)",
                ha="center", va="bottom", fontsize=7.5, color="#084298")
        ax.text(x[i] + bw / 2, null_maxbar[i] + 1.2, f"{null_maxbar[i]:.1f}b\n({null_lms[i]:.1f} LMs)",
                ha="center", va="bottom", fontsize=7.5, color="#495057")

    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 74)
    ax.set_ylabel("Max Hamming-1 barrier height (bits)")
    ax.set_title("C. Lossless Motif-Dictionary Barriers: Real Music vs Markov-1 Null (62 Mvts)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel D: Smooth Factorized Collapse vs Wormhole vs Direct (Spring.lean on Mozart)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    sw = exp4["Mozart"]["sweep"]
    rs = [row["ratio_lam_over_crit"] for row in sw]
    ax.plot(rs, [row["amp_direct"] for row in sw], "-s", color="#198754", lw=2.0, ms=5.5,
            label="Direct unfactorized ridge (survives past r=1)")
    ax.plot(rs, [row["amp_fac_large"] for row in sw], "-o", color="#0d6efd", lw=2.0, ms=5.5,
            label="Factorized (t³), large init")
    ax.plot(rs, [row["amp_fac_wormhole"] for row in sw], "--^", color="#fd7e14", lw=2.0, ms=6.0,
            label="Factorized (t³), small init + rare upweight wormhole")
    ax.plot(rs, [row["amp_fac_small"] for row in sw], "-x", color="#dc3545", lw=2.0, ms=6.5,
            label="Factorized (t³), small init (trapped at 0!)")

    ax.axvline(1.0, color="black", linestyle=":", lw=1.2, alpha=0.75)
    ax.axvspan(0.20, 1.0, color="#fff3cd", alpha=0.45, label="Bistable trapping zone (wormhole escapes)")
    ax.axvspan(1.0, 2.05, color="#f8d7da", alpha=0.35, label="Past fold bifurcation (all factorized collapse)")

    ax.set_xlim(0.05, 2.05)
    ax.set_ylim(-0.04, 0.85)
    ax.set_xlabel("Normalized penalty-to-frequency ratio r = λ / λ_crit(p, μ)")
    ax.set_ylabel("Learned chromatic-resolution amplitude")
    ax.set_title("D. Spring.lean Bifurcation on Real Mozart Rare Chromatic Resolution")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Empirical Test of Astra's Expanded Kolmogorov Compression Theory on Mozart & Haydn String Quartets",
        fontsize=12.5, fontweight="bold", y=0.992
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_png = os.path.join(FIG_DIR, "astra_kolmogorov_music_landscape.png")
    out_pdf = os.path.join(FIG_DIR, "astra_kolmogorov_music_landscape.pdf")
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


def make_fig2():
    exp2 = json.load(open(os.path.join(RES_DIR, "exp2_motif_dictionary_results.json")))
    exp3 = json.load(open(os.path.join(RES_DIR, "exp3_relations_ambiguity_results.json")))
    moz_sh = np.load(os.path.join(RES_DIR, "exp2_mozart_showcase.npz"))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))

    # Panel A: Single real Mozart movement's exact 4,096-dictionary structure function h_x(k)
    ax = axes[0]
    m = moz_sh["model_bits"]
    r = moz_sh["resid_bits"]
    tot = m + r
    mv_id = str(moz_sh["movement_id"])
    ax.scatter(m, r, s=8, alpha=0.18, color="#6c757d", label="All 4,096 lossless dictionaries")

    from common import pareto_and_convex_hull, greedy_descent, find_local_minima
    pf = pareto_and_convex_hull(m, r)
    g_i = int(np.argmin(tot))
    gr_i, _ = greedy_descent(tot, int(round(np.log2(len(tot)))), start=0, radius=1)
    lms = find_local_minima(tot, int(round(np.log2(len(tot)))), radius=1)
    trapped_lms = [i for i in lms if tot[i] > tot[g_i] + 1e-4]

    ax.plot(m[pf["hull"]], r[pf["hull"]], "-o", color="#0d6efd", lw=1.7, ms=4.5,
            label=f"Convex hull ({len(pf['hull'])})")
    ax.scatter(m[pf["skipped"]], r[pf["skipped"]], marker="x", s=40, color="#dc3545", zorder=5,
               label=f"Linear-price skipped ({len(pf['skipped'])}/{len(pf['pareto'])})")
    ax.scatter(m[trapped_lms], r[trapped_lms], marker="^", s=42, color="#6f42c1", alpha=0.85, zorder=6,
               label=f"Trapped H1 local minima ({len(trapped_lms)})")
    ax.scatter([m[g_i]], [r[g_i]], marker="*", s=160, color="#198754", edgecolor="black", lw=0.7, zorder=8,
               label=f"Global optimum ({tot[g_i]:.1f}b)")
    if gr_i != g_i:
        ax.scatter([m[gr_i]], [r[gr_i]], marker="D", s=70, color="#fd7e14", edgecolor="black", lw=0.7, zorder=8,
                   label=f"Greedy 1-step trapped (+{tot[gr_i]-tot[g_i]:.1f}b)")

    ax.set_xlabel("Dictionary description length m(D) (bits)")
    ax.set_ylabel("Exact lossless KT stream residual r(D) (bits)")
    ax.set_title(f"A. Exact 4,096-Dictionary Compression Landscape ({mv_id})")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel B: Two-level transformation & correspondence ambiguity (Exp 3: Oracle + Mozart + Haydn + Nulls)
    ax = axes[1]
    groups = ["Oracle\nSynth", "Mozart\nTest", "Mozart\nTranspNull", "Haydn\nTest", "Haydn\nTranspNull"]
    coders = [
        ("M0_identity_only", "M0: Identity only", "#6c757d"),
        ("M1_best1_greedy", "M1: Best-1 greedy", "#fd7e14"),
        ("M2_marginalized", "M2: Marginalized links", "#0d6efd"),
        ("M3_topdown_revised", "M3: Top-down revised", "#198754"),
        ("M4_wrong_prior", "M4: Wrong prior", "#dc3545"),
    ]
    x = np.arange(len(groups))
    bw = 0.16
    for ci, (ckey, clabel, ccol) in enumerate(coders):
        vals = []
        # Oracle uses slightly different key M0_identity
        okey = "M0_identity" if ckey == "M0_identity_only" else ckey
        vals.append(exp3["oracle_synthetic_control"]["bits_per_return"][okey])
        vals.append(exp3["Mozart"]["test"]["bits_per_return"][ckey])
        vals.append(exp3["Mozart"]["transp_shuffle_null"]["bits_per_return"][ckey])
        vals.append(exp3["Haydn"]["test"]["bits_per_return"][ckey])
        vals.append(exp3["Haydn"]["transp_shuffle_null"]["bits_per_return"][ckey])
        ax.bar(x + (ci - 2) * bw, vals, width=bw, color=ccol, alpha=0.88, label=clabel)

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Causal predictive code length (bits / recurring phrase)")
    ax.set_ylim(1.5, 4.1)
    ax.set_title("B. Two-Level Transformation & Correspondence Ambiguity (relations/NEXT.md)")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_png = os.path.join(FIG_DIR, "astra_motif_and_relations.png")
    out_pdf = os.path.join(FIG_DIR, "astra_motif_and_relations.pdf")
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
