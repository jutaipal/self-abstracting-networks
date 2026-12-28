"""Regenerate polished Track J publication figure from saved JSON (showing RI-MWS Raw, RI-MWS Smooth-AS,
AE-Latent Smooth-AS, Gray-Box Helper, and CNN-Std with zero overlaps)."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_j_results"


def make_polished_figure():
    summary = json.load(open(os.path.join(OUT_DIR, "track_j_mws_latent_autoseed.json")))
    lt = summary["locked_test"]

    fig = plt.figure(figsize=(14.6, 9.2), dpi=190)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Track J: Smooth Autoseed in Mallat Wavelet Scattering (RI-MWS, 0 NN) & Unsupervised AE Latent Space",
        fontsize=12.4, fontweight="bold", color="#0f172a", y=0.975,
    )
    fig.text(
        0.5, 0.946,
        f"Oxford-IIIT Grayscale (240 Locked Test) · RI-MWS Raw (84p, 0 NN) vs. RI-MWS Smooth-AS (6p, 1 mode) vs. AE-Latent Smooth-AS (18p, 3 modes) vs. CNN-Std (241k p)",
        ha="center", va="center", fontsize=8.3, color="#475569",
    )

    # Top row: Panel A (Headline 5-Condition Bar Chart) + Panel B (Unsupervised Alarm AUROC Bar Chart!)
    gs1 = fig.add_gridspec(1, 2, width_ratios=[1.65, 1.0], left=0.055, right=0.975, top=0.88, bottom=0.54, wspace=0.25)

    ax_a = fig.add_subplot(gs1[0, 0])
    conds = ["Clean\nUpright", "Extreme Fog\n(f=0.88)", "Unseen Rot\n(90°)", "Checker Jam\n(ε=0.12)", "CNN-PGD\n(ε=0.04)"]
    vals = {
        "CNN-Std (241k p)":       [lt["clean"]["cnn_std"], lt["fog"]["0.88"]["cnn_std"], lt["rotation"]["90"]["cnn_std"], lt["checker_jam"]["0.12"]["cnn_std"], lt["pgd_cnn"]["0.04"]["cnn_std"]],
        "RI-MWS Raw (84p, 0 NN)": [lt["clean"]["mws_raw"], lt["fog"]["0.88"]["mws_raw"], lt["rotation"]["90"]["mws_raw"], lt["checker_jam"]["0.12"]["mws_raw"], lt["pgd_cnn"]["0.04"]["mws_raw"]],
        "RI-MWS Smooth-AS (6p)":  [lt["clean"]["mws_as"],  lt["fog"]["0.88"]["mws_as"],  lt["rotation"]["90"]["mws_as"],  lt["checker_jam"]["0.12"]["mws_as"],  lt["pgd_cnn"]["0.04"]["mws_as"]],
        "AE-Latent Smooth-AS":    [lt["clean"]["ae_as"],   lt["fog"]["0.88"]["ae_as"],   lt["rotation"]["90"]["ae_as"],   lt["checker_jam"]["0.12"]["ae_as"],   lt["pgd_cnn"]["0.04"]["ae_as"]],
    }
    cols = ["#dc2626", "#0284c7", "#1d4ed8", "#d97706"]
    x = np.arange(len(conds))
    w = 0.19
    for si, ((lbl, vs), col) in enumerate(zip(vals.items(), cols)):
        bs = ax_a.bar(x + (si - 1.5) * w, vs, w, color=col, edgecolor="#0f172a", lw=0.55, label=lbl)
        for b in bs:
            h = b.get_height()
            ax_a.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax_a.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax_a.set_xticks(x); ax_a.set_xticklabels(conds, fontsize=8.0)
    ax_a.set_ylim(0.0, 1.09)
    ax_a.set_ylabel("Locked-Test ROC-AUC (n=240)", fontsize=8.4, fontweight="bold")
    ax_a.set_title("A. Headline Comparison: Mathematical MWS & Smooth Autoseed vs. 241k-Param CNN", fontsize=9.2, fontweight="bold", pad=6)
    ax_a.legend(loc="upper right", ncol=2, fontsize=7.2, frameon=True)
    ax_a.grid(axis="y", ls="--", alpha=0.3)
    ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    ax_b = fig.add_subplot(gs1[0, 1])
    al_cats = ["PGD\nε=0.02", "PGD\nε=0.04", "PGD\nε=0.08", "Noise\nσ=0.10", "Noise\nσ=0.15", "Noise\nσ=0.22"]
    al_vals = [
        lt["pgd_cnn"]["0.02"]["alarm_auc"],
        lt["pgd_cnn"]["0.04"]["alarm_auc"],
        lt["pgd_cnn"]["0.08"]["alarm_auc"],
        lt["noise"]["0.1"]["alarm_auc"],
        lt["noise"]["0.15"]["alarm_auc"],
        lt["noise"]["0.22"]["alarm_auc"],
    ]
    bs = ax_b.bar(al_cats, al_vals, color="#7c3aed", edgecolor="#0f172a", lw=0.65, width=0.58)
    ax_b.axhline(0.5, color="#dc2626", ls="--", lw=1.0)
    for b in bs:
        h = b.get_height()
        ax_b.text(b.get_x() + b.get_width() / 2, h + 0.018, f"{h:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax_b.set_ylim(0.0, 1.13)
    ax_b.set_ylabel("Unsupervised Detection AUROC", fontsize=8.3, fontweight="bold")
    ax_b.set_title("B. Unsupervised |p_CNN - p_MWS-AS| Alarm (0 Labels)", fontsize=9.2, fontweight="bold", pad=6)
    ax_b.tick_params(axis="x", labelsize=7.5)
    ax_b.grid(axis="y", ls="--", alpha=0.3)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    # Bottom row: 4 Stress Curves
    gs2 = fig.add_gridspec(1, 4, left=0.055, right=0.975, top=0.40, bottom=0.08, wspace=0.26)
    styles = [
        ("cnn_std",  "CNN-Std (241k p)",       "#dc2626", "o", "-"),
        ("mws_raw",  "RI-MWS Raw (84p, 0 NN)", "#0284c7", "^", "--"),
        ("mws_as",   "RI-MWS Smooth-AS (6p)",  "#1d4ed8", "s", "-"),
        ("ae_as",    "AE-Latent Smooth-AS",    "#d97706", "v", "-."),
        ("gray_mws", "Helper: CNN+MWS-AS",     "#059669", "D", "-"),
    ]

    ax1 = fig.add_subplot(gs2[0, 0])
    xs = [0.0, 0.30, 0.55, 0.75, 0.88]
    for k, l, c, mk, ls in styles:
        ax1.plot(xs, [lt["clean"][k]] + [lt["fog"][str(v)][k] for v in xs[1:]], marker=mk, color=c, ls=ls, lw=2.1, markersize=5, label=l)
    ax1.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax1.set_title("C. Dense Fog + Grain", fontsize=9.0, fontweight="bold", pad=5)
    ax1.set_xlabel("Fog Severity (f)", fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("Locked-Test ROC-AUC", fontsize=8.2, fontweight="bold")
    ax1.set_ylim(0.35, 1.02); ax1.grid(True, ls="--", alpha=0.3)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    ax2 = fig.add_subplot(gs2[0, 1])
    xr = [0, 45, 90, 135, 180]
    for k, l, c, mk, ls in styles:
        ax2.plot(xr, [lt["clean"][k]] + [lt["rotation"][str(v)][k] for v in xr[1:]], marker=mk, color=c, ls=ls, lw=2.1, markersize=5)
    ax2.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax2.set_title("D. Unseen Rotation OOD", fontsize=9.0, fontweight="bold", pad=5)
    ax2.set_xlabel("Rotation Angle (deg)", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(xr); ax2.set_ylim(0.35, 1.02); ax2.grid(True, ls="--", alpha=0.3)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    ax3 = fig.add_subplot(gs2[0, 2])
    xc = [0.0, 0.02, 0.04, 0.08, 0.12]
    for k, l, c, mk, ls in styles:
        ax3.plot(xc, [lt["clean"][k]] + [lt["checker_jam"][str(v)][k] for v in xc[1:]], marker=mk, color=c, ls=ls, lw=2.1, markersize=5)
    ax3.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax3.set_title("E. Checkerboard Jamming", fontsize=9.0, fontweight="bold", pad=5)
    ax3.set_xlabel("L∞ Amplitude ε", fontsize=8.0, fontweight="bold")
    ax3.set_ylim(0.35, 1.02); ax3.grid(True, ls="--", alpha=0.3)
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    ax4 = fig.add_subplot(gs2[0, 3])
    xe = [0.0, 0.02, 0.04, 0.08, 0.12]
    for k, l, c, mk, ls in styles:
        if k == "gray_mws":
            continue
        ax4.plot(xe, [lt["clean"][k]] + [lt["pgd_cnn"][str(v)][k] for v in xe[1:]], marker=mk, color=c, ls=ls, lw=2.1, markersize=5)
    xsb = [0.0, 0.04, 0.08]
    ax4.plot(xsb, [lt["direct_simba_mws"]["0.04"]["clean_sub_auc"], lt["direct_simba_mws"]["0.04"]["adv_auc"], lt["direct_simba_mws"]["0.08"]["adv_auc"]],
             "*-.", color="#7c3aed", lw=2.2, markersize=8, label="MWS-AS Direct SimBA")
    ax4.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax4.set_title("F. CNN-PGD & Direct SimBA", fontsize=9.0, fontweight="bold", pad=5)
    ax4.set_xlabel("L∞ Perturbation ε", fontsize=8.0, fontweight="bold")
    ax4.set_ylim(0.0, 1.02); ax4.grid(True, ls="--", alpha=0.3)
    ax4.legend(loc="upper right", fontsize=6.9, frameon=True)
    ax4.spines["top"].set_visible(False); ax4.spines["right"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.5, 0.478), ncol=5, fontsize=8.0, frameon=True, framealpha=0.95)

    pdf_p = os.path.join(OUT_DIR, "track_j_mws_latent_autoseed.pdf")
    png_p = os.path.join(OUT_DIR, "track_j_mws_latent_autoseed.png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}", flush=True)


if __name__ == "__main__":
    make_polished_figure()
