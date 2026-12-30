"""Generate airy 2-panel 300-DPI Nature-style figures matching SAN's REPORT_STYLE_GUIDE.md."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Nature / Okabe-Ito colorblind-safe muted palette (matching Protein_DMS_Self_Abstraction_Report)
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_AMBER = "#E69F00"
C_SLATE = "#64748B"
C_INK = "#1E293B"
C_GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.titleweight": "normal",
    "axes.labelsize": 9.0,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.85,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _panel_label(ax, letter: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12.0, fontweight="bold", color=C_INK, va="bottom", ha="left")


def make_fig1(orth: dict, m2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.55),
        gridspec_kw={"width_ratios": [1.12, 1.05], "wspace": 0.44},
    )

    # --- Panel a: Zero-shot MegaScale ΔΔG progression + r_BB whitening ---
    md = m2["experiment_a_megascale_ddg"]["models"]
    aw = m2["experiment_a_megascale_ddg"]["adversarial_whitening"]
    stages = ["Seq-only\n(H0, 19p)", "3D linear\n(H1, 29p)", "SAN auto\n(39p)", "SAN biophys\n(40p)"]
    maes = [
        md["H0_SeqOnly_Linear"]["per_protein_mae_mean"],
        md["H1_Linear_3D"]["per_protein_mae_mean"],
        md["SAN_Autonomous_ASA"]["per_protein_mae_mean"],
        md["SAN_PureBiophys_ASA"]["per_protein_mae_mean"],
    ]
    colors = [C_SLATE, C_SKY, C_BLUE, C_GREEN]
    x = np.arange(len(stages))
    ax1.yaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    ax1.set_axisbelow(True)
    bars = ax1.bar(x, maes, width=0.52, color=colors, edgecolor="none", zorder=3)
    ax1.set_ylim(0.42, 0.82)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages)
    ax1.set_ylabel("Per-protein MAE (kcal/mol; lower = better)", color=C_INK)
    ax1.set_title("Unseen MegaScale proteins (28 proteins, 28,172 mutants)", pad=10, color="#334155")
    _panel_label(ax1, "a", x=-0.16, y=1.06)

    for b, v in zip(bars, maes):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold" if v == maes[-1] else "normal", color=C_INK)

    # Published & neural reference lines (clean legend at top, zero overlap on bars!)
    l_fbb = ax1.axhline(md["f_BB_NoASA"]["per_protein_mae_mean"], color=C_INK, ls="--", lw=1.05, zorder=2, label="f_BB MLP (0.587)")
    l_tmp = ax1.axhline(md["Published_ThermoMPNN"]["per_protein_mae_mean"], color=C_AMBER, ls=":", lw=1.35, zorder=2, label="ThermoMPNN (0.529)")
    l_esm = ax1.axhline(md["Published_ESM3dG"]["per_protein_mae_mean"], color="#7C3AED", ls="-.", lw=1.15, zorder=2, label="ESM3dG (0.489)")

    # Right axis: r_BB extractable residual variance (H1 -> SAN biophys: 7.18% -> 3.05%)
    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["right"].set_visible(True)
    ax1r.spines["right"].set_color(C_VERM)
    ax1r.tick_params(axis="y", colors=C_VERM, labelsize=8.0)
    ax1r.set_ylabel("Residual signal left in AI critic (%)", color=C_VERM, fontsize=8.4)
    ax1r.set_ylim(0.0, 11.2)
    rx = [1.0, 3.0]
    ry = [100.0 * aw["rbb_before_extractable_r2"], 100.0 * aw["rbb_after_extractable_r2"]]
    (l_rbb,) = ax1r.plot(rx, ry, color=C_VERM, marker="o", lw=2.0, ms=5.5, zorder=6, label="Left in AI critic (%)")
    ax1r.text(1.02, ry[0] + 0.45, f"{ry[0]:.1f}%", color=C_VERM, fontsize=8.1, fontweight="bold", ha="center")
    ax1r.text(
        3.0, ry[1] - 1.35, f"{ry[1]:.1f}% (−60%)", color="white", fontsize=7.6, fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc=C_VERM, ec="none", alpha=0.92),
    )
    ax1.legend(
        handles=[l_fbb, l_tmp, l_esm, l_rbb], loc="upper right", ncol=2,
        frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.1, handlelength=1.8, columnspacing=0.9,
    )

    # --- Panel b: Orthogonal value of 40-param SAN on top of published predictors (strict LOCO) ---
    comps = orth["comparisons"]
    pub_order = ["ProteinDPO", "SaProtdG", "ThermoMPNN", "ESM3dG"]
    cat_only = [100.0 * comps[k]["loco_pub_only"]["cat2"] for k in pub_order]
    cat_plus = [100.0 * comps[k]["loco_pub_plus_san_bio"]["cat2"] for k in pub_order]
    dnll = [comps[k]["san_physical_uncertainty_on_pub"]["delta_nll_bits"] for k in pub_order]
    xb = np.arange(len(pub_order))
    w = 0.35
    ax2.yaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    ax2.set_axisbelow(True)
    b_o = ax2.bar(xb - w / 2, cat_only, width=w, color=C_SLATE, edgecolor="none", label="Published alone (LOCO)", zorder=3)
    b_p = ax2.bar(xb + w / 2, cat_plus, width=w, color=C_GREEN, edgecolor="none", label="+ 40p SAN physics", zorder=3)
    ax2.set_ylim(0.0, 3.55)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(pub_order, fontsize=8.1)
    ax2.set_ylabel("Catastrophic errors |e| > 2 kcal/mol (%)")
    ax2.set_title("Orthogonal value added to published predictors", pad=10, color="#334155")
    _panel_label(ax2, "b", x=-0.16, y=1.06)
    for bo, bp, vo, vp, dn in zip(b_o, b_p, cat_only, cat_plus, dnll):
        ax2.text(bo.get_x() + bo.get_width() / 2, vo + 0.06, f"{vo:.2f}%", ha="center", va="bottom", fontsize=7.2, color=C_SLATE)
        ax2.text(bp.get_x() + bp.get_width() / 2, vp + 0.06, f"{vp:.2f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_GREEN)
        ax2.text(
            (bo.get_x() + bp.get_x() + bp.get_width()) / 2,
            max(vo, vp) + 0.32,
            f"ΔNLL {dn:+.2f}b",
            ha="center", va="bottom", fontsize=7.0, color=C_BLUE, fontweight="bold",
        )
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.4)

    fig.savefig(FIG_DIR / "fig1_m1_and_megascale_ladder.png", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def make_fig2(m2: dict, pred_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.60),
        gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.38},
    )

    # --- Panel a: The 6 Kraft-confirmed nonlinear biophysical laws ---
    rules = [r for r in m2["experiment_a_megascale_ddg"]["discovered_biophysical_rules"] if r["kind"] != "linear"]
    pretty = {
        "d_polarity * cn_8A": "Buried polarity desolvation\n(ΔPolarity × CN 8Å)",
        "hse_up * plddt": "Rigid core fragility\n(HSE-up × pLDDT)",
        "d_polarity * hse_up": "Inward side-chain polarity\n(ΔPolarity × HSE-up)",
        "xor2(d_aromatic, plddt)": "Rigid aromatic packing\n(ΔAromatic, pLDDT)",
        "d_charge * neigh_charge": "3D Coulomb charge clash\n(ΔCharge × Neigh. charge)",
        "d_sheet_prop * neigh_hydropathy": "Hydrophobic β-strand\n(ΔSheet × Neigh. hydro.)",
    }
    lbls = [pretty.get(r["expression"], r["expression"]) for r in rules]
    ws = [r["weight_kcal"] for r in rules]
    cols = [C_GREEN if "adviser" in r["origin"] else C_BLUE for r in rules]
    y = np.arange(len(rules))
    ax1.xaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    ax1.set_axisbelow(True)
    ax1.barh(y, ws, height=0.58, color=cols, edgecolor="none", zorder=3)
    ax1.axvline(0.0, color="#475569", lw=0.9, zorder=4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=7.9)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.50, 0.14)
    ax1.set_xlabel("Learned effect weight (kcal/mol per RMS unit)")
    ax1.set_title("Six nonlinear thermodynamic laws confirmed by Kraft MDL", pad=10, color="#334155")
    _panel_label(ax1, "a", x=-0.38, y=1.06)

    for i, w in enumerate(ws):
        off = -0.012 if w < 0 else 0.010
        ha = "right" if w < 0 else "left"
        ax1.text(w + off, i, f"{w:+.3f}", va="center", ha=ha, fontsize=8.0, fontweight="bold", color=C_INK)

    ax1.legend(
        handles=[Patch(fc=C_GREEN, label="r_BB-adviser proposed"), Patch(fc=C_BLUE, label="Autonomous SAN")],
        loc="lower left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.6,
    )

    # --- Panel b: OOD uncertainty reliability curve ---
    y_true = pred_df["y_true"].to_numpy()
    ax2.yaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    ax2.xaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    ax2.set_axisbelow(True)
    series = [
        ("SAN_PureBiophys_ASA", "SAN physics (1.65 bits, ρ = +0.28)", C_GREEN, "o", "-"),
        ("f_BB_NoASA", "f_BB MLP no-ASA (1.77 bits, ρ = −0.01)", C_BLUE, "s", "--"),
        ("SAN_ASA_Guided_NN", "SAN-guided MLP (1.78 bits, ρ = −0.19)", C_VERM, "^", "-."),
    ]
    for key, lbl, col, mk, ls in series:
        p = pred_df[f"pred_{key}"].to_numpy()
        s = pred_df[f"std_{key}"].to_numpy()
        qs = np.quantile(s, np.linspace(0.0, 1.0, 11))
        xs, ys = [], []
        for b in range(10):
            m = (s >= qs[b]) & (s <= qs[b + 1] + 1e-9)
            if np.sum(m) >= 50:
                xs.append(float(np.mean(s[m])))
                ys.append(float(np.sqrt(np.mean((y_true[m] - p[m]) ** 2))))
        ax2.plot(xs, ys, marker=mk, ls=ls, color=col, lw=2.0, ms=5.0, label=lbl, zorder=4)

    ax2.plot([0.42, 1.28], [0.42, 1.28], color="#64748B", ls=":", lw=1.2, label="Ideal calibration (RMSE = σ)", zorder=2)
    ax2.set_xlim(0.42, 1.32)
    ax2.set_ylim(0.42, 1.44)
    ax2.set_xlabel("Predicted uncertainty σ (kcal/mol; decile mean)")
    ax2.set_ylabel("Observed error RMSE (kcal/mol)")
    ax2.set_title("Out-of-distribution uncertainty on unseen proteins", pad=10, color="#334155")
    _panel_label(ax2, "b", x=-0.16, y=1.06)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.5)
    ax2.annotate(
        "4-param physical variance\ntracks real OOD error",
        xy=(0.70, 0.69), xytext=(0.44, 0.90),
        fontsize=7.4, color=C_GREEN, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0),
    )

    fig.savefig(FIG_DIR / "fig2_biophysical_laws_and_calibration.png", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def make_fig3(m2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.50),
        gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.36},
    )

    # --- Panel a: MGnify Absolute ΔG vs Finite-Difference ΔΔG contrast ---
    mg = m2["experiment_b_mgnify_abs_dg"]["models"]
    md = m2["experiment_a_megascale_ddg"]["models"]
    lbls_a = ["MGnify 1D-CNN\nAbs. ΔG\n(3,282 domains)", "MGnify 1D-CNN\nFinite-diff ΔΔG\n(MegaScale)", "SAN physics\nDirect 3D ΔΔG\n(MegaScale)", "ESM3dG (pub.)\nDirect ΔΔG\n(MegaScale)"]
    rhos_a = [
        mg["MGnify_AbsDG_CNN"]["spearman_rho"],
        md["MGnify_AbsDG_FiniteDiff"]["per_protein_rho_mean"],
        md["SAN_PureBiophys_ASA"]["per_protein_rho_mean"],
        md["Published_ESM3dG"]["per_protein_rho_mean"],
    ]
    cats_a = [
        100.0 * mg["MGnify_AbsDG_CNN"]["cat_rate_2kcal"],
        100.0 * md["MGnify_AbsDG_FiniteDiff"]["cat_rate_2kcal"],
        100.0 * md["SAN_PureBiophys_ASA"]["cat_rate_2kcal"],
        100.0 * md["Published_ESM3dG"]["cat_rate_2kcal"],
    ]
    cols_a = [C_BLUE, C_VERM, C_GREEN, C_AMBER]
    xa = np.arange(len(lbls_a))
    ax1.yaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    ax1.set_axisbelow(True)
    bars_a = ax1.bar(xa, rhos_a, width=0.52, color=cols_a, edgecolor="none", zorder=3)
    ax1.set_ylim(0.0, 0.94)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(lbls_a, fontsize=7.8)
    ax1.set_ylabel("Rank correlation (Spearman ρ)")
    ax1.set_title("Global folding ΔG vs. single-mutant ΔΔG regimes", pad=10, color="#334155")
    _panel_label(ax1, "a", x=-0.16, y=1.06)
    for b, rv, cv in zip(bars_a, rhos_a, cats_a):
        ax1.text(b.get_x() + b.get_width() / 2, rv + 0.022, f"ρ = {rv:.2f}\ncat {cv:.1f}%",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_INK)

    # --- Panel b: Domainome 1.0 cross-assay transfer (138 unseen human domains) ---
    dom = m2["experiment_c_domainome_apca"]["models"]
    lbls_b = ["MGnify\nfinite-diff", "SAN+NN\n(seq)", "f_BB MLP\n(seq)", "H0 linear\n(seq)", "SAN ASA\n(seq)"]
    keys_b = ["MGnify_AbsDG_FiniteDiff", "SAN_Seq_ASA_Guided_NN", "f_BB_SeqOnly_NoASA", "H0_SeqOnly_Linear", "SAN_Seq_ASA"]
    vals_b = [dom[k]["per_domain_spearman_mean"] for k in keys_b]
    cols_b = [C_VERM, C_SKY, C_BLUE, C_SLATE, C_GREEN]
    xb = np.arange(len(lbls_b))
    ax2.yaxis.grid(True, color=C_GRID, lw=0.7, zorder=0)
    ax2.set_axisbelow(True)
    bars_b = ax2.bar(xb, vals_b, width=0.52, color=cols_b, edgecolor="none", zorder=3)
    blos = dom["BLOSUM62_Only"]["per_domain_spearman_mean"]
    ax2.axhline(blos, color=C_INK, ls="--", lw=1.15, zorder=4)
    ax2.text(0.02, blos + 0.010, f"BLOSUM62 0-param ceiling (ρ = {blos:.3f})", ha="left", va="bottom", fontsize=7.7, color=C_INK)
    ax2.set_ylim(0.0, 0.37)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(lbls_b, fontsize=8.0)
    ax2.set_ylabel("Per-domain Spearman ρ (138 domains)")
    ax2.set_title("Domainome 1.0 human abundance (zero-shot, seq-only)", pad=10, color="#334155")
    _panel_label(ax2, "b", x=-0.16, y=1.06)
    for b, v in zip(bars_b, vals_b):
        if v >= 0.27:
            ax2.text(b.get_x() + b.get_width() / 2, v - 0.012, f"{v:.3f}", ha="center", va="top",
                     fontsize=8.0, fontweight="bold", color="white")
        else:
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=8.0, color=C_INK)

    fig.savefig(FIG_DIR / "fig3_absdg_vs_ddg_and_domainome.png", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def main() -> None:
    orth = json.loads((RESULTS_DIR / "mission2_orthogonality_audit.json").read_text())
    m2 = json.loads((RESULTS_DIR / "mission2_protein_stability_results.json").read_text())
    pq_path = RESULTS_DIR / "mission2_test_predictions.parquet"
    if not pq_path.exists():
        pq_path = DATA_DIR / "mission2_test_predictions.parquet"
    pred_df = pd.read_parquet(pq_path)
    make_fig1(orth, m2)
    make_fig2(m2, pred_df)
    make_fig3(m2)
    print("Generated Mission 2 airy 2-panel Nature-style figures in", FIG_DIR)


if __name__ == "__main__":
    main()
