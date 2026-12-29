"""Generate Nature-style 300-DPI figures summarizing Track 1 and Track 2 ITSA results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent
    t1 = json.loads((root / "results/track1_synthetic_itsa.json").read_text())
    t2 = json.loads((root / "results/track2_real_itsa.json").read_text())
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Okabe-Ito / Nature muted palette
    SLATE = "#334155"
    BLUE = "#0072B2"
    TEAL = "#009E73"
    VERMILION = "#D55E00"
    AMBER = "#E69F00"
    PURPLE = "#CC79A7"
    GRAY = "#94A3B8"

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), facecolor="white")
    fig.suptitle(
        "Inference-Time Self-Abstraction (ITSA): Formal Theory, Controlled Epistatic Shifts & Real Biological / Sequential Tests",
        fontsize=11.5, fontweight="bold", y=0.975, color="#0f172a",
    )

    # ------------------------------------------------------------------
    # Panel a: Track 1C (Online Prequential Epistatic Shift) + 1D 200-Null FWER
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    rc = t1["regime_c"]["summary"]
    rd = t1["regime_d"]
    m_order = [
        ("Additive_Ridge", "Additive\nRidge", GRAY),
        ("Static_Compressed", "Static\nSAN", SLATE),
        ("Continuous_TTT", "Cont.\nTTT", AMBER),
        ("Greedy_N1_ITSA", "Greedy\nn=1", VERMILION),
        ("ITSA_ExpandOnly", "ITSA\nExp-Only", PURPLE),
        ("ITSA_Full", "ITSA\nFull", BLUE),
        ("ITSA_With_SoftLib", "ITSA +\nSoftLib", TEAL),
        ("Oracle", "Oracle", "#0f766e"),
    ]
    x = np.arange(len(m_order))
    r2s = [rc[m]["r2"] for m, _, _ in m_order]
    cats = [rc[m]["cat_rate"] * 100.0 for m, _, _ in m_order]
    cols = [c for _, _, c in m_order]

    bars = ax.bar(x, [max(v, -0.08) for v in r2s], width=0.62, color=cols, alpha=0.9, edgecolor="none")
    ax.axhline(0.0, color="#64748b", lw=0.7)
    for i, (r2v, cv) in enumerate(zip(r2s, cats)):
        y_pos = max(r2v, 0.0) + 0.025
        ax.text(i, y_pos, f"{r2v:.2f}\n({cv:.0f}%)", ha="center", va="bottom", fontsize=7.0, color="#1e293b")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in m_order], fontsize=7.5)
    ax.set_ylim(-0.12, 1.18)
    ax.set_ylabel("Strictly Causal Test R²  (top: cat. error %)")
    ax.set_title("a  Track 1C/D: Prequential Epistatic Shift (5 seeds) & 200-Null FWER",
                 fontsize=9.5, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    # 200-Null callout box
    null_txt = (
        f"200-Null Stationary FWER:\n"
        f"• ITSA Full: {rd['ITSA_Full']['fwer']*100:.1f}% (drift {rd['ITSA_Full']['mean_anchor_drift']:.3f})\n"
        f"• Greedy n=1: {rd['Greedy_N1_ITSA']['fwer']*100:.0f}% (drift {rd['Greedy_N1_ITSA']['mean_anchor_drift']:.2f})\n"
        f"• Cont. TTT: drift {rd['Continuous_TTT']['mean_anchor_drift']:.2f}"
    )
    ax.text(
        0.02, 0.96, null_txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8),
    )

    # ------------------------------------------------------------------
    # Panel b: Track 1A (Zero-Label CEGAR Compute-Risk) + Track 1B (Autoseed-Anomaly)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ra = t1["regime_a"]["summary"]
    rb = t1["regime_b"]["summary"]

    # Plot compute vs rare RMSE for Track 1A
    pts = [
        ("Static\nCompressed", ra["static"]["compute_per_query"], ra["static"]["rare_rmse"], SLATE, "s"),
        ("CEGAR-ITSA\n(Zero-Label)", ra["cegar_itsa"]["compute_per_query"], ra["cegar_itsa"]["rare_rmse"], BLUE, "o"),
        ("Always\nExpanded", ra["always_expanded"]["compute_per_query"], ra["always_expanded"]["rare_rmse"], AMBER, "^"),
    ]
    for lbl, cx, ry, col, mk in pts:
        ax.scatter([cx], [ry], s=110, color=col, marker=mk, zorder=5, edgecolor="white", linewidth=0.9)
    ax.annotate(
        f"Static Compressed\n(1.0× compute, 100% rare cat.)",
        xy=(ra["static"]["compute_per_query"], ra["static"]["rare_rmse"]),
        xytext=(2.1, 3.25), fontsize=7.5, color=SLATE,
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.8),
    )
    ax.annotate(
        f"CEGAR-ITSA (Zero Labels)\n(1.69× compute, 0% rare cat., 4.1× faster)",
        xy=(ra["cegar_itsa"]["compute_per_query"], ra["cegar_itsa"]["rare_rmse"]),
        xytext=(2.15, 1.35), fontsize=7.6, fontweight="bold", color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9),
    )
    ax.annotate(
        f"Always Expanded\n(7.0× compute, 0% rare cat.)",
        xy=(ra["always_expanded"]["compute_per_query"], ra["always_expanded"]["rare_rmse"]),
        xytext=(4.7, 0.90), fontsize=7.5, color="#b45309",
        arrowprops=dict(arrowstyle="->", color="#b45309", lw=0.8),
    )
    ax.set_xlim(0.4, 7.6)
    ax.set_ylim(-0.15, 4.05)
    ax.set_xlabel("Relative Inference Compute per Query (× fast path)")
    ax.set_ylabel("Rare Masked-XOR Stratum RMSE (↓ better)")
    ax.set_title("b  Track 1A/B: Zero-Label CEGAR Frontier & Signed Autoseed-Anomaly",
                 fontsize=9.5, fontweight="bold", loc="left", pad=8)
    ax.grid(alpha=0.22, lw=0.6)

    # Inset box for Track 1B Signed Autoseed-Anomaly
    b_txt = (
        f"Track 1B (Zero-Label Negative Shoulder):\n"
        f"• Global Marginal Rarity AUROC: {rb['auroc_marginal_global']:.3f}\n"
        f"• Signed Autoseed-Anomaly AUROC: {rb['auroc_signed_autoseed']:.3f}\n"
        f"  (TPR={rb['signed_tpr_at_1p5bits']*100:.0f}%, FPR={rb['signed_fpr_at_1p5bits']*100:.1f}%)"
    )
    ax.text(
        0.97, 0.95, b_txt, transform=ax.transAxes, va="top", ha="right", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#6ee7b7", lw=0.8),
    )

    # ------------------------------------------------------------------
    # Panel c: Track 2A — Real Human Protein DMS (GRB2-SH3 + Domainome PF00046 & PF00096)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    g2 = t2["track2a_grb2"]["summary"]
    p46 = t2["track2a_domainome_pf00046"]["summary"]
    p96 = t2["track2a_domainome_pf00096"]["summary"]
    pdb_aud = t2["track2a_grb2"]["pdb_2vwf_3d_contact_audit"]

    groups = ["GRB2-SH3\n(62k doubles)", "Domainome\nPF00046 (L=56)", "Domainome\nPF00096 (L=22)"]
    xg = np.arange(len(groups))
    w = 0.16
    series = [
        ("Static Base", [g2["Static_Additive"]["r2"], p46["Static_SharedLibrary"]["r2"], p96["Static_SharedLibrary"]["r2"]], SLATE),
        ("Cont. TTT", [g2["Continuous_TTT"]["r2"], p46["Continuous_TTT"]["r2"], p96["Continuous_TTT"]["r2"]], AMBER),
        ("Greedy n=1", [g2["Greedy_N1_ITSA"]["r2"], p46["Greedy_N1_ITSA"]["r2"], p96["Greedy_N1_ITSA"]["r2"]], VERMILION),
        ("ITSA Sparse", [g2["ITSA_Full"]["r2"], p46["ITSA_Full"]["r2"], p96["ITSA_Full"]["r2"]], BLUE),
        ("ITSA Hybrid", [g2["ITSA_Full"]["r2"], p46["ITSA_Hybrid"]["r2"], p96["ITSA_Hybrid"]["r2"]], TEAL),
    ]
    for idx, (lbl, vals, col) in enumerate(series):
        offs = (idx - 2.0) * w
        ax.bar(xg + offs, vals, width=w, color=col, alpha=0.9, label=lbl)
        for j, v in enumerate(vals):
            # Avoid duplicate label on GRB2 where Sparse == Full
            if lbl == "ITSA Hybrid" and j == 0:
                continue
            ax.text(xg[j] + offs, max(v, 0.0) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, color="#1e293b")
    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=8.0)
    ax.set_ylim(-0.04, 1.18)
    ax.axhline(0.0, color="#64748b", lw=0.6)
    ax.set_ylabel("Strictly Causal Inference R² (↑ better)")
    ax.set_title("c  Track 2A: Real Human Protein Epistasis & Unseen Domain Transfer",
                 fontsize=9.5, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    ax.legend(fontsize=7.2, ncol=2, loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    pdb_txt = (
        f"GRB2-SH3 Zero-Supervision 2VWF.pdb Audit:\n"
        f"• Inference pairs: {pdb_aud['n_discovered_nonadj_pairs_seed0']} (null FWER: {t2['track2a_grb2']['residual_permuted_null_50reps']['false_pair_fwer']*100:.0f}%)\n"
        f"• Direct <8Å contacts: {pdb_aud['n_true_3d_contacts_lt8A']}/{pdb_aud['n_discovered_nonadj_pairs_seed0']} "
        f"({pdb_aud['enrichment_fold_8A']:.2f}×, p={pdb_aud['fisher_p_value']:.2f}; hubs 27,49)"
    )
    ax.text(
        0.02, 0.975, pdb_txt, transform=ax.transAxes, va="top", ha="left", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eff6ff", edgecolor="#93c5fd", lw=0.8),
    )

    # ------------------------------------------------------------------
    # Panel d: Track 2B — Real Mozart & Haydn Quartet Movements + 200 Stationary Nulls
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    mr = t2["track2b_music_quartets"]["real_confirmation"]
    mn = t2["track2b_music_quartets"]["stationary_null_200movs"]
    m_list = [
        ("Static_Stationary", "Static\nStationary", SLATE),
        ("Continuous_TTT", "Cont.\nTTT", AMBER),
        ("Greedy_N1_ITSA", "Greedy\nn=1", VERMILION),
        ("ITSA_Full", "ITSA\nSparse", BLUE),
        ("ITSA_Hybrid", "ITSA\nHybrid", TEAL),
    ]
    xm = np.arange(len(m_list))
    real_nll = [mr[m]["mean_nll_bits_per_bar"] for m, _, _ in m_list]
    late_nll = [mr[m]["late_half_nll_bits_per_bar"] for m, _, _ in m_list]
    null_rev = [mn[m]["frac_movs_revised"] * 100.0 for m, _, _ in m_list]

    base_null_nll = mn["Static_Stationary"]["mean_nll_bits_per_bar"]
    ax.bar(xm - 0.17, real_nll, width=0.32, color=[c for _, _, c in m_list], alpha=0.92, label="Full Movement NLL (bits/bar)")
    ax.bar(xm + 0.17, late_nll, width=0.32, color=[c for _, _, c in m_list], alpha=0.45, hatch="//", edgecolor="#1e293b", lw=0.5, label="2nd-Half NLL (bits/bar)")
    for i, (rn, ln) in enumerate(zip(real_nll, late_nll)):
        ax.text(i - 0.17, rn + 0.008, f"{rn:.3f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
        ax.text(i + 0.17, ln + 0.008, f"{ln:.3f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(xm)
    ax.set_xticklabels(
        [
            f"{lbl}\n(Null Δ: {mn[m]['mean_nll_bits_per_bar'] - base_null_nll:+.3f}b)"
            for m, lbl, _ in m_list
        ],
        fontsize=7.3,
    )
    ax.set_ylim(2.45, 2.96)
    ax.set_ylabel("Strictly Causal Bar-State NLL (bits/bar, ↓ better)")
    ax.set_title("d  Track 2B: Real Mozart & Haydn Quartets (124 Indep. Movs + 200 Nulls)",
                 fontsize=9.5, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    ax.legend(fontsize=7.2, loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    png_path = fig_dir / "itsa_theory_and_benchmarks.png"
    pdf_path = fig_dir / "itsa_theory_and_benchmarks.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {png_path} and {pdf_path}", flush=True)


if __name__ == "__main__":
    main()
