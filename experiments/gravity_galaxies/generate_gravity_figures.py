"""Generate 300-DPI Nature-style figures for the Gravity from Planets & Spinning Galaxies study."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "gravity_galaxies"
FIG_DIR = ROOT / "figures" / "gravity_galaxies"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_NEWT = "#64748B"
C_SAN = "#0E7490"
C_HINGE = "#047857"
C_MLP = "#D97706"
C_RAR = "#1E293B"
C_OOD = "#DC2626"
C_STAR = "#F59E0B"
C_INK = "#111827"
C_GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8,
    "xtick.color": C_INK,
    "ytick.color": C_INK,
    "text.color": C_INK,
})


def _rar_curve(log10_gb: np.ndarray, log10_a0: float = -9.843) -> np.ndarray:
    gb = 10.0 ** log10_gb
    a0 = 10.0 ** log10_a0
    x = np.sqrt(np.maximum(gb / a0, 1e-12))
    return np.log10(gb / np.maximum(1.0 - np.exp(-x), 1e-12))


def make_figure1(res: dict, hinge: dict) -> Path:
    t3 = [t for t in res["tasks"] if t["task_id"] == "g3_galaxies_sparc_rar"][0]
    t4 = [t for t in res["tasks"] if t["task_id"] == "g4_unified_planets_to_galaxies"][0]
    c3 = t3["curve_seed0"]
    c4 = t4["curve_seed0"]
    h4 = hinge["g4_unified_planets_to_galaxies"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # --- Panel a: Unified 14-Decade Gravity Curve (Planets + Galaxies) ---
    gb_id = np.asarray(c4["id_log10_gbar"])
    go_id = np.asarray(c4["id_log10_gobs"])
    gb_ood = np.asarray(c4["ood_log10_gbar"])
    go_ood = np.asarray(c4["ood_log10_gobs"])
    gb_ss = np.asarray(c4["ss_log10_gbar"])
    go_ss = np.asarray(c4["ss_log10_gobs"])

    is_planet = gb_id > -7.0
    ax1.scatter(gb_id[is_planet], go_id[is_planet], s=9, alpha=0.45, color="#38BDF8", label="Real NASA Exoplanets (ID)", zorder=2)
    ax1.scatter(gb_id[~is_planet], go_id[~is_planet], s=10, alpha=0.40, color="#6366F1", label="Real SPARC Galaxies (ID)", zorder=2)
    ax1.scatter(gb_ood, go_ood, s=11, alpha=0.42, color=C_OOD, label="Real SPARC LSB Dwarfs (OOD)", zorder=2)
    ax1.scatter(gb_ss, go_ss, s=55, marker="*", color=C_STAR, edgecolor=C_INK, linewidth=0.5, label="8 Solar System Planets", zorder=6)

    gx = np.asarray(h4["grid_log10_gbar"])
    gy_hinge = np.asarray(h4["grid_pred"])
    gy_rar = _rar_curve(gx, -9.843)

    ax1.plot(gx, gx, linestyle="--", color=C_NEWT, linewidth=1.2, label="Pure Newton ($g_{\\mathrm{obs}}=g_{\\mathrm{bar}}$)", zorder=3)
    ax1.plot(gx, gy_rar, linestyle=":", color=C_RAR, linewidth=1.5, label="McGaugh+2016 RAR ($a_0$)", zorder=4)
    ax1.plot(gx, gy_hinge, color=C_HINGE, linewidth=2.2, label="SAN 3-Hinge Law (discovered)", zorder=5)

    # Annotate transition knee & asymptotic slopes
    ax1.axvline(-9.92, color="#94A3B8", linestyle="-.", linewidth=0.9, zorder=1)
    ax1.annotate("Transition knee\n$a_0 \\approx 10^{-10}\\,\\mathrm{m/s^2}$", xy=(-9.92, -9.6), xytext=(-7.9, -11.9),
                 fontsize=7.3, fontweight="bold", color=C_HINGE,
                 arrowprops=dict(arrowstyle="->", color=C_HINGE, lw=1.0))
    ax1.text(-6.8, -1.8, "Newtonian regime\nSAN slope = 0.991", fontsize=7.4, fontweight="bold", color=C_SAN,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.95))
    ax1.text(-12.4, -8.5, "Spinning galaxies\nSAN slope = 0.555", fontsize=7.4, fontweight="bold", color=C_OOD,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#FECACA", alpha=0.9))

    ax1.set_xlim(-12.7, 0.8)
    ax1.set_ylim(-12.4, 0.8)
    ax1.set_xlabel("$\\log_{10} g_{\\mathrm{bar}}$ (Newtonian baryonic accel., $\\mathrm{m/s^2}$)", fontsize=8.3)
    ax1.set_ylabel("$\\log_{10} g_{\\mathrm{obs}}$ (Observed orbital accel., $\\mathrm{m/s^2}$)", fontsize=8.3)
    ax1.grid(color=C_GRID, linewidth=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.0)
    ax1.set_title("Unified 14-Decade Gravity: Planets to Galaxies", fontsize=9.0, fontweight="bold", pad=9)
    ax1.text(-0.14, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # --- Panel b: Zoom on Real SPARC Spinning Galaxies (Galaxy-Disjoint ID + LSB Dwarf OOD) ---
    g3_id_x = np.asarray(c3["id_log10_gbar"])
    g3_id_y = np.asarray(c3["id_log10_gobs"])
    g3_ood_x = np.asarray(c3["ood_log10_gbar"])
    g3_ood_y = np.asarray(c3["ood_log10_gobs"])
    g3_id_san = np.asarray(c3["id_san_pred"])
    g3_ood_san = np.asarray(c3["ood_san_pred"])

    ax2.scatter(g3_id_x, g3_id_y, s=13, alpha=0.42, color="#6366F1", label="Unseen HSB Galaxies (ID)", zorder=2)
    ax2.scatter(g3_ood_x, g3_ood_y, s=13, alpha=0.42, color=C_OOD, label="Unseen LSB Dwarfs (OOD)", zorder=2)

    gx_z = np.linspace(-12.5, -8.5, 160)
    ax2.plot(gx_z, gx_z, linestyle="--", color=C_NEWT, linewidth=1.3, label="Pure Newton (0.66 dex OOD err!)", zorder=3)
    ax2.plot(gx_z, _rar_curve(gx_z, -9.843), linestyle=":", color=C_RAR, linewidth=1.8, label="Published MOND/RAR (0.161 / 0.230)", zorder=4)
    # Plot binned mean of SAN predictions across g_bar bins for clean curve visualization
    all_x = np.concatenate([g3_id_x, g3_ood_x])
    all_s = np.concatenate([g3_id_san, g3_ood_san])
    bins = np.linspace(-12.3, -8.7, 15)
    bx, by = [], []
    for k in range(len(bins) - 1):
        m = (all_x >= bins[k]) & (all_x < bins[k + 1])
        if np.sum(m) >= 5:
            bx.append(float(np.mean(all_x[m])))
            by.append(float(np.mean(all_s[m])))
    ax2.plot(bx, by, color=C_SAN, linewidth=2.1, marker="o", markersize=3.5, label="Blind 3-Rule SAN (slope 0.657)", zorder=5)

    # Also plot SAN 3-hinge unified curve in galactic zoom
    mz = (gx >= -12.5) & (gx <= -8.5)
    ax2.plot(gx[mz], gy_hinge[mz], color=C_HINGE, linewidth=2.0, linestyle="-", label="SAN 3-Hinge Law (slope 0.555)", zorder=5)

    ax2.annotate("Missing-mass / MOND\ndiscrepancy (~4.5× in dwarfs)", xy=(-11.7, -10.75), xytext=(-11.15, -12.15),
                 fontsize=7.2, fontweight="bold", color=C_OOD,
                 arrowprops=dict(arrowstyle="->", color=C_OOD, lw=1.0))

    ax2.set_xlim(-12.5, -8.5)
    ax2.set_ylim(-12.4, -8.5)
    ax2.set_xlabel("$\\log_{10} g_{\\mathrm{bar}}$ (Baryons only, $\\mathrm{m/s^2}$)", fontsize=8.3)
    ax2.set_ylabel("$\\log_{10} g_{\\mathrm{obs}}$ (Measured spin, $\\mathrm{m/s^2}$)", fontsize=8.3)
    ax2.grid(color=C_GRID, linewidth=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.9)
    ax2.set_title("Zoom: 153 Real SPARC Spinning Galaxies (Galaxy-Disjoint)", fontsize=9.0, fontweight="bold", pad=9)
    ax2.text(-0.16, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="bottom")

    plt.tight_layout(w_pad=2.1)
    out = FIG_DIR / "fig1_planets_to_galaxies_rar.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_figure2(res: dict) -> Path:
    tmap = {t["task_id"]: t["summary"] for t in res["tasks"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # --- Panel a: Planetary Gravity (OOD Comets & 8 Unseen Solar System Planets!) ---
    cats = ["G1. Real Exoplanets\n(ID RMSE)", "G1. 8 Solar System\nPlanets (Unseen!)", "G2. Astrometric\nOrbits (ID)", "G2. High-e Comets\n(OOD Extrap.)"]
    x = np.arange(len(cats))
    w = 0.23
    v_newt = [
        tmap["g1_planets_real_kepler"]["Pure_Newton_Baryons"]["id"]["rmse"],
        0.0001,  # exact Newton on Solar System (~0.000)
        tmap["g2_planets_trajectories"]["Pure_Newton_Baryons"]["id"]["rmse"],
        tmap["g2_planets_trajectories"]["Pure_Newton_Baryons"]["ood"]["rmse"],
    ]
    v_san = [
        tmap["g1_planets_real_kepler"]["SAN_Plus_SquareHinge"]["id"]["rmse"],
        tmap["g1_planets_real_kepler"]["SAN_Plus_SquareHinge"]["solar_system_rmse_dex"],
        tmap["g2_planets_trajectories"]["SAN_Plus_SquareHinge"]["id"]["rmse"],
        tmap["g2_planets_trajectories"]["SAN_Plus_SquareHinge"]["ood"]["rmse"],
    ]
    v_mlp = [
        tmap["g1_planets_real_kepler"]["f_BB_MLP"]["id"]["rmse"],
        tmap["g1_planets_real_kepler"]["f_BB_MLP"]["solar_system_rmse_dex"],
        tmap["g2_planets_trajectories"]["f_BB_MLP"]["id"]["rmse"],
        tmap["g2_planets_trajectories"]["f_BB_MLP"]["ood"]["rmse"],
    ]

    ax1.bar(x - w, v_newt, width=w, color=C_NEWT, label="Exact Newton ($GM/r^2$)", zorder=3)
    ax1.bar(x, v_san, width=w, color=C_SAN, label="SAN (4–6 rules)", zorder=3)
    ax1.bar(x + w, v_mlp, width=w, color=C_MLP, label="Black-Box MLP (9.4k params)", zorder=3)

    for i in range(len(cats)):
        ax1.text(x[i], v_san[i] + 0.002, f"{v_san[i]:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_SAN)
        ax1.text(x[i] + w, v_mlp[i] + 0.002, f"{v_mlp[i]:.3f}", ha="center", va="bottom", fontsize=7.2, color=C_MLP)

    ax1.annotate("10.7× more accurate\nthan MLP!", xy=(1, 0.012), xytext=(0.76, 0.052),
                 ha="center", fontsize=7.2, fontweight="bold", color=C_HINGE,
                 arrowprops=dict(arrowstyle="->", color=C_HINGE, lw=1.0))
    ax1.annotate("4.0× better on\nOOD comets!", xy=(3, 0.023), xytext=(2.48, 0.056),
                 ha="center", fontsize=7.2, fontweight="bold", color=C_HINGE,
                 arrowprops=dict(arrowstyle="->", color=C_HINGE, lw=1.0))

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.6)
    ax1.set_ylim(0, 0.092)
    ax1.set_ylabel("Acceleration RMSE (dex; lower is better)", fontsize=8.3)
    ax1.grid(axis="y", color=C_GRID, linewidth=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.1)
    ax1.set_title("Planetary Motion: SAN vs. MLP & Exact Newton", fontsize=9.0, fontweight="bold", pad=9)
    ax1.text(-0.14, 1.04, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold", va="bottom")

    # --- Panel b: Real SPARC Spinning Galaxies & Unified OOD (LSB Dwarfs) ---
    g_cats = ["G3. SPARC\nHSB (ID)", "G3. SPARC\nLSB Dwarfs (OOD)", "G4. Unified\nPlanets+Gal (ID)", "G4. Unified\nLSB Dwarfs (OOD)"]
    xg = np.arange(len(g_cats))
    wg = 0.19
    g_newt = [
        tmap["g3_galaxies_sparc_rar"]["Pure_Newton_Baryons"]["id"]["rmse"],
        tmap["g3_galaxies_sparc_rar"]["Pure_Newton_Baryons"]["ood"]["rmse"],
        tmap["g4_unified_planets_to_galaxies"]["Pure_Newton_Baryons"]["id"]["rmse"],
        tmap["g4_unified_planets_to_galaxies"]["Pure_Newton_Baryons"]["ood"]["rmse"],
    ]
    g_san = [
        tmap["g3_galaxies_sparc_rar"]["SAN_Default_ASA"]["id"]["rmse"],
        tmap["g3_galaxies_sparc_rar"]["SAN_Default_ASA"]["ood"]["rmse"],
        tmap["g4_unified_planets_to_galaxies"]["SAN_Default_ASA"]["id"]["rmse"],
        tmap["g4_unified_planets_to_galaxies"]["SAN_Default_ASA"]["ood"]["rmse"],
    ]
    g_rar = [
        tmap["g3_galaxies_sparc_rar"]["Published_MOND_RAR"]["id"]["rmse"],
        tmap["g3_galaxies_sparc_rar"]["Published_MOND_RAR"]["ood"]["rmse"],
        tmap["g4_unified_planets_to_galaxies"]["Published_MOND_RAR"]["id"]["rmse"],
        tmap["g4_unified_planets_to_galaxies"]["Published_MOND_RAR"]["ood"]["rmse"],
    ]
    g_cf = [
        tmap["g3_galaxies_sparc_rar"]["Crystal_Plus_Fluid"]["id"]["rmse"],
        tmap["g3_galaxies_sparc_rar"]["Crystal_Plus_Fluid"]["ood"]["rmse"],
        tmap["g4_unified_planets_to_galaxies"]["Crystal_Plus_Fluid"]["id"]["rmse"],
        tmap["g4_unified_planets_to_galaxies"]["Crystal_Plus_Fluid"]["ood"]["rmse"],
    ]

    ax2.bar(xg - 1.5 * wg, g_newt, width=wg, color=C_OOD, alpha=0.82, label="Pure Newton (Baryons)", zorder=3)
    ax2.bar(xg - 0.5 * wg, g_san, width=wg, color=C_SAN, label="Blind SAN (3–4 rules)", zorder=3)
    ax2.bar(xg + 0.5 * wg, g_rar, width=wg, color=C_RAR, label="Published MOND/RAR (1p)", zorder=3)
    ax2.bar(xg + 1.5 * wg, g_cf, width=wg, color=C_HINGE, label="Crystal+Fluid (SAN+MLP)", zorder=3)

    for i in range(len(g_cats)):
        ax2.text(xg[i] - 1.5 * wg, g_newt[i] + 0.015, f"{g_newt[i]:.2f}", ha="center", va="bottom", fontsize=6.9, color=C_OOD, fontweight="bold")
        ax2.text(xg[i] + 1.5 * wg, g_cf[i] + 0.015, f"{g_cf[i]:.2f}", ha="center", va="bottom", fontsize=6.9, color=C_HINGE, fontweight="bold")

    ax2.axhline(0.057, color="#475569", linestyle=":", linewidth=1.0, zorder=4)
    ax2.text(2.05, 0.56, "Dotted line: SPARC obs. velocity\nerror floor (0.06 dex ID / 0.08 OOD)", ha="center",
             fontsize=6.9, color="#334155",
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CBD5E1", alpha=0.95))

    ax2.set_xticks(xg)
    ax2.set_xticklabels(g_cats, fontsize=7.5)
    ax2.set_ylim(0, 0.76)
    ax2.set_ylabel("Acceleration RMSE (dex; lower is better)", fontsize=8.3)
    ax2.grid(axis="y", color=C_GRID, linewidth=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.0)
    ax2.set_title("Spinning Galaxies: Newton Breaks, SAN & RAR Converge", fontsize=9.0, fontweight="bold", pad=9)
    ax2.text(-0.15, 1.04, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold", va="bottom")

    plt.tight_layout(w_pad=2.1)
    out = FIG_DIR / "fig2_gravity_scoreboard.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    res = json.load(open(RES_DIR / "gravity_galaxies_results.json"))
    hinge = json.load(open(RES_DIR / "hinge_knee_probe.json"))
    f1 = make_figure1(res, hinge)
    f2 = make_figure2(res)
    print("Generated:", f1, f2)


if __name__ == "__main__":
    main()
