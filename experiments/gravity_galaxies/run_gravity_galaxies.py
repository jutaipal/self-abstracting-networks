"""Gravity from Planetary Motion & Spinning Galaxies — Unified SAN Scientific Benchmark.

Tests Self-Abstracting Networks (SAN) across 14 orders of magnitude in gravitational
acceleration (g ~ 10^0 m/s^2 down to 10^-12 m/s^2) on REAL public astronomical data:

  1. `g1_planets_real_kepler`:
       Real NASA Exoplanet Archive (host-star-disjoint) + 8 Solar System planets (locked probe).
       Tests autonomous discovery of Kepler/Newton v_orb = sqrt(GM_*/a) & Equivalence Principle.
  2. `g2_planets_trajectories`:
       Noisy symplectic astrometric orbits (x(t), y(t)) -> Savitzky-Golay acceleration a_r(t).
       Tests discovering inverse-square gravity directly from noisy motion + OOD high-e comets.
  3. `g3_galaxies_sparc_rar`:
       Real SPARC 175-galaxy rotation curves (Lelli, McGaugh & Schombert 2016; galaxy-disjoint!).
       OOD test = faintest 30% Low-Surface-Brightness (LSB) dark-matter-dominated dwarf galaxies!
       Compares Pure Newton (baryons only), Additive Ridge, Blind SAN, SAN+Unwired-Square/Thresholds,
       Published 1-param MOND/RAR (McGaugh+2016), Black-Box MLP, r_BB residual hunter, & Crystal+Fluid.
  4. `g4_unified_planets_to_galaxies`:
       Planets + SPARC galaxies unified in ONE dataset (NO planet/galaxy indicator!) spanning
       14 decades of acceleration: tests whether SAN discovers ONE unified law (slope 1.0 in
       Newtonian regime -> knee at a_0 ~ 1.2e-10 m/s^2 -> slope ~0.5 in deep-galactic regime).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import savgol_filter
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.cross_domain_pilot.harness import (
    GroupAwareScaler,
    _describe_san_rules,
    _fit_rbb_residual_hunter,
    _fit_torch_model,
    _law_of_total_variance_sigma,
    _predict_torch,
)
from san.core.types import Prediction, UncertaintyEstimate
from san.eval.metrics import evaluate_predictor_f45
from san.session import SANSession, SessionBudget
from san.visionary import AdviceDeviationAdviser, VisionaryAdviser

DATA_PILOT = ROOT / "data" / "cross_domain_pilot"
DATA_GRAV = ROOT / "data" / "gravity_galaxies"
OUT_DIR = ROOT / "results" / "gravity_galaxies"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Physical constants (SI)
G_SI = 6.67430e-11           # m^3 kg^-1 s^-2
M_SUN_KG = 1.98847e30        # kg
AU_M = 1.495978707e11        # m
KPC_M = 3.08567758149e19     # m
DAY_S = 86400.0
KM2_S2_PER_KPC_TO_MS2 = 1e6 / KPC_M  # 3.240779289e-14 (km/s)^2 / kpc -> m/s^2

# Real Solar System 8 planets: (name, a_AU, P_days, m_earth, ecc)
SOLAR_SYSTEM = [
    ("Mercury", 0.387098, 87.9691, 0.0553, 0.2056),
    ("Venus",   0.723332, 224.701, 0.8150, 0.0068),
    ("Earth",   1.000000, 365.256, 1.0000, 0.0167),
    ("Mars",    1.523679, 686.980, 0.1074, 0.0934),
    ("Jupiter", 5.204400, 4332.59, 317.83, 0.0489),
    ("Saturn",  9.582600, 10759.2, 95.159, 0.0565),
    ("Uranus",  19.21840, 30688.5, 14.536, 0.0457),
    ("Neptune", 30.11000, 60182.0, 17.147, 0.0113),
]


def _sha16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()[:16]


# =============================================================================
# 1. SPARC Real Galaxy Database Parser (Lelli, McGaugh & Schombert 2016)
# =============================================================================
def load_sparc_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Parse official SPARC Table 1 (175 galaxies) and Table 2 (3,391 rotation-curve points)."""
    gal_path = DATA_GRAV / "SPARC_Galaxies.mrt"
    mm_path = DATA_GRAV / "SPARC_MassModels.mrt"

    # Parse Table 1 (data starts after last dashed separator line '----...')
    gal_lines = gal_path.read_text(encoding="utf-8", errors="replace").splitlines()
    last_sep = max(i for i, ln in enumerate(gal_lines) if ln.startswith("----"))
    gal_rows = []
    for ln in gal_lines[last_sep + 1 :]:
        if not ln.strip():
            continue
        parts = ln.split()
        if len(parts) < 18:
            continue
        try:
            gal_rows.append({
                "galaxy": parts[0].strip(),
                "Hubble_T": int(parts[1]),
                "D_Mpc": float(parts[2]),
                "Inc_deg": float(parts[5]),
                "L36_1e9": float(parts[7]),
                "Reff_kpc": float(parts[9]),
                "SBeff": float(parts[10]),
                "Rdisk_kpc": float(parts[11]),
                "SBdisk0": float(parts[12]),
                "MHI_1e9": float(parts[13]),
                "Vflat": float(parts[15]),
                "Q": int(parts[17]),
            })
        except ValueError:
            continue
    df_gal = pd.DataFrame(gal_rows)

    # Parse Table 2 (MassModels)
    mm_lines = mm_path.read_text(encoding="utf-8", errors="replace").splitlines()
    last_sep_mm = max(i for i, ln in enumerate(mm_lines) if ln.startswith("----"))
    mm_rows = []
    for ln in mm_lines[last_sep_mm + 1 :]:
        if not ln.strip():
            continue
        parts = ln.split()
        if len(parts) < 10:
            continue
        try:
            mm_rows.append({
                "galaxy": parts[0].strip(),
                "D_Mpc_mm": float(parts[1]),
                "R_kpc": float(parts[2]),
                "Vobs": float(parts[3]),
                "e_Vobs": float(parts[4]),
                "Vgas": float(parts[5]),
                "Vdisk": float(parts[6]),
                "Vbul": float(parts[7]),
                "SBdisk_r": float(parts[8]),
                "SBbul_r": float(parts[9]),
            })
        except ValueError:
            continue
    df_mm = pd.DataFrame(mm_rows)

    df = df_mm.merge(df_gal, on="galaxy", how="inner")

    # Standard McGaugh, Lelli & Schombert (2016) PRL quality cuts:
    #   Q <= 2 (exclude severely asymmetric Q=3), Inc >= 30 deg, Vobs > 0, R > 0, e_Vobs/Vobs < 0.25
    df = df[(df["Q"] <= 2) & (df["Inc_deg"] >= 30.0) & (df["Vobs"] > 0.0) & (df["R_kpc"] > 0.0)].copy()
    df = df[(df["e_Vobs"] / np.maximum(df["Vobs"], 1e-3)) < 0.25].copy()

    # Standard Spitzer [3.6 um] baryonic mass-to-light ratios: Upsilon_disk = 0.5, Upsilon_bul = 0.7
    vgas_sq = np.abs(df["Vgas"].values) * df["Vgas"].values
    vdisk_sq = 0.5 * np.abs(df["Vdisk"].values) * df["Vdisk"].values
    vbul_sq = 0.7 * np.abs(df["Vbul"].values) * df["Vbul"].values
    vbar_sq = vgas_sq + vdisk_sq + vbul_sq
    df["Vbar_sq"] = vbar_sq
    df = df[df["Vbar_sq"] > 1.0].copy()  # strictly positive net inward Newtonian baryonic pull

    df["g_obs"] = (df["Vobs"].values ** 2 / df["R_kpc"].values) * KM2_S2_PER_KPC_TO_MS2
    df["g_bar"] = (df["Vbar_sq"].values / df["R_kpc"].values) * KM2_S2_PER_KPC_TO_MS2
    df["log10_gobs"] = np.log10(df["g_obs"].values)
    df["log10_gbar"] = np.log10(df["g_bar"].values)
    df["f_gas"] = np.clip(vgas_sq[df.index.map(lambda _: True)] if False else (np.abs(df["Vgas"].values) * df["Vgas"].values) / df["Vbar_sq"].values, -0.5, 1.5)
    df["f_bul"] = np.clip((0.7 * np.abs(df["Vbul"].values) * df["Vbul"].values) / df["Vbar_sq"].values, 0.0, 1.5)
    df["log10_R_kpc"] = np.log10(df["R_kpc"].values)
    df["log10_SBdisk"] = np.log10(np.maximum(df["SBdisk_r"].values, 0.05))
    df["log10_L36"] = np.log10(np.maximum(df["L36_1e9"].values, 1e-4))
    df["log10_Reff"] = np.log10(np.maximum(df["Reff_kpc"].values, 0.05))
    # Observational uncertainty propagated to log10(g_obs): d(log10 g) = (2 / ln 10) * (e_Vobs / Vobs)
    df["sigma_log10_gobs"] = (2.0 / math.log(10.0)) * (df["e_Vobs"].values / df["Vobs"].values)

    return df.reset_index(drop=True), df_gal


# =============================================================================
# 2. Planetary Orbital & Symplectic Trajectory Builders
# =============================================================================
def build_planets_kepler_dataset(seed: int = 2026) -> Dict[str, Any]:
    """Real NASA Exoplanet Archive (host-disjoint) + 8 Solar System planets verification set."""
    rng = np.random.default_rng(seed + 11)
    exo_path = DATA_PILOT / "nasa_exoplanets.csv"
    df = pd.read_csv(exo_path)
    req = ["hostname", "pl_orbper", "pl_orbsmax", "pl_bmasse", "pl_orbeccen", "st_mass", "st_rad", "st_met"]
    df = df.dropna(subset=req).copy()
    df = df[(df["pl_orbper"] > 0.1) & (df["pl_orbsmax"] > 1e-3) & (df["st_mass"] > 0.05) & (df["pl_bmasse"] > 1e-3) & (df["st_rad"] > 0.05)].copy()
    df = df.reset_index(drop=True)

    # Measured mean orbital speed v_orb = 2*pi*a / P (m/s) and centripetal acceleration g_obs = v^2 / a (m/s^2)
    a_m = df["pl_orbsmax"].values * AU_M
    P_s = df["pl_orbper"].values * DAY_S
    v_ms = (2.0 * math.pi * a_m) / P_s
    g_obs = (v_ms ** 2) / a_m
    g_newton = G_SI * (df["st_mass"].values * M_SUN_KG) / (a_m ** 2)

    df["log10_a_AU"] = np.log10(df["pl_orbsmax"].values)
    df["log10_Mstar"] = np.log10(df["st_mass"].values)
    df["log10_mplanet"] = np.log10(df["pl_bmasse"].values)
    df["log10_Rstar"] = np.log10(df["st_rad"].values)
    df["log10_gobs"] = np.log10(g_obs)
    df["log10_gnewton"] = np.log10(g_newton)
    df["distr_noise"] = rng.normal(0.0, 1.0, len(df))

    # Filter extreme catalog measurement glitches (>0.5 dex from Kepler 3rd law indicates bad a/P row)
    kepler_resid = np.abs(df["log10_gobs"].values - df["log10_gnewton"].values)
    df = df[kepler_resid < 0.5].reset_index(drop=True)

    # Host-star-disjoint split; OOD = widest 20% orbital separations (outer planets!)
    host_a = df.groupby("hostname")["log10_a_AU"].mean()
    a_cut = float(np.quantile(host_a.values, 0.80))
    ood_hosts = set(host_a[host_a >= a_cut].index.tolist())
    id_hosts = np.array(sorted(set(host_a.index.tolist()) - ood_hosts))
    rng.shuffle(id_hosts)
    n_h = len(id_hosts)
    h_tr = set(id_hosts[: int(0.50 * n_h)].tolist())
    h_va = set(id_hosts[int(0.50 * n_h) : int(0.75 * n_h)].tolist())
    h_te = set(id_hosts[int(0.75 * n_h) :].tolist())

    fcols = ["log10_a_AU", "log10_Mstar", "log10_mplanet", "pl_orbeccen", "log10_Rstar", "st_met", "distr_noise"]
    df_tr = df[df["hostname"].isin(h_tr)].reset_index(drop=True)
    df_va = df[df["hostname"].isin(h_va)].reset_index(drop=True)
    df_te = df[df["hostname"].isin(h_te)].reset_index(drop=True)
    df_ood = df[df["hostname"].isin(ood_hosts)].reset_index(drop=True)

    # Build 8 Solar System planets verification matrix
    ss_rows, ss_y, ss_gnewt = [], [], []
    for name, a_au, p_d, m_e, ecc in SOLAR_SYSTEM:
        am = a_au * AU_M
        ps = p_d * DAY_S
        v = 2.0 * math.pi * am / ps
        go = (v ** 2) / am
        gn = G_SI * M_SUN_KG / (am ** 2)
        ss_rows.append([math.log10(a_au), 0.0, math.log10(m_e), ecc, 0.0, 0.0, 0.0])
        ss_y.append(math.log10(go))
        ss_gnewt.append(math.log10(gn))

    return {
        "task_id": "g1_planets_real_kepler",
        "title": "Real Planetary & Exoplanet Orbital Gravity (Host-Disjoint)",
        "data_source": "real_public",
        "feature_names": fcols,
        "feature_units": ["log_AU", "log_Msun", "log_Mearth", "ecc", "log_Rsun", "dex_FeH", "noise"],
        "X_train": df_tr[fcols].to_numpy(dtype=np.float64),
        "y_train": df_tr["log10_gobs"].to_numpy(dtype=np.float64),
        "X_val": df_va[fcols].to_numpy(dtype=np.float64),
        "y_val": df_va["log10_gobs"].to_numpy(dtype=np.float64),
        "val_groups": df_va["hostname"].to_numpy(),
        "X_test_id": df_te[fcols].to_numpy(dtype=np.float64),
        "y_test_id": df_te["log10_gobs"].to_numpy(dtype=np.float64),
        "y_newton_id": df_te["log10_gnewton"].to_numpy(dtype=np.float64),
        "X_test_ood": df_ood[fcols].to_numpy(dtype=np.float64),
        "y_test_ood": df_ood["log10_gobs"].to_numpy(dtype=np.float64),
        "y_newton_ood": df_ood["log10_gnewton"].to_numpy(dtype=np.float64),
        "X_solar_system": np.asarray(ss_rows, dtype=np.float64),
        "y_solar_system": np.asarray(ss_y, dtype=np.float64),
        "rare_mask_id": df_te["pl_orbeccen"].values >= np.quantile(df_te["pl_orbeccen"].values, 0.85),
        "rare_label": "high_eccentricity_orbits_15pct",
        "cat_threshold": 0.15,  # 0.15 dex acceleration error
        "df_all": df,
        "metadata": {
            "source": "NASA Exoplanet Archive pscomppars + 8 Solar System planets",
            "sha256_prefix16": _sha16(exo_path),
            "a_ood_cutoff_AU": round(10.0 ** a_cut, 4),
            "n_hosts": {"train": len(h_tr), "val": len(h_va), "test_id": len(h_te), "test_ood": len(ood_hosts)},
        },
    }


def build_planets_trajectory_dataset(seed: int = 2026) -> Dict[str, Any]:
    """Simulate noisy astrometric telescope trajectories (x(t), y(t)) via exact Velocity-Verlet,
    differentiate noisy positions with Savitzky-Golay -> measured (r, v_r, v_theta, theta, M_*, m_p) -> log10(|a_r|)."""
    rng = np.random.default_rng(seed + 22)
    # Work in AU, yr, M_sun units where G = 4*pi^2 AU^3 / (M_sun * yr^2)
    G_AU = 4.0 * math.pi ** 2
    AU_YR2_TO_MS2 = AU_M / ((365.256 * DAY_S) ** 2)

    def _simulate_orbits(n_orbits: int, *, ood: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X_list, y_list, yn_list, grp_list = [], [], [], []
        for orb_id in range(n_orbits):
            M_star = float(rng.uniform(0.4, 2.5)) if not ood else float(rng.uniform(1.5, 4.0))
            m_p = float(10.0 ** rng.uniform(-1.0, 3.0))  # Earth masses (should have ZERO effect!)
            a = float(rng.uniform(0.5, 3.0)) if not ood else float(rng.uniform(3.5, 10.0))
            ecc = float(rng.uniform(0.02, 0.45)) if not ood else float(rng.uniform(0.55, 0.80))
            # Start at perihelion: r0 = a*(1-e), v0 = sqrt(G*M*(1+e)/(a*(1-e)))
            r0 = a * (1.0 - ecc)
            v0 = math.sqrt(G_AU * M_star * (1.0 + ecc) / r0)
            P_yr = math.sqrt((a ** 3) / M_star)

            # Fine symplectic Velocity-Verlet integration over 1 orbit (400 substeps -> sample 40 epochs)
            n_sub = 400
            dt = P_yr / n_sub
            rx, ry = r0, 0.0
            vx, vy = 0.0, v0
            xs, ys = np.empty(n_sub), np.empty(n_sub)
            for k in range(n_sub):
                xs[k], ys[k] = rx, ry
                r3 = (rx * rx + ry * ry) ** 1.5
                ax0 = -G_AU * M_star * rx / r3
                ay0 = -G_AU * M_star * ry / r3
                rx += vx * dt + 0.5 * ax0 * dt * dt
                ry += vy * dt + 0.5 * ay0 * dt * dt
                r3_n = (rx * rx + ry * ry) ** 1.5
                ax1 = -G_AU * M_star * rx / r3_n
                ay1 = -G_AU * M_star * ry / r3_n
                vx += 0.5 * (ax0 + ax1) * dt
                vy += 0.5 * (ay0 + ay1) * dt

            # Sample 40 telescope epochs with realistic astrometric noise (~0.05% of semi-major axis)
            step = 10
            dt_obs = dt * step
            x_obs = xs[::step] + rng.normal(0.0, 5e-4 * a, len(xs[::step]))
            y_obs = ys[::step] + rng.normal(0.0, 5e-4 * a, len(ys[::step]))

            # Savitzky-Golay numerical differentiation (window=9, polyorder=3) -> measured v, a!
            vx_m = savgol_filter(x_obs, window_length=9, polyorder=3, deriv=1, delta=dt_obs)
            vy_m = savgol_filter(y_obs, window_length=9, polyorder=3, deriv=1, delta=dt_obs)
            ax_m = savgol_filter(x_obs, window_length=9, polyorder=3, deriv=2, delta=dt_obs)
            ay_m = savgol_filter(y_obs, window_length=9, polyorder=3, deriv=2, delta=dt_obs)

            # Trim boundary epochs (indices 5..34) where SavGol derivative is clean
            sl = slice(5, 35, 2)  # 15 measurements per orbit
            xm, ym = x_obs[sl], y_obs[sl]
            vxm, vym = vx_m[sl], vy_m[sl]
            axm, aym = ax_m[sl], ay_m[sl]
            r_m = np.hypot(xm, ym)
            theta_m = np.arctan2(ym, xm)
            vr_m = (xm * vxm + ym * vym) / r_m
            vt_m = (xm * vym - ym * vxm) / r_m
            ar_m = -(xm * axm + ym * aym) / r_m  # inward radial acceleration magnitude (AU/yr^2)
            keep = ar_m > 1e-6
            if not np.any(keep):
                continue
            r_m, theta_m, vr_m, vt_m, ar_m = r_m[keep], theta_m[keep], vr_m[keep], vt_m[keep], ar_m[keep]
            a_si = ar_m * AU_YR2_TO_MS2
            a_newt_si = (G_AU * M_star / (r_m ** 2)) * AU_YR2_TO_MS2
            n_k = len(r_m)
            X_orb = np.column_stack([
                np.log10(r_m),
                np.full(n_k, math.log10(M_star)),
                np.full(n_k, math.log10(m_p)),
                np.log10(np.maximum(np.abs(vt_m), 1e-4)),
                vr_m,
                theta_m,
                rng.normal(0.0, 1.0, n_k),
            ])
            X_list.append(X_orb)
            y_list.append(np.log10(a_si))
            yn_list.append(np.log10(a_newt_si))
            grp_list.append(np.full(n_k, orb_id, dtype=np.int64))
        return np.vstack(X_list), np.concatenate(y_list), np.concatenate(yn_list), np.concatenate(grp_list)

    # 240 disjoint orbits ID (120 train, 60 val, 60 test_id) + 60 OOD high-eccentricity outer comet orbits!
    X_tr, y_tr, _, _ = _simulate_orbits(120, ood=False)
    X_va, y_va, _, grp_va = _simulate_orbits(60, ood=False)
    X_id, y_id, yn_id, _ = _simulate_orbits(60, ood=False)
    X_ood, y_ood, yn_ood, _ = _simulate_orbits(60, ood=True)

    fcols = ["log10_r_AU", "log10_Mstar", "log10_mplanet", "log10_vtheta", "v_radial", "theta_rad", "distr_noise"]
    rare_id = y_id >= np.quantile(y_id, 0.85)  # Perihelion high-acceleration whip!

    return {
        "task_id": "g2_planets_trajectories",
        "title": "Noisy Astrometric Planet Orbits (x(t),y(t) -> a_r(t))",
        "data_source": "exact_simulation",
        "feature_names": fcols,
        "feature_units": ["log_AU", "log_Msun", "log_Mearth", "log_vel", "vel", "rad", "noise"],
        "X_train": X_tr, "y_train": y_tr,
        "X_val": X_va, "y_val": y_va, "val_groups": grp_va,
        "X_test_id": X_id, "y_test_id": y_id, "y_newton_id": yn_id,
        "X_test_ood": X_ood, "y_test_ood": y_ood, "y_newton_ood": yn_ood,
        "rare_mask_id": rare_id,
        "rare_label": "perihelion_high_accel_15pct",
        "cat_threshold": 0.15,
        "metadata": {
            "integrator": "Velocity-Verlet (400 substeps/orbit) + SavGol(w=9, p=3) on noisy astrometry (5e-4*a)",
            "ood_regime": "High-eccentricity outer comets (e in [0.55, 0.80], a in [3.5, 10] AU)",
        },
    }


# =============================================================================
# 3. SPARC Real Spinning Galaxies & Unified Planet-to-Galaxy Tasks
# =============================================================================
def build_sparc_galaxy_dataset(df_sparc: pd.DataFrame, seed: int = 2026) -> Dict[str, Any]:
    """Real SPARC 175 galaxies — strictly galaxy-disjoint splits; OOD = faintest 30% LSB dwarfs!"""
    rng = np.random.default_rng(seed + 33)
    gal_sb = df_sparc.groupby("galaxy")["SBdisk0"].first()
    sb_cut = float(np.quantile(gal_sb.values, 0.30))
    ood_gals = set(gal_sb[gal_sb < sb_cut].index.tolist())  # Dark-matter-dominated LSB dwarfs!
    id_gals = np.array(sorted(set(gal_sb.index.tolist()) - ood_gals))
    rng.shuffle(id_gals)

    n_g = len(id_gals)
    g_tr = set(id_gals[: int(0.55 * n_g)].tolist())
    g_va = set(id_gals[int(0.55 * n_g) : int(0.78 * n_g)].tolist())
    g_te = set(id_gals[int(0.78 * n_g) :].tolist())

    # Verify zero galaxy overlap across ALL 4 splits!
    assert len(g_tr & g_va) == 0 and len(g_tr & g_te) == 0 and len(g_va & g_te) == 0
    assert len((g_tr | g_va | g_te) & ood_gals) == 0

    fcols = ["log10_gbar", "log10_R_kpc", "log10_SBdisk", "f_gas", "f_bul", "log10_L36", "log10_Reff", "Hubble_T"]
    df_tr = df_sparc[df_sparc["galaxy"].isin(g_tr)].reset_index(drop=True)
    df_va = df_sparc[df_sparc["galaxy"].isin(g_va)].reset_index(drop=True)
    df_te = df_sparc[df_sparc["galaxy"].isin(g_te)].reset_index(drop=True)
    df_ood = df_sparc[df_sparc["galaxy"].isin(ood_gals)].reset_index(drop=True)

    # Rare/extreme dark-matter-dominated stratum on ID: lowest 20% baryonic acceleration (g_bar << a_0)
    rare_id = df_te["log10_gbar"].values <= np.quantile(df_te["log10_gbar"].values, 0.20)

    return {
        "task_id": "g3_galaxies_sparc_rar",
        "title": "Real SPARC Spinning Galaxies (Galaxy-Disjoint, LSB Dwarf OOD)",
        "data_source": "real_public",
        "feature_names": fcols,
        "feature_units": ["log_acc", "log_kpc", "log_sb", "frac", "frac", "log_lum", "log_kpc", "morph"],
        "X_train": df_tr[fcols].to_numpy(dtype=np.float64),
        "y_train": df_tr["log10_gobs"].to_numpy(dtype=np.float64),
        "X_val": df_va[fcols].to_numpy(dtype=np.float64),
        "y_val": df_va["log10_gobs"].to_numpy(dtype=np.float64),
        "val_groups": df_va["galaxy"].to_numpy(),
        "X_test_id": df_te[fcols].to_numpy(dtype=np.float64),
        "y_test_id": df_te["log10_gobs"].to_numpy(dtype=np.float64),
        "y_newton_id": df_te["log10_gbar"].to_numpy(dtype=np.float64),
        "X_test_ood": df_ood[fcols].to_numpy(dtype=np.float64),
        "y_test_ood": df_ood["log10_gobs"].to_numpy(dtype=np.float64),
        "y_newton_ood": df_ood["log10_gbar"].to_numpy(dtype=np.float64),
        "obs_noise_id": float(np.sqrt(np.mean(df_te["sigma_log10_gobs"].values ** 2))),
        "obs_noise_ood": float(np.sqrt(np.mean(df_ood["sigma_log10_gobs"].values ** 2))),
        "rare_mask_id": rare_id,
        "rare_label": "deep_low_accel_outer_disk_20pct",
        "cat_threshold": 0.30,  # 0.30 dex (factor of 2x acceleration error)
        "splits_df": {"train": df_tr, "val": df_va, "test_id": df_te, "test_ood": df_ood},
        "metadata": {
            "source": "SPARC Lelli, McGaugh & Schombert (2016) AJ 152, 157 (Q<=2, Inc>=30)",
            "sha256_massmodels": _sha16(DATA_GRAV / "SPARC_MassModels.mrt"),
            "sha256_galaxies": _sha16(DATA_GRAV / "SPARC_Galaxies.mrt"),
            "sb_ood_cutoff": round(sb_cut, 2),
            "n_galaxies": {"train": len(g_tr), "val": len(g_va), "test_id": len(g_te), "test_ood": len(ood_gals)},
            "n_points": {"train": len(df_tr), "val": len(df_va), "test_id": len(df_te), "test_ood": len(df_ood)},
        },
    }


def build_unified_planets_galaxies_dataset(
    p_data: Dict[str, Any], g_data: Dict[str, Any], seed: int = 2026
) -> Dict[str, Any]:
    """Combine REAL NASA Exoplanets + 8 Solar System planets + REAL SPARC Galaxies into ONE dataset
    spanning 14 decades of acceleration (log10 g_bar in [-12.5, +1.0]) with ZERO planet/galaxy label!
    Features: [log10_gbar, log10_R_m, log10_M_baryon_enc_kg, distr_noise] -> log10_gobs."""
    rng = np.random.default_rng(seed + 44)
    df_p = p_data["df_all"].copy()
    # Balanced sample of 1,500 real exoplanets (host-disjoint!) + all SPARC galaxy points
    hosts_p = np.array(sorted(df_p["hostname"].unique().tolist()))
    rng.shuffle(hosts_p)
    n_hp = len(hosts_p)
    hp_tr = set(hosts_p[: int(0.55 * n_hp)][:700].tolist())
    hp_va = set(hosts_p[int(0.55 * n_hp) : int(0.78 * n_hp)][:300].tolist())
    hp_te = set(hosts_p[int(0.78 * n_hp) :][:300].tolist())

    def _planet_feats(sub: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r_m = sub["pl_orbsmax"].values * AU_M
        m_kg = sub["st_mass"].values * M_SUN_KG
        gb = sub["log10_gnewton"].values
        go = sub["log10_gobs"].values
        X = np.column_stack([gb, np.log10(r_m), np.log10(m_kg), rng.normal(0.0, 1.0, len(sub))])
        return X, go, gb, sub["hostname"].values

    def _galaxy_feats(sub: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r_m = sub["R_kpc"].values * KPC_M
        # Enclosed baryonic mass from g_bar = G M_bar / R^2 -> M_bar = g_bar * R^2 / G
        m_kg = np.maximum(sub["g_bar"].values * (r_m ** 2) / G_SI, 1e30)
        gb = sub["log10_gbar"].values
        go = sub["log10_gobs"].values
        X = np.column_stack([gb, np.log10(r_m), np.log10(m_kg), rng.normal(0.0, 1.0, len(sub))])
        return X, go, gb, sub["galaxy"].values

    Xp_tr, yp_tr, _, _ = _planet_feats(df_p[df_p["hostname"].isin(hp_tr)])
    Xp_va, yp_va, _, gp_va = _planet_feats(df_p[df_p["hostname"].isin(hp_va)])
    Xp_te, yp_te, np_te, _ = _planet_feats(df_p[df_p["hostname"].isin(hp_te)])

    sd = g_data["splits_df"]
    Xg_tr, yg_tr, _, _ = _galaxy_feats(sd["train"])
    Xg_va, yg_va, _, gg_va = _galaxy_feats(sd["val"])
    Xg_te, yg_te, ng_te, _ = _galaxy_feats(sd["test_id"])
    Xg_ood, yg_ood, ng_ood, _ = _galaxy_feats(sd["test_ood"])

    # Add 8 Solar System planets to locked ID test & record separately!
    ss_X, ss_y, ss_gb = [], [], []
    for _, a_au, p_d, _, _ in SOLAR_SYSTEM:
        rm = a_au * AU_M
        ps = p_d * DAY_S
        go = ((2.0 * math.pi * rm / ps) ** 2) / rm
        gb = G_SI * M_SUN_KG / (rm ** 2)
        ss_X.append([math.log10(gb), math.log10(rm), math.log10(M_SUN_KG), 0.0])
        ss_y.append(math.log10(go))
        ss_gb.append(math.log10(gb))

    X_tr = np.vstack([Xp_tr, Xg_tr])
    y_tr = np.concatenate([yp_tr, yg_tr])
    X_va = np.vstack([Xp_va, Xg_va])
    y_va = np.concatenate([yp_va, yg_va])
    val_groups = np.concatenate([gp_va, gg_va])
    X_id = np.vstack([Xp_te, Xg_te])
    y_id = np.concatenate([yp_te, yg_te])
    yn_id = np.concatenate([np_te, ng_te])

    # Rare stratum on ID: low-acceleration transition/deep-galactic regime (log10 g_bar < -10.5)
    rare_id = X_id[:, 0] < -10.5

    return {
        "task_id": "g4_unified_planets_to_galaxies",
        "title": "Unified Gravity: Planets + Spinning Galaxies (14 Decades)",
        "data_source": "real_public",
        "feature_names": ["log10_gbar", "log10_R_m", "log10_M_bar_kg", "distr_noise"],
        "feature_units": ["log_acc", "log_m", "log_kg", "noise"],
        "X_train": X_tr, "y_train": y_tr,
        "X_val": X_va, "y_val": y_va, "val_groups": val_groups,
        "X_test_id": X_id, "y_test_id": y_id, "y_newton_id": yn_id,
        "X_test_ood": Xg_ood, "y_test_ood": yg_ood, "y_newton_ood": ng_ood,
        "X_solar_system": np.asarray(ss_X, dtype=np.float64),
        "y_solar_system": np.asarray(ss_y, dtype=np.float64),
        "rare_mask_id": rare_id,
        "rare_label": "deep_galactic_low_accel_lt_1e-10.5",
        "cat_threshold": 0.30,
        "metadata": {
            "acceleration_span_decades": round(float(np.max(X_tr[:, 0]) - np.min(X_tr[:, 0])), 2),
            "note": "Zero planet/galaxy indicator; OOD = unseen LSB dwarf galaxies",
        },
    }


# =============================================================================
# 4. Published MOND / McGaugh+2016 RAR 1-Parameter Baseline & Benchmark Runner
# =============================================================================
def fit_mond_rar_baseline(log10_gbar_tr: np.ndarray, log10_gobs_tr: np.ndarray, log10_gbar_scr: np.ndarray, log10_gobs_scr: np.ndarray) -> Tuple[Callable[[np.ndarray], Prediction], float]:
    """Fit the 1-parameter McGaugh, Lelli & Schombert (2016, PRL) Radial Acceleration Relation:
        g_obs = g_bar / (1 - exp(-sqrt(g_bar / a_0)))
    strictly on training data (`a_0` fitted via 1D scalar minimization in log10(a_0) in [-12, -8])."""
    gb_tr = 10.0 ** log10_gbar_tr

    def _rar_log10(log10_gb: np.ndarray, log10_a0: float) -> np.ndarray:
        gb = 10.0 ** log10_gb
        a0 = 10.0 ** log10_a0
        x = np.sqrt(np.maximum(gb / a0, 1e-12))
        denom = np.maximum(1.0 - np.exp(-x), 1e-12)
        return np.log10(gb / denom)

    res = minimize_scalar(
        lambda la0: float(np.mean((log10_gobs_tr - _rar_log10(log10_gbar_tr, la0)) ** 2)),
        bounds=(-12.0, -8.0),
        method="bounded",
    )
    best_log10_a0 = float(res.x)
    sig = max(float(np.std(log10_gobs_scr - _rar_log10(log10_gbar_scr, best_log10_a0))), 1e-4)

    def _pred_fn(X_raw: np.ndarray) -> Prediction:
        mu = _rar_log10(X_raw[:, 0], best_log10_a0)
        return Prediction(mean=mu, uncertainty=UncertaintyEstimate(total_std=np.full_like(mu, sig)))

    return _pred_fn, best_log10_a0


def _make_enhanced_eki_candidates(n_features: int, gbar_idx: Optional[int] = None) -> List[Dict[str, Any]]:
    """General-purpose univariate `square` + threshold knees (strictly gated by Kraft on val_confirm!)."""
    cands: List[Dict[str, Any]] = [{"kind": "square", "indices": [j]} for j in range(n_features)]
    if gbar_idx is not None:
        # Offer generic dimensionless hinge/threshold knees across standardized space (zero hardcoding of a_0!)
        for thr in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0):
            cands.append({"kind": "threshold", "indices": [gbar_idx], "params": {"threshold": thr}})
    return cands


def run_gravity_task(task: Dict[str, Any], *, seeds: Sequence[int] = (42, 137, 2026)) -> Dict[str, Any]:
    t0 = time.perf_counter()
    X_tr_raw, y_tr = task["X_train"], task["y_train"]
    X_va_raw, y_va = task["X_val"], task["y_val"]
    X_id_raw, y_id = task["X_test_id"], task["y_test_id"]
    X_ood_raw, y_ood = task["X_test_ood"], task["y_test_ood"]
    fnames = task["feature_names"]
    cat_thr = float(task["cat_threshold"])
    rare_id = task["rare_mask_id"]
    has_gbar_col0 = (fnames[0] == "log10_gbar")

    seed_runs = []
    for seed in seeds:
        scaler = GroupAwareScaler().fit(X_tr_raw)
        X_tr = scaler.transform(X_tr_raw)
        X_va = scaler.transform(X_va_raw)
        X_id = scaler.transform(X_id_raw)
        X_ood = scaler.transform(X_ood_raw)

        probe = SANSession(
            X_tr, y_tr, X_va, y_va,
            val_confirm_frac=0.35, val_groups=task.get("val_groups"),
            feature_names=fnames, cat_threshold=cat_thr, seed=seed,
        )
        scr_idx, cnf_idx = probe._val_screen_idx, probe._val_confirm_idx
        X_scr, y_scr = X_va[scr_idx], y_va[scr_idx]
        X_cnf, y_cnf = X_va[cnf_idx], y_va[cnf_idx]

        arms: Dict[str, Any] = {}

        # 1. Pure Newton (baryons only, 0 free parameters!)
        yn_id = task["y_newton_id"]
        yn_ood = task["y_newton_ood"]
        sig_newt = max(float(np.std(y_va[scr_idx] - (X_va_raw[scr_idx, 0] if has_gbar_col0 else y_va[scr_idx]))), 0.05)
        arms["Pure_Newton_Baryons"] = {
            "id": evaluate_predictor_f45(lambda _: Prediction(mean=yn_id, uncertainty=UncertaintyEstimate(total_std=np.full_like(yn_id, sig_newt))), X_id, y_id, rare_mask=rare_id, cat_threshold=cat_thr),
            "ood": evaluate_predictor_f45(lambda _: Prediction(mean=yn_ood, uncertainty=UncertaintyEstimate(total_std=np.full_like(yn_ood, sig_newt))), X_ood, y_ood, cat_threshold=cat_thr),
            "n_params": 0,
        }

        # 2. H0_Additive_Ridge (single power-law / linear in log-space)
        reg = RidgeCV(alphas=np.logspace(-4, 3, 25)).fit(X_tr, y_tr)
        sig_h0 = max(float(np.std(y_scr - reg.predict(X_scr))), 1e-4)
        h0_fn = lambda X, r=reg, s=sig_h0: Prediction(mean=r.predict(X), uncertainty=UncertaintyEstimate(total_std=np.full(len(X), s)))
        rbb_h0 = _fit_rbb_residual_hunter(X_tr, y_tr, h0_fn(X_tr).mean, X_scr, y_scr, h0_fn(X_scr).mean, X_id, y_id, h0_fn(X_id).mean, task_type="regression", seed=seed)
        arms["H0_Additive_Ridge"] = {
            "id": evaluate_predictor_f45(h0_fn, X_id, y_id, rare_mask=rare_id, cat_threshold=cat_thr),
            "ood": evaluate_predictor_f45(h0_fn, X_ood, y_ood, cat_threshold=cat_thr),
            "rbb": rbb_h0,
            "n_params": len(fnames) + 1,
        }

        # 3. Published MOND/RAR 1-parameter physical law (for SPARC & Unified)
        if has_gbar_col0:
            rar_fn, best_la0 = fit_mond_rar_baseline(X_tr_raw[:, 0], y_tr, X_va_raw[scr_idx, 0], y_scr)
            rbb_rar = _fit_rbb_residual_hunter(
                X_tr, y_tr, rar_fn(X_tr_raw).mean,
                X_scr, y_scr, rar_fn(X_va_raw[scr_idx]).mean,
                X_id, y_id, rar_fn(X_id_raw).mean,
                task_type="regression", seed=seed,
            )
            arms["Published_MOND_RAR"] = {
                "id": evaluate_predictor_f45(lambda _: rar_fn(X_id_raw), X_id, y_id, rare_mask=rare_id, cat_threshold=cat_thr),
                "ood": evaluate_predictor_f45(lambda _: rar_fn(X_ood_raw), X_ood, y_ood, cat_threshold=cat_thr),
                "rbb": rbb_rar,
                "fitted_log10_a0": round(best_la0, 4),
                "fitted_a0_ms2": float(f"{10.0 ** best_la0:.3e}"),
                "n_params": 1,
            }

        # 4. SAN_Default_ASA (unmodified blind SANSession, prior=None)
        san_strat = {
            "interaction_order": 2,
            "enable_hinge_pairs": True,
            "max_candidates": 48,
            "max_stall_rounds": 4,
            "pair_corr_floor": 0.05,
            "ridge_alpha": 1e-2,
        }
        san_sess = SANSession(
            X_tr, y_tr, X_va, y_va,
            prior=None, strategy=san_strat,
            budget=SessionBudget(max_rounds=16, max_wall_seconds=35.0),
            kraft_alpha=0.05, val_confirm_frac=0.35, val_groups=task.get("val_groups"),
            feature_names=fnames, feature_units=task.get("feature_units"), cat_threshold=cat_thr, seed=seed,
        )
        san_sess.run()
        rbb_san = _fit_rbb_residual_hunter(
            X_tr, y_tr, san_sess.predict(X_tr).mean,
            X_scr, y_scr, san_sess.predict(X_scr).mean,
            X_id, y_id, san_sess.predict(X_id).mean,
            task_type="regression", seed=seed,
        )
        # Also extract unstandardized physical linear coefficients when rules are linear!
        unstd_eq = _extract_physical_equation(san_sess, scaler)
        arms["SAN_Default_ASA"] = {
            "id": evaluate_predictor_f45(san_sess.predict, X_id, y_id, rare_mask=rare_id, cat_threshold=cat_thr),
            "ood": evaluate_predictor_f45(san_sess.predict, X_ood, y_ood, cat_threshold=cat_thr),
            "rbb": rbb_san,
            "n_active_rules": len(san_sess.active_features),
            "n_params": len(san_sess.active_features) + 1,
            "top_rules": _describe_san_rules(san_sess, top_k=8),
            "physical_equation": unstd_eq,
        }
        if "X_solar_system" in task:
            X_ss_s = scaler.transform(task["X_solar_system"])
            ss_pred = san_sess.predict(X_ss_s).mean
            arms["SAN_Default_ASA"]["solar_system_rmse_dex"] = round(float(np.sqrt(np.mean((ss_pred - task["y_solar_system"]) ** 2))), 5)

        # 5. SAN_Enhanced_Basis (same Kraft gate + unwired square(x_j) & dimensionless threshold knees!)
        enh_cands = _make_enhanced_eki_candidates(X_tr.shape[1], gbar_idx=0 if has_gbar_col0 else None)
        enh_sess = SANSession(
            X_tr, y_tr, X_va, y_va,
            prior=None, strategy=san_strat, eki_candidates=enh_cands,
            budget=SessionBudget(max_rounds=16, max_wall_seconds=35.0),
            kraft_alpha=0.05, val_confirm_frac=0.35, val_groups=task.get("val_groups"),
            feature_names=fnames, feature_units=task.get("feature_units"), cat_threshold=cat_thr, seed=seed,
        )
        enh_sess.run()
        rbb_enh = _fit_rbb_residual_hunter(
            X_tr, y_tr, enh_sess.predict(X_tr).mean,
            X_scr, y_scr, enh_sess.predict(X_scr).mean,
            X_id, y_id, enh_sess.predict(X_id).mean,
            task_type="regression", seed=seed,
        )
        arms["SAN_Plus_SquareHinge"] = {
            "id": evaluate_predictor_f45(enh_sess.predict, X_id, y_id, rare_mask=rare_id, cat_threshold=cat_thr),
            "ood": evaluate_predictor_f45(enh_sess.predict, X_ood, y_ood, cat_threshold=cat_thr),
            "rbb": rbb_enh,
            "n_active_rules": len(enh_sess.active_features),
            "n_params": len(enh_sess.active_features) + 1,
            "top_rules": _describe_san_rules(enh_sess, top_k=8),
            "physical_equation": _extract_physical_equation(enh_sess, scaler),
        }
        if "X_solar_system" in task:
            X_ss_s = scaler.transform(task["X_solar_system"])
            ss_pred = enh_sess.predict(X_ss_s).mean
            arms["SAN_Plus_SquareHinge"]["solar_system_rmse_dex"] = round(float(np.sqrt(np.mean((ss_pred - task["y_solar_system"]) ** 2))), 5)

        # 6. f_BB_MLP
        mlp_mdl, _ = _fit_torch_model(X_tr, y_tr, X_scr, y_scr, task_type="regression", seed=seed, epochs=80, hidden=(128, 64))
        mlp_fn = lambda X, m=mlp_mdl: _predict_torch(m, X, task_type="regression")
        arms["f_BB_MLP"] = {
            "id": evaluate_predictor_f45(mlp_fn, X_id, y_id, rare_mask=rare_id, cat_threshold=cat_thr),
            "ood": evaluate_predictor_f45(mlp_fn, X_ood, y_ood, cat_threshold=cat_thr),
            "n_params": int(sum(p.numel() for p in mlp_mdl.parameters())),
        }
        if "X_solar_system" in task:
            X_ss_s = scaler.transform(task["X_solar_system"])
            ss_pred = mlp_fn(X_ss_s).mean
            arms["f_BB_MLP"]["solar_system_rmse_dex"] = round(float(np.sqrt(np.mean((ss_pred - task["y_solar_system"]) ** 2))), 5)

        # 7. Crystal_Plus_Fluid (MLP + best SAN arm selected on val_screen, gated on val_confirm)
        # Pick between san_sess and enh_sess strictly on val_screen MSE
        mse_s = float(np.mean((y_scr - san_sess.predict(X_scr).mean) ** 2))
        mse_e = float(np.mean((y_scr - enh_sess.predict(X_scr).mean) ** 2))
        best_san = enh_sess if mse_e < mse_s else san_sess
        p_bb_scr, p_san_scr = mlp_fn(X_scr), best_san.predict(X_scr)
        p_bb_cnf, p_san_cnf = mlp_fn(X_cnf), best_san.predict(X_cnf)
        best_w, best_mse = 1.0, float("inf")
        for w in np.linspace(0.0, 1.0, 21):
            m = float(np.mean((y_scr - (w * p_bb_scr.mean + (1.0 - w) * p_san_scr.mean)) ** 2))
            if m < best_mse:
                best_mse, best_w = m, float(w)
        mse_bl_c = float(np.mean((y_cnf - (best_w * p_bb_cnf.mean + (1.0 - best_w) * p_san_cnf.mean)) ** 2))
        mse_bb_c = float(np.mean((y_cnf - p_bb_cnf.mean) ** 2))
        w_use = best_w if mse_bl_c <= mse_bb_c + 1e-6 else 1.0
        sig_fn, c_cal = _law_of_total_variance_sigma(
            y_scr, [p_bb_scr.mean, p_san_scr.mean],
            [p_bb_scr.uncertainty.resolved_std(), p_san_scr.uncertainty.resolved_std()],
            np.array([w_use, 1.0 - w_use]),
            w_use * p_bb_scr.mean + (1.0 - w_use) * p_san_scr.mean,
            predictor_fns=[lambda X: mlp_fn(X).mean, lambda X: best_san.predict(X).mean],
            sigma_fns=[lambda X: mlp_fn(X).uncertainty.resolved_std(), lambda X: best_san.predict(X).uncertainty.resolved_std()],
        )
        blend_fn = lambda X, w=w_use, sf=sig_fn: Prediction(
            mean=w * mlp_fn(X).mean + (1.0 - w) * best_san.predict(X).mean,
            uncertainty=UncertaintyEstimate(total_std=sf(X)),
        )
        arms["Crystal_Plus_Fluid"] = {
            "id": evaluate_predictor_f45(blend_fn, X_id, y_id, rare_mask=rare_id, cat_threshold=cat_thr),
            "ood": evaluate_predictor_f45(blend_fn, X_ood, y_ood, cat_threshold=cat_thr),
            "w_fluid": round(w_use, 3),
            "w_crystal": round(1.0 - w_use, 3),
        }

        # 8. Null_Permuted_Control
        rng_n = np.random.default_rng(seed + 8888)
        null_s = SANSession(
            X_tr, rng_n.permutation(y_tr), X_va, rng_n.permutation(y_va),
            prior=None, strategy=san_strat, eki_candidates=enh_cands,
            budget=SessionBudget(max_rounds=8, max_wall_seconds=15.0),
            kraft_alpha=0.05, val_confirm_frac=0.35, val_groups=task.get("val_groups"),
            feature_names=fnames, cat_threshold=cat_thr, seed=seed + 99,
        )
        null_s.run()
        arms["Null_Permuted_Control"] = {"n_false_discoveries": len(null_s.active_features)}

        # Save curve arrays on seed 0 for high-res plotting!
        curve_dump = None
        if seed == seeds[0] and has_gbar_col0:
            curve_dump = {
                "id_log10_gbar": X_id_raw[:, 0].round(4).tolist(),
                "id_log10_gobs": y_id.round(4).tolist(),
                "id_san_pred": enh_sess.predict(X_id).mean.round(4).tolist(),
                "id_mlp_pred": mlp_fn(X_id).mean.round(4).tolist(),
                "id_rar_pred": rar_fn(X_id_raw).mean.round(4).tolist(),
                "ood_log10_gbar": X_ood_raw[:, 0].round(4).tolist(),
                "ood_log10_gobs": y_ood.round(4).tolist(),
                "ood_san_pred": enh_sess.predict(X_ood).mean.round(4).tolist(),
                "ood_mlp_pred": mlp_fn(X_ood).mean.round(4).tolist(),
                "ood_rar_pred": rar_fn(X_ood_raw).mean.round(4).tolist(),
            }
            if "X_solar_system" in task:
                X_ss_s = scaler.transform(task["X_solar_system"])
                curve_dump["ss_log10_gbar"] = task["X_solar_system"][:, 0].round(4).tolist()
                curve_dump["ss_log10_gobs"] = task["y_solar_system"].round(4).tolist()
                curve_dump["ss_san_pred"] = enh_sess.predict(X_ss_s).mean.round(4).tolist()

        seed_runs.append({"seed": int(seed), "arms": arms, "curve": curve_dump})

    # Aggregate across seeds
    arm_names = list(seed_runs[0]["arms"].keys())
    summary: Dict[str, Any] = {}
    for arm in arm_names:
        al = [r["arms"][arm] for r in seed_runs]
        if arm == "Null_Permuted_Control":
            fd = [int(a["n_false_discoveries"]) for a in al]
            summary[arm] = {"per_seed": fd, "total_false_discoveries": int(sum(fd))}
            continue
        agg: Dict[str, Any] = {}
        for sec in ("id", "ood", "rbb"):
            if sec in al[0] and isinstance(al[0][sec], dict):
                agg[sec] = {}
                for k, v in al[0][sec].items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        vals = [float(a[sec][k]) for a in al if k in a.get(sec, {})]
                        agg[sec][k] = round(float(np.mean(vals)), 5)
                        agg[sec][f"{k}_std"] = round(float(np.std(vals)), 5)
        for k, v in al[0].items():
            if k in ("id", "ood", "rbb"):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                agg[k] = round(float(np.mean([float(a[k]) for a in al])), 5)
            else:
                agg[k] = v
        summary[arm] = agg

    return {
        "task_id": task["task_id"],
        "title": task["title"],
        "data_source": task["data_source"],
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "n_test_id": int(len(y_id)),
        "n_test_ood": int(len(y_ood)),
        "feature_names": fnames,
        "rare_label": task["rare_label"],
        "cat_threshold": cat_thr,
        "obs_noise_id": task.get("obs_noise_id"),
        "obs_noise_ood": task.get("obs_noise_ood"),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "metadata": task["metadata"],
        "summary": summary,
        "curve_seed0": seed_runs[0]["curve"],
    }


def _extract_physical_equation(sess: SANSession, scaler: GroupAwareScaler) -> str:
    """For purely linear rules, recover exact unstandardized physical slopes (e.g. +1.00*log M - 2.00*log r)."""
    if not sess.active_features or len(sess.weights_) == 0:
        return "constant"
    terms = []
    intercept = float(sess.bias_)
    all_linear = all(sp.kind == "linear" for sp in sess.active_features)
    if all_linear:
        for sp, w in zip(sess.active_features, sess.weights_):
            j = sp.indices[0]
            slope = float(w) / float(scaler.scale_[j])
            intercept -= slope * float(scaler.mean_[j])
            terms.append(f"{slope:+.3f}*{sess.feature_names[j]}")
        return f"y = {intercept:+.3f} " + " ".join(terms)
    # Mixed linear + nonlinear: show physical slope for linear terms & threshold location in physical units!
    for sp, w in zip(sess.active_features, sess.weights_):
        j = sp.indices[0]
        if sp.kind == "linear":
            slope = float(w) / float(scaler.scale_[j])
            terms.append(f"{slope:+.3f}*{sess.feature_names[j]}")
        elif sp.kind == "threshold":
            thr_phys = float(sp.params.get("threshold", 0.0)) * float(scaler.scale_[j]) + float(scaler.mean_[j])
            terms.append(f"{float(w):+.3f}*I({sess.feature_names[j]}>{thr_phys:.2f})")
        elif sp.kind == "square":
            terms.append(f"{float(w):+.3f}*z({sess.feature_names[j]})^2")
        else:
            names = ",".join(sess.feature_names[i] for i in sp.indices)
            terms.append(f"{float(w):+.3f}*{sp.kind}({names})")
    return " ".join(terms)


def main() -> None:
    t_all = time.perf_counter()
    print("=== Loading REAL SPARC 175-Galaxy Database ===", flush=True)
    df_sparc, df_gal = load_sparc_data()
    print(f"SPARC loaded: {len(df_gal)} total galaxies -> {df_sparc['galaxy'].nunique()} quality-cut galaxies, {len(df_sparc)} radial points!", flush=True)

    t1 = build_planets_kepler_dataset(seed=2026)
    t2 = build_planets_trajectory_dataset(seed=2026)
    t3 = build_sparc_galaxy_dataset(df_sparc, seed=2026)
    t4 = build_unified_planets_galaxies_dataset(t1, t3, seed=2026)

    results = []
    for task in (t1, t2, t3, t4):
        print(f"\n--- Running {task['task_id']}: {task['title']} (N_tr={len(task['y_train'])}, N_id={len(task['y_test_id'])}, N_ood={len(task['y_test_ood'])}) ---", flush=True)
        res = run_gravity_task(task, seeds=(42, 137, 2026))
        s = res["summary"]
        newt_id, newt_ood = s["Pure_Newton_Baryons"]["id"]["rmse"], s["Pure_Newton_Baryons"]["ood"]["rmse"]
        san_id, san_ood = s["SAN_Default_ASA"]["id"]["rmse"], s["SAN_Default_ASA"]["ood"]["rmse"]
        enh_id, enh_ood = s["SAN_Plus_SquareHinge"]["id"]["rmse"], s["SAN_Plus_SquareHinge"]["ood"]["rmse"]
        mlp_id, mlp_ood = s["f_BB_MLP"]["id"]["rmse"], s["f_BB_MLP"]["ood"]["rmse"]
        nfd = s["Null_Permuted_Control"]["total_false_discoveries"]
        rar_str = ""
        if "Published_MOND_RAR" in s:
            rar = s["Published_MOND_RAR"]
            rar_str = f" | MOND_RAR={rar['id']['rmse']:.4f} (OOD={rar['ood']['rmse']:.4f}, a0={rar['fitted_a0_ms2']:.2e})"
        print(f"  ID  RMSE (dex): Newton={newt_id:.4f} | SAN={san_id:.4f} | SAN+SqH={enh_id:.4f} | MLP={mlp_id:.4f}{rar_str}", flush=True)
        print(f"  OOD RMSE (dex): Newton={newt_ood:.4f} | SAN={san_ood:.4f} | SAN+SqH={enh_ood:.4f} | MLP={mlp_ood:.4f} | NullFD={nfd}", flush=True)
        print(f"  SAN Default eq: {s['SAN_Default_ASA']['physical_equation']}", flush=True)
        print(f"  SAN+SqHinge eq: {s['SAN_Plus_SquareHinge']['physical_equation']}", flush=True)
        if "rbb" in s["SAN_Plus_SquareHinge"]:
            print(f"  r_BB var% remaining: H0={s['H0_Additive_Ridge']['rbb']['rbb_var_frac_remaining']*100:.2f}% -> SAN+SqH={s['SAN_Plus_SquareHinge']['rbb']['rbb_var_frac_remaining']*100:.2f}%"
                  + (f" (MOND_RAR={s['Published_MOND_RAR']['rbb']['rbb_var_frac_remaining']*100:.2f}%)" if "Published_MOND_RAR" in s else ""), flush=True)
        results.append(res)

    out_path = OUT_DIR / "gravity_galaxies_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_wall_seconds": round(time.perf_counter() - t_all, 2),
            "seeds": [42, 137, 2026],
            "sparc_total_galaxies_after_cuts": int(df_sparc["galaxy"].nunique()),
            "sparc_total_points_after_cuts": int(len(df_sparc)),
            "tasks": results,
        }, f, indent=2)
    print(f"\nALL 4 GRAVITY & GALAXY TASKS COMPLETE in {time.perf_counter() - t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
