"""Domain 3: Astronomy (Real Public Observational Catalogs).

Two real public astrophysics datasets (strictly zero-leakage splits):

  - Task 3A (`astro_a_sdss_photoz`): Real SDSS DR17 SpecObj+PhotoObj (~4,500–6,000 galaxies/QSOs).
    * Raw inputs: [u, g, r, i, z_mag, psfMag_r, petroR50_r, extinction_r]
      (raw magnitudes ONLY — NOT precomputed colors! Shared scale on bands 0..5 tests whether
       SAN autonomously rediscovers astronomical colors (u-g, g-r, r-i, i-z) via `corr_diff`!)
    * Target: ln(1 + redshift) -> errors directly measure delta_z / (1 + z)!
    * OOD split: Magnitude-limit shift (train/val/test_id on bright r < q80; test_ood on faint r >= q80).
    * Catastrophic threshold: 0.15 (standard astrophysics catastrophic photo-z failure criterion!).

  - Task 3B (`astro_b_exoplanet_eqt`): Real NASA Exoplanet Archive (`pscomppars`, ~5,000 planets).
    * Strictly host-star-disjoint splits (zero shared host stars across train/val/test_id/test_ood,
      plus `val_groups = hostname` for host-disjoint val_screen/val_confirm!).
    * Raw inputs: [pl_orbper, pl_orbsmax, pl_rade, pl_bmasse, pl_orbeccen,
                   st_teff, st_rad, st_mass, st_met, st_logg]
    * Target: Equilibrium temperature T_eq / 1000 K (true physics ~ T_eff * sqrt(R_* / (2a))!).
    * OOD split: Hot host stars (st_teff >= q80, ultra-hot Jupiter regime!).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .harness import DomainTask

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "cross_domain_pilot"


def _sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def build_astronomy_tasks(seed: int = 2026) -> List[DomainTask]:
    rng = np.random.default_rng(seed + 303)
    tasks: List[DomainTask] = []

    # ------------------------------------------------------------------
    # Task 3A: Real SDSS DR17 Photometric Redshift from Raw Magnitudes
    # ------------------------------------------------------------------
    sdss_path = DATA_DIR / "sdss_dr17_specphoto.csv"
    df_s = pd.read_csv(sdss_path, comment="#")
    cols_s = ["u", "g", "r", "i", "z_mag", "psfMag_r", "petroR50_r", "extinction_r"]
    df_s = df_s.dropna(subset=cols_s + ["redshift"]).copy()
    # Filter obvious bad photometry values (-9999 etc.)
    for c in ["u", "g", "r", "i", "z_mag", "psfMag_r"]:
        df_s = df_s[(df_s[c] > 10.0) & (df_s[c] < 26.0)]
    df_s = df_s[(df_s["petroR50_r"] > 0.0) & (df_s["petroR50_r"] < 50.0)]
    df_s = df_s[(df_s["redshift"] > 0.001) & (df_s["redshift"] < 4.0)]
    df_s = df_s.reset_index(drop=True)

    # Shuffle before splitting so no SQL ordering leaks
    perm_s = rng.permutation(len(df_s))
    df_s = df_s.iloc[perm_s].reset_index(drop=True)
    if len(df_s) > 5000:
        df_s = df_s.iloc[:5000].reset_index(drop=True)

    # OOD split: faintest 20% in r-band magnitude
    r_cut = float(np.quantile(df_s["r"].values, 0.80))
    ood_mask_s = df_s["r"].values >= r_cut
    df_s_id = df_s.loc[~ood_mask_s].reset_index(drop=True)
    df_s_ood = df_s.loc[ood_mask_s].reset_index(drop=True)

    X_s_id_all = df_s_id[cols_s].to_numpy(dtype=np.float64)
    y_s_id_all = np.log1p(df_s_id["redshift"].to_numpy(dtype=np.float64))
    X_s_ood = df_s_ood[cols_s].to_numpy(dtype=np.float64)
    y_s_ood = np.log1p(df_s_ood["redshift"].to_numpy(dtype=np.float64))

    n_id = len(X_s_id_all)
    n_tr = int(0.50 * n_id)
    n_va = int(0.25 * n_id)
    Xs_tr, ys_tr = X_s_id_all[:n_tr], y_s_id_all[:n_tr]
    Xs_va, ys_va = X_s_id_all[n_tr : n_tr + n_va], y_s_id_all[n_tr : n_tr + n_va]
    Xs_te, ys_te = X_s_id_all[n_tr + n_va :], y_s_id_all[n_tr + n_va :]

    # Rare stratum: top 15% highest-redshift objects on test_id
    rare_s = ys_te >= np.quantile(ys_te, 0.85)
    # Standard astronomy catastrophic photo-z threshold: |dz|/(1+z) > 0.15
    cat_thr_s = 0.15

    def _sdss_sym_probe(pred_raw_fn, X_raw: np.ndarray) -> Dict[str, float]:
        # Diagnostic probe: shift all 6 magnitudes (u,g,r,i,z,psfMag_r) by +0.5 mag (preserves colors!)
        X_shift = np.array(X_raw, dtype=np.float64, copy=True)
        X_shift[:, :6] += 0.5
        p1 = pred_raw_fn(X_raw)
        p2 = pred_raw_fn(X_shift)
        return {
            "mag_zeropoint_shift_0p5_mae": round(float(np.mean(np.abs(p1 - p2))), 5),
        }

    tasks.append(DomainTask(
        domain="astronomy",
        task_id="astro_a_sdss_photoz",
        title="SDSS DR17 Photo-z from Raw (u,g,r,i,z) Magnitudes",
        task_type="regression",
        data_source="real_public",
        feature_names=cols_s,
        X_train=Xs_tr, y_train=ys_tr, X_val=Xs_va, y_val=ys_va,
        X_test_id=Xs_te, y_test_id=ys_te, X_test_ood=X_s_ood, y_test_ood=y_s_ood,
        rare_mask_id=rare_s, rare_label="high_redshift_top15pct",
        cat_threshold=cat_thr_s,
        symmetry_probe=_sdss_sym_probe,
        symmetry_transform=None,  # Brightness carries weak Malmquist info, so diagnostic only
        shared_scale_groups=[[0, 1, 2, 3, 4, 5]],  # preserve exact u-g, g-r, r-i, i-z colors!
        feature_units=["mag", "mag", "mag", "mag", "mag", "mag", "arcsec", "ext_mag"],
        metadata={
            "source": "SDSS DR17 SkyServer SpecObj+PhotoObj",
            "sha256_prefix16": _sha256_prefix(sdss_path),
            "r_ood_cutoff_mag": round(r_cut, 3),
            "n_qso_total": int((df_s["class"] == "QSO").sum()),
            "n_galaxy_total": int((df_s["class"] == "GALAXY").sum()),
        },
    ))

    # ------------------------------------------------------------------
    # Task 3B: Real NASA Exoplanet Archive — Equilibrium Temperature T_eq
    # ------------------------------------------------------------------
    exo_path = DATA_DIR / "nasa_exoplanets.csv"
    df_e = pd.read_csv(exo_path)
    cols_e = [
        "pl_orbper", "pl_orbsmax", "pl_rade", "pl_bmasse",
        "pl_orbeccen", "st_teff", "st_rad", "st_mass", "st_met", "st_logg",
    ]
    df_e = df_e.dropna(subset=["hostname", "pl_eqt", "pl_orbsmax", "pl_orbper", "st_teff", "st_rad", "st_mass"]).copy()
    # Clean physical bounds & impute sparse eccentricity/metallicity with median strictly later?
    # Better: keep complete rows for clean zero-imputation provenance!
    df_e = df_e.dropna(subset=cols_e + ["pl_eqt"]).copy()
    df_e = df_e[(df_e["pl_eqt"] > 50.0) & (df_e["pl_eqt"] < 4500.0) & (df_e["pl_orbsmax"] > 1e-4) & (df_e["pl_orbper"] > 0.05)]
    df_e = df_e.reset_index(drop=True)

    # Host-star-disjoint split!
    host_teff = df_e.groupby("hostname")["st_teff"].mean()
    teff_cut = float(np.quantile(host_teff.values, 0.80))
    ood_hosts = set(host_teff[host_teff >= teff_cut].index.tolist())
    id_hosts = np.array(sorted(set(host_teff.index.tolist()) - ood_hosts))
    rng.shuffle(id_hosts)

    n_h = len(id_hosts)
    h_tr = set(id_hosts[: int(0.50 * n_h)].tolist())
    h_va = set(id_hosts[int(0.50 * n_h) : int(0.75 * n_h)].tolist())
    h_te = set(id_hosts[int(0.75 * n_h) :].tolist())

    def _exo_xy(sub_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        X_raw = sub_df[cols_e].to_numpy(dtype=np.float64)
        # Keep raw linear physical units (NOT pre-log-transformed!) to honestly test SAN on
        # real astrophysical power-law scaling T_eq ~ T_eff * sqrt(R_* / 2a)!
        y_raw = sub_df["pl_eqt"].to_numpy(dtype=np.float64) / 1000.0  # in 1000 K units
        return X_raw, y_raw

    df_e_tr = df_e[df_e["hostname"].isin(h_tr)].reset_index(drop=True)
    df_e_va = df_e[df_e["hostname"].isin(h_va)].reset_index(drop=True)
    df_e_te = df_e[df_e["hostname"].isin(h_te)].reset_index(drop=True)
    df_e_ood = df_e[df_e["hostname"].isin(ood_hosts)].reset_index(drop=True)

    Xe_tr, ye_tr = _exo_xy(df_e_tr)
    Xe_va, ye_va = _exo_xy(df_e_va)
    Xe_te, ye_te = _exo_xy(df_e_te)
    Xe_ood, ye_ood = _exo_xy(df_e_ood)

    rare_e = ye_te >= np.quantile(ye_te, 0.85)  # Ultra-hot planets
    cat_thr_e = 0.35  # 350 K catastrophic temperature error

    def _exo_sym_probe(pred_raw_fn, X_raw: np.ndarray) -> Dict[str, float]:
        # Scale-invariance check of T_eq ~ T_eff * sqrt(R_* / 2a): doubling BOTH R_* and a leaves T_eq invariant!
        X_sc = np.array(X_raw, dtype=np.float64, copy=True)
        X_sc[:, 1] *= 2.0  # pl_orbsmax * 2
        X_sc[:, 6] *= 2.0  # st_rad * 2
        p1 = pred_raw_fn(X_raw)
        p2 = pred_raw_fn(X_sc)
        return {
            "radiative_scale_invar_2x_mae": round(float(np.mean(np.abs(p1 - p2))), 5),
        }

    tasks.append(DomainTask(
        domain="astronomy",
        task_id="astro_b_exoplanet_eqt",
        title="NASA Exoplanet Archive T_eq (Host-Disjoint)",
        task_type="regression",
        data_source="real_public",
        feature_names=cols_e,
        X_train=Xe_tr, y_train=ye_tr, X_val=Xe_va, y_val=ye_va,
        X_test_id=Xe_te, y_test_id=ye_te, X_test_ood=Xe_ood, y_test_ood=ye_ood,
        val_groups=df_e_va["hostname"].to_numpy(),
        rare_mask_id=rare_e, rare_label="ultra_hot_planets_top15pct",
        cat_threshold=cat_thr_e,
        symmetry_probe=_exo_sym_probe,
        symmetry_transform=None,
        feature_units=["day", "AU", "R_earth", "M_earth", "ecc", "K", "R_sun", "M_sun", "dex_FeH", "logg"],
        metadata={
            "source": "NASA Exoplanet Archive pscomppars (complete rows, host-star-disjoint)",
            "sha256_prefix16": _sha256_prefix(exo_path),
            "st_teff_ood_cutoff_K": round(teff_cut, 1),
            "n_hosts_train": len(h_tr),
            "n_hosts_val": len(h_va),
            "n_hosts_test_id": len(h_te),
            "n_hosts_test_ood": len(ood_hosts),
        },
    ))

    return tasks
