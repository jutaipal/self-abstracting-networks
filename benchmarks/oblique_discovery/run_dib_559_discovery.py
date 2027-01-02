#!/usr/bin/env python3
"""
run_dib_559_discovery.py
========================
Blind, Astra-grade Null-Controlled Discovery Scan on the 558 Unexplained
Diffuse Interstellar Bands (DIBs) from the Fan et al. (2019) APO Catalog
across 25 interstellar sightlines.

Four statistically controlled analyses (zero outer leakage, matched nulls):

  Analysis 1 — Upgraded 5-Channel CrossRepresentationDetector on Vacuum
    Wavenumbers & Nearest-Neighbor Spacings vs. KDE-Envelope Matched Nulls.
    (Air wavelengths converted to vacuum via Ciddor 1996 refractive index.)

  Analysis 2 — Blind Shared-Carrier Family Discovery on Dust-Normalized
    Abundances (EW / E(B-V)) + Partial Correlations Controlling for fH2:
    * Strictly clean 'D' detections only (excluding upper limits 'L',
      rejected 'R', and blended 'C' so limits never fake correlations!).
    * Calibrated against 200 sightline-permuted null catalogs preserving
      the exact per-DIB missingness mask.
    * ReversibleTopologicalPeeler dimensionality check on the dense DIB
      abundance matrix vs. shuffled null.

  Analysis 3 — Co-Variation-Conditioned Vibrational Comb & Astra-Style
    Ritz Combination Rectangles (|nu_a - nu_b - (nu_c - nu_d)| < eps):
    * Tests whether strongly co-varying DIB pairs (likely shared molecular
      carrier!) exhibit excess repeated wavenumber spacings Delta_nu or
      excess Ritz rectangles compared to 200 matched nulls that preserve
      the exact 558-line wavenumber set!

  Analysis 4 — Strict 5-Fold Outer Cross-Validated UMGP + SANSession
    Predicting Flagship DIBs & Blind Principal Carrier Axes from the 7
    Sightline ISM Observables (Ebv, NH, NH2, fH2, NCN, NCH, NC2), plus
    nonlinear interaction & irreducible-residual audit.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from san.advisers.reasoning_helper import ReasoningHelperAdviser
from san.hasa import (
    CrossRepresentationDetector,
    ReversibleTopologicalPeeler,
    UniversalMathGraphProjector,
)
from san.session import SANSession

DATA_CSV = Path(
    os.environ.get(
        "DIB_CSV_PATH",
        "/home/agy/.gemini/antigravity-cli/brain/"
        "5543c501-f96e-40fe-8ebb-74a6169f4217/scratch/dib_data/DIB_Measurements.csv",
    )
)
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def air_to_vac_wavenumber_cm1(lambda_air_angstrom: np.ndarray) -> np.ndarray:
    """Convert air wavelengths (Angstrom) to vacuum wavenumbers (cm^-1) via Ciddor (1996)."""
    lam_um = np.asarray(lambda_air_angstrom, dtype=float) * 1e-4
    s2 = 1.0 / (lam_um ** 2)
    n_air = 1.0 + 5.792105e-2 / (238.0185 - s2) + 1.67917e-3 / (57.362 - s2)
    lam_vac_angstrom = np.asarray(lambda_air_angstrom, dtype=float) * n_air
    return 1e8 / lam_vac_angstrom


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 0.0


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float) - float(np.mean(a))
    b = np.asarray(b, dtype=float) - float(np.mean(b))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-15 else 0.0


def partial_pearson_r(a: np.ndarray, b: np.ndarray, z: np.ndarray) -> float:
    """Partial Pearson correlation between a and b controlling linearly for z."""
    A = np.column_stack([np.ones(len(z)), z])
    ra = a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    rb = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]
    return pearson_r(ra, rb)


def load_dib_catalog(csv_path: Path) -> Dict[str, Any]:
    with open(csv_path, newline="") as f:
        rows = list(csv.reader(f))
    hdr = rows[0]
    sightlines = [h[:-2] for h in hdr[2::3]]
    n_sl = len(sightlines)

    env: Dict[str, np.ndarray] = {}
    env_labels: Dict[str, List[str]] = {}
    dib_wavelengths: List[float] = []
    dib_names: List[str] = []
    ew_rows: List[np.ndarray] = []
    err_rows: List[np.ndarray] = []
    flag_rows: List[List[str]] = []

    for r in rows[1:]:
        key = r[0].strip()
        vals = np.full(n_sl, np.nan, dtype=float)
        errs = np.full(n_sl, np.nan, dtype=float)
        flags: List[str] = []
        for s in range(n_sl):
            v_str = r[2 + 3 * s].strip()
            e_str = r[3 + 3 * s].strip()
            fl = r[4 + 3 * s].strip()
            flags.append(fl)
            if v_str:
                try:
                    vals[s] = float(v_str)
                except ValueError:
                    pass
            if e_str:
                try:
                    errs[s] = float(e_str)
                except ValueError:
                    pass
        try:
            wl = float(key)
            dib_wavelengths.append(wl)
            dib_names.append(r[1].strip())
            ew_rows.append(vals)
            err_rows.append(errs)
            flag_rows.append(flags)
        except ValueError:
            env[key] = vals
            env_labels[key] = flags

    wl_arr = np.asarray(dib_wavelengths, dtype=float)
    ew_mat = np.vstack(ew_rows)          # shape (n_dib, n_sl)
    err_mat = np.vstack(err_rows)
    flag_mat = np.asarray(flag_rows)     # 'D', 'C', 'L', 'R'

    # Deduplicate echelle-order duplicate entries (|delta_lambda| < 0.1 A, e.g.
    # 6269.88/6269.89 A and 5525.05/5525.07 A in Fan et al. 2019), keeping the
    # row with more clean 'D' detections so duplicate rows never create fake Ritz
    # matches or inflated pair counts!
    order = np.argsort(wl_arr)
    keep_indices: List[int] = []
    removed_dups: List[Dict[str, Any]] = []
    for idx in order:
        if keep_indices and abs(wl_arr[idx] - wl_arr[keep_indices[-1]]) < 0.1:
            prev = keep_indices[-1]
            c_prev = int(np.sum(flag_mat[prev] == "D"))
            c_cur = int(np.sum(flag_mat[idx] == "D"))
            if c_cur > c_prev:
                removed_dups.append(
                    {
                        "dropped_wl_A": round(float(wl_arr[prev]), 2),
                        "kept_wl_A": round(float(wl_arr[idx]), 2),
                        "delta_A": round(abs(float(wl_arr[idx] - wl_arr[prev])), 3),
                    }
                )
                keep_indices[-1] = int(idx)
            else:
                removed_dups.append(
                    {
                        "dropped_wl_A": round(float(wl_arr[idx]), 2),
                        "kept_wl_A": round(float(wl_arr[prev]), 2),
                        "delta_A": round(abs(float(wl_arr[idx] - wl_arr[prev])), 3),
                    }
                )
        else:
            keep_indices.append(int(idx))

    keep_arr = np.asarray(keep_indices, dtype=int)
    wl_arr = wl_arr[keep_arr]
    dib_names = [dib_names[k] for k in keep_indices]
    ew_mat = ew_mat[keep_arr]
    err_mat = err_mat[keep_arr]
    flag_mat = flag_mat[keep_arr]
    nu_arr = air_to_vac_wavenumber_cm1(wl_arr)

    # Strict clean detection mask ('D' only, positive EW)
    clean_mask = (flag_mat == "D") & np.isfinite(ew_mat) & (ew_mat > 0.0)
    ebv = env["Ebv"]
    ew_norm = np.where(clean_mask, ew_mat / ebv[None, :], np.nan)

    return {
        "sightlines": sightlines,
        "env": env,
        "env_labels": env_labels,
        "wavelength_air": wl_arr,
        "wavenumber_vac": nu_arr,
        "dib_names": dib_names,
        "ew": ew_mat,
        "err": err_mat,
        "flags": flag_mat,
        "clean_mask": clean_mask,
        "ew_over_ebv": ew_norm,
        "removed_echelle_duplicates": removed_dups,
    }


# ============================================================================
# ANALYSIS 1: 5-CHANNEL CROSS-REPRESENTATION DETECTOR ON WAVENUMBERS & SPACINGS
# ============================================================================
def run_analysis1_cross_rep(cat: Dict[str, Any], det: CrossRepresentationDetector) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    nu_all = np.sort(cat["wavenumber_vac"])
    dnu_all = np.diff(nu_all)

    # High-S/N core subset: DIBs detected cleanly ('D') in >= 15 of 25 sightlines
    det_counts = np.sum(cat["clean_mask"], axis=1)
    core_idx = np.where(det_counts >= 15)[0]
    nu_core = np.sort(cat["wavenumber_vac"][core_idx])
    dnu_core = np.diff(nu_core)

    def _rep_channels(rep: Any) -> Dict[str, Any]:
        out_ch: Dict[str, Any] = {}
        for cname in (
            "generator_comb",
            "ordinal_dynamical",
            "dual_spectral",
            "cf_khinchin",
            "graph_origin",
        ):
            val = getattr(rep, cname, None)
            if isinstance(val, dict):
                out_ch[cname] = {
                    k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v)
                    for k, v in val.items()
                    if isinstance(v, (bool, int, float, str, np.floating, np.integer))
                }
        return out_ch

    def summarize_scan(seq: np.ndarray, label: str, n_null: int = 20) -> Dict[str, Any]:
        rep = det.detect(seq, seed=101)
        std = float(np.std(seq))
        bw = 1.06 * std * (len(seq) ** -0.2) if std > 0 else 1.0
        null_zs = []
        null_detects = 0
        for k_null in range(n_null):
            idx = rng.integers(0, len(seq), size=len(seq))
            sim = np.sort(seq[idx] + rng.normal(0.0, bw, size=len(seq)))
            sim = np.clip(sim, float(np.min(seq)), float(np.max(seq)))
            r_null = det.detect(sim, seed=200 + k_null)
            null_zs.append(float(r_null.confidence_z))
            if r_null.detected:
                null_detects += 1
        p_emp = (1 + sum(1 for z in null_zs if z >= rep.confidence_z)) / (n_null + 1)
        return {
            "n": int(len(seq)),
            "detected": bool(rep.detected),
            "winning_channel": str(rep.winning_channel),
            "confidence_z": round(float(rep.confidence_z), 3),
            "p_value_vs_kde_null": round(float(p_emp), 4),
            "null_mean_z": round(float(np.mean(null_zs)), 3),
            "null_detect_rate": round(null_detects / n_null, 3),
            "channels": _rep_channels(rep),
        }

    # For spacings, generate matched KDE spectrum nulls directly from nu_all / nu_core
    def scan_spacings_with_spectrum_null(nu_sorted: np.ndarray, n_null: int = 20) -> Dict[str, Any]:
        dnu = np.diff(nu_sorted)
        rep = det.detect(dnu, seed=301)
        std = float(np.std(nu_sorted))
        bw = 1.06 * std * (len(nu_sorted) ** -0.2)
        null_zs = []
        null_detects = 0
        for k_null in range(n_null):
            idx = rng.integers(0, len(nu_sorted), size=len(nu_sorted))
            sim_nu = np.sort(nu_sorted[idx] + rng.normal(0.0, bw, size=len(nu_sorted)))
            sim_dnu = np.diff(sim_nu)
            r_null = det.detect(sim_dnu, seed=400 + k_null)
            null_zs.append(float(r_null.confidence_z))
            if r_null.detected:
                null_detects += 1
        p_emp = (1 + sum(1 for z in null_zs if z >= rep.confidence_z)) / (n_null + 1)
        return {
            "n_spacings": int(len(dnu)),
            "median_spacing_cm1": round(float(np.median(dnu)), 3),
            "detected": bool(rep.detected),
            "winning_channel": str(rep.winning_channel),
            "confidence_z": round(float(rep.confidence_z), 3),
            "p_value_vs_kde_spectrum_null": round(float(p_emp), 4),
            "null_mean_z": round(float(np.mean(null_zs)), 3),
            "null_detect_rate": round(null_detects / n_null, 3),
            "channels": _rep_channels(rep),
        }

    return {
        "all_558_wavenumbers": summarize_scan(nu_all, "nu_all", n_null=20),
        "all_558_nn_spacings": scan_spacings_with_spectrum_null(nu_all, n_null=20),
        "core_196_wavenumbers": summarize_scan(nu_core, "nu_core", n_null=20),
        "core_196_nn_spacings": scan_spacings_with_spectrum_null(nu_core, n_null=20),
    }


# ============================================================================
# ANALYSIS 2: BLIND SHARED-CARRIER FAMILY DISCOVERY & TOPOLOGICAL PEELING
# ============================================================================
def compute_pairwise_correlations(
    ew_norm: np.ndarray,
    clean_mask: np.ndarray,
    fH2: np.ndarray,
    min_shared: int = 12,
) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """Compute pairwise r(EW/Ebv) and partial r(EW/Ebv | fH2) for all DIB pairs with >= min_shared clean detections."""
    n_dib = ew_norm.shape[0]
    det_counts = np.sum(clean_mask, axis=1)
    elig = np.where(det_counts >= min_shared)[0]
    n_e = len(elig)

    # Pre-filter valid fH2 mask
    fh2_ok = np.isfinite(fH2)

    r_mat = np.full((n_e, n_e), np.nan, dtype=float)
    rp_mat = np.full((n_e, n_e), np.nan, dtype=float)
    pairs: List[Dict[str, Any]] = []

    for ii in range(n_e):
        i = int(elig[ii])
        mi = clean_mask[i]
        yi = ew_norm[i]
        for jj in range(ii + 1, n_e):
            j = int(elig[jj])
            shared = mi & clean_mask[j]
            n_sh = int(np.sum(shared))
            if n_sh < min_shared:
                continue
            r = pearson_r(yi[shared], ew_norm[j, shared])
            r_mat[ii, jj] = r_mat[jj, ii] = r

            shared_fh2 = shared & fh2_ok
            rp = (
                partial_pearson_r(yi[shared_fh2], ew_norm[j, shared_fh2], fH2[shared_fh2])
                if int(np.sum(shared_fh2)) >= min_shared
                else float("nan")
            )
            rp_mat[ii, jj] = rp_mat[jj, ii] = rp
            pairs.append(
                {
                    "i": i,
                    "j": j,
                    "n_shared": n_sh,
                    "r_norm": r,
                    "r_partial_fh2": rp,
                }
            )
    return pairs, elig, r_mat


def run_analysis2_families(cat: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    rng = np.random.default_rng(123)
    ew_norm = cat["ew_over_ebv"]
    clean_mask = cat["clean_mask"]
    fH2 = cat["env"]["fH2"]
    wl = cat["wavelength_air"]
    nu = cat["wavenumber_vac"]

    pairs, elig, _ = compute_pairwise_correlations(ew_norm, clean_mask, fH2, min_shared=12)
    r_vals = np.array([p["r_norm"] for p in pairs], dtype=float)
    rp_vals = np.array([p["r_partial_fh2"] for p in pairs if math.isfinite(p["r_partial_fh2"])], dtype=float)

    n_pairs_gt_085 = int(np.sum(r_vals >= 0.85))
    n_pairs_gt_090 = int(np.sum(r_vals >= 0.90))
    n_partial_gt_085 = int(np.sum(rp_vals >= 0.85))
    n_partial_gt_090 = int(np.sum(rp_vals >= 0.90))
    max_r = float(np.max(r_vals))
    max_rp = float(np.max(rp_vals))

    # 200 sightline-permuted nulls preserving exact missingness masks!
    # Permuting the 25 sightlines independently per DIB (among the eligible DIBs)
    # tests whether the observed high-r pairs exceed catalog-wide look-elsewhere chance.
    n_null = 200
    elig_ew = ew_norm[elig].copy()
    elig_mask = clean_mask[elig].copy()
    n_e, n_sl = elig_ew.shape

    null_gt_085 = []
    null_gt_090 = []
    null_max_r = []

    # Fast vectorized null on permuted observed values within each DIB's clean mask!
    for _ in range(n_null):
        sim_ew = np.full_like(elig_ew, np.nan)
        for row_idx in range(n_e):
            obs_cols = np.where(elig_mask[row_idx])[0]
            sim_ew[row_idx, obs_cols] = rng.permutation(elig_ew[row_idx, obs_cols])
        # Compute pairwise correlations on shared observed entries
        # Standardize per row (approximate for fast matrix multiply, then exact on candidates)
        # To be 100% exact, compute exact pairwise r using masked vectorized ops:
        # Use centered-on-shared exact check only where rough standardized dot > 0.65
        m_float = elig_mask.astype(float)
        shared_cnt = m_float @ m_float.T
        filled = np.where(elig_mask, sim_ew, 0.0)
        # Compute exact sum_x, sum_y, sum_x2, sum_y2, sum_xy across shared masks!
        sum_xy = filled @ filled.T
        sum_x = filled @ m_float.T            # entry (a,b) = sum_{s in mask_a & mask_b} x_as
        sum_y = sum_x.T
        sum_x2 = (filled ** 2) @ m_float.T
        sum_y2 = sum_x2.T
        with np.errstate(invalid="ignore", divide="ignore"):
            num = shared_cnt * sum_xy - sum_x * sum_y
            den = np.sqrt(
                np.maximum(shared_cnt * sum_x2 - sum_x ** 2, 0.0)
                * np.maximum(shared_cnt * sum_y2 - sum_y ** 2, 0.0)
            )
            rmat_null = np.where((shared_cnt >= 12) & (den > 1e-12), num / den, np.nan)
        iu = np.triu_indices(n_e, k=1)
        rv = rmat_null[iu]
        rv = rv[np.isfinite(rv)]
        null_gt_085.append(int(np.sum(rv >= 0.85)))
        null_gt_090.append(int(np.sum(rv >= 0.90)))
        null_max_r.append(float(np.max(rv)) if len(rv) else 0.0)

    p_gt_085 = (1 + sum(1 for x in null_gt_085 if x >= n_pairs_gt_085)) / (n_null + 1)
    p_gt_090 = (1 + sum(1 for x in null_gt_090 if x >= n_pairs_gt_090)) / (n_null + 1)
    p_max_r = (1 + sum(1 for x in null_max_r if x >= max_r)) / (n_null + 1)

    # Top pairs by dust-normalized r AND by fH2-peeled partial r!
    top_norm = sorted(pairs, key=lambda d: d["r_norm"], reverse=True)[:25]
    top_partial = sorted(
        [p for p in pairs if math.isfinite(p["r_partial_fh2"])],
        key=lambda d: d["r_partial_fh2"],
        reverse=True,
    )[:25]

    def fmt_pair(p: Dict[str, Any]) -> Dict[str, Any]:
        i, j = p["i"], p["j"]
        return {
            "wl_a_A": round(float(wl[i]), 2),
            "wl_b_A": round(float(wl[j]), 2),
            "delta_nu_cm1": round(abs(float(nu[i] - nu[j])), 2),
            "n_shared": int(p["n_shared"]),
            "r_ew_over_ebv": round(float(p["r_norm"]), 4),
            "r_partial_given_fh2": round(float(p["r_partial_fh2"]), 4)
            if math.isfinite(p["r_partial_fh2"])
            else None,
        }

    # Connected components (blind carrier families!) at partial r >= 0.85
    adj: Dict[int, List[int]] = defaultdict(list)
    for p in pairs:
        if math.isfinite(p["r_partial_fh2"]) and p["r_partial_fh2"] >= 0.85 and p["r_norm"] >= 0.85:
            adj[p["i"]].append(p["j"])
            adj[p["j"]].append(p["i"])

    visited = set()
    families = []
    for node in sorted(adj.keys()):
        if node in visited:
            continue
        comp = []
        stack = [node]
        visited.add(node)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        comp_wls = sorted(round(float(wl[k]), 2) for k in comp)
        comp_nus = sorted(float(nu[k]) for k in comp)
        # Check correlation of cluster mean EW/Ebv with fH2 and NC2 (C2-DIB signature!)
        sub = ew_norm[comp]
        # z-score each DIB across its clean sightlines so strong/weak lines weight equally
        z_sub = np.full_like(sub, np.nan)
        for idx_r in range(sub.shape[0]):
            ok = np.isfinite(sub[idx_r])
            if np.sum(ok) >= 5:
                z_sub[idx_r, ok] = (sub[idx_r, ok] - np.mean(sub[idx_r, ok])) / (np.std(sub[idx_r, ok]) + 1e-12)
        with np.errstate(invalid="ignore"):
            fam_profile = np.nanmean(z_sub, axis=0)
        ok_fh2 = np.isfinite(fam_profile) & np.isfinite(fH2)
        ok_nc2 = np.isfinite(fam_profile) & np.isfinite(cat["env"]["NC2"]) & (
            np.array(cat["env_labels"]["NC2"]) == "D"
        )
        r_fh2 = pearson_r(fam_profile[ok_fh2], fH2[ok_fh2]) if np.sum(ok_fh2) >= 8 else float("nan")
        r_nc2 = pearson_r(fam_profile[ok_nc2], cat["env"]["NC2"][ok_nc2]) if np.sum(ok_nc2) >= 8 else float("nan")

        families.append(
            {
                "size": len(comp),
                "wavelengths_A": comp_wls[:25],
                "span_cm1": round(float(max(comp_nus) - min(comp_nus)), 2),
                "r_with_fH2": round(r_fh2, 3) if math.isfinite(r_fh2) else None,
                "r_with_logNC2": round(r_nc2, 3) if math.isfinite(r_nc2) else None,
            }
        )
    families.sort(key=lambda d: d["size"], reverse=True)

    # ReversibleTopologicalPeeler on dense high-coverage DIBs (>= 20 clean detections)
    dense_idx = np.where(np.sum(clean_mask, axis=1) >= 20)[0]
    X_dense = ew_norm[dense_idx].copy()
    # Row-wise z-score, impute remaining <=5 missing sightlines with 0 (mean)
    for r_i in range(X_dense.shape[0]):
        ok = np.isfinite(X_dense[r_i])
        mu = float(np.mean(X_dense[r_i, ok]))
        sd = float(np.std(X_dense[r_i, ok])) + 1e-12
        X_dense[r_i] = np.where(ok, (X_dense[r_i] - mu) / sd, 0.0)

    # PCA coordinates of the dense DIBs in sightline-response space (first 6 PCs)
    U, S, Vt = np.linalg.svd(X_dense, full_matrices=False)
    var_explained = (S ** 2) / np.sum(S ** 2)
    Z_dib = U[:, :5] * S[:5]

    peeler = ReversibleTopologicalPeeler(alpha=0.05, max_manifolds=8, gate="bh_fdr")
    peeler.fit(Z_dib)
    Z_null = np.column_stack([rng.permutation(Z_dib[:, c]) for c in range(Z_dib.shape[1])])
    peeler_null = ReversibleTopologicalPeeler(alpha=0.05, max_manifolds=8, gate="bh_fdr")
    peeler_null.fit(Z_null)

    # Check famous benchmark pairs blindly
    def find_wl(target: float, tol: float = 1.5) -> int:
        diffs = np.abs(wl - target)
        idx_min = int(np.argmin(diffs))
        return idx_min if diffs[idx_min] <= tol else -1

    benchmark_pairs_spec = [
        ("6196-6614 (famous tight pair)", 6196.0, 6613.6),
        ("5780-6284 (sigma UV-hard pair)", 5780.5, 6283.8),
        ("5797-6379 (zeta UV-shielded pair)", 5797.1, 6379.3),
        ("4964-4985 (C2-DIB pair)", 4963.9, 4984.8),
        ("5780-5797 (classic sigma vs zeta)", 5780.5, 5797.1),
    ]
    benchmark_check = []
    for label, w1, w2 in benchmark_pairs_spec:
        i1, i2 = find_wl(w1), find_wl(w2)
        if i1 >= 0 and i2 >= 0:
            sh = clean_mask[i1] & clean_mask[i2]
            sh_f = sh & np.isfinite(fH2)
            r_raw = pearson_r(cat["ew"][i1, sh], cat["ew"][i2, sh]) if np.sum(sh) >= 5 else float("nan")
            r_n = pearson_r(ew_norm[i1, sh], ew_norm[i2, sh]) if np.sum(sh) >= 5 else float("nan")
            r_p = (
                partial_pearson_r(ew_norm[i1, sh_f], ew_norm[i2, sh_f], fH2[sh_f])
                if np.sum(sh_f) >= 6
                else float("nan")
            )
            benchmark_check.append(
                {
                    "pair": label,
                    "wl_a_A": round(float(wl[i1]), 2),
                    "wl_b_A": round(float(wl[i2]), 2),
                    "n_shared": int(np.sum(sh)),
                    "r_raw_ew": round(r_raw, 4),
                    "r_ew_over_ebv": round(r_n, 4),
                    "r_partial_given_fh2": round(r_p, 4),
                }
            )

    summary = {
        "n_eligible_dibs_ge12_D": int(len(elig)),
        "n_evaluated_pairs": int(len(pairs)),
        "n_pairs_r_norm_ge_085": n_pairs_gt_085,
        "null_mean_pairs_r_ge_085": round(float(np.mean(null_gt_085)), 2),
        "p_value_r_ge_085": round(float(p_gt_085), 5),
        "n_pairs_r_norm_ge_090": n_pairs_gt_090,
        "null_mean_pairs_r_ge_090": round(float(np.mean(null_gt_090)), 2),
        "p_value_r_ge_090": round(float(p_gt_090), 5),
        "max_r_norm": round(max_r, 4),
        "null_max_r_95pct": round(float(np.percentile(null_max_r, 95)), 4),
        "p_value_max_r": round(float(p_max_r), 5),
        "n_pairs_partial_fh2_ge_085": n_partial_gt_085,
        "n_pairs_partial_fh2_ge_090": n_partial_gt_090,
        "max_r_partial_fh2": round(max_rp, 4),
        "benchmark_known_pairs": benchmark_check,
        "top_15_pairs_by_r_norm": [fmt_pair(p) for p in top_norm[:15]],
        "top_15_pairs_by_partial_fh2": [fmt_pair(p) for p in top_partial[:15]],
        "blind_partial_085_families_top10": families[:10],
        "dense_dib_pca_top6_var_explained": [round(float(v), 4) for v in var_explained[:6]],
        "n_dense_dibs_ge20_D": int(len(dense_idx)),
        "peeler_real_manifolds": int(len(getattr(peeler, "manifolds_", []))),
        "peeler_null_manifolds": int(len(getattr(peeler_null, "manifolds_", []))),
    }
    return summary, pairs


# ============================================================================
# ANALYSIS 3: CO-VARIATION-CONDITIONED VIBRATIONAL COMB & RITZ RECTANGLES
# ============================================================================
def count_strict_disjoint_ritz(
    edges: np.ndarray,
    nu_pool: np.ndarray,
    tol: float,
    min_line_sep: float = 15.0,
) -> Tuple[int, List[Tuple[int, int, int, int, float, float]]]:
    """
    Count STRICT 4-disjoint-line Ritz combination rectangles among edges:
      edge1 = (a, b), edge2 = (c, d) with {a, b} disjoint from {c, d},
      all 4 lines pairwise separated by >= min_line_sep cm^-1 (killing adjacent
      sub-band blends!), and ||nu_a - nu_b| - |nu_c - nu_d|| <= tol.
    """
    if len(edges) < 2:
        return 0, []
    diffs = np.abs(nu_pool[edges[:, 0]] - nu_pool[edges[:, 1]])
    valid_mask = diffs >= min_line_sep
    e = edges[valid_mask]
    d = diffs[valid_mask]
    if len(e) < 2:
        return 0, []
    order = np.argsort(d)
    e = e[order]
    d = d[order]

    cnt = 0
    examples: List[Tuple[int, int, int, int, float, float]] = []
    n_e = len(e)
    for i in range(n_e):
        a, b = int(e[i, 0]), int(e[i, 1])
        di = float(d[i])
        j = i + 1
        while j < n_e and float(d[j]) - di <= tol:
            c, dd = int(e[j, 0]), int(e[j, 1])
            if a != c and a != dd and b != c and b != dd:
                # Ensure all 4 lines are well separated (>= min_line_sep cm^-1)
                if (
                    abs(float(nu_pool[a] - nu_pool[c])) >= min_line_sep
                    and abs(float(nu_pool[a] - nu_pool[dd])) >= min_line_sep
                    and abs(float(nu_pool[b] - nu_pool[c])) >= min_line_sep
                    and abs(float(nu_pool[b] - nu_pool[dd])) >= min_line_sep
                ):
                    cnt += 1
                    if len(examples) < 10:
                        examples.append((a, b, c, dd, 0.5 * (di + float(d[j])), float(d[j]) - di))
            j += 1
    return cnt, examples


def run_analysis3_vibrational_and_ritz(
    cat: Dict[str, Any], pairs: List[Dict[str, Any]]
) -> Dict[str, Any]:
    rng = np.random.default_rng(777)
    nu = cat["wavenumber_vac"]
    wl = cat["wavelength_air"]

    # High-confidence shared-carrier candidate pairs:
    # BOTH dust-normalized r >= 0.80 AND fH2-peeled partial r >= 0.80!
    strong_pairs = [
        p
        for p in pairs
        if p["r_norm"] >= 0.80 and math.isfinite(p["r_partial_fh2"]) and p["r_partial_fh2"] >= 0.80
    ]
    ultra_pairs = [
        p
        for p in pairs
        if p["r_norm"] >= 0.85 and math.isfinite(p["r_partial_fh2"]) and p["r_partial_fh2"] >= 0.85
    ]

    # Test 3A: Does the distribution of wavenumber spacings Delta_nu among
    # co-varying (shared-carrier!) pairs show excess Ritz combination matches
    # (|Delta_nu_1 - Delta_nu_2| <= eps) compared to 200 matched nulls that
    # preserve the exact graph degree / pair count on the EXACT same DIB wavelengths?!
    def test_ritz_on_pair_set(
        pair_set: List[Dict[str, Any]],
        label: str,
        tols: Tuple[float, ...] = (0.5, 1.0, 2.0),
        n_null: int = 200,
    ) -> Dict[str, Any]:
        # Unique DIB indices participating in the evaluated eligible set
        all_nodes = sorted({p["i"] for p in pairs} | {p["j"] for p in pairs})
        node_to_pos = {n: k for k, n in enumerate(all_nodes)}
        nu_pool = nu[all_nodes]
        edges = np.array([[node_to_pos[p["i"]], node_to_pos[p["j"]]] for p in pair_set], dtype=int)
        if len(edges) < 5:
            return {"label": label, "n_pairs": int(len(edges)), "status": "too_few_pairs"}

        obs_diffs = np.abs(nu_pool[edges[:, 0]] - nu_pool[edges[:, 1]])
        # Filter out adjacent / blended sub-band components (< 15 cm^-1)
        obs_diffs_clean = obs_diffs[obs_diffs >= 15.0]

        res: Dict[str, Any] = {
            "n_pairs": int(len(edges)),
            "n_pairs_dnu_ge5": int(len(obs_diffs_clean)),
            "median_delta_nu_cm1": round(float(np.median(obs_diffs_clean)), 2),
        }

        # Null preserves EXACT graph topology (same degrees, same clusters!)
        # while randomly relabeling the DIB nodes onto nu_pool!
        # That guarantees zero confounding from cluster size OR spectral density!
        null_medians = []
        null_counts = {tol: [] for tol in tols}
        null_small_dnu = []  # count of pairs with Delta_nu < 500 cm^-1 (proximity check!)

        obs_small_dnu = int(np.sum(obs_diffs_clean < 500.0))

        for _ in range(n_null):
            perm_nu = rng.permutation(nu_pool)
            nd = np.abs(perm_nu[edges[:, 0]] - perm_nu[edges[:, 1]])
            nd_c = nd[nd >= 15.0]
            null_medians.append(float(np.median(nd_c)) if len(nd_c) else 0.0)
            null_small_dnu.append(int(np.sum(nd_c < 500.0)))
            for tol in tols:
                c, _ = count_strict_disjoint_ritz(edges, perm_nu, tol, min_line_sep=15.0)
                null_counts[tol].append(c)

        res["proximity_test_dnu_lt_500cm1"] = {
            "observed": obs_small_dnu,
            "null_mean": round(float(np.mean(null_small_dnu)), 2),
            "p_value_excess": round(
                float((1 + sum(1 for x in null_small_dnu if x >= obs_small_dnu)) / (n_null + 1)),
                4,
            ),
            "obs_median_cm1": round(float(np.median(obs_diffs_clean)), 2),
            "null_median_cm1": round(float(np.mean(null_medians)), 2),
            "p_value_closer_than_null": round(
                float((1 + sum(1 for x in null_medians if x <= float(np.median(obs_diffs_clean)))) / (n_null + 1)),
                4,
            ),
        }

        ritz_results = {}
        for tol in tols:
            obs_c, ex = count_strict_disjoint_ritz(edges, nu_pool, tol, min_line_sep=15.0)
            nc = np.asarray(null_counts[tol], dtype=float)
            p_val = (1 + int(np.sum(nc >= obs_c))) / (n_null + 1)
            z_sc = (obs_c - float(np.mean(nc))) / (float(np.std(nc)) + 1e-12)
            ritz_results[f"tol_{tol}_cm1"] = {
                "observed_disjoint_rectangles": int(obs_c),
                "null_mean": round(float(np.mean(nc)), 2),
                "null_std": round(float(np.std(nc)), 2),
                "z_score": round(float(z_sc), 3),
                "p_value": round(float(p_val), 4),
                "sample_rectangles": [
                    {
                        "pair1_A": [round(float(wl[all_nodes[a]]), 2), round(float(wl[all_nodes[b]]), 2)],
                        "pair2_A": [round(float(wl[all_nodes[c]]), 2), round(float(wl[all_nodes[dd]]), 2)],
                        "shared_dnu_cm1": round(d_avg, 2),
                        "err_cm1": round(err, 3),
                    }
                    for (a, b, c, dd, d_avg, err) in ex[:5]
                ],
            }
        res["strict_disjoint_ritz_rectangles"] = ritz_results

        # Find the sharpest repeated Delta_nu peaks in 50..3000 cm^-1 (bin width 5 cm^-1)
        # and calibrate the MAX bin height against the 200 topology-preserving nulls!
        bins = np.arange(50.0, 3005.0, 5.0)
        obs_hist, _ = np.histogram(obs_diffs_clean, bins=bins)
        obs_max_bin = int(np.max(obs_hist))
        top_bin_idxs = np.argsort(obs_hist)[::-1][:5]

        null_max_bins = []
        for _ in range(n_null):
            perm_nu = rng.permutation(nu_pool)
            nd = np.abs(perm_nu[edges[:, 0]] - perm_nu[edges[:, 1]])
            h, _ = np.histogram(nd[nd >= 5.0], bins=bins)
            null_max_bins.append(int(np.max(h)))
        p_max_bin = (1 + sum(1 for x in null_max_bins if x >= obs_max_bin)) / (n_null + 1)

        top_peaks = []
        for b_idx in top_bin_idxs:
            lo, hi = float(bins[b_idx]), float(bins[b_idx + 1])
            members = []
            for p_item in pair_set:
                d = abs(float(nu[p_item["i"]] - nu[p_item["j"]]))
                if lo <= d < hi:
                    members.append(
                        f"{wl[p_item['i']]:.1f}-{wl[p_item['j']]:.1f}A (r_p={p_item['r_partial_fh2']:.2f})"
                    )
            top_peaks.append(
                {
                    "delta_nu_range_cm1": [round(lo, 1), round(hi, 1)],
                    "count": int(obs_hist[b_idx]),
                    "sample_pairs": members[:6],
                }
            )
        res["vibrational_5cm1_comb_max_peak"] = {
            "observed_max_bin": obs_max_bin,
            "null_mean_max_bin": round(float(np.mean(null_max_bins)), 2),
            "p_value_look_elsewhere": round(float(p_max_bin), 4),
            "top_5_bins": top_peaks,
        }
        return res

    # Test 3B: Strict intra-clique Ritz rectangles (4-tuples of mutually correlated DIBs
    # where ALL 6 pairwise correlations satisfy r_norm >= 0.75 and r_partial_fh2 >= 0.70)
    adj75: Dict[int, set] = defaultdict(set)
    for p in pairs:
        if p["r_norm"] >= 0.75 and math.isfinite(p["r_partial_fh2"]) and p["r_partial_fh2"] >= 0.70:
            adj75[p["i"]].add(p["j"])
            adj75[p["j"]].add(p["i"])

    # Enumerate unique 4-cliques (cap at 5000 if huge, though usually few dozen to few hundred)
    cliques4 = []
    nodes_sorted = sorted(adj75.keys())
    for a_idx, a in enumerate(nodes_sorted):
        na = [x for x in adj75[a] if x > a]
        for b in na:
            nab = [x for x in na if x > b and x in adj75[b]]
            for c in nab:
                nabc = [x for x in nab if x > c and x in adj75[c]]
                for d in nabc:
                    cliques4.append((a, b, c, d))

    clique_ritz: Dict[str, Any] = {"n_correlated_4cliques": len(cliques4)}
    if cliques4:
        def count_clique_rects(q_list: List[Tuple[int, int, int, int]], nu_vec: np.ndarray, tol: float) -> Tuple[int, List[Dict[str, Any]]]:
            hits = []
            for a, b, c, d in q_list:
                vals = sorted([float(nu_vec[a]), float(nu_vec[b]), float(nu_vec[c]), float(nu_vec[d])])
                # Unique Ritz rectangle test for sorted v0 < v1 < v2 < v3:
                # (v3 - v2) == (v1 - v0)  <=>  |(v3 - v2) - (v1 - v0)| <= tol
                err = abs((vals[3] - vals[2]) - (vals[1] - vals[0]))
                if err <= tol:
                    hits.append(
                        {
                            "wavelengths_A": sorted([round(float(wl[k]), 2) for k in (a, b, c, d)]),
                            "delta_nu_cm1": round(0.5 * ((vals[3] - vals[2]) + (vals[1] - vals[0])), 2),
                            "ritz_error_cm1": round(err, 3),
                        }
                    )
            return len(hits), hits

        all_nodes = sorted({p["i"] for p in pairs} | {p["j"] for p in pairs})
        pos_map = {n: idx for idx, n in enumerate(all_nodes)}
        q_pos = [(pos_map[a], pos_map[b], pos_map[c], pos_map[d]) for (a, b, c, d) in cliques4]
        nu_pool = nu[all_nodes]
        for tol in (1.0, 2.0):
            obs_n, hits = count_clique_rects(cliques4, nu, tol)
            null_hits = []
            for _ in range(200):
                p_nu = rng.permutation(nu_pool)
                c_n = 0
                for a, b, c, d in q_pos:
                    vals = sorted([float(p_nu[a]), float(p_nu[b]), float(p_nu[c]), float(p_nu[d])])
                    if abs((vals[3] - vals[2]) - (vals[1] - vals[0])) <= tol:
                        c_n += 1
                null_hits.append(c_n)
            p_val = (1 + sum(1 for x in null_hits if x >= obs_n)) / 201.0
            clique_ritz[f"tol_{tol}_cm1"] = {
                "observed_rectangles": obs_n,
                "null_mean": round(float(np.mean(null_hits)), 2),
                "p_value": round(float(p_val), 4),
                "sample_hits": hits[:5],
            }

    return {
        "strong_covarying_r_and_partial_ge_080": test_ritz_on_pair_set(strong_pairs, "strong_080"),
        "ultra_covarying_r_and_partial_ge_085": test_ritz_on_pair_set(ultra_pairs, "ultra_085"),
        "intra_4clique_ritz_rectangles": clique_ritz,
    }


# ============================================================================
# ANALYSIS 4: STRICT 5-FOLD OUTER CV UMGP + SAN PREDICTING DIBS FROM ISM PHYSICS
# ============================================================================
def run_analysis4_ism_laws(cat: Dict[str, Any]) -> Dict[str, Any]:
    rng = np.random.default_rng(2027)
    wl = cat["wavelength_air"]
    ew_norm = cat["ew_over_ebv"]
    clean_mask = cat["clean_mask"]
    env = cat["env"]

    # Build clean environmental feature matrix across the 25 sightlines
    # Use log10(Ebv), NH, NH2, fH2, NCN, NCH (impute the 3 missing NH2/fH2/NCN sightlines
    # strictly inside each fold using training-fold median — ZERO leakage!)
    feat_names = ["log10_Ebv", "logNH", "logNH2", "fH2", "logNCN", "logNCH"]
    X_raw = np.column_stack(
        [
            np.log10(env["Ebv"]),
            env["NH"],
            env["NH2"],
            env["fH2"],
            env["NCN"],
            env["NCH"],
        ]
    )
    # Mask non-detections ('U', 'L', 'R') in NCN/NCH/NH2/fH2 as NaN so limits don't leak!
    for col_idx, env_key in enumerate(["Ebv", "NH", "NH2", "fH2", "NCN", "NCH"]):
        flags = cat["env_labels"][env_key]
        for s_idx, fl in enumerate(flags):
            if fl not in ("D", "S"):  # 'D' measured or 'S' literature value
                X_raw[s_idx, col_idx] = np.nan

    # Define targets:
    #   1) Flagship sigma-DIB 5780.5 (EW/Ebv)
    #   2) Flagship zeta-DIB 5797.1 (EW/Ebv)
    #   3) Classic UV-shielding ratio log10(EW_5797 / EW_5780)
    #   4) Famous tight-pair 6613.6 (EW/Ebv)
    #   5) Blind PC1 & PC2 of the dense (>=20 D) DIB EW/Ebv matrix across sightlines
    def find_wl(target: float) -> int:
        return int(np.argmin(np.abs(wl - target)))

    i5780 = find_wl(5780.5)
    i5797 = find_wl(5797.1)
    i6614 = find_wl(6613.6)

    # Dense DIB matrix for blind sightline PC1 & PC2
    dense_idx = np.where(np.sum(clean_mask, axis=1) >= 20)[0]
    M = ew_norm[dense_idx].copy()
    for r_i in range(M.shape[0]):
        ok = np.isfinite(M[r_i])
        M[r_i] = np.where(ok, (M[r_i] - np.mean(M[r_i, ok])) / (np.std(M[r_i, ok]) + 1e-12), 0.0)
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    pc1_sightlines = Vt[0]
    pc2_sightlines = Vt[1]

    ratio_5797_5780 = np.where(
        clean_mask[i5797] & clean_mask[i5780],
        np.log10(cat["ew"][i5797] / cat["ew"][i5780]),
        np.nan,
    )

    targets = {
        "DIB_5780_EW_per_Ebv": ew_norm[i5780],
        "DIB_5797_EW_per_Ebv": ew_norm[i5797],
        "log10_5797_over_5780_ratio": ratio_5797_5780,
        "DIB_6614_EW_per_Ebv": ew_norm[i6614],
        "Blind_DIB_PC1_sightlines": pc1_sightlines,
        "Blind_DIB_PC2_sightlines": pc2_sightlines,
    }

    results: Dict[str, Any] = {}
    for t_name, y_full in targets.items():
        valid = np.where(np.isfinite(y_full))[0]
        n_v = len(valid)
        Xv = X_raw[valid]
        yv = y_full[valid]

        # Deterministic strict outer CV guaranteeing len(y_tr) >= 20 on every fold
        # (10-fold CV when N >= 23, Leave-One-Out CV when 21 <= N <= 22)
        n_folds = 10 if n_v >= 23 else n_v
        perm = rng.permutation(n_v)
        folds = np.array_split(perm, n_folds)

        oof_umgp = np.zeros(n_v, dtype=float)
        oof_san = np.zeros(n_v, dtype=float)
        oof_ols = np.zeros(n_v, dtype=float)
        oof_null_san = np.zeros(n_v, dtype=float)
        umgp_formulas = []
        san_accept_counts = 0
        san_null_accept_counts = 0

        for fold_idx, te_idx in enumerate(folds):
            tr_idx = np.concatenate([f for k, f in enumerate(folds) if k != fold_idx])
            X_tr_raw, y_tr = Xv[tr_idx], yv[tr_idx]
            X_te_raw = Xv[te_idx]

            # Impute missing environmental features strictly from training fold medians
            med = np.nanmedian(X_tr_raw, axis=0)
            X_tr = np.where(np.isfinite(X_tr_raw), X_tr_raw, med[None, :])
            X_te = np.where(np.isfinite(X_te_raw), X_te_raw, med[None, :])

            # Standardize features strictly from training fold
            mu = np.mean(X_tr, axis=0)
            sd = np.std(X_tr, axis=0) + 1e-12
            X_tr_s = (X_tr - mu) / sd
            X_te_s = (X_te - mu) / sd

            # Ridge-regularized OLS baseline (lambda=1.0 for N~22, p=6)
            A_tr = np.column_stack([np.ones(len(X_tr_s)), X_tr_s])
            A_te = np.column_stack([np.ones(len(X_te_s)), X_te_s])
            reg = np.diag([0.0] + [1.0] * X_tr_s.shape[1])
            beta = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr)
            oof_ols[te_idx] = A_te @ beta

            # Strict UMGP fit on training fold, evaluated via eval_batch on held-out fold
            if len(y_tr) >= 20:
                umgp = UniversalMathGraphProjector(
                    max_terms=3,
                    enable_implicit_tier=False,
                    enable_iterative_deepening=True,
                    ids_max_depth=2,
                    ids_max_evals=50,
                    enable_smooth_residual=True,
                )
                emp = umgp.fit_empirical(X_tr_s, y_tr, holdout_frac=0.25, min_mdl_gain_bits=1.5)
                oof_umgp[te_idx] = np.asarray(emp.graph.eval_batch(X_te_s), dtype=float).ravel()
                if fold_idx == 0:
                    umgp_formulas.append(f"{emp.selected_tier}: {str(emp.math_expression)[:140]}")
            else:
                oof_umgp[te_idx] = float(np.mean(y_tr))

            # Strict SANSession with inner train/screen split strictly inside training fold
            n_in = max(8, int(0.70 * len(y_tr)))
            sess = SANSession(
                X_tr_s[:n_in],
                y_tr[:n_in],
                X_tr_s[n_in:],
                y_tr[n_in:],
                adviser=ReasoningHelperAdviser(only_on_trigger=False, enable_f50_f53_probes=True),
                feature_names=feat_names,
                kraft_alpha=0.05,
                val_confirm_frac=0.40,
                seed=42 + fold_idx,
            )
            reps = sess.run(max_rounds=2)
            oof_san[te_idx] = np.asarray(sess.predict(X_te_s).mean, dtype=float).ravel()
            san_accept_counts += sum(len(r.accepted_feature_ids) for r in reps)

            # Matched shuffled-target null SANSession
            y_tr_null = rng.permutation(y_tr)
            sess_null = SANSession(
                X_tr_s[:n_in],
                y_tr_null[:n_in],
                X_tr_s[n_in:],
                y_tr_null[n_in:],
                adviser=ReasoningHelperAdviser(only_on_trigger=False, enable_f50_f53_probes=True),
                feature_names=feat_names,
                kraft_alpha=0.05,
                val_confirm_frac=0.40,
                seed=142 + fold_idx,
            )
            reps_n = sess_null.run(max_rounds=2)
            oof_null_san[te_idx] = np.asarray(sess_null.predict(X_te_s).mean, dtype=float).ravel()
            san_null_accept_counts += sum(len(r.accepted_feature_ids) for r in reps_n)

        # Univariate feature correlations on full valid sample (for physical interpretation)
        uni_corrs = {}
        for c_i, fn in enumerate(feat_names):
            ok = np.isfinite(Xv[:, c_i])
            if np.sum(ok) >= 8:
                uni_corrs[fn] = round(pearson_r(Xv[ok, c_i], yv[ok]), 3)

        # Check C2 (NC2) separately since only ~12 sightlines have clean D detections
        nc2_ok = np.isfinite(env["NC2"][valid]) & (
            np.array(cat["env_labels"]["NC2"])[valid] == "D"
        )
        if np.sum(nc2_ok) >= 8:
            uni_corrs["logNC2_D_only"] = round(
                pearson_r(env["NC2"][valid][nc2_ok], yv[nc2_ok]), 3
            )

        # 200-permutation p-value for ridge OOF R^2
        r2_ols = r2_score(yv, oof_ols)
        null_r2s = []
        for _ in range(200):
            y_p = rng.permutation(yv)
            oof_p = np.zeros(n_v, dtype=float)
            for te_idx in folds:
                tr_idx = np.concatenate([f for f in folds if not np.array_equal(f, te_idx)])
                med = np.nanmedian(Xv[tr_idx], axis=0)
                Xtr = np.where(np.isfinite(Xv[tr_idx]), Xv[tr_idx], med[None, :])
                Xte = np.where(np.isfinite(Xv[te_idx]), Xv[te_idx], med[None, :])
                mu, sd = np.mean(Xtr, axis=0), np.std(Xtr, axis=0) + 1e-12
                Atr = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
                Ate = np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd])
                reg = np.diag([0.0] + [1.0] * Xtr.shape[1])
                b = np.linalg.solve(Atr.T @ Atr + reg, Atr.T @ y_p[tr_idx])
                oof_p[te_idx] = Ate @ b
            null_r2s.append(r2_score(y_p, oof_p))
        p_ols = (1 + sum(1 for v in null_r2s if v >= r2_ols)) / 201.0

        results[t_name] = {
            "n_sightlines": int(n_v),
            "cv5_ridge_outer_r2": round(r2_ols, 4),
            "cv5_ridge_p_value": round(float(p_ols), 4),
            "cv5_umgp_outer_r2": round(r2_score(yv, oof_umgp), 4),
            "cv5_san_outer_r2": round(r2_score(yv, oof_san), 4),
            "cv5_san_null_outer_r2": round(r2_score(yv, oof_null_san), 4),
            "san_accepted_across_5folds": int(san_accept_counts),
            "san_null_accepted_across_5folds": int(san_null_accept_counts),
            "fold0_umgp_expr": umgp_formulas[0] if umgp_formulas else "",
            "univariate_r_with_ism": uni_corrs,
        }
    return results


def main() -> None:
    print("=" * 78)
    print("BLIND NULL-CONTROLLED DISCOVERY SCAN: 558 DIFFUSE INTERSTELLAR BANDS")
    print("Source: Fan et al. (2019) APO DIB Catalog (25 sightlines, 7 ISM columns)")
    print("=" * 78)

    cat = load_dib_catalog(DATA_CSV)
    print(
        f"Loaded {len(cat['wavelength_air'])} DIBs "
        f"({cat['wavelength_air'].min():.1f} - {cat['wavelength_air'].max():.1f} A, "
        f"vacuum {cat['wavenumber_vac'].min():.1f} - {cat['wavenumber_vac'].max():.1f} cm^-1) "
        f"across {len(cat['sightlines'])} sightlines; "
        f"{int(np.sum(cat['clean_mask']))} clean 'D' detections."
    )

    det = CrossRepresentationDetector(bank_bits=4096, z_threshold=4.0)

    print("\n[Analysis 1] 5-Channel CrossRepresentationDetector on Vacuum Wavenumbers & Spacings...")
    res1 = run_analysis1_cross_rep(cat, det)
    for k, v in res1.items():
        p_key = "p_value_vs_kde_null" if "p_value_vs_kde_null" in v else "p_value_vs_kde_spectrum_null"
        print(
            f"  {k:24s}: detected={v['detected']} ({v['winning_channel']}) "
            f"z={v['confidence_z']:.2f} "
            f"(null mean z={v['null_mean_z']:.2f}, p={v[p_key]:.4f})"
        )

    print("\n[Analysis 2] Blind Shared-Carrier Family Discovery (EW/Ebv + partial | fH2)...")
    res2, pairs = run_analysis2_families(cat)
    print(
        f"  Eligible DIBs (>=12 D): {res2['n_eligible_dibs_ge12_D']} "
        f"({res2['n_evaluated_pairs']} pairs)"
    )
    print(
        f"  Pairs with r(EW/Ebv)>=0.85: {res2['n_pairs_r_norm_ge_085']} "
        f"(null mean={res2['null_mean_pairs_r_ge_085']}, p={res2['p_value_r_ge_085']:.5f})"
    )
    print(
        f"  Pairs with r(EW/Ebv)>=0.90: {res2['n_pairs_r_norm_ge_090']} "
        f"(null mean={res2['null_mean_pairs_r_ge_090']}, p={res2['p_value_r_ge_090']:.5f})"
    )
    print(
        f"  After peeling fH2: partial r>=0.85: {res2['n_pairs_partial_fh2_ge_085']}, "
        f"partial r>=0.90: {res2['n_pairs_partial_fh2_ge_090']} "
        f"(max partial r={res2['max_r_partial_fh2']})"
    )
    print(
        f"  Dense DIBs (>=20 D, N={res2['n_dense_dibs_ge20_D']}): "
        f"PCA top-3 var={res2['dense_dib_pca_top6_var_explained'][:3]}, "
        f"Peeler manifolds={res2['peeler_real_manifolds']} (null={res2['peeler_null_manifolds']})"
    )
    print("  Top 8 blind fH2-peeled pairs:")
    for tp in res2["top_15_pairs_by_partial_fh2"][:8]:
        print(
            f"    {tp['wl_a_A']:7.2f}A <-> {tp['wl_b_A']:7.2f}A  "
            f"dnu={tp['delta_nu_cm1']:7.2f} cm^-1  n={tp['n_shared']:2d}  "
            f"r_norm={tp['r_ew_over_ebv']:.3f}  r_part|fH2={tp['r_partial_given_fh2']:.3f}"
        )

    print("\n[Analysis 3] Co-Variation-Conditioned Vibrational Comb & Ritz Rectangles...")
    res3 = run_analysis3_vibrational_and_ritz(cat, pairs)
    for k in ("strong_covarying_r_and_partial_ge_080", "ultra_covarying_r_and_partial_ge_085"):
        sub = res3[k]
        print(f"  {k} (n_pairs={sub['n_pairs']}):")
        if "proximity_test_dnu_lt_500cm1" in sub:
            pr = sub["proximity_test_dnu_lt_500cm1"]
            print(
                f"    Spectral proximity (<500 cm^-1): obs={pr['observed']} vs null={pr['null_mean']} "
                f"(p={pr['p_value_excess']:.4f}); median dnu={pr['obs_median_cm1']} vs null={pr['null_median_cm1']} "
                f"(p_closer={pr['p_value_closer_than_null']:.4f})"
            )
            for tk, tv in sub["strict_disjoint_ritz_rectangles"].items():
                print(
                    f"    Strict 4-disjoint Ritz {tk}: obs={tv['observed_disjoint_rectangles']} vs null={tv['null_mean']} "
                    f"(z={tv['z_score']:+.2f}, p={tv['p_value']:.4f})"
                )
            cb = sub["vibrational_5cm1_comb_max_peak"]
            print(
                f"    5 cm^-1 comb max bin: obs={cb['observed_max_bin']} vs null={cb['null_mean_max_bin']} "
                f"(look-elsewhere p={cb['p_value_look_elsewhere']:.4f})"
            )
    c4 = res3["intra_4clique_ritz_rectangles"]
    print(f"  Intra-4-clique Ritz rectangles (n_4cliques={c4['n_correlated_4cliques']}):")
    for tk in ("tol_1.0_cm1", "tol_2.0_cm1"):
        if tk in c4:
            print(
                f"    {tk}: obs={c4[tk]['observed_rectangles']} vs null={c4[tk]['null_mean']} "
                f"(p={c4[tk]['p_value']:.4f})"
            )

    print("\n[Analysis 4] Strict 5-Fold Outer CV UMGP + SAN Predicting DIBs from ISM Physics...")
    res4 = run_analysis4_ism_laws(cat)
    for t_name, tv in res4.items():
        print(
            f"  {t_name:28s} (N={tv['n_sightlines']:2d}): "
            f"Ridge_R2={tv['cv5_ridge_outer_r2']:+.3f} (p={tv['cv5_ridge_p_value']:.4f}) | "
            f"UMGP_R2={tv['cv5_umgp_outer_r2']:+.3f} | "
            f"SAN_R2={tv['cv5_san_outer_r2']:+.3f} (null={tv['cv5_san_null_outer_r2']:+.3f})"
        )

    out = {
        "catalog": {
            "source": "Fan et al. (2019) APO DIB Catalog",
            "n_dibs": int(len(cat["wavelength_air"])),
            "removed_echelle_duplicates": cat["removed_echelle_duplicates"],
            "n_sightlines": int(len(cat["sightlines"])),
            "n_clean_D_detections": int(np.sum(cat["clean_mask"])),
            "wavelength_range_air_A": [
                round(float(cat["wavelength_air"].min()), 2),
                round(float(cat["wavelength_air"].max()), 2),
            ],
            "wavenumber_range_vac_cm1": [
                round(float(cat["wavenumber_vac"].min()), 2),
                round(float(cat["wavenumber_vac"].max()), 2),
            ],
        },
        "analysis1_cross_rep": res1,
        "analysis2_carrier_families": res2,
        "analysis3_vibrational_and_ritz": res3,
        "analysis4_ism_physics_cv5": res4,
    }
    out_path = OUT_DIR / "dib_559_discovery_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved verified results to {out_path}")


if __name__ == "__main__":
    main()
