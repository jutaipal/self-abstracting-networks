#!/usr/bin/env python3
"""
run_oblique_real_data.py
========================
Oblique Real-Data Discovery & Reasoning-Helper Blindspot Audit on TWO live
public datasets sitting directly across incompatible representations:

  Track A — Pantheon+SH0ES (1,701 real Type Ia Supernovae — Cosmology / Hubble Tension):
    - Strict chronological outer holdout by peak date PKMJD (65% earliest dev,
      untouched 35% latest outer test — ZERO outer leakage!).
    - Fit flat LCDM distance modulus mu_LCDM(z_HD) strictly on pre-2013 data.
    - Peel mu_LCDM from BOTH:
        (1) Raw uncorrected peak magnitude mB (watch UMGP/SAN blindly rediscover
            Tripp's stretch-luminosity + color-dust law on untouched outer SNe!),
        (2) Already-corrected MU_SH0ES Hubble residual Delta_mu (oblique hunt!).
    - Oblique & Reasoning-Helper Probes on the untouched outer Hubble residual:
        * Sky angle cos(theta_CMB) to Earth's 370 km/s CMB dipole (low-z vs high-z),
        * Survey-boundary / selection-bias check (F53/F55: IDSURVEY & biasCor_m_b),
        * F56 3-way nonlinear interaction probe (color x host_mass x z),
        * 5-channel CrossRepresentationDetector (upgraded Astra-patched version!).

  Track B — BMRB Real Protein-NMR (Human Ubiquitin bmr17769, 1,001 quantum shifts):
    - Oblique Frequency-Space (Quantum NMR Shielding) <-> 3D Euclidean Fold!
    - Blind 5-channel CrossRepresentationDetector on backbone CA, CB, C, N, H
      chemical-shift sequences along the chain (detecting 3.6-res alpha-helix &
      2-res beta-strand 3D geometry strictly from 1D quantum frequencies!).
    - Strict block outer holdout (residues 1..50 train, untouched residues 51..76
      outer test): blind UMGP + SAN cross-nucleus prediction & peeled outlier
      residues (exposing 3D tertiary fold / turn / ring-current seam points!).
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import integrate, optimize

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

DATA_DIR = Path(
    os.environ.get(
        "OBLIQUE_DATA_DIR",
        "/home/agy/.gemini/antigravity-cli/brain/"
        "5543c501-f96e-40fe-8ebb-74a6169f4217/scratch/oblique_data",
    )
)
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

C_KM_S = 299792.458
# Planck 2018 CMB dipole direction in J2000 equatorial coordinates:
#   l = 264.021 deg, b = +48.253 deg -> RA = 167.942 deg, DEC = -6.944 deg
CMB_RA_RAD = math.radians(167.942)
CMB_DEC_RAD = math.radians(-6.944)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 0.0


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float) - float(np.mean(a))
    b = np.asarray(b, dtype=float) - float(np.mean(b))
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / d) if d > 1e-15 else 0.0


def cos_angle_to_cmb(ra_deg: float, dec_deg: float) -> float:
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    return (
        math.sin(dec) * math.sin(CMB_DEC_RAD)
        + math.cos(dec) * math.cos(CMB_DEC_RAD) * math.cos(ra - CMB_RA_RAD)
    )


def flat_lcdm_mu(z_arr: np.ndarray, omega_m: float, m_offset: float) -> np.ndarray:
    """Exact flat LCDM distance modulus mu(z) = 5*log10(d_L(z)) + m_offset."""
    out = np.empty_like(z_arr, dtype=float)
    for i, z in enumerate(z_arr):
        val, _ = integrate.quad(
            lambda zp: 1.0 / math.sqrt(omega_m * ((1.0 + zp) ** 3) + (1.0 - omega_m)),
            0.0,
            float(z),
        )
        dl = (1.0 + float(z)) * val  # dimensionless d_L * H0 / c
        out[i] = 5.0 * math.log10(max(dl, 1e-12)) + m_offset
    return out


def strict_umgp_and_san(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_outer: np.ndarray,
    y_outer: np.ndarray,
    feature_names: List[str],
    seed: int = 42,
) -> Dict[str, Any]:
    """Astra-grade zero-leakage protocol: outer test NEVER enters SAN or UMGP!"""
    rng = np.random.default_rng(seed)

    # 1. UMGP fit strictly on dev, evaluated via eval_batch strictly on outer
    umgp = UniversalMathGraphProjector(
        max_terms=5,
        enable_implicit_tier=True,
        enable_iterative_deepening=True,
        ids_max_depth=2,
        ids_max_evals=160,
        enable_smooth_residual=True,
    )
    emp = umgp.fit_empirical(X_dev, y_dev, holdout_frac=0.25, min_mdl_gain_bits=2.0)
    umgp_pred_outer = np.asarray(emp.graph.eval_batch(X_outer), dtype=float).ravel()
    umgp_r2_outer = r2_score(y_outer, umgp_pred_outer)

    # 2. Strict inner train/screen split inside dev for SANSession
    n_in = int(0.75 * len(y_dev))
    adviser = ReasoningHelperAdviser(only_on_trigger=False, enable_f50_f53_probes=True)
    sess = SANSession(
        X_dev[:n_in],
        y_dev[:n_in],
        X_dev[n_in:],
        y_dev[n_in:],
        adviser=adviser,
        feature_names=feature_names,
        kraft_alpha=0.05,
        val_confirm_frac=0.40,
        seed=seed,
    )
    reports = sess.run(max_rounds=4)
    san_pred_outer = np.asarray(sess.predict(X_outer).mean, dtype=float).ravel()
    san_r2_outer = r2_score(y_outer, san_pred_outer)
    accepted = [
        {"round": r.round_idx, "features": list(r.accepted_feature_ids)}
        for r in reports
        if r.accepted_feature_ids
    ]

    # 3. Matched shuffled-dev null control (same outer test!)
    y_in_null = rng.permutation(y_dev[:n_in])
    y_sc_null = rng.permutation(y_dev[n_in:])
    sess_null = SANSession(
        X_dev[:n_in],
        y_in_null,
        X_dev[n_in:],
        y_sc_null,
        adviser=ReasoningHelperAdviser(only_on_trigger=False, enable_f50_f53_probes=True),
        feature_names=feature_names,
        kraft_alpha=0.05,
        val_confirm_frac=0.40,
        seed=seed,
    )
    null_reps = sess_null.run(max_rounds=4)
    null_pred_outer = np.asarray(sess_null.predict(X_outer).mean, dtype=float).ravel()

    return {
        "n_dev": int(len(y_dev)),
        "n_outer": int(len(y_outer)),
        "umgp_tier": str(emp.selected_tier),
        "umgp_formula": str(emp.math_expression)[:220],
        "umgp_dev_mdl_gain_bits": round(float(emp.null_holdout_mdl_bits - emp.holdout_mdl_bits), 2),
        "umgp_outer_r2": round(umgp_r2_outer, 5),
        "san_outer_r2": round(san_r2_outer, 5),
        "san_accepted": accepted,
        "san_shuffled_dev_accepted": int(sum(len(r.accepted_feature_ids) for r in null_reps)),
        "san_shuffled_dev_outer_r2": round(r2_score(y_outer, null_pred_outer), 5),
        "_umgp_resid_outer": y_outer - umgp_pred_outer,
    }


# ============================================================================
# TRACK A: PANTHEON+SH0ES (1,701 REAL TYPE Ia SUPERNOVAE)
# ============================================================================
def run_trackA_pantheon_plus(det: CrossRepresentationDetector) -> Dict[str, Any]:
    lines = (DATA_DIR / "pantheon_plus_sh0es.dat").read_text().splitlines()
    hdr = lines[0].split()
    idx = {k: i for i, k in enumerate(hdr)}

    rows = []
    seen_cid = set()
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < len(hdr):
            continue
        cid = parts[idx["CID"]]
        # Deduplicate repeated observations of the same SN (avoid CID leakage!)
        if cid in seen_cid:
            continue
        try:
            zhd = float(parts[idx["zHD"]])
            zcmb = float(parts[idx["zCMB"]])
            mu = float(parts[idx["MU_SH0ES"]])
            mu_err = float(parts[idx["MU_SH0ES_ERR_DIAG"]])
            mb = float(parts[idx["mB"]])
            x1 = float(parts[idx["x1"]])
            c = float(parts[idx["c"]])
            ra = float(parts[idx["RA"]])
            dec = float(parts[idx["DEC"]])
            mwebv = float(parts[idx["MWEBV"]])
            hmass = float(parts[idx["HOST_LOGMASS"]])
            pkmjd = float(parts[idx["PKMJD"]])
            vpec = float(parts[idx["VPEC"]])
            bcor = float(parts[idx["biasCor_m_b"]])
            surv = int(parts[idx["IDSURVEY"]])
            is_cal = int(parts[idx["IS_CALIBRATOR"]])
        except ValueError:
            continue
        # Hubble-flow SNe with valid host mass & sky coords (z > 0.01, non-calibrator)
        if zhd <= 0.01 or is_cal == 1 or hmass <= 0.0 or pkmjd <= 0.0 or mu_err <= 0.0:
            continue
        seen_cid.add(cid)
        rows.append({
            "cid": cid,
            "zHD": zhd,
            "zCMB": zcmb,
            "mu": mu,
            "mu_err": mu_err,
            "mB": mb,
            "x1": x1,
            "c": c,
            "cos_cmb": cos_angle_to_cmb(ra, dec),
            "mwebv": mwebv,
            "hmass": hmass,
            "pkmjd": pkmjd,
            "vpec": vpec,
            "bcor": bcor,
            "surv": surv,
        })

    # Strict chronological split by peak date PKMJD (earliest 65% dev, untouched latest 35% outer!)
    rows.sort(key=lambda r: r["pkmjd"])
    n_tot = len(rows)
    n_dev = int(0.65 * n_tot)
    dev_rows = rows[:n_dev]
    out_rows = rows[n_dev:]

    # Fit flat LCDM strictly on dev_rows!
    z_dev = np.array([r["zHD"] for r in dev_rows])
    mu_dev = np.array([r["mu"] for r in dev_rows])
    w_dev = 1.0 / np.array([r["mu_err"] for r in dev_rows])

    def loss_lcdm(theta: np.ndarray) -> np.ndarray:
        om, moff = float(theta[0]), float(theta[1])
        return (mu_dev - flat_lcdm_mu(z_dev, om, moff)) * w_dev

    fit = optimize.least_squares(loss_lcdm, x0=[0.3, 43.1], bounds=([0.05, 38.0], [0.95, 48.0]))
    om_fit, moff_fit = float(fit.x[0]), float(fit.x[1])
    h0_implied = C_KM_S / (10.0 ** ((moff_fit - 25.0) / 5.0))

    z_out = np.array([r["zHD"] for r in out_rows])
    mu_out = np.array([r["mu"] for r in out_rows])
    mu_lcdm_dev = flat_lcdm_mu(z_dev, om_fit, moff_fit)
    mu_lcdm_out = flat_lcdm_mu(z_out, om_fit, moff_fit)

    # Target A1: Blind Tripp-law rediscovery from RAW uncorrected mB - mu_LCDM!
    f_raw = ["x1", "c", "hmass", "cos_cmb", "mwebv", "zHD"]
    X_dev_a1 = np.array([[r[k] for k in f_raw] for r in dev_rows], dtype=float)
    y_dev_a1 = np.array([r["mB"] for r in dev_rows], dtype=float) - mu_lcdm_dev
    X_out_a1 = np.array([[r[k] for k in f_raw] for r in out_rows], dtype=float)
    y_out_a1 = np.array([r["mB"] for r in out_rows], dtype=float) - mu_lcdm_out
    res_a1 = strict_umgp_and_san(X_dev_a1, y_dev_a1, X_out_a1, y_out_a1, f_raw, seed=301)
    res_a1.pop("_umgp_resid_outer")

    # Target A2: Oblique residual hunt on ALREADY-CORRECTED MU_SH0ES - mu_LCDM!
    f_res = ["cos_cmb", "hmass", "c", "x1", "mwebv", "zHD", "bcor"]
    X_dev_a2 = np.array([[r[k] for k in f_res] for r in dev_rows], dtype=float)
    y_dev_a2 = mu_dev - mu_lcdm_dev
    X_out_a2 = np.array([[r[k] for k in f_res] for r in out_rows], dtype=float)
    y_out_a2 = mu_out - mu_lcdm_out
    res_a2 = strict_umgp_and_san(X_dev_a2, y_dev_a2, X_out_a2, y_out_a2, f_res, seed=302)
    res_a2.pop("_umgp_resid_outer")

    # Oblique CMB-Dipole directional test (comparing ALL SNe, low-z < 0.06, deep z >= 0.1)
    all_resid = np.concatenate([y_dev_a2, y_out_a2])
    all_z = np.concatenate([z_dev, z_out])
    all_cos = np.array([r["cos_cmb"] for r in rows])
    all_hm = np.array([r["hmass"] for r in rows])
    all_c = np.array([r["c"] for r in rows])
    all_bcor = np.array([r["bcor"] for r in rows])

    rng = np.random.default_rng(20270102)

    def corr_with_perm_p(a: np.ndarray, b: np.ndarray, n_perm: int = 500) -> Dict[str, Any]:
        r_obs = pearson_r(a, b)
        exceed = sum(1 for _ in range(n_perm) if abs(pearson_r(a, rng.permutation(b))) >= abs(r_obs))
        return {"n": int(len(a)), "r": round(r_obs, 4), "perm_p_two_sided": round((1 + exceed) / (n_perm + 1), 4)}

    lo_z = all_z < 0.06
    hi_z = all_z >= 0.10

    # F56 3-way interaction probe on ALREADY-CORRECTED Hubble residual:
    # Center and scale strictly using DEV statistics (zero pooled leakage to outer!).
    hm_c = (all_hm - np.mean(all_hm[:n_dev])) / (np.std(all_hm[:n_dev]) + 1e-12)
    col_c = (all_c - np.mean(all_c[:n_dev])) / (np.std(all_c[:n_dev]) + 1e-12)
    z_c = (all_z - np.mean(all_z[:n_dev])) / (np.std(all_z[:n_dev]) + 1e-12)
    # Orthogonalize 3-way product against linear terms strictly on dev, test on outer!
    lin_dev = np.column_stack([np.ones(n_dev), hm_c[:n_dev], col_c[:n_dev], z_c[:n_dev]])
    lin_out = np.column_stack([np.ones(n_tot - n_dev), hm_c[n_dev:], col_c[n_dev:], z_c[n_dev:]])
    beta_lin, *_ = np.linalg.lstsq(lin_dev, y_dev_a2, rcond=None)
    resid_after_lin_out = y_out_a2 - lin_out @ beta_lin
    tri_out = hm_c[n_dev:] * col_c[n_dev:] * z_c[n_dev:]
    pair_hc_out = hm_c[n_dev:] * col_c[n_dev:]

    # 5-channel CrossRepresentationDetector on outer Hubble residuals ordered by zHD
    order_z = np.argsort(z_out)
    rep_sn = det.detect(y_out_a2[order_z], seed=303)
    rep_sn_null = det.detect(rng.permutation(y_out_a2), seed=304)

    return {
        "n_unique_hubble_flow_SNe": n_tot,
        "split_cutoff_PKMJD": round(dev_rows[-1]["pkmjd"], 1),
        "dev_fitted_flat_LCDM": {
            "Omega_m": round(om_fit, 4),
            "H0_implied_km_s_Mpc": round(h0_implied, 2),
            "outer_LCDM_R2": round(r2_score(mu_out, mu_lcdm_out), 6),
            "outer_residual_rms_mag": round(float(np.std(y_out_a2)), 4),
        },
        "target_A1_blind_Tripp_from_raw_mB": res_a1,
        "target_A2_oblique_corrected_Hubble_residual": res_a2,
        "oblique_directional_and_nuisance_probes": {
            "CMB_dipole_all_z": corr_with_perm_p(all_cos, all_resid),
            "CMB_dipole_low_z_lt_0p06": corr_with_perm_p(all_cos[lo_z], all_resid[lo_z]),
            "CMB_dipole_deep_z_ge_0p10": corr_with_perm_p(all_cos[hi_z], all_resid[hi_z]),
            "F53_selection_biasCor_m_b": corr_with_perm_p(all_bcor, all_resid),
            "outer_2way_hostmass_x_color_after_linear": corr_with_perm_p(pair_hc_out, resid_after_lin_out),
            "outer_F56_3way_hostmass_x_color_x_z": corr_with_perm_p(tri_out, resid_after_lin_out),
        },
        "cross_rep_5channel_outer_z_ordered": {
            "real_detected": rep_sn.detected,
            "real_channel": rep_sn.winning_channel,
            "real_z": round(rep_sn.confidence_z, 2),
            "null_detected": rep_sn_null.detected,
            "null_z": round(rep_sn_null.confidence_z, 2),
        },
    }


# ============================================================================
# TRACK B: REAL BMRB PROTEIN-NMR (HUMAN UBIQUITIN bmr17769, 1,001 SHIFTS)
# ============================================================================
def run_trackB_bmrb_nmr(det: CrossRepresentationDetector) -> Dict[str, Any]:
    d = json.loads((DATA_DIR / "bmrb_17769.json").read_text())
    entry = next(iter(d.values()))
    shifts: Dict[int, Dict[str, float]] = defaultdict(dict)
    res_names: Dict[int, str] = {}

    for sf in entry.get("saveframes", []):
        for lp in sf.get("loops", []):
            if lp.get("category") != "_Atom_chem_shift":
                continue
            tags = lp["tags"]
            i_seq = tags.index("Seq_ID")
            i_comp = tags.index("Comp_ID")
            i_atom = tags.index("Atom_ID")
            i_val = tags.index("Val")
            for row in lp["data"]:
                try:
                    seq_id = int(row[i_seq])
                    atom = str(row[i_atom])
                    val = float(row[i_val])
                    shifts[seq_id][atom] = val
                    res_names[seq_id] = str(row[i_comp])
                except (ValueError, TypeError):
                    continue

    # Standard random-coil CA & CB backbone averages (Wishart et al.) to peel
    # amino-acid identity (1D sequence) so ONLY 3D secondary/tertiary fold remains!
    rc_CA = {
        "ALA": 52.5, "ARG": 56.0, "ASN": 53.1, "ASP": 54.2, "CYS": 58.2,
        "GLN": 55.7, "GLU": 56.6, "GLY": 45.1, "HIS": 55.0, "ILE": 61.1,
        "LEU": 55.1, "LYS": 56.2, "MET": 55.4, "PHE": 57.7, "PRO": 63.3,
        "SER": 58.3, "THR": 61.8, "TRP": 57.5, "TYR": 57.9, "VAL": 62.2,
    }
    rc_CB = {
        "ALA": 19.1, "ARG": 30.6, "ASN": 38.9, "ASP": 41.1, "CYS": 28.0,
        "GLN": 29.4, "GLU": 30.0, "HIS": 29.0, "ILE": 38.8, "LEU": 42.4,
        "LYS": 33.1, "MET": 32.9, "PHE": 39.6, "PRO": 32.1, "SER": 63.8,
        "THR": 69.8, "TRP": 29.6, "TYR": 38.8, "VAL": 32.9,
    }

    # Build ordered residue table with full backbone (CA, CB, C, N, H)
    seq_ids = sorted(shifts.keys())
    dca_chain = []
    full_rows = []
    for sid in seq_ids:
        s = shifts[sid]
        aa = res_names.get(sid, "")
        if "CA" in s and aa in rc_CA:
            dca = s["CA"] - rc_CA[aa]
            dcb = (s["CB"] - rc_CB[aa]) if ("CB" in s and aa in rc_CB) else 0.0
            dca_chain.append((sid, aa, dca, dcb, dca - dcb))
            if all(k in s for k in ("CA", "CB", "C", "N", "H")) and aa in rc_CB:
                full_rows.append((sid, aa, s["CA"], s["CB"], s["C"], s["N"], s["H"], dca, dcb))

    # 1. Blind 5-channel CrossRepresentationDetector on 1D secondary-shift chain (dCA - dCB)
    #    (peeled of residue type! Tests whether 3D helix/sheet periodicity emerges blindly!)
    sec_index = np.array([r[4] for r in dca_chain], dtype=float)
    rng = np.random.default_rng(202704)
    rep_nmr = det.detect(sec_index, seed=401)
    rep_nmr_null = det.detect(rng.permutation(sec_index), seed=402)

    # 2. Strict block outer holdout (residues 1..50 dev, untouched residues 51..76 outer!)
    #    Predict backbone carbonyl C shift from (CA, CB, N, H, dCA, dCB) — oblique cross-nucleus!
    dev_f = [r for r in full_rows if r[0] <= 50]
    out_f = [r for r in full_rows if r[0] > 50]
    f_nmr = ["CA", "CB", "N", "H", "dCA", "dCB"]
    X_dev_b = np.array([[r[2], r[3], r[5], r[6], r[7], r[8]] for r in dev_f], dtype=float)
    y_dev_b = np.array([r[4] for r in dev_f], dtype=float)
    X_out_b = np.array([[r[2], r[3], r[5], r[6], r[7], r[8]] for r in out_f], dtype=float)
    y_out_b = np.array([r[4] for r in out_f], dtype=float)

    res_nmr = strict_umgp_and_san(X_dev_b, y_dev_b, X_out_b, y_out_b, f_nmr, seed=403)
    umgp_resid_b = res_nmr.pop("_umgp_resid_outer")

    # Top 5 peeled outer residue outliers (3D tertiary fold / turn / H-bond seams!)
    top_idx = np.argsort(np.abs(umgp_resid_b))[::-1][:5]
    top_outliers = [
        {
            "residue": f"{out_f[int(i)][1]}{out_f[int(i)][0]}",
            "C_obs_ppm": round(float(y_out_b[int(i)]), 2),
            "peeled_residual_ppm": round(float(umgp_resid_b[int(i)]), 2),
            "dCA_minus_dCB": round(float(out_f[int(i)][7] - out_f[int(i)][8]), 2),
        }
        for i in top_idx
    ]
    res_nmr["top_3D_fold_outlier_residues"] = top_outliers

    # 3. Blind ReversibleTopologicalPeeler on 5D backbone chemical shifts + null
    M_bb = np.array([[r[2], r[3], r[4], r[5], r[6]] for r in full_rows], dtype=float)
    M_bb_std = (M_bb - M_bb.mean(axis=0)) / (M_bb.std(axis=0) + 1e-12)
    peeler = ReversibleTopologicalPeeler(alpha=0.05, max_manifolds=8, gate="bh_fdr")
    peeler.fit(M_bb_std)
    M_bb_null = np.column_stack([rng.permutation(M_bb_std[:, j]) for j in range(M_bb_std.shape[1])])
    p_null = ReversibleTopologicalPeeler(alpha=0.05, max_manifolds=8, gate="bh_fdr")
    p_null.fit(M_bb_null)

    return {
        "protein": "Human Ubiquitin (BMRB 17769, real experimental NMR shifts)",
        "n_residues_with_CA": len(dca_chain),
        "n_residues_full_5_nuclei": len(full_rows),
        "chain_secondary_shift_5channel_detector": {
            "real_detected": rep_nmr.detected,
            "real_winning_channel": rep_nmr.winning_channel,
            "real_z": round(rep_nmr.confidence_z, 2),
            "real_ordinal_z": rep_nmr.ordinal_dynamical["max_z"] if rep_nmr.ordinal_dynamical else None,
            "real_spectral_z": rep_nmr.dual_spectral["max_z"] if rep_nmr.dual_spectral else None,
            "real_dominant_freqs_per_residue": rep_nmr.dominant_dual_freqs,
            "shuffled_null_detected": rep_nmr_null.detected,
            "shuffled_null_z": round(rep_nmr_null.confidence_z, 2),
        },
        "cross_nucleus_backbone_C_strict_block_holdout": res_nmr,
        "topological_peeler_5D_backbone_real_manifolds": len(getattr(peeler, "manifolds_", [])),
        "topological_peeler_5D_backbone_null_manifolds": len(getattr(p_null, "manifolds_", [])),
    }


def main() -> None:
    det = CrossRepresentationDetector(bank_bits=4096, z_threshold=4.0)
    print("Running Track A: Pantheon+SH0ES (1,701 real Type Ia SNe)...", flush=True)
    tA = run_trackA_pantheon_plus(det)
    print("Running Track B: BMRB 17769 Human Ubiquitin real Protein-NMR...", flush=True)
    tB = run_trackB_bmrb_nmr(det)

    out = {
        "trackA_pantheon_plus_supernovae": tA,
        "trackB_bmrb_ubiquitin_protein_nmr": tB,
    }
    out_path = OUT_DIR / "oblique_real_data_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
