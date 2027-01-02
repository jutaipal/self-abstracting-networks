#!/usr/bin/env python3
"""
run_astro_discovery.py
======================
Blind Black-Box Discovery on Real Public Astrophysics Data using SAN + H-ASA +
ReversibleTopologicalPeeler + UniversalMathGraphProjector +
ReasoningHelperAdviser (with F50-F53 probes) + Observable 5 (Delta_L_cross).

Three independent real public datasets (strict chronological/holdout confirm +
matched shuffled / off-source time-slide null controls — ZERO target peeking):

  Track 1 — GWOSC GWTC Catalog (492 real LIGO/Virgo/KAGRA mergers, GWTC-1..6):
    1a. Blind ReversibleTopologicalPeeler manifold discovery + 10-trial null.
    1b. Blind SANSession + UniversalMathGraphProjector on relativistic radiated
        energy fraction eps_rad = (M_tot - M_f) / M_tot (60% earlier by GPS,
        hold out 40% later), THEN peel residual r_BB to test what
        genuinely survives beyond mass-ratio & spin!
    1c. Blind spin-evolution / formation-channel hunt: predicting chi_eff from
        (m1, m2, q, z, dL, snr) with F50-F53 audit + shuffled null.

  Track 2 — Real LIGO H1 & L1 4096 Hz Strain (GW150914, 32 s, GWOSC):
    2a. Pure off-source PSD whitening (zero peeking at merger).
    2b. Blind H1 <-> L1 cross-detector merger extraction & ringdown peeling.
    2c. Post-merger Planck-seam echo search (15 ms .. 500 ms, checking the
        ~75 ms Bekenstein-Hawking echo delay for M_f = 63.1 M_sun) calibrated
        against 200 off-source time-slides on the EXACT SAME LIGO noise.
    2d. Observable 5 (Delta_L_cross, 8-mer diversity, Takens delay-embedding
        ReversibleTopologicalPeeler) on the post-merger residual vs. off-source.

  Track 3 — Real NASA Exoplanet Archive (6,488 confirmed planets, pscomppars):
    3a. Strict chronological split: discover on pre-2022 planets, confirm
        untouched on 2022-2026 planets!
    3b. Blind orbital law discovery: log10(P) from (log10(a), log10(M_star),
        e, st_teff, st_met) + residual peeling!
    3c. Blind mass-radius-metallicity-insolation discovery: log10(M_p) from
        (log10(R_p), log10(P), st_teff, st_met, st_mass) + peeled residual
        audit + shuffled-target null control!
"""

from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import signal

# Ensure san package is importable from repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from san.advisers.reasoning_helper import ReasoningHelperAdviser
from san.hasa import ReversibleTopologicalPeeler, UniversalMathGraphProjector
from san.session import SANSession

import os
try:
    import h5py  # optional fallback when .hdf5 strain is provided instead of .txt.gz
except ImportError:
    h5py = None
DATA_DIR = Path(
    os.environ.get(
        "DATA_DIR",
        "/home/agy/.gemini/antigravity-cli/brain/"
        "5543c501-f96e-40fe-8ebb-74a6169f4217/scratch/astro_data",
    )
)
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-15:
        return 0.0
    return 1.0 - ss_res / ss_tot


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a - np.mean(a)
    b = b - np.mean(b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-15 else 0.0


def run_umgp_and_session(
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: List[str],
    seed: int = 42,
    groups=None,
) -> Dict[str, Any]:
    """Run both UniversalMathGraphProjector + SANSession (with F50-F53 adviser)
    plus a matched shuffled-target null control."""
    rng = np.random.default_rng(seed)

    # 1. UniversalMathGraphProjector (3-pole noise-aware holdout two-part MDL)
    umgp = UniversalMathGraphProjector(
        max_terms=5,
        enable_implicit_tier=True,
        enable_iterative_deepening=True,
        ids_max_depth=2,
        ids_max_evals=160,
        enable_smooth_residual=True,
    )
    emp = umgp.fit_empirical(X_tr, y_tr, holdout_frac=0.25, min_mdl_gain_bits=2.0)
    umgp_tier,umgp_formula = str(emp.selected_tier),str(emp.math_expression)
    umgp_r2_tr = float(emp.holdout_r2)
    umgp_mdl_gain = float(emp.null_holdout_mdl_bits - emp.holdout_mdl_bits)
    umgp_pred_val = np.asarray(emp.graph.eval_batch(X_val),dtype=float).ravel()
    assert umgp_pred_val.shape == y_val.shape and np.isfinite(umgp_pred_val).all()
    umgp_r2_val = r2_score(y_val, umgp_pred_val)

    # A disjoint inner set for SAN selection. Never pass the outer test to SAN.
    groups = np.arange(len(y_tr)) if groups is None else np.asarray(groups)
    ids = list(dict.fromkeys(groups))
    screen = np.isin(groups,ids[int(0.75*len(ids)):])
    train = ~screen
    assert not set(groups[train]).intersection(groups[screen])
    def permute(mask):
        # Exchange intact groups with equal multiplicity.
        loc = {}
        for j,g in enumerate(groups[mask]):
            loc.setdefault(g,[]).append(j)
        shuffled = y_tr[mask].copy()
        for size in sorted({len(i) for i in loc.values()}):
            ix = np.array([i for i in loc.values() if len(i)==size])
            shuffled[ix] = shuffled[rng.permutation(ix)]
        return shuffled

    # 2. SANSession with ReasoningHelperAdviser (F50-F53 probes enabled!)
    adviser = ReasoningHelperAdviser(
        only_on_trigger=False,
        enable_f50_f53_probes=True,
    )
    sess = SANSession(
        X_tr[train], y_tr[train], X_tr[screen], y_tr[screen],
        adviser=adviser, val_groups=groups[screen],
        feature_names=feature_names,
        kraft_alpha=0.05,
        val_confirm_frac=0.40,
        seed=seed,
    )
    reports = sess.run(max_rounds=4)
    san_pred_val = np.asarray(sess.predict(X_val).mean, dtype=float)
    san_pred_tr = np.asarray(sess.predict(X_tr).mean, dtype=float)
    san_r2_val = r2_score(y_val, san_pred_val)
    san_r2_tr = r2_score(y_tr, san_pred_tr)
    accepted_edits = [
        {
            "round": r.round_idx,
            "accepted": list(r.accepted_feature_ids),
            "kraft_margin_bits": round(float(r.kraft_margin_bits), 2),
            "val_confirm_mdl_bits": round(float(r.val_confirm_mdl_bits), 2),
        }
        for r in reports
        if r.accepted_feature_ids
    ]
    adviser_notes = []
    for r in reports:
        for iv in (r.interventions or []):
            adviser_notes.append(str(iv)[:180])

    # Same adviser, budgets, split and test outcomes for negative control.
    sess_null = SANSession(
        X_tr[train], permute(train), X_tr[screen], permute(screen),
        adviser=ReasoningHelperAdviser(only_on_trigger=False, enable_f50_f53_probes=True),
        val_groups=groups[screen],
        feature_names=feature_names,
        kraft_alpha=0.05,
        val_confirm_frac=0.40,
        seed=seed,
    )
    null_reports = sess_null.run(max_rounds=4)
    null_accepted = sum(len(r.accepted_feature_ids) for r in null_reports)
    null_r2_val = r2_score(y_val, np.asarray(sess_null.predict(X_val).mean, dtype=float))

    np.savetxt(OUT_DIR / (name+".tsv"), np.column_stack(
        (y_val,san_pred_val,umgp_pred_val,sess_null.predict(X_val).mean)),
        delimiter="\t",header="observed\tsan\tprojector\tshuffle",fmt="%.10g")
    # 4. Peel residual r_BB on untouched validation set
    resid_val = y_val - san_pred_val
    resid_corrs = {
        fn: round(pearson_r(X_val[:, j], resid_val), 4)
        for j, fn in enumerate(feature_names)
    }

    return {
        "task": name,
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_val)),
        "umgp_tier": umgp_tier,
        "umgp_formula": umgp_formula[:240],
        "umgp_holdout_mdl_gain_bits": round(umgp_mdl_gain, 2) if math.isfinite(umgp_mdl_gain) else None,
        "inner_train": int(train.sum()), "inner_selection": int(screen.sum()),
        "umgp_r2_inner": round(umgp_r2_tr, 5) if math.isfinite(umgp_r2_tr) else None,
        "umgp_r2_val": round(umgp_r2_val, 5) if math.isfinite(umgp_r2_val) else None,
        "san_r2_train": round(san_r2_tr, 5),
        "san_r2_val": round(san_r2_val, 5),
        "san_accepted_edits": accepted_edits,
        "san_rounds": len(reports),
        "adviser_notes": adviser_notes[:6],
        "shuffled_null_accepted": int(null_accepted),
        "shuffled_null_r2_val": round(null_r2_val, 5),
        "val_residual_std": round(float(np.std(resid_val)), 5),
        "val_residual_feature_corrs": resid_corrs,
        "_resid_val": resid_val,
        "_san_pred_val": san_pred_val,
    }


# ============================================================================
# TRACK 1: GWOSC GWTC (492 REAL LIGO/VIRGO/KAGRA BLACK-HOLE MERGERS)
# ============================================================================
def run_track1_gwtc() -> Dict[str, Any]:
    raw = json.loads((DATA_DIR / "gwtc_catalog.json").read_text())["events"]
    by_name: Dict[str, Tuple[int, Dict[str, Any]]] = {}
    for k, ev in raw.items():
        cn = ev.get("commonName", k)
        ver = int(ev.get("version", 1))
        if cn not in by_name or ver > by_name[cn][0]:
            by_name[cn] = (ver, ev)

    rows = []
    for _, ev in by_name.values():
        keys = [
            "mass_1_source",
            "mass_2_source",
            "chirp_mass_source",
            "total_mass_source",
            "final_mass_source",
            "chi_eff",
            "luminosity_distance",
            "redshift",
            "network_matched_filter_snr",
        ]
        if all(ev.get(k) is not None for k in keys):
            m1 = float(ev["mass_1_source"])
            m2 = float(ev["mass_2_source"])
            mt = float(ev["total_mass_source"])
            mf = float(ev["final_mass_source"])
            if m1 > 0 and m2 > 0 and mt > 0 and mf > 0 and mf < mt:
                rows.append({
                    "name": ev.get("commonName", ""),
                    "catalog": str(ev.get("catalog.shortName", "")),
                    "gps": float(ev.get("GPS", 0.0)),
                    "m1": m1,
                    "m2": m2,
                    "mc": float(ev["chirp_mass_source"]),
                    "mt": mt,
                    "mf": mf,
                    "eps_rad": (mt - mf) / mt,
                    "chi_eff": float(ev["chi_eff"]),
                    "dL": float(ev["luminosity_distance"]),
                    "z": float(ev["redshift"]),
                    "snr": float(ev["network_matched_filter_snr"]),
                    "q": min(m1, m2) / max(m1, m2),
                })

    # Strict chronological split by GPS time (earlier 60% train, untouched later 40% confirm!)
    rows.sort(key=lambda r: r["gps"])
    n_tot = len(rows)
    n_tr = int(0.60 * n_tot)

    # 1a. Blind ReversibleTopologicalPeeler on standardized 9D physical table + null
    cols9 = ["m1", "m2", "mc", "mt", "mf", "chi_eff", "dL", "z", "snr"]
    M_all = np.array([[r[c] for c in cols9] for r in rows], dtype=float)
    M_std = (M_all - M_all.mean(axis=0)) / (M_all.std(axis=0) + 1e-12)
    peeler = ReversibleTopologicalPeeler(alpha=0.05, max_manifolds=12, gate="bh_fdr")
    peeler.fit(M_std)
    real_manifolds = len(getattr(peeler, "manifolds_", []))
    manifold_summaries = []
    for mf_obj in getattr(peeler, "manifolds_", [])[:8]:
        manifold_summaries.append(str(mf_obj)[:140])

    # Column-permuted null (10 trials)
    rng = np.random.default_rng(2027)
    null_manifold_counts = []
    for _ in range(10):
        M_null = np.column_stack([rng.permutation(M_std[:, j]) for j in range(M_std.shape[1])])
        p_null = ReversibleTopologicalPeeler(alpha=0.05, max_manifolds=12, gate="bh_fdr")
        p_null.fit(M_null)
        null_manifold_counts.append(len(getattr(p_null, "manifolds_", [])))

    # 1b. Blind SAN on relativistic radiated energy fraction eps_rad = (M_tot - M_f)/M_tot
    feat_names_1b = ["m1", "m2", "q", "chi_eff", "z", "dL", "snr"]
    X_1b = np.array([[r[c] for c in feat_names_1b] for r in rows], dtype=float)
    y_1b = np.array([r["eps_rad"] for r in rows], dtype=float)
    res_1b = run_umgp_and_session(
        "GWTC_radiated_energy_fraction",
        X_1b[:n_tr], y_1b[:n_tr], X_1b[n_tr:], y_1b[n_tr:],
        feat_names_1b, seed=101,
    )

    # Check physical GR formula comparison on held-out confirm:
    # Exact symmetric mass ratio eta = q / (1+q)^2 and GR leading law eps ~ 0.0487*(4*eta)^2 + spin
    q_val = X_1b[n_tr:, 2]
    chi_val = X_1b[n_tr:, 3]
    eta_val = q_val / ((1.0 + q_val) ** 2)
    resid_1b = res_1b.pop("_resid_val")
    res_1b.pop("_san_pred_val")
    # Identify largest residual outliers on untouched confirm!
    outlier_idx = np.argsort(np.abs(resid_1b))[::-1][:5]
    top_outliers = [
        {
            "event": rows[n_tr + int(i)]["name"],
            "catalog": rows[n_tr + int(i)]["catalog"],
            "eps_rad_true": round(float(y_1b[n_tr + int(i)]), 4),
            "residual": round(float(resid_1b[int(i)]), 4),
            "m1": rows[n_tr + int(i)]["m1"],
            "m2": rows[n_tr + int(i)]["m2"],
            "chi_eff": rows[n_tr + int(i)]["chi_eff"],
            "snr": rows[n_tr + int(i)]["snr"],
        }
        for i in outlier_idx
    ]
    snr_val = X_1b[n_tr:, 6]
    m1_val = X_1b[n_tr:, 0]
    hi_snr = snr_val >= 15.0
    lo_snr = snr_val < 12.0
    res_1b["val_resid_corr_with_eta"] = round(pearson_r(eta_val, resid_1b), 4)
    res_1b["val_resid_corr_with_chi_eff"] = round(pearson_r(chi_val, resid_1b), 4)
    res_1b["val_resid_m1_corr_high_snr_ge15"] = round(pearson_r(m1_val[hi_snr], resid_1b[hi_snr]), 4) if int(np.sum(hi_snr)) >= 5 else None
    res_1b["val_resid_m1_corr_low_snr_lt12"] = round(pearson_r(m1_val[lo_snr], resid_1b[lo_snr]), 4) if int(np.sum(lo_snr)) >= 5 else None
    res_1b["n_high_snr_ge15"] = int(np.sum(hi_snr))
    res_1b["n_low_snr_lt12"] = int(np.sum(lo_snr))
    res_1b["top_confirm_residual_outliers"] = top_outliers

    # 1c. Blind SAN on effective spin chi_eff (formation-channel & cosmic evolution test)
    feat_names_1c = ["m1", "m2", "q", "z", "dL", "snr"]
    X_1c = np.array([[r[c] for c in feat_names_1c] for r in rows], dtype=float)
    y_1c = np.array([r["chi_eff"] for r in rows], dtype=float)
    res_1c = run_umgp_and_session(
        "GWTC_effective_spin_chi_eff",
        X_1c[:n_tr], y_1c[:n_tr], X_1c[n_tr:], y_1c[n_tr:],
        feat_names_1c, seed=102,
    )
    res_1c.pop("_resid_val")
    res_1c.pop("_san_pred_val")

    return {
        "n_complete_events": n_tot,
        "train_split_events": n_tr,
        "confirm_split_events": n_tot - n_tr,
        "train_catalogs": sorted({r["catalog"] for r in rows[:n_tr]}),
        "confirm_catalogs": sorted({r["catalog"] for r in rows[n_tr:]}),
        "topological_peeler_real_manifolds": real_manifolds,
        "topological_peeler_null_mean": round(float(np.mean(null_manifold_counts)), 2),
        "topological_peeler_null_max": int(np.max(null_manifold_counts)),
        "topological_peeler_summaries": manifold_summaries,
        "target_1b_radiated_energy": res_1b,
        "target_1c_effective_spin": res_1c,
    }


# ============================================================================
# TRACK 2: REAL LIGO H1 & L1 4096 Hz STRAIN (GW150914) — ECHO & DELTA_L_CROSS
# ============================================================================
def _load_gwosc_txt_gz(path: Path) -> np.ndarray:
    if not path.exists():
        with h5py.File(path.with_suffix("").with_suffix(".hdf5")) as f:
            a = f["strain/Strain"]
            assert a.attrs["Xstart"] == 1126259447 and a.attrs["Xspacing"] == 1/4096
            assert a.shape == (131072,) and np.isfinite(a[:]).all()
            return a[:]
    vals = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            vals.append(float(line))
    return np.asarray(vals, dtype=float)


def _whiten_offsource(x: np.ndarray, fs: float, offsource_end_idx: int) -> np.ndarray:
    """Whiten strain using ONLY off-source background PSD (zero peeking at merger!),
    then bandpass [35, 350] Hz."""
    bg = x[:offsource_end_idx]
    freqs_psd, psd = signal.welch(bg, fs=fs, nperseg=int(fs * 2), window="hann")
    n = len(x)
    win = signal.windows.tukey(n, alpha=0.05)
    xf = np.fft.rfft(x * win)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    psd_interp = np.interp(freqs, freqs_psd, psd)
    psd_interp = np.maximum(psd_interp, 1e-60)
    white = np.fft.irfft(xf / np.sqrt(psd_interp * fs / 2.0), n=n)
    sos = signal.butter(4, [35.0, 350.0], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, white)


def run_track2_gw150914_strain() -> Dict[str, Any]:
    fs = 4096.0
    t_start_gps = 1126259447.0
    t_merger_gps = 1126259462.422  # GW150914 H1 peak

    h1_raw = _load_gwosc_txt_gz(DATA_DIR / "H-H1_GWOSC_4KHZ_R1-1126259447-32.txt.gz")
    l1_raw = _load_gwosc_txt_gz(DATA_DIR / "L-L1_GWOSC_4KHZ_R1-1126259447-32.txt.gz")

    merger_idx = int(round((t_merger_gps - t_start_gps) * fs))
    # Strictly off-source background: first 10 seconds (more than 5 s before merger!)
    off_end = int(10.0 * fs)
    h1_w = _whiten_offsource(h1_raw, fs, off_end)
    l1_w = _whiten_offsource(l1_raw, fs, off_end)

    # Normalize to unit variance on off-source background [2s, 10s]
    s_bg = slice(int(2.0 * fs), int(10.0 * fs))
    h1_w = h1_w / (np.std(h1_w[s_bg]) + 1e-12)
    l1_w = l1_w / (np.std(l1_w[s_bg]) + 1e-12)

    # 2a. Blind cross-detector alignment around merger [-0.15s, +0.05s]
    win_m = slice(merger_idx - int(0.15 * fs), merger_idx + int(0.05 * fs))
    max_lag = int(0.015 * fs)  # +/- 15 ms (light travel time H1-L1 is <= 10 ms)
    best_lag = 0
    best_corr = 0.0
    for lag in range(-max_lag, max_lag + 1):
        # Shift L1 relative to H1 (note H1 & L1 are inverted in polarization!)
        a = h1_w[win_m]
        b = l1_w[win_m.start - lag : win_m.stop - lag]
        c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        if abs(c) > abs(best_corr):
            best_corr = c
            best_lag = lag

    # Align L1 to H1 (flip sign if anti-correlated polarization)
    sign_pol = -1.0 if best_corr < 0 else 1.0
    l1_aligned = sign_pol * np.roll(l1_w, best_lag)

    # Coherent H1*L1 matched energy around merger peak vs off-source
    coh_ts = h1_w * l1_aligned
    # Smooth with 15 ms moving window (typical ringdown/echo packet duration)
    pkt_len = int(0.015 * fs)
    kernel = np.ones(pkt_len) / pkt_len
    coh_env = np.convolve(coh_ts, kernel, mode="same")
    bg_std = float(np.std(coh_env[s_bg]))
    bg_mean = float(np.mean(coh_env[s_bg]))
    coh_z = (coh_env - bg_mean) / (bg_std + 1e-12)

    merger_peak_z = float(np.max(coh_z[merger_idx - int(0.05 * fs) : merger_idx + int(0.05 * fs)]))

    # 2b. Post-merger Planck-seam echo search: t in [merger + 20ms, merger + 500ms]
    #     For M_f = 63.1 M_sun, 4*G*M_f/c^3 * ln(R_s / l_P) ~ 72 ms (Abedi/Cardoso scale)
    echo_start = merger_idx + int(0.020 * fs)
    echo_end = merger_idx + int(0.500 * fs)
    echo_seg = coh_z[echo_start:echo_end]
    echo_max_idx = int(np.argmax(echo_seg))
    echo_max_z = float(echo_seg[echo_max_idx])
    echo_max_dt_ms = (echo_start + echo_max_idx - merger_idx) * 1000.0 / fs

    # Exact 200-trial off-source time-slide null on the SAME real LIGO noise!
    rng = np.random.default_rng(20270102)
    win_echo_len = echo_end - echo_start
    null_max_zs = []
    for _ in range(200):
        # Pick random start inside off-source regions [2s..11s] or [20s..29s]
        if rng.random() < 0.5:
            i0 = int(rng.integers(int(2.0 * fs), int(10.5 * fs)))
        else:
            i0 = int(rng.integers(int(20.0 * fs), int(28.5 * fs)))
        # Also apply an independent unphysical time-slide to L1 (> 0.5 s)
        slide = int(rng.integers(int(0.5 * fs), int(5.0 * fs)))
        seg_h = h1_w[i0 : i0 + win_echo_len]
        start = (i0 + slide) % (len(l1_aligned)-win_echo_len)
        while start < merger_idx+int(fs) and start+win_echo_len > merger_idx-int(fs):
            slide = int(rng.integers(int(.5*fs),int(5*fs)))
            start = (i0 + slide) % (len(l1_aligned)-win_echo_len)
        seg_l = l1_aligned[start:start+win_echo_len]
        env_null = np.convolve(seg_h * seg_l, kernel, mode="same")
        z_null = (env_null - bg_mean) / (bg_std + 1e-12)
        null_max_zs.append(float(np.max(z_null)))

    np.savetxt(OUT_DIR/"echo_null.tsv", null_max_zs, fmt="%.10g")
    echo_empirical_p = float((1 + sum(1 for v in null_max_zs if v >= echo_max_z)) / (len(null_max_zs) + 1))

    # 2c. Observable 5 on post-merger residual: sign-bit 8-mer diversity +
    #     Takens delay-embedding ReversibleTopologicalPeeler vs off-source!
    # Anti-alias before decimation. Apply the same filter to both windows.
    def window(start):
        pad = 600
        return signal.resample_poly(h1_w[start-pad:start+int(1.5*fs)+pad],1,6)[100:-100]
    pm_h1_ds,bg_h1_ds = window(echo_start),window(int(4*fs))
    pm_bits = "".join("1" if v >= 0 else "0" for v in pm_h1_ds)
    bg_bits = "".join("1" if v >= 0 else "0" for v in bg_h1_ds)
    pm_8mers = len({pm_bits[i : i + 8] for i in range(len(pm_bits) - 7)})
    bg_8mers = len({bg_bits[i : i + 8] for i in range(len(bg_bits) - 7)})

    # Takens 5D delay embedding on post-merger vs off-source background
    def takens_peel_count(sig: np.ndarray, dim: int = 5, tau: int = 2) -> int:
        n_rows = len(sig) - (dim - 1) * tau
        mat = np.column_stack([sig[i * tau : i * tau + n_rows] for i in range(dim)])
        mat = (mat - mat.mean(axis=0)) / (mat.std(axis=0) + 1e-12)
        p = ReversibleTopologicalPeeler(alpha=0.05, max_manifolds=8, gate="bh_fdr")
        p.fit(mat)
        return len(getattr(p, "manifolds_", []))

    pm_takens_manifolds = takens_peel_count(pm_h1_ds)
    bg_takens_manifolds = takens_peel_count(bg_h1_ds)

    return {
        "event": "GW150914 (real 4096 Hz H1 & L1 strain)",
        "detected_h1_l1_lag_ms": round(best_lag * 1000.0 / fs, 3),
        "detected_h1_l1_merger_corr": round(best_corr, 4),
        "merger_coherent_peak_z": round(merger_peak_z, 2),
        "post_merger_search_window_ms": [20.0, 500.0],
        "post_merger_max_echo_z": round(echo_max_z, 2),
        "post_merger_max_echo_dt_ms": round(echo_max_dt_ms, 2),
        "offsource_200_timeslide_null_mean_max_z": round(float(np.mean(null_max_zs)), 2),
        "offsource_200_timeslide_null_95pct_z": round(float(np.percentile(null_max_zs, 95)), 2),
        "post_merger_echo_empirical_p": round(echo_empirical_p, 4),
        "observable5_post_merger_8mers_of_256": pm_8mers,
        "observable5_offsource_8mers_of_256": bg_8mers,
        "observable5_post_merger_takens_manifolds": pm_takens_manifolds,
        "observable5_offsource_takens_manifolds": bg_takens_manifolds,
    }


# ============================================================================
# TRACK 3: NASA EXOPLANET ARCHIVE (6,488 REAL PLANETS, CHRONOLOGICAL SPLIT)
# ============================================================================
def unseen_hosts(rows, raw):
    host = {r["pl_name"]:r["hostname"] for r in raw}
    rows = sorted(rows,key=lambda x:(x[0],x[1]))
    test = [x for x in rows if x[0]>=2022]
    later = {host[x[1]] for x in test}
    train = [x for x in rows if x[0]<2022 and host[x[1]] not in later]
    groups = [host[x[1]] for x in train]
    assert not later.intersection(groups) and all(groups) and all(later)
    return train,test,groups

def run_track3_exoplanets() -> Dict[str, Any]:
    raw = json.loads((DATA_DIR / "nasa_exoplanets.json").read_text())
    # Catalog-derived estimates of mass can be circular when radius predicts mass.

    # 3a. Orbital law discovery: log10(P) from log10(a), log10(M_star), e, st_teff, st_met
    orb_rows = []
    for r in raw:
        vals = [r.get(k) for k in ("disc_year", "pl_orbper", "pl_orbsmax", "st_mass", "st_teff", "st_met")]
        if all(v is not None for v in vals):
            yr, P, a, ms, teff, met = [float(v) for v in vals]
            ecc = float(r["pl_orbeccen"]) if r.get("pl_orbeccen") is not None else 0.0
            if P > 0 and a > 0 and ms > 0 and teff > 0:
                orb_rows.append((yr, r.get("pl_name", ""), math.log10(P), math.log10(a), math.log10(ms), ecc, teff / 5778.0, met))

    tr_o,va_o,groups_o = unseen_hosts(orb_rows,raw)
    f_orb = ["log10_a", "log10_Mstar", "ecc", "Teff_sun", "FeH"]
    X_tr_o = np.array([x[3:] for x in tr_o], dtype=float)
    y_tr_o = np.array([x[2] for x in tr_o], dtype=float)
    X_va_o = np.array([x[3:] for x in va_o], dtype=float)
    y_va_o = np.array([x[2] for x in va_o], dtype=float)

    res_orb = run_umgp_and_session(
        "NASA_Exoplanet_Kepler_logP",
        X_tr_o, y_tr_o, X_va_o, y_va_o,
        f_orb, seed=201, groups=groups_o,
    )
    resid_o = res_orb.pop("_resid_val")
    res_orb.pop("_san_pred_val")
    # Also check exact Kepler residual log10(P_yr) - (1.5*log10(a) - 0.5*log10(M))
    kepler_pred = 1.5 * X_va_o[:, 0] - 0.5 * X_va_o[:, 1] + math.log10(365.25)
    res_orb["exact_kepler_3rd_law_r2_val"] = round(r2_score(y_va_o, kepler_pred), 5)
    res_orb["san_minus_kepler_rms_dex"] = round(float(np.sqrt(np.mean((y_va_o - kepler_pred) ** 2))), 5)
    res_orb["n_outliers_gt_0p1_dex"] = int(np.sum(np.abs(resid_o) > 0.1))

    # 3b. Mass-Radius-Metallicity-Period black-box discovery (non-Keplerian physics!)
    mr_rows = []
    for r in raw:
        if r.get("pl_bmassprov") not in ("Mass","Msini"):
            continue
        vals = [r.get(k) for k in ("disc_year", "pl_bmasse", "pl_rade", "pl_orbper", "st_mass", "st_teff", "st_met")]
        if all(v is not None for v in vals):
            yr, mp, rp, P, ms, teff, met = [float(v) for v in vals]
            if mp > 0 and rp > 0 and P > 0 and ms > 0 and teff > 0:
                mr_rows.append((yr, r.get("pl_name", ""), math.log10(mp), math.log10(rp), math.log10(P), math.log10(ms), teff / 5778.0, met))

    tr_m,va_m,groups_m = unseen_hosts(mr_rows,raw)
    f_mr = ["log10_Rp", "log10_P", "log10_Mstar", "Teff_sun", "FeH"]
    X_tr_m = np.array([x[3:] for x in tr_m], dtype=float)
    y_tr_m = np.array([x[2] for x in tr_m], dtype=float)
    X_va_m = np.array([x[3:] for x in va_m], dtype=float)
    y_va_m = np.array([x[2] for x in va_m], dtype=float)

    res_mr = run_umgp_and_session(
        "NASA_Exoplanet_Mass_Radius_Metallicity",
        X_tr_m, y_tr_m, X_va_m, y_va_m,
        f_mr, seed=202, groups=groups_m,
    )
    resid_mr = res_mr.pop("_resid_val")
    res_mr.pop("_san_pred_val")

    # Test radius-valley nonlinearity in peeled residual (Fulton gap ~1.8 R_earth => log10(R) ~ 0.255)
    logR_va = X_va_m[:, 0]
    rocky_mask = logR_va < math.log10(1.8)
    subnep_mask = (logR_va >= math.log10(1.8)) & (logR_va < math.log10(6.0))
    giant_mask = logR_va >= math.log10(6.0)
    res_mr["peeled_residual_mean_by_regime_dex"] = {
        "rocky_lt_1p8Re": round(float(np.mean(resid_mr[rocky_mask])), 4) if np.any(rocky_mask) else None,
        "subneptune_1p8_to_6Re": round(float(np.mean(resid_mr[subnep_mask])), 4) if np.any(subnep_mask) else None,
        "giant_ge_6Re": round(float(np.mean(resid_mr[giant_mask])), 4) if np.any(giant_mask) else None,
    }

    # Blind ReversibleTopologicalPeeler on standardized 6D exoplanet manifold
    M_exo = np.column_stack([y_va_m, X_va_m])
    M_exo_std = (M_exo - M_exo.mean(axis=0)) / (M_exo.std(axis=0) + 1e-12)
    p_exo = ReversibleTopologicalPeeler(alpha=0.05, max_manifolds=10, gate="bh_fdr")
    p_exo.fit(M_exo_std)

    rng = np.random.default_rng(202703)
    M_exo_null = np.column_stack([rng.permutation(M_exo_std[:, j]) for j in range(M_exo_std.shape[1])])
    p_exo_null = ReversibleTopologicalPeeler(alpha=0.05, max_manifolds=10, gate="bh_fdr")
    p_exo_null.fit(M_exo_null)

    return {
        "total_archive_planets": len(raw),
        "orbital_law_track": res_orb,
        "mass_radius_metallicity_track": res_mr,
        "unseen_2022_2026_peeler_real_manifolds": len(getattr(p_exo, "manifolds_", [])),
        "unseen_2022_2026_peeler_null_manifolds": len(getattr(p_exo_null, "manifolds_", [])),
    }


def main() -> None:
    print("Running Track 1: GWOSC GWTC (492 real mergers)...", flush=True)
    t1 = run_track1_gwtc()
    print("Running Track 2: Real LIGO H1/L1 4096 Hz Strain (GW150914)...", flush=True)
    t2 = run_track2_gw150914_strain()
    print("Running Track 3: Real NASA Exoplanet Archive (6,488 planets)...", flush=True)
    t3 = run_track3_exoplanets()

    summary = {
        "track1_gwtc_mergers": t1,
        "track2_gw150914_raw_strain": t2,
        "track3_nasa_exoplanets": t3,
    }
    out_file = OUT_DIR / "astro_blackbox_discovery_results.json"
    out_file.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
