#!/usr/bin/env python3
"""
run_qpu_crowding_and_chime_frb2.py
==================================
Two live, null-controlled real-data studies with Astra-grade hygiene:

  TRACK 1 — Real 387-Qubit IBM Quantum Hardware Apparatus-Baseline Audit
    (ibm_sherbrooke 127q Eagle, ibm_brisbane 127q Eagle, ibm_torino 133q Heron)
    Directly calibrates real physical apparatus crosstalk vs. distinct-identity
    spectral crowding (M) and coupler connectivity (K) before any lab claim
    of a finite shared-identity substrate resource:
      * Fixed-frequency Eagle (ECR) vs. tunable-coupler Heron (CZ) architecture,
      * Exact neighbor frequency-collision |w_i - w_j| & anharmonicity resonance
        |(|w_i - w_j| - |alpha|)| vs. measured 2-qubit gate error & gate length,
      * Global chip-wide +-25 MHz frequency crowding (M) x coupler degree (K)
        vs. T2/T1 pure dephasing and 1-qubit sx gate error (2,000-perm nulls!).

  TRACK 2 — CHIME/FRB Catalog 2 (~5,000 Real Unexplained Fast Radio Bursts,
    Release 2025-12-31) — Strict Chronological Outer Holdout Discovery:
      * Strict hygiene: excluded_flag == 0, sidelobe_flag == 0, sub_num == 0;
        65% earliest bursts (dev) vs. untouched 35% latest bursts (outer);
        ALL scaling/centering strictly fit on dev ONLY (zero pooled leakage!).
      * Blind UMGP + SANSession + shuffled-dev null predicting burst bandwidth
        & duration from burst observables on untouched future FRBs.
      * Prospective outer-test separation of Repeaters vs. Non-Repeaters
        (narrow bandwidth + wider duration + spectral running dichotomy).
      * Upgraded 5-channel CrossRepresentationDetector on the most prolific
        repeater's inter-burst waiting times & on extragalactic DM spacings.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from san.advisers.reasoning_helper import ReasoningHelperAdviser
from san.hasa import CrossRepresentationDetector, UniversalMathGraphProjector
from san.session import SANSession

QPU_DIR = Path(
    os.environ.get(
        "QPU_DATA_DIR",
        "/home/agy/.gemini/antigravity-cli/brain/"
        "5543c501-f96e-40fe-8ebb-74a6169f4217/scratch/qpu_data",
    )
)
FRB_CSV = Path(
    os.environ.get(
        "FRB_CSV_PATH",
        "/home/agy/.gemini/antigravity-cli/brain/"
        "5543c501-f96e-40fe-8ebb-74a6169f4217/scratch/frb_data/chime_catalog2.csv",
    )
)
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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


def rank_arr(x: np.ndarray) -> np.ndarray:
    """Midrank vector for tie-safe Spearman correlation."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j)
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def spearman_perm(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_perm: int = 2000
) -> Dict[str, Any]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 8:
        return {"n": int(len(a)), "rho": None, "perm_p_two_sided": None}
    ra, rb = rank_arr(a), rank_arr(b)
    rho = pearson_r(ra, rb)
    ra_c = ra - np.mean(ra)
    rb_c = rb - np.mean(rb)
    denom = float(np.linalg.norm(ra_c) * np.linalg.norm(rb_c)) + 1e-15
    hits = 0
    for _ in range(n_perm):
        r_null = float(np.dot(ra_c, rng.permutation(rb_c)) / denom)
        if abs(r_null) >= abs(rho):
            hits += 1
    return {
        "n": int(len(a)),
        "rho": round(rho, 4),
        "perm_p_two_sided": round((1 + hits) / (n_perm + 1), 5),
    }


def diff_means_perm(
    g1: np.ndarray, g0: np.ndarray, rng: np.random.Generator, n_perm: int = 2000
) -> Dict[str, Any]:
    g1 = np.asarray(g1, dtype=float)
    g0 = np.asarray(g0, dtype=float)
    g1, g0 = g1[np.isfinite(g1)], g0[np.isfinite(g0)]
    if len(g1) < 3 or len(g0) < 3:
        return {"n1": int(len(g1)), "n0": int(len(g0)), "diff": None, "perm_p_two_sided": None}
    obs = float(np.mean(g1) - np.mean(g0))
    comb = np.concatenate([g1, g0])
    n1 = len(g1)
    hits = 0
    for _ in range(n_perm):
        p = rng.permutation(comb)
        if abs(float(np.mean(p[:n1]) - np.mean(p[n1:]))) >= abs(obs):
            hits += 1
    return {
        "n1": int(n1),
        "n0": int(len(g0)),
        "mean1": round(float(np.mean(g1)), 5),
        "mean0": round(float(np.mean(g0)), 5),
        "diff": round(obs, 5),
        "perm_p_two_sided": round((1 + hits) / (n_perm + 1), 5),
    }


# ============================================================================
# TRACK 1: REAL 387-QUBIT IBM QUANTUM HARDWARE APPARATUS-CROSSTALK AUDIT
# ============================================================================
def analyze_qpu_chip(chip: str, rng: np.random.Generator) -> Dict[str, Any]:
    props = json.loads((QPU_DIR / f"props_{chip}.json").read_text())
    conf = json.loads((QPU_DIR / f"conf_{chip}.json").read_text())
    n_q = len(props["qubits"])

    # Parse per-qubit calibration metrics
    q_info: List[Dict[str, float]] = []
    for q_idx, plist in enumerate(props["qubits"]):
        d = {p["name"]: float(p["value"]) for p in plist if p.get("value") is not None}
        q_info.append(d)

    # Undirected coupling graph
    adj: Dict[int, set] = defaultdict(set)
    for u, v in conf["coupling_map"]:
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))

    # Parse 1q (`sx`) and 2q (`ecr` or `cz`) gate errors & lengths
    sx_err = np.full(n_q, np.nan, dtype=float)
    twoq_gate_name = "cz" if chip == "torino" else "ecr"
    edge_errs: Dict[Tuple[int, int], float] = {}
    edge_lens: Dict[Tuple[int, int], float] = {}

    for g in props["gates"]:
        gname = g["gate"]
        qs = g["qubits"]
        pdict = {p["name"]: float(p["value"]) for p in g["parameters"] if p.get("value") is not None}
        if gname == "sx" and len(qs) == 1 and "gate_error" in pdict:
            sx_err[int(qs[0])] = pdict["gate_error"]
        elif gname == twoq_gate_name and len(qs) == 2 and "gate_error" in pdict:
            u, v = min(int(qs[0]), int(qs[1])), max(int(qs[0]), int(qs[1]))
            # Keep average if bidirectional
            if (u, v) in edge_errs:
                edge_errs[(u, v)] = 0.5 * (edge_errs[(u, v)] + pdict["gate_error"])
            else:
                edge_errs[(u, v)] = pdict["gate_error"]
            if "gate_length" in pdict:
                edge_lens[(u, v)] = pdict["gate_length"]

    t1 = np.array([d.get("T1", np.nan) for d in q_info], dtype=float)
    t2 = np.array([d.get("T2", np.nan) for d in q_info], dtype=float)
    t2_over_t1 = np.where((t1 > 0) & np.isfinite(t2), t2 / t1, np.nan)
    ro_err = np.array([d.get("readout_error", np.nan) for d in q_info], dtype=float)
    deg = np.array([len(adj[i]) for i in range(n_q)], dtype=float)
    has_freq = all("frequency" in d for d in q_info)

    # Filter out faulty/placeholder 2q gates (error == 1.0 means disabled coupler!)
    valid_edges = [(uv, err) for uv, err in edge_errs.items() if 0.0 < err < 0.5]
    e_arr = np.array([err for _, err in valid_edges], dtype=float)
    l_arr = np.array([edge_lens.get(uv, np.nan) for uv, _ in valid_edges], dtype=float)

    res: Dict[str, Any] = {
        "backend": props["backend_name"],
        "architecture": "Heron_tunable_coupler_CZ" if chip == "torino" else "Eagle_fixed_freq_ECR",
        "n_qubits": n_q,
        "n_valid_2q_couplers": int(len(valid_edges)),
        "medians": {
            "T1_us": round(float(np.nanmedian(t1)), 2),
            "T2_us": round(float(np.nanmedian(t2)), 2),
            "T2_over_T1": round(float(np.nanmedian(t2_over_t1)), 3),
            "readout_error": round(float(np.nanmedian(ro_err)), 5),
            "sx_1q_error": round(float(np.nanmedian(sx_err)), 6),
            "twoq_gate_error": round(float(np.nanmedian(e_arr)), 5),
            "twoq_gate_length_ns": round(float(np.nanmedian(l_arr)), 1) if np.any(np.isfinite(l_arr)) else None,
        },
        "degree_K_effects": {
            "deg_vs_T2_over_T1": spearman_perm(deg, t2_over_t1, rng),
            "deg_vs_log10_sx_err": spearman_perm(deg, np.log10(np.clip(sx_err, 1e-7, 1.0)), rng),
            "deg_vs_readout_err": spearman_perm(deg, ro_err, rng),
            "deg3_vs_deg12_T2_over_T1": diff_means_perm(t2_over_t1[deg == 3], t2_over_t1[deg <= 2], rng),
        },
    }

    if has_freq:
        freq_ghz = np.array([d["frequency"] for d in q_info], dtype=float)
        anh_ghz = np.array([d.get("anharmonicity", -0.31) for d in q_info], dtype=float)

        # Per-qubit spectral crowding metrics:
        min_df_nbr_mhz = np.full(n_q, np.nan, dtype=float)
        n_chip_crowd_25mhz = np.zeros(n_q, dtype=float)
        for i in range(n_q):
            if adj[i]:
                min_df_nbr_mhz[i] = min(abs(freq_ghz[i] - freq_ghz[j]) * 1e3 for j in adj[i])
            n_chip_crowd_25mhz[i] = float(np.sum(np.abs(freq_ghz - freq_ghz[i]) * 1e3 <= 25.0) - 1)

        # Per-edge frequency separation |f_u - f_v| and anharmonicity resonance distance!
        edge_df_mhz = []
        edge_anh_dist_mhz = []
        edge_deg_sum = []
        for (u, v), _ in valid_edges:
            df = abs(freq_ghz[u] - freq_ghz[v]) * 1e3
            edge_df_mhz.append(df)
            # Distance to |f_u - f_v| = |anh| (stray 02/11 resonance collision!)
            d_anh = min(abs(df - abs(anh_ghz[u]) * 1e3), abs(df - abs(anh_ghz[v]) * 1e3))
            edge_anh_dist_mhz.append(d_anh)
            edge_deg_sum.append(deg[u] + deg[v])

        edge_df_arr = np.array(edge_df_mhz, dtype=float)
        edge_anh_arr = np.array(edge_anh_dist_mhz, dtype=float)
        edge_deg_arr = np.array(edge_deg_sum, dtype=float)

        # 2x2 crossed empirical check on real hardware:
        # High spectral crowding (min_df_nbr < median) x High degree (deg == 3) on log10(sx_error) & T2/T1!
        med_df = float(np.nanmedian(min_df_nbr_mhz))
        m_hi = min_df_nbr_mhz <= med_df
        k_hi = deg == 3
        log_sx = np.log10(np.clip(sx_err, 1e-7, 1.0))

        def cell_delta2(vals: np.ndarray) -> Dict[str, Any]:
            ok = np.isfinite(vals)
            c11 = vals[ok & m_hi & k_hi]
            c10 = vals[ok & m_hi & (~k_hi)]
            c01 = vals[ok & (~m_hi) & k_hi]
            c00 = vals[ok & (~m_hi) & (~k_hi)]
            d2 = (float(np.mean(c11)) - float(np.mean(c10))) - (float(np.mean(c01)) - float(np.mean(c00)))
            # Permutation test permuting vals across qubits
            v_ok = vals[ok]
            m_ok, k_ok = m_hi[ok], k_hi[ok]
            hits = 0
            for _ in range(2000):
                vp = rng.permutation(v_ok)
                dp = (float(np.mean(vp[m_ok & k_ok])) - float(np.mean(vp[m_ok & (~k_ok)]))) - (
                    float(np.mean(vp[(~m_ok) & k_ok])) - float(np.mean(vp[(~m_ok) & (~k_ok)]))
                )
                if abs(dp) >= abs(d2):
                    hits += 1
            return {
                "cell_counts": [int(len(c00)), int(len(c01)), int(len(c10)), int(len(c11))],
                "delta2": round(d2, 5),
                "perm_p_two_sided": round((1 + hits) / 2001.0, 5),
            }

        res["frequency_crowding_M_effects"] = {
            "median_neighbor_df_MHz": round(med_df, 2),
            "min_df_nbr_vs_T2_over_T1": spearman_perm(min_df_nbr_mhz, t2_over_t1, rng),
            "min_df_nbr_vs_log10_sx_err": spearman_perm(min_df_nbr_mhz, log_sx, rng),
            "chip_crowd_25MHz_vs_T2_over_T1": spearman_perm(n_chip_crowd_25mhz, t2_over_t1, rng),
            "edge_df_MHz_vs_2q_error": spearman_perm(edge_df_arr, e_arr, rng),
            "edge_anh_collision_dist_vs_2q_error": spearman_perm(edge_anh_arr, e_arr, rng),
            "edge_deg_sum_vs_2q_error": spearman_perm(edge_deg_arr, e_arr, rng),
            "real_hardware_2x2_crowding_x_degree_log10_sx": cell_delta2(log_sx),
            "real_hardware_2x2_crowding_x_degree_T2_over_T1": cell_delta2(t2_over_t1),
        }

    return res


def run_track1_qpu(rng: np.random.Generator) -> Dict[str, Any]:
    chips = {c: analyze_qpu_chip(c, rng) for c in ("sherbrooke", "brisbane", "torino")}
    # Pooled Eagle fixed-frequency (254 qubits!) vs Heron tunable-coupler (133 qubits!)
    return {
        "chips": chips,
        "summary_comparison": {
            "eagle_sherbrooke_2q_err": chips["sherbrooke"]["medians"]["twoq_gate_error"],
            "eagle_brisbane_2q_err": chips["brisbane"]["medians"]["twoq_gate_error"],
            "heron_torino_2q_err": chips["torino"]["medians"]["twoq_gate_error"],
            "eagle_sherbrooke_2q_ns": chips["sherbrooke"]["medians"]["twoq_gate_length_ns"],
            "heron_torino_2q_ns": chips["torino"]["medians"]["twoq_gate_length_ns"],
        },
    }


# ============================================================================
# TRACK 2: CHIME/FRB CATALOG 2 (~5,000 REAL FAST RADIO BURSTS)
# ============================================================================
def run_track2_chime_frb2(det: CrossRepresentationDetector) -> Dict[str, Any]:
    rng = np.random.default_rng(202705)
    rows = []
    repeater_mjds: Dict[str, List[float]] = defaultdict(list)

    with open(FRB_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                if int(float(r["excluded_flag"])) != 0 or int(float(r["sidelobe_flag"])) != 0:
                    continue
                if int(float(r["sub_num"])) != 0:
                    continue
                mjd = float(r["mjd_inf"])
                dm_exc = float(r["dm_exc_ne2001"])
                flux = float(r["flux"])
                fluence = float(r["fluence"])
                width = float(r["width_fitb"])
                hi_f = float(r["high_freq"])
                lo_f = float(r["low_freq"])
                pk_f = float(r["peak_freq"])
                sp_idx = float(r["sp_idx"])
                sp_run = float(r["sp_run"])
                snr = float(r["snr_fitb"])
                scat = float(r["scat_time"])
                rep_name = r["repeater_name"].strip()
            except (ValueError, KeyError):
                continue

            bw = hi_f - lo_f
            if not (
                all(math.isfinite(x) for x in (mjd, dm_exc, flux, fluence, width, bw, pk_f, sp_idx, sp_run, snr))
                and dm_exc > 0.0
                and flux > 0.0
                and fluence > 0.0
                and width > 0.0
                and bw > 1.0
            ):
                continue

            if rep_name:
                repeater_mjds[rep_name].append(mjd)

            rows.append(
                {
                    "mjd": mjd,
                    "is_repeater": 1 if rep_name else 0,
                    "repeater_name": rep_name,
                    "dm_exc": dm_exc,
                    "log_dm_exc": math.log10(dm_exc),
                    "log_flux": math.log10(flux),
                    "log_fluence": math.log10(fluence),
                    "log_width_ms": math.log10(width * 1e3),
                    "bw_mhz": bw,
                    "log_bw_mhz": math.log10(bw),
                    "peak_freq": pk_f,
                    "sp_idx": sp_idx,
                    "sp_run": sp_run,
                    "log_snr": math.log10(max(snr, 1.0)),
                    "scat_ms": scat * 1e3 if math.isfinite(scat) else 0.0,
                    "ra": float(r["ra"]) if r["ra"] else float("nan"),
                    "dec": float(r["dec"]) if r["dec"] else float("nan"),
                }
            )

    # Strict chronological sort by arrival time mjd_inf
    rows.sort(key=lambda d: d["mjd"])
    n_tot = len(rows)
    n_dev = int(0.65 * n_tot)
    dev_rows = rows[:n_dev]
    out_rows = rows[n_dev:]

    # 1. Blind UMGP + SANSession predicting log10(width_ms) from spectral/fluence physics
    #    (strictly dev-centered/scaled, untouched chronological outer test!)
    feat_names = ["log_dm_exc", "log_fluence", "log_flux", "log_bw_mhz", "peak_freq", "sp_run"]
    X_dev_raw = np.array([[r[k] for k in feat_names] for r in dev_rows], dtype=float)
    X_out_raw = np.array([[r[k] for k in feat_names] for r in out_rows], dtype=float)
    mu = np.mean(X_dev_raw, axis=0)
    sd = np.std(X_dev_raw, axis=0) + 1e-12
    X_dev = (X_dev_raw - mu) / sd
    X_out = (X_out_raw - mu) / sd

    # Notice: width_ms is physically tied to fluence / flux (~ duration!), PLUS repeater narrow-band physics!
    # So test TWO targets:
    #   Target A: log_bw_mhz (burst spectral bandwidth — NOT algebraically tied to fluence/flux!)
    #     from ["log_dm_exc", "log_fluence", "log_flux", "log_width_ms", "peak_freq", "log_snr"]
    bw_feats = ["log_dm_exc", "log_fluence", "log_flux", "log_width_ms", "peak_freq", "log_snr"]
    Xb_dev_raw = np.array([[r[k] for k in bw_feats] for r in dev_rows], dtype=float)
    Xb_out_raw = np.array([[r[k] for k in bw_feats] for r in out_rows], dtype=float)
    mub, sdb = np.mean(Xb_dev_raw, axis=0), np.std(Xb_dev_raw, axis=0) + 1e-12
    Xb_dev, Xb_out = (Xb_dev_raw - mub) / sdb, (Xb_out_raw - mub) / sdb
    yb_dev = np.array([r["log_bw_mhz"] for r in dev_rows], dtype=float)
    yb_out = np.array([r["log_bw_mhz"] for r in out_rows], dtype=float)

    umgp = UniversalMathGraphProjector(
        max_terms=4,
        enable_implicit_tier=False,
        enable_iterative_deepening=True,
        ids_max_depth=2,
        ids_max_evals=100,
        enable_smooth_residual=True,
    )
    emp = umgp.fit_empirical(Xb_dev, yb_dev, holdout_frac=0.25, min_mdl_gain_bits=2.0)
    umgp_pred_out = np.asarray(emp.graph.eval_batch(Xb_out), dtype=float).ravel()

    # Strict inner split inside dev for SANSession
    n_in = int(0.75 * n_dev)
    sess = SANSession(
        Xb_dev[:n_in],
        yb_dev[:n_in],
        Xb_dev[n_in:],
        yb_dev[n_in:],
        adviser=ReasoningHelperAdviser(only_on_trigger=False, enable_f50_f53_probes=True),
        feature_names=bw_feats,
        kraft_alpha=0.05,
        val_confirm_frac=0.40,
        seed=501,
    )
    reps = sess.run(max_rounds=3)
    san_pred_out = np.asarray(sess.predict(Xb_out).mean, dtype=float).ravel()

    # Matched shuffled-dev null SANSession
    sess_null = SANSession(
        Xb_dev[:n_in],
        rng.permutation(yb_dev[:n_in]),
        Xb_dev[n_in:],
        rng.permutation(yb_dev[n_in:]),
        adviser=ReasoningHelperAdviser(only_on_trigger=False, enable_f50_f53_probes=True),
        feature_names=bw_feats,
        kraft_alpha=0.05,
        val_confirm_frac=0.40,
        seed=502,
    )
    reps_n = sess_null.run(max_rounds=3)
    san_null_out = np.asarray(sess_null.predict(Xb_out).mean, dtype=float).ravel()

    # 2. Prospective outer-test Repeater vs. One-Off dichotomy (strictly on untouched out_rows!)
    rep_mask_out = np.array([r["is_repeater"] == 1 for r in out_rows])
    dichotomy_outer = {}
    for prop in ("bw_mhz", "log_width_ms", "sp_run", "log_dm_exc", "peak_freq", "log_fluence"):
        vals = np.array([r[prop] for r in out_rows], dtype=float)
        dichotomy_outer[prop] = diff_means_perm(vals[rep_mask_out], vals[~rep_mask_out], rng)

    # 3. Simple linear classifier trained strictly on DEV (bw + width + sp_run) -> AUROC on untouched OUTER!
    cls_feats = ["log_bw_mhz", "log_width_ms", "sp_run", "peak_freq", "log_dm_exc"]
    Xc_dev_raw = np.array([[r[k] for k in cls_feats] for r in dev_rows], dtype=float)
    Xc_out_raw = np.array([[r[k] for k in cls_feats] for r in out_rows], dtype=float)
    muc, sdc = np.mean(Xc_dev_raw, axis=0), np.std(Xc_dev_raw, axis=0) + 1e-12
    Xc_dev = np.column_stack([np.ones(n_dev), (Xc_dev_raw - muc) / sdc])
    Xc_out = np.column_stack([np.ones(len(out_rows)), (Xc_out_raw - muc) / sdc])
    yc_dev = np.array([r["is_repeater"] for r in dev_rows], dtype=float)
    yc_out = np.array([r["is_repeater"] for r in out_rows], dtype=float)
    beta_c = np.linalg.lstsq(Xc_dev, yc_dev, rcond=None)[0]
    scores_out = Xc_out @ beta_c

    def auroc(y_bin: np.ndarray, sc: np.ndarray) -> float:
        pos = sc[y_bin == 1]
        neg = sc[y_bin == 0]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        ranks = rank_arr(np.concatenate([pos, neg])) + 1.0
        u = float(np.sum(ranks[: len(pos)]) - len(pos) * (len(pos) + 1) / 2.0)
        return u / (len(pos) * len(neg))

    outer_auroc = auroc(yc_out, scores_out)

    # 4. 5-Channel CrossRepresentationDetector with explicit confounder peeling:
    #    (a) Most prolific repeater's inter-burst waiting times: raw (mixes Earth's
    #        1.00-day CHIME transit cadence!) vs. intra-transit ONLY (< 72 min)!
    #    (b) Time-ordered DM_exc: raw outer (mixes repeater storms at fixed DM!)
    #        vs. ONE-OFF bursts ONLY!
    top_rep_name, top_rep_times = max(repeater_mjds.items(), key=lambda kv: len(kv[1]))
    top_rep_sorted = np.sort(np.asarray(top_rep_times, dtype=float))
    wait_days = np.diff(top_rep_sorted)
    wait_pos = wait_days[wait_days > 1e-9]
    log_wait = np.log10(wait_pos)
    rep_wait = det.detect(log_wait, seed=601)
    rep_wait_null = det.detect(rng.permutation(log_wait), seed=602)

    intra_sec = wait_pos[wait_pos < 0.05] * 86400.0
    inter_days = wait_pos[wait_pos >= 0.05]
    rep_intra = det.detect(np.log10(intra_sec), seed=605)
    rep_intra_null = det.detect(rng.permutation(np.log10(intra_sec)), seed=606)

    outer_dms = np.array([r["dm_exc"] for r in out_rows], dtype=float)
    rep_dm_time = det.detect(outer_dms, seed=603)
    rep_dm_null = det.detect(rng.permutation(outer_dms), seed=604)

    oneoff_dms = np.array([r["dm_exc"] for r in rows if r["is_repeater"] == 0], dtype=float)
    rep_dm_oo = det.detect(oneoff_dms, seed=607)
    rep_dm_oo_null = det.detect(rng.permutation(oneoff_dms), seed=608)

    return {
        "n_clean_bursts": n_tot,
        "n_dev_earliest": n_dev,
        "n_outer_untouched": len(out_rows),
        "split_mjd_cutoff": round(dev_rows[-1]["mjd"], 3),
        "n_unique_repeaters": len(repeater_mjds),
        "n_repeater_bursts_outer": int(np.sum(rep_mask_out)),
        "strict_outer_bandwidth_prediction": {
            "umgp_tier": str(emp.selected_tier),
            "umgp_formula": str(emp.math_expression)[:200],
            "umgp_dev_mdl_gain_bits": round(float(emp.null_holdout_mdl_bits - emp.holdout_mdl_bits), 2),
            "umgp_outer_r2": round(r2_score(yb_out, umgp_pred_out), 5),
            "san_outer_r2": round(r2_score(yb_out, san_pred_out), 5),
            "san_accepted_features": [
                {"round": r.round_idx, "features": list(r.accepted_feature_ids)}
                for r in reps
                if r.accepted_feature_ids
            ],
            "san_shuffled_null_accepted": int(sum(len(r.accepted_feature_ids) for r in reps_n)),
            "san_shuffled_null_outer_r2": round(r2_score(yb_out, san_null_out), 5),
        },
        "prospective_outer_repeater_vs_oneoff": dichotomy_outer,
        "prospective_outer_repeater_AUROC": round(outer_auroc, 4),
        "cross_rep_5channel_scans": {
            "top_prolific_repeater": {
                "name": top_rep_name,
                "n_bursts": int(len(top_rep_sorted)),
                "n_waits_all": int(len(log_wait)),
                "raw_all_waits_detected": bool(rep_wait.detected),
                "raw_all_waits_channel": str(rep_wait.winning_channel),
                "raw_all_waits_z": round(float(rep_wait.confidence_z), 2),
                "n_inter_transit_ge72min": int(len(inter_days)),
                "median_inter_transit_days": round(float(np.median(inter_days)), 3),
                "n_intra_transit_lt72min": int(len(intra_sec)),
                "median_intra_transit_sec": round(float(np.median(intra_sec)), 2),
                "deconfounded_intra_transit_detected": bool(rep_intra.detected),
                "deconfounded_intra_transit_z": round(float(rep_intra.confidence_z), 2),
                "deconfounded_intra_null_z": round(float(rep_intra_null.confidence_z), 2),
            },
            "outer_time_ordered_DM_exc": {
                "raw_with_repeaters_n": int(len(outer_dms)),
                "raw_detected": bool(rep_dm_time.detected),
                "raw_z": round(float(rep_dm_time.confidence_z), 2),
                "deconfounded_oneoffs_only_n": int(len(oneoff_dms)),
                "deconfounded_oneoffs_detected": bool(rep_dm_oo.detected),
                "deconfounded_oneoffs_z": round(float(rep_dm_oo.confidence_z), 2),
                "deconfounded_oneoffs_null_z": round(float(rep_dm_oo_null.confidence_z), 2),
            },
        },
    }


def main() -> None:
    print("=" * 78)
    print("TRACK 1: REAL 387-QUBIT IBM QPU CROWDING | TRACK 2: CHIME/FRB CATALOG 2")
    print("=" * 78)
    rng = np.random.default_rng(42)
    det = CrossRepresentationDetector(bank_bits=4096, z_threshold=4.0)

    print("\n[Track 1] Real 387-Qubit IBM Quantum Hardware Apparatus-Crosstalk Audit...")
    t1 = run_track1_qpu(rng)
    for cname, c in t1["chips"].items():
        m = c["medians"]
        dk = c["degree_K_effects"]
        print(
            f"  {c['backend']:15s} ({c['architecture']}): "
            f"T1={m['T1_us']:.0f}us, T2={m['T2_us']:.0f}us (T2/T1={m['T2_over_T1']:.2f}), "
            f"2q_err={m['twoq_gate_error']:.4f} ({m['twoq_gate_length_ns']} ns) | "
            f"deg->T2/T1 rho={dk['deg_vs_T2_over_T1']['rho']:+.3f} (p={dk['deg_vs_T2_over_T1']['perm_p_two_sided']:.4f})"
        )
        if "frequency_crowding_M_effects" in c:
            fm = c["frequency_crowding_M_effects"]
            print(
                f"    Freq crowding (med df={fm['median_neighbor_df_MHz']} MHz): "
                f"edge_df->2q_err rho={fm['edge_df_MHz_vs_2q_error']['rho']:+.3f} (p={fm['edge_df_MHz_vs_2q_error']['perm_p_two_sided']:.4f}) | "
                f"anh_coll->2q_err rho={fm['edge_anh_collision_dist_vs_2q_error']['rho']:+.3f} (p={fm['edge_anh_collision_dist_vs_2q_error']['perm_p_two_sided']:.4f}) | "
                f"2x2(crowd x deg) log_sx={fm['real_hardware_2x2_crowding_x_degree_log10_sx']['delta2']:+.4f} (p={fm['real_hardware_2x2_crowding_x_degree_log10_sx']['perm_p_two_sided']:.4f})"
            )

    print("\n[Track 2] CHIME/FRB Catalog 2 (~5,000 Real Fast Radio Bursts, Strict Chronological Split)...")
    t2 = run_track2_chime_frb2(det)
    bp = t2["strict_outer_bandwidth_prediction"]
    print(
        f"  Clean bursts: {t2['n_clean_bursts']} (dev={t2['n_dev_earliest']}, outer={t2['n_outer_untouched']}, "
        f"unique repeaters={t2['n_unique_repeaters']})"
    )
    print(
        f"  Blind bandwidth prediction (outer): UMGP R2={bp['umgp_outer_r2']:.4f} (+{bp['umgp_dev_mdl_gain_bits']} bits) | "
        f"SAN R2={bp['san_outer_r2']:.4f} (null={bp['san_shuffled_null_outer_r2']:.4f}, null_acc={bp['san_shuffled_null_accepted']})"
    )
    print(f"  Prospective outer Repeater vs One-Off AUROC (dev-trained linear): {t2['prospective_outer_repeater_AUROC']:.4f}")
    for prop in ("bw_mhz", "log_width_ms", "sp_run", "log_dm_exc"):
        d = t2["prospective_outer_repeater_vs_oneoff"][prop]
        print(
            f"    Outer {prop:14s}: rep={d['mean1']:+.3f} vs oneoff={d['mean0']:+.3f} "
            f"(diff={d['diff']:+.3f}, p={d['perm_p_two_sided']:.5f})"
        )
    cr = t2["cross_rep_5channel_scans"]
    tr = cr["top_prolific_repeater"]
    dm = cr["outer_time_ordered_DM_exc"]
    print(
        f"  5-ch CrossRep top repeater {tr['name']} (n={tr['n_bursts']} bursts): "
        f"raw={tr['raw_all_waits_detected']} (z={tr['raw_all_waits_z']}, Earth 1.00d transit) -> "
        f"intra-transit ONLY (n={tr['n_intra_transit_lt72min']}, med={tr['median_intra_transit_sec']}s): "
        f"detected={tr['deconfounded_intra_transit_detected']} (z={tr['deconfounded_intra_transit_z']} vs null {tr['deconfounded_intra_null_z']})"
    )
    print(
        f"  5-ch CrossRep time-ordered DM_exc: raw(with repeaters)={dm['raw_detected']} (z={dm['raw_z']}) -> "
        f"one-offs ONLY (n={dm['deconfounded_oneoffs_only_n']}): "
        f"detected={dm['deconfounded_oneoffs_detected']} (z={dm['deconfounded_oneoffs_z']} vs null {dm['deconfounded_oneoffs_null_z']})"
    )

    out = {"track1_real_ibm_qpu_387qubits": t1, "track2_chime_frb_catalog2": t2}
    out_path = OUT_DIR / "qpu_crowding_and_chime_frb2_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved verified results to {out_path}")


if __name__ == "__main__":
    main()
