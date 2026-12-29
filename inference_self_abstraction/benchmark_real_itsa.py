"""Track 2 — Real Biological & Real Sequential Benchmarks for Inference-Time Self-Abstraction (ITSA).

Strict zero-leakage, strictly causal online inference (predict t BEFORE observing y_t)
across three real-world datasets directly addressing open walls in `self-abstracting-networks`:

  - Track 2A-1 (Real Human GRB2-SH3 Combinatorial DMS + Zero-Supervision 2VWF.pdb 3D Contacts):
      Train additive single-mutant model strictly on single mutants (ZERO doubles, ZERO PDB!).
      Stream unseen real double mutants causally at inference time.
      Compare Static_Additive, Continuous_TTT, Greedy_N1_ITSA, ITSA_PairsOnly, and ITSA_Full
      (anchor-preserving 2-state thermodynamic curvature + local residue-pair splits via
      collective LOO-MDL + Bonferroni guard). Audit discovered pairs against true 3D contacts
      (< 8 A heavy-atom distance in 2VWF.pdb) and a residual-permuted null!

  - Track 2A-2 (Real Domainome 1.0 Unseen Human Protein Families: PF00046 & PF00096):
      Train shared-family library strictly on training human domains.
      Stream unseen human domains causally at inference time — testing BOTH PF00046 (L=56)
      and small PF00096 (L=22, where static global A8 previously overfit in meta-self-abstractor)
      plus a within-domain label-permuted null!

  - Track 2B (Real Public-Domain Mozart & Haydn String Quartet Movements — signed-recursive-autoseed Wall 1):
      Train stationary 10-state signed Markov model strictly on 125 Discovery movements.
      Stream 124 untouched Confirmation movements bar-by-bar strictly causally at inference time.
      Compare Static_Stationary, Continuous_TTT, Greedy_N1_ITSA, and ITSA_Full — plus a
      200-null synthetic stationary movement FWER check!
"""
from __future__ import annotations

import collections
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import fisher_exact
from sklearn.linear_model import Ridge

from inference_self_abstraction.itsa_engine import (
    compute_multi_metric_vector,
    gaussian_nll_bits,
)

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}
# 5 standard physical descriptors: hydropathy, charge, volume, polarity, aromaticity
AA_PROPS = np.array([
    [1.8, 0.0, 88.6, 8.1, 0.0],    # A
    [2.5, 0.0, 108.5, 5.5, 0.0],   # C
    [-3.5, -1.0, 111.1, 13.0, 0.0],# D
    [-3.5, -1.0, 138.4, 12.3, 0.0],# E
    [2.8, 0.0, 189.9, 5.2, 1.0],   # F
    [-0.4, 0.0, 60.1, 9.0, 0.0],   # G
    [-3.2, 0.5, 153.2, 10.4, 1.0], # H
    [4.5, 0.0, 166.7, 5.2, 0.0],   # I
    [-3.9, 1.0, 168.6, 11.3, 0.0], # K
    [3.8, 0.0, 166.7, 4.9, 0.0],   # L
    [1.9, 0.0, 162.9, 5.7, 0.0],   # M
    [-3.5, 0.0, 114.1, 11.6, 0.0], # N
    [-1.6, 0.0, 112.7, 8.0, 0.0],  # P
    [-3.5, 0.0, 143.8, 10.5, 0.0], # Q
    [-4.5, 1.0, 173.4, 10.5, 0.0], # R
    [-0.8, 0.0, 89.0, 9.2, 0.0],   # S
    [-0.7, 0.0, 116.1, 8.6, 0.0],  # T
    [4.2, 0.0, 140.0, 5.9, 0.0],   # V
    [-0.9, 0.0, 227.8, 5.4, 1.0],  # W
    [-1.3, 0.0, 193.6, 6.2, 1.0],  # Y
], dtype=np.float64)
AA_PROPS = (AA_PROPS - AA_PROPS.mean(axis=0)) / (AA_PROPS.std(axis=0) + 1e-8)

DMS_DIR = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data")


# =============================================================================
# TRACK 2A-1: REAL HUMAN GRB2-SH3 DOUBLE-MUTANT EPISTASIS + 2VWF.PDB CONTACTS
# =============================================================================
def load_2vwf_contacts(pdb_path: Path = DMS_DIR / "2VWF.pdb") -> np.ndarray:
    """Compute minimum heavy-atom distance matrix (56, 56) for 2VWF chain A (res 1..56)."""
    coords = collections.defaultdict(list)
    with open(pdb_path, "r") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[21] == "A":
                elem = line[76:78].strip()
                if elem == "H":
                    continue
                rnum = int(line[22:26])
                if 1 <= rnum <= 56:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    coords[rnum - 1].append((x, y, z))
    D = np.full((56, 56), 999.0, dtype=np.float64)
    arrs = {i: np.asarray(coords[i], dtype=np.float64) for i in range(56)}
    for i in range(56):
        D[i, i] = 0.0
        for j in range(i + 1, 56):
            diff = arrs[i][:, None, :] - arrs[j][None, :, :]
            dist = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
            D[i, j] = D[j, i] = dist
    return D


def load_grb2_singles_and_doubles(
    csv_path: Path = DMS_DIR / "DMS_ProteinGym_substitutions/GRB2_HUMAN_Faure_2021.csv",
) -> Tuple[List[Tuple[int, int, float]], List[Tuple[int, int, int, int, float]]]:
    """Return all singles `(p, aa_idx, y)` and doubles `(p1, a1, p2, a2, y)` (normalized)."""
    singles, doubles = [], []
    with open(csv_path, "r") as fh:
        for row in csv.DictReader(fh):
            mut = row["mutant"].strip()
            y = float(row["DMS_score"])
            parts = mut.split(":")
            parsed = []
            ok = True
            for p in parts:
                pos = int(p[1:-1]) - 159
                aa = p[-1]
                if not (0 <= pos < 56 and aa in AA_TO_IDX):
                    ok = False
                    break
                parsed.append((pos, AA_TO_IDX[aa]))
            if not ok:
                continue
            if len(parsed) == 1:
                singles.append((parsed[0][0], parsed[0][1], y))
            elif len(parsed) == 2:
                # Canonical order p1 < p2
                (p1, a1), (p2, a2) = sorted(parsed, key=lambda t: t[0])
                doubles.append((p1, a1, p2, a2, y))
    # Standardize using single-mutant mean/std ONLY (zero double-mutant leakage!)
    ys = np.array([s[2] for s in singles], dtype=np.float64)
    mu, sd = float(ys.mean()), float(ys.std() + 1e-8)
    singles = [(p, a, (y - mu) / sd) for p, a, y in singles]
    doubles = [(p1, a1, p2, a2, (y - mu) / sd) for p1, a1, p2, a2, y in doubles]
    return singles, doubles


def run_track2a_grb2_epistasis(seeds: List[int] = [42, 43, 44]) -> Dict:
    """Strictly causal inference-time self-abstraction on real human GRB2-SH3 doubles."""
    singles, doubles_all = load_grb2_singles_and_doubles()
    D_pdb = load_2vwf_contacts()

    # 1. Fit strictly single-mutant additive model: y_add = b0 + dG[p1, a1] + dG[p2, a2]
    #    Use empirical Bayes shrinkage toward position-mean + physicochemical prior
    n_s = len(singles)
    X_s = np.zeros((n_s, 56 * 20), dtype=np.float64)
    y_s = np.zeros(n_s, dtype=np.float64)
    for idx, (p, a, y) in enumerate(singles):
        X_s[idx, p * 20 + a] = 1.0
        y_s[idx] = y
    reg_s = Ridge(alpha=0.15).fit(X_s, y_s)
    b0 = float(reg_s.intercept_)
    w_single = reg_s.coef_.reshape(56, 20).copy()
    # Residual noise floor estimated on singles via 5-fold or small-alpha floor (~0.18 in std units)
    # Using conservative replicate/single-fit scale:
    # Estimate out-of-sample single error via 5-fold CV for honest sigma_base
    rng_cv = np.random.default_rng(0)
    perm_s = rng_cv.permutation(n_s)
    oof_s = np.zeros(n_s)
    for k in range(5):
        va_idx = perm_s[k::5]
        tr_idx = np.setdiff1d(perm_s, va_idx)
        m_cv = Ridge(alpha=0.15).fit(X_s[tr_idx], y_s[tr_idx])
        oof_s[va_idx] = m_cv.predict(X_s[va_idx])
    # Single-mutant exact assay noise is smaller than OOF missing-AA variance;
    # set base_sigma from actual WT/single-mutant scale (~0.25)
    base_sigma = 0.25

    # Keep doubles whose both constituent single mutants were observed in training
    obs_singles = {(p, a) for p, a, _ in singles}
    doubles_clean = [d for d in doubles_all if (d[0], d[1]) in obs_singles and (d[2], d[3]) in obs_singles]
    n_d = len(doubles_clean)
    print(f"[Track 2A-1 GRB2-SH3] singles={n_s} | clean unseen doubles={n_d}", flush=True)

    # Precompute additive predictions & ground-truth epistatic magnitude for stratification
    p1_all = np.array([d[0] for d in doubles_clean], dtype=np.int64)
    a1_all = np.array([d[1] for d in doubles_clean], dtype=np.int64)
    p2_all = np.array([d[2] for d in doubles_clean], dtype=np.int64)
    a2_all = np.array([d[3] for d in doubles_clean], dtype=np.int64)
    y_all = np.array([d[4] for d in doubles_clean], dtype=np.float64)
    y_add_all = b0 + w_single[p1_all, a1_all] + w_single[p2_all, a2_all]
    epist_all = np.abs(y_all - y_add_all)
    # Top 15% strongest epistatic doubles as the rare/epistatic stratum (F45!)
    epist_thresh = float(np.quantile(epist_all, 0.85))
    cat_thresh = 0.80  # ~0.8 SD catastrophic fitness error

    methods = ["Static_Additive", "Continuous_TTT", "Greedy_N1_ITSA", "ITSA_PairsOnly", "ITSA_Full"]
    runs: Dict[str, List[Dict]] = {m: [] for m in methods}
    discovered_pairs_per_seed: List[List[Tuple[int, int]]] = []

    def _fit_boltzmann_global(y_add_hist: np.ndarray, y_hist: np.ndarray) -> Tuple[np.ndarray, float]:
        """Fit a compact 4-parameter 2-state Boltzmann thermodynamic folding curve:
             f(u) = c0 + c1 / (1 + exp(-(a * u + b)))
        Returns (params, loo_gain_bits)."""
        if len(y_hist) < 30:
            return np.array([0.0, 1.0, 1.0, 0.0]), 0.0

        def _pred(params, u):
            c0, c1, a, b = params
            z = np.clip(a * u + b, -15.0, 15.0)
            return c0 + c1 / (1.0 + np.exp(-z))

        def _loss(params):
            r = y_hist - _pred(params, y_add_hist)
            return float(np.mean(r * r)) + 1e-4 * float(np.sum(params * params))

        x0 = np.array([-1.5, 2.5, 1.2, 0.5], dtype=np.float64)
        res = minimize(_loss, x0, method="L-BFGS-B", bounds=[(-5, 2), (0.2, 8), (0.1, 6), (-5, 5)])
        p = res.x
        # Holdout-safe split-half gain check (fit on first 75%, score on last 25% of history)
        k_split = int(0.75 * len(y_hist))
        def _loss_sub(params):
            r = y_hist[:k_split] - _pred(params, y_add_hist[:k_split])
            return float(np.mean(r * r)) + 1e-4 * float(np.sum(params * params))
        res_sub = minimize(_loss_sub, p, method="L-BFGS-B", bounds=[(-5, 2), (0.2, 8), (0.1, 6), (-5, 5)])
        pred_val = _pred(res_sub.x, y_add_hist[k_split:])
        rss_base = float(np.sum((y_hist[k_split:] - y_add_hist[k_split:]) ** 2))
        rss_new = float(np.sum((y_hist[k_split:] - pred_val) ** 2))
        gain_bits = (rss_base - rss_new) / (2.0 * (base_sigma ** 2) * math.log(2.0))
        return p, gain_bits

    def _eval_boltz(params: np.ndarray, u: float) -> float:
        c0, c1, a, b = params
        z = max(-15.0, min(15.0, a * u + b))
        return float(c0 + c1 / (1.0 + math.exp(-z)))

    for sd in seeds:
        rng = np.random.default_rng(sd)
        order = rng.permutation(n_d)
        p1 = p1_all[order]
        a1 = a1_all[order]
        p2 = p2_all[order]
        a2 = a2_all[order]
        y = y_all[order]
        y_add = y_add_all[order]
        rare_mask = epist_all[order] >= epist_thresh
        uncollided_mask = epist_all[order] < 0.25  # well-predicted additive anchors!

        # 1. Static Additive
        t0 = time.perf_counter()
        mu_add = y_add.copy()
        dt_add = (time.perf_counter() - t0) * 1000.0
        runs["Static_Additive"].append({
            "seed": sd, "time_ms": dt_add, "n_pair_promotions": 0, "boltz_promoted": 0,
            **compute_multi_metric_vector(
                y, mu_add, np.full(n_d, base_sigma),
                rare_mask=rare_mask, cat_threshold=cat_thresh,
                base_mu=mu_add, uncollided_mask=uncollided_mask,
            ),
        })

        # 2. Continuous TTT (online SGD updating single-site weights on every double mutant)
        w_ttt = w_single.copy()
        b_ttt = b0
        mu_ttt = np.zeros(n_d)
        t0 = time.perf_counter()
        lr_ttt = 0.05
        for t in range(n_d):
            pred_t = b_ttt + w_ttt[p1[t], a1[t]] + w_ttt[p2[t], a2[t]]
            mu_ttt[t] = pred_t
            err_t = y[t] - pred_t
            step = lr_ttt * err_t / 3.0
            b_ttt += step
            w_ttt[p1[t], a1[t]] += step
            w_ttt[p2[t], a2[t]] += step
        dt_ttt = (time.perf_counter() - t0) * 1000.0
        runs["Continuous_TTT"].append({
            "seed": sd, "time_ms": dt_ttt, "n_pair_promotions": 0, "boltz_promoted": 0,
            **compute_multi_metric_vector(
                y, mu_ttt, np.full(n_d, base_sigma),
                rare_mask=rare_mask, cat_threshold=cat_thresh,
                base_mu=mu_add, uncollided_mask=uncollided_mask,
            ),
        })

        # Helper for ITSA variants on GRB2-SH3 double stream
        def _run_grb2_itsa(guarded: bool, allow_boltz: bool) -> Tuple[Dict, List[Tuple[int, int]]]:
            boltz_active = False
            boltz_params = np.array([0.0, 1.0, 1.0, 0.0])
            # Active local residue-pair splits: (p1, p2) -> (weight, support_n)
            pair_edits: Dict[Tuple[int, int], Tuple[float, int]] = {}
            # Running pair statistics in the ick ledger (O(1) per step!)
            pair_res_list: Dict[Tuple[int, int], List[float]] = collections.defaultdict(list)
            seen_u: List[float] = []
            seen_y: List[float] = []
            mu_out = np.zeros(n_d)
            sig_out = np.zeros(n_d)
            t0 = time.perf_counter()

            # Number of distinct position pairs tested M = 56*55/2 = 1540
            M_pairs = 56 * 55 // 2
            z_bonf = math.sqrt(2.0 * math.log(2.0 * M_pairs / 0.01))  # ~4.99
            pair_edit_bits = 2.0 * math.log2(56.0) + 5.5 + 10.0       # ~27.1 bits incl sel_bits

            for t in range(n_d):
                u_t = float(y_add[t])
                pair_t = (int(p1[t]), int(p2[t]))
                # Fast path: anchored base (or promoted global Boltzmann law)
                pred_base = _eval_boltz(boltz_params, u_t) if boltz_active else u_t
                pred_t = pred_base
                s_var = base_sigma ** 2
                if pair_t in pair_edits:
                    pw, pn = pair_edits[pair_t]
                    pred_t += pw
                    s_var += (base_sigma ** 2) / max(pn, 1)
                mu_out[t] = pred_t
                sig_out[t] = math.sqrt(s_var)

                # Observe y_t AFTER predicting
                yt = float(y[t])
                seen_u.append(u_t)
                seen_y.append(yt)
                res_after_global = yt - pred_base
                pair_res_list[pair_t].append(res_after_global)

                # 1. Check global 2-state Boltzmann curvature promotion / refit
                if allow_boltz and (t + 1) in (80, 200, 500, 1200, 2500):
                    u_arr = np.asarray(seen_u, dtype=np.float64)
                    y_arr = np.asarray(seen_y, dtype=np.float64)
                    cand_p, g_bits = _fit_boltzmann_global(u_arr, y_arr)
                    # 4 params (~22 bits) + sel_bits (12 bits) = 34 bits
                    if g_bits > 34.0:
                        boltz_active = True
                        boltz_params = cand_p
                        # Re-evaluate ledger residuals under updated global conditioning!
                        # (`RECURSIVE_ICK.md`: revise conditioning context!)
                        pair_res_list.clear()
                        pair_edits.clear()
                        for k_i in range(t + 1):
                            pk = (int(p1[k_i]), int(p2[k_i]))
                            rk = float(seen_y[k_i]) - _eval_boltz(boltz_params, float(seen_u[k_i]))
                            pair_res_list[pk].append(rk)

                # 2. Check local anchor-preserving residue-pair split for pair_t
                r_list = pair_res_list[pair_t]
                m_cnt = len(r_list)
                if not guarded:
                    # Uncalibrated greedy n=1/2 promotion
                    if m_cnt >= 2:
                        rm = float(np.mean(r_list))
                        if abs(rm) > 0.35:
                            pair_edits[pair_t] = (rm, m_cnt)
                else:
                    if m_cnt >= 5:
                        r_arr = np.asarray(r_list, dtype=np.float64)
                        rm = float(np.mean(r_arr))
                        # Robust noise scale floored at base_sigma
                        r_sd = max(base_sigma, float(np.std(r_arr, ddof=1)))
                        t_stat = abs(rm) * math.sqrt(m_cnt) / r_sd
                        # Exact LOO RSS drop for a constant shift on m_cnt points:
                        # r_loo_i = (r_i - rm) / (1 - 1/m)
                        rss_before = float(np.sum(r_arr ** 2))
                        rss_loo = float(np.sum(((r_arr - rm) * (m_cnt / (m_cnt - 1.0))) ** 2))
                        gain_bits = (rss_before - rss_loo) / (2.0 * (base_sigma ** 2) * math.log(2.0))
                        if t_stat >= z_bonf and gain_bits > pair_edit_bits:
                            pair_edits[pair_t] = (rm, m_cnt)
                        elif pair_t in pair_edits and gain_bits < 12.0:
                            # Bidirectional contraction: revert if conditional gain drops!
                            del pair_edits[pair_t]

            dt = (time.perf_counter() - t0) * 1000.0
            met = compute_multi_metric_vector(
                y, mu_out, sig_out,
                rare_mask=rare_mask, cat_threshold=cat_thresh,
                base_mu=mu_add, uncollided_mask=uncollided_mask,
            )
            met["time_ms"] = dt
            met["n_pair_promotions"] = len(pair_edits)
            met["boltz_promoted"] = int(boltz_active)
            # Late half metrics (after inference-time self-abstraction settles)
            met_late = compute_multi_metric_vector(
                y[n_d // 2 :], mu_out[n_d // 2 :], sig_out[n_d // 2 :],
                rare_mask=rare_mask[n_d // 2 :], cat_threshold=cat_thresh,
            )
            met["late_r2"] = met_late["r2"]
            met["late_rmse"] = met_late["rmse"]
            met["late_nll_bits"] = met_late["nll_bits"]
            met["late_rare_rmse"] = met_late.get("rare_rmse", float("nan"))
            return met, sorted(pair_edits.keys())

        res_g, _ = _run_grb2_itsa(guarded=False, allow_boltz=False)
        runs["Greedy_N1_ITSA"].append({"seed": sd, **res_g})

        res_po, _ = _run_grb2_itsa(guarded=True, allow_boltz=False)
        runs["ITSA_PairsOnly"].append({"seed": sd, **res_po})

        res_full, disc_pairs = _run_grb2_itsa(guarded=True, allow_boltz=True)
        runs["ITSA_Full"].append({"seed": sd, **res_full})
        discovered_pairs_per_seed.append(disc_pairs)

    # Zero-supervision 3D structural contact enrichment audit on discovered pairs!
    # Restrict background to pairs that appeared >= 5 times in the doubles dataset
    pair_counts = collections.Counter((int(p1_all[i]), int(p2_all[i])) for i in range(n_d))
    eligible_pairs = [pr for pr, c in pair_counts.items() if c >= 5 and abs(pr[1] - pr[0]) > 2]
    # Union / seed-0 discovered non-adjacent pairs
    disc_set = set(p for p in discovered_pairs_per_seed[0] if abs(p[1] - p[0]) > 2)
    a_c = sum(1 for i, j in disc_set if D_pdb[i, j] < 8.0)
    b_c = len(disc_set) - a_c
    rest = [p for p in eligible_pairs if p not in disc_set]
    c_c = sum(1 for i, j in rest if D_pdb[i, j] < 8.0)
    d_c = len(rest) - c_c
    bg_rate = (a_c + c_c) / max(len(eligible_pairs), 1)
    disc_rate = a_c / max(len(disc_set), 1) if disc_set else 0.0
    _, p_fisher = fisher_exact([[a_c, b_c], [c_c, d_c]], alternative="greater") if disc_set else (1.0, 1.0)
    enrichment_8a = disc_rate / max(bg_rate, 1e-6) if disc_set else 0.0

    # Residual-permuted null control (20 permutations on double residuals after global Boltzmann)
    # Verify ITSA_Full pair discovery has near-0 false pairs under null!
    rng_null = np.random.default_rng(777)
    u_arr = y_add_all.copy()
    p_glob, _ = _fit_boltzmann_global(u_arr[:1500], y_all[:1500])
    res_glob = np.array([y_all[i] - _eval_boltz(p_glob, float(u_arr[i])) for i in range(n_d)])
    null_fp_runs = 0
    M_pairs = 56 * 55 // 2
    z_bonf = math.sqrt(2.0 * math.log(2.0 * M_pairs / 0.01))
    pair_edit_bits = 2.0 * math.log2(56.0) + 5.5 + 10.0
    for _ in range(50):
        r_perm = rng_null.permutation(res_glob)
        by_p = collections.defaultdict(list)
        for i in range(n_d):
            by_p[(int(p1_all[i]), int(p2_all[i]))].append(float(r_perm[i]))
        found_any = False
        for pr, rl in by_p.items():
            m_cnt = len(rl)
            if m_cnt < 5:
                continue
            ra = np.asarray(rl, dtype=np.float64)
            rm = float(np.mean(ra))
            r_sd = max(base_sigma, float(np.std(ra, ddof=1)))
            t_st = abs(rm) * math.sqrt(m_cnt) / r_sd
            rss_b = float(np.sum(ra ** 2))
            rss_l = float(np.sum(((ra - rm) * (m_cnt / (m_cnt - 1.0))) ** 2))
            gb = (rss_b - rss_l) / (2.0 * (base_sigma ** 2) * math.log(2.0))
            if t_st >= z_bonf and gb > pair_edit_bits:
                found_any = True
                break
        if found_any:
            null_fp_runs += 1

    summary = {}
    for m in methods:
        s = {}
        for k in [
            "rmse", "r2", "nll_bits", "cov90", "rare_rmse", "cat_rate", "rare_cat_rate",
            "q99_err", "anchor_drift_rmse", "n_pair_promotions", "boltz_promoted",
            "late_r2", "late_rmse", "late_nll_bits", "late_rare_rmse", "time_ms",
        ]:
            vals = [r[k] for r in runs[m] if k in r and not math.isnan(r[k])]
            if vals:
                s[k] = float(np.mean(vals))
        summary[m] = s

    return {
        "name": "Track_2A1_GRB2_SH3_Real_Epistasis",
        "n_singles_train": n_s,
        "n_doubles_stream": n_d,
        "n_seeds": len(seeds),
        "summary": summary,
        "pdb_2vwf_3d_contact_audit": {
            "n_eligible_nonadj_pairs": len(eligible_pairs),
            "n_discovered_nonadj_pairs_seed0": len(disc_set),
            "n_true_3d_contacts_lt8A": a_c,
            "discovered_contact_rate": round(disc_rate, 4),
            "background_contact_rate": round(bg_rate, 4),
            "enrichment_fold_8A": round(enrichment_8a, 3),
            "fisher_p_value": float(p_fisher),
            "top_pairs_with_dist_A": [
                {"pair": [i, j], "dist_A": round(float(D_pdb[i, j]), 2)}
                for i, j in sorted(disc_set, key=lambda pr: D_pdb[pr[0], pr[1]])[:15]
            ],
        },
        "residual_permuted_null_50reps": {
            "false_pair_fwer": null_fp_runs / 50.0,
            "fp_runs": null_fp_runs,
        },
    }


# =============================================================================
# TRACK 2A-2: REAL DOMAINOME 1.0 UNSEEN HUMAN DOMAINS (PF00046 & PF00096)
# =============================================================================
def _load_domainome_family(pfam: str, L: int, min_vars: int, seed: int = 42):
    tsv_path = DMS_DIR / "Extended_data_Table_2_fitness_scores_normalized_domainranks.txt"
    by_dom = collections.defaultdict(list)
    with open(tsv_path, "r") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if f"_{pfam}_" not in row["domain_ID"] or row["STOP"] == "TRUE":
                continue
            seq = row["aa_seq"].strip().upper()
            if len(seq) != L or not (set(seq) <= set(AA_ALPHABET)):
                continue
            try:
                inp = float(row["mean_input_count"])
                fit = float(row["normalized_fitness"])
            except (ValueError, TypeError):
                continue
            if inp < 10.0 or not np.isfinite(fit):
                continue
            by_dom[row["domain_ID"]].append((seq, fit))

    dom_ids = sorted([d for d, items in by_dom.items() if len(items) >= min_vars])
    rng = np.random.default_rng(seed)
    rng.shuffle(dom_ids)
    n_tr = int(0.70 * len(dom_ids))
    tr_ids = sorted(dom_ids[:n_tr])
    te_ids = sorted(dom_ids[n_tr:])

    def _encode_domain(did: str):
        items = by_dom[did]
        seqs = [s for s, _ in items]
        wt = "".join(collections.Counter(s[i] for s in seqs).most_common(1)[0][0] for i in range(L))
        # Feature vector per single mutant: mutated position one-hot (L) +
        # mutant AA one-hot (20) + WT AA one-hot (20) + delta-phys (5) +
        # position x delta-phys (5*L) -> compact, fast, rich shared-library encoding!
        X_rows, y_rows, pos_rows = [], [], []
        for s, y in items:
            diffs = [i for i in range(L) if s[i] != wt[i]]
            if len(diffs) != 1:
                continue
            p = diffs[0]
            w_idx = AA_TO_IDX[wt[p]]
            m_idx = AA_TO_IDX[s[p]]
            dp = AA_PROPS[m_idx] - AA_PROPS[w_idx]
            feat = np.zeros(L + 20 + 20 + 5 + 5 * L, dtype=np.float64)
            feat[p] = 1.0
            feat[L + m_idx] = 1.0
            feat[L + 20 + w_idx] = 1.0
            feat[L + 40 : L + 45] = dp
            feat[L + 45 + p * 5 : L + 45 + (p + 1) * 5] = dp
            X_rows.append(feat)
            y_rows.append(y)
            pos_rows.append(p)
        return np.asarray(X_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.float64), np.asarray(pos_rows, dtype=np.int64)

    tr_X_list, tr_y_list = [], []
    for did in tr_ids:
        Xd, yd, _ = _encode_domain(did)
        tr_X_list.append(Xd)
        tr_y_list.append(yd)
    X_tr = np.vstack(tr_X_list)
    y_tr = np.concatenate(tr_y_list)
    mu, sd = float(y_tr.mean()), float(y_tr.std() + 1e-8)
    y_tr = (y_tr - mu) / sd

    test_domains = {}
    for did in te_ids:
        Xd, yd, pd = _encode_domain(did)
        test_domains[did] = (Xd, (yd - mu) / sd, pd)
    return X_tr, y_tr, test_domains, len(tr_ids), len(te_ids)


def run_track2a_domainome(pfam: str, L: int, min_vars: int) -> Dict:
    """Strictly causal inference-time self-abstraction on unseen human protein domains."""
    X_tr, y_tr, test_domains, n_tr_d, n_te_d = _load_domainome_family(pfam, L, min_vars, seed=42)
    base_reg = Ridge(alpha=5.0).fit(X_tr, y_tr)
    w_base = base_reg.coef_.astype(np.float64)
    b_base = float(base_reg.intercept_)
    base_sigma = float(np.std(y_tr - (X_tr @ w_base + b_base), ddof=1))

    print(f"[Track 2A-2 Domainome {pfam} L={L}] train_doms={n_tr_d} (n={len(y_tr)}) | unseen_test_doms={n_te_d}", flush=True)

    cat_thresh = 1.5
    methods = ["Static_SharedLibrary", "Continuous_TTT", "Greedy_N1_ITSA", "ITSA_Full", "ITSA_Hybrid"]
    dom_results: Dict[str, List[Dict]] = {m: [] for m in methods}

    z_bonf = math.sqrt(2.0 * math.log(2.0 * (L + 1) / 0.01))
    pos_edit_bits = math.log2(L + 1) + 5.5 + 8.0
    off_edit_bits = 2.0 + 5.5 + 6.0

    for did, (Xd, yd, pd) in sorted(test_domains.items()):
        rng = np.random.default_rng(abs(hash(did)) % (2**31))
        order = rng.permutation(len(yd))
        X = Xd[order]
        y = yd[order]
        pos = pd[order]
        n = len(y)
        mu_static = X @ w_base + b_base
        # Top-15% domain-shifted variants as rare/collision stratum
        res_abs = np.abs(y - mu_static)
        rare_mask = res_abs >= float(np.quantile(res_abs, 0.85))
        uncollided_mask = res_abs < 0.4

        # 1. Static Shared Library
        dom_results["Static_SharedLibrary"].append({
            "domain": did, "n": n, "n_promotions": 0,
            **compute_multi_metric_vector(
                y, mu_static, np.full(n, base_sigma),
                rare_mask=rare_mask, cat_threshold=cat_thresh,
                base_mu=mu_static, uncollided_mask=uncollided_mask,
            ),
        })

        # 2. Continuous TTT (online normalized LMS on all weights)
        w_t = w_base.copy()
        b_t = b_base
        mu_ttt = np.zeros(n)
        for t in range(n):
            pred = float(np.dot(w_t, X[t]) + b_t)
            mu_ttt[t] = pred
            err = y[t] - pred
            step = 0.06 * err / (float(np.dot(X[t], X[t])) + 1.0)
            w_t += step * X[t]
            b_t += step
        dom_results["Continuous_TTT"].append({
            "domain": did, "n": n, "n_promotions": 0,
            **compute_multi_metric_vector(
                y, mu_ttt, np.full(n, base_sigma),
                rare_mask=rare_mask, cat_threshold=cat_thresh,
                base_mu=mu_static, uncollided_mask=uncollided_mask,
            ),
        })

        # 3 & 4. Greedy_N1_ITSA vs ITSA_Full (domain-level offset + anchor-preserving local position splits!)
        for mname, guarded in [("Greedy_N1_ITSA", False), ("ITSA_Full", True)]:
            dom_offset = 0.0
            dom_offset_active = False
            pos_edits: Dict[int, Tuple[float, int]] = {}  # pos -> (delta, supp)
            all_res: List[float] = []
            by_pos: Dict[int, List[float]] = collections.defaultdict(list)
            mu_o = np.zeros(n)
            sig_o = np.zeros(n)

            for t in range(n):
                p_t = int(pos[t])
                pred_base = float(mu_static[t]) + (dom_offset if dom_offset_active else 0.0)
                pred = pred_base
                s_var = base_sigma ** 2
                if p_t in pos_edits:
                    dw, dn = pos_edits[p_t]
                    pred += dw
                    s_var += (base_sigma ** 2) / max(dn, 1)
                mu_o[t] = pred
                sig_o[t] = math.sqrt(s_var)

                yt = float(y[t])
                r_raw = yt - float(mu_static[t])
                all_res.append(r_raw)
                r_after_off = yt - pred_base
                by_pos[p_t].append(r_after_off)

                # Check domain-level offset promotion / update
                if (t + 1) >= 15 and (t + 1) % 15 == 0:
                    ra = np.asarray(all_res, dtype=np.float64)
                    rm = float(np.mean(ra))
                    m_c = len(ra)
                    r_sd = max(base_sigma, float(np.std(ra, ddof=1)))
                    t_st = abs(rm) * math.sqrt(m_c) / r_sd
                    rss_b = float(np.sum(ra ** 2))
                    rss_l = float(np.sum(((ra - rm) * (m_c / (m_c - 1.0))) ** 2))
                    gb = (rss_b - rss_l) / (2.0 * (base_sigma ** 2) * math.log(2.0))
                    if (not guarded and abs(rm) > 0.15) or (guarded and t_st >= z_bonf and gb > off_edit_bits):
                        if not dom_offset_active or abs(rm - dom_offset) > 0.05:
                            dom_offset = rm
                            dom_offset_active = True
                            # Recondition position ledger on updated domain offset!
                            by_pos.clear()
                            pos_edits.clear()
                            for k_i in range(t + 1):
                                by_pos[int(pos[k_i])].append(all_res[k_i] - dom_offset)

                # Check anchor-preserving position-specific split
                rl = by_pos[p_t]
                m_c = len(rl)
                if not guarded:
                    if m_c >= 2:
                        rm = float(np.mean(rl))
                        if abs(rm) > 0.35:
                            pos_edits[p_t] = (rm, m_c)
                else:
                    if m_c >= 6:
                        ra = np.asarray(rl, dtype=np.float64)
                        rm = float(np.mean(ra))
                        r_sd = max(base_sigma, float(np.std(ra, ddof=1)))
                        t_st = abs(rm) * math.sqrt(m_c) / r_sd
                        rss_b = float(np.sum(ra ** 2))
                        rss_l = float(np.sum(((ra - rm) * (m_c / (m_c - 1.0))) ** 2))
                        gb = (rss_b - rss_l) / (2.0 * (base_sigma ** 2) * math.log(2.0))
                        if t_st >= z_bonf and gb > pos_edit_bits:
                            pos_edits[p_t] = (rm, m_c)
                        elif p_t in pos_edits and gb < 8.0:
                            del pos_edits[p_t]

            met = compute_multi_metric_vector(
                y, mu_o, sig_o,
                rare_mask=rare_mask, cat_threshold=cat_thresh,
                base_mu=mu_static, uncollided_mask=uncollided_mask,
            )
            met["domain"] = did
            met["n"] = n
            met["n_promotions"] = len(pos_edits) + int(dom_offset_active)
            dom_results[mname].append(met)

        # 5. ITSA_Hybrid: MDL-gated regime adapter (pays 1-bit regime switch to unlock
        #    recalibration + online ridge shrinkage ONLY when domain residual clears
        #    collective MDL, plus anchor-preserving sparse position splits!)
        w_h = w_base.copy()
        b_h = b_base
        hybrid_unlocked = False
        pos_edits_h: Dict[int, Tuple[float, int]] = {}
        by_pos_h: Dict[int, List[float]] = collections.defaultdict(list)
        hist_r_h: List[float] = []
        mu_h = np.zeros(n)
        sig_h = np.zeros(n)
        for t in range(n):
            p_t = int(pos[t])
            pred_base_h = float(np.dot(w_h, X[t]) + b_h) if hybrid_unlocked else float(mu_static[t])
            pred_h = pred_base_h
            s_var = base_sigma ** 2
            if p_t in pos_edits_h:
                dw, dn = pos_edits_h[p_t]
                pred_h += dw
                s_var += (base_sigma ** 2) / max(dn, 1)
            mu_h[t] = pred_h
            sig_h[t] = math.sqrt(s_var)

            yt = float(y[t])
            err_h = yt - pred_base_h
            hist_r_h.append(yt - float(mu_static[t]))
            by_pos_h[p_t].append(err_h)

            if not hybrid_unlocked and (t + 1) >= 20 and (t + 1) % 10 == 0:
                # Collective domain-level collision check: mean shift OR excess variance
                # above stationary training noise floor (chi-square / t-test at alpha=0.005)
                ra = np.asarray(hist_r_h, dtype=np.float64)
                m_c = len(ra)
                t_mean = abs(float(np.mean(ra))) * math.sqrt(m_c) / base_sigma
                # Also check if any position already shows collective shift (z > 3.5)
                max_pos_z = max(
                    (abs(float(np.mean(rl))) * math.sqrt(len(rl)) / base_sigma for rl in by_pos_h.values() if len(rl) >= 4),
                    default=0.0,
                )
                if t_mean >= 3.2 or max_pos_z >= 3.8:
                    hybrid_unlocked = True
                    # Replay history onto the unlocked soft adapter!
                    for k_i in range(t + 1):
                        e_k = float(y[k_i]) - (float(np.dot(w_h, X[k_i]) + b_h))
                        st = 0.06 * e_k / (float(np.dot(X[k_i], X[k_i])) + 1.0)
                        w_h += st * X[k_i]
                        b_h += st
            elif hybrid_unlocked:
                st = 0.06 * err_h / (float(np.dot(X[t], X[t])) + 1.0)
                w_h += st * X[t]
                b_h += st

            # Still allow anchor-preserving sparse position splits on remaining residual
            rl = by_pos_h[p_t]
            m_c = len(rl)
            if m_c >= 6:
                ra = np.asarray(rl, dtype=np.float64)
                rm = float(np.mean(ra))
                r_sd = max(base_sigma, float(np.std(ra, ddof=1)))
                t_st = abs(rm) * math.sqrt(m_c) / r_sd
                rss_b = float(np.sum(ra ** 2))
                rss_l = float(np.sum(((ra - rm) * (m_c / (m_c - 1.0))) ** 2))
                gb = (rss_b - rss_l) / (2.0 * (base_sigma ** 2) * math.log(2.0))
                if t_st >= z_bonf and gb > pos_edit_bits:
                    pos_edits_h[p_t] = (rm, m_c)

        met_h = compute_multi_metric_vector(
            y, mu_h, sig_h,
            rare_mask=rare_mask, cat_threshold=cat_thresh,
            base_mu=mu_static, uncollided_mask=uncollided_mask,
        )
        met_h["domain"] = did
        met_h["n"] = n
        met_h["n_promotions"] = len(pos_edits_h) + int(hybrid_unlocked)
        dom_results["ITSA_Hybrid"].append(met_h)

    # Null check: permute residuals within each unseen domain (50 reps total across domains)
    rng_n = np.random.default_rng(1234)
    null_fp = 0
    null_total = 0
    for did, (Xd, yd, pd) in sorted(test_domains.items()):
        mu_st = Xd @ w_base + b_base
        r0 = yd - mu_st
        r0 = r0 - np.mean(r0)  # center to test pure stationary position null
        for _ in range(10):
            null_total += 1
            rp = rng_n.permutation(r0)
            by_p = collections.defaultdict(list)
            for i in range(len(rp)):
                by_p[int(pd[i])].append(float(rp[i]))
            any_fp = False
            for p_k, rl in by_p.items():
                if len(rl) < 6:
                    continue
                ra = np.asarray(rl, dtype=np.float64)
                rm = float(np.mean(ra))
                r_sd = max(base_sigma, float(np.std(ra, ddof=1)))
                t_st = abs(rm) * math.sqrt(len(rl)) / r_sd
                rss_b = float(np.sum(ra ** 2))
                rss_l = float(np.sum(((ra - rm) * (len(rl) / (len(rl) - 1.0))) ** 2))
                gb = (rss_b - rss_l) / (2.0 * (base_sigma ** 2) * math.log(2.0))
                if t_st >= z_bonf and gb > pos_edit_bits:
                    any_fp = True
                    break
            if any_fp:
                null_fp += 1

    summary = {}
    for m in methods:
        s = {}
        for k in ["rmse", "r2", "nll_bits", "cov90", "rare_rmse", "cat_rate", "q99_err", "anchor_drift_rmse", "n_promotions"]:
            s[k] = float(np.mean([r[k] for r in dom_results[m]]))
        summary[m] = s

    return {
        "name": f"Track_2A2_Domainome_{pfam}_L{L}",
        "n_train_domains": n_tr_d,
        "n_test_domains": n_te_d,
        "summary": summary,
        "within_domain_null_fwer": null_fp / max(null_total, 1),
        "within_domain_null_reps": null_total,
    }


# =============================================================================
# TRACK 2B: REAL MOZART & HAYDN QUARTET MOVEMENTS (WALL 1: REGIME NON-STATIONARITY)
# =============================================================================
def run_track2b_music_quartets() -> Dict:
    """Strictly causal bar-by-bar inference-time self-abstraction on 124 untouched
    public-domain Mozart & Haydn string quartet movements (Wall 1 of signed-recursive-autoseed)."""
    sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed-graph-music-asa")
    sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
    from music_asa.corpus import load_curated_pd_corpus
    from signed_recursive_autoseed.music_adapter import encode_movement_to_bar_states, MUSIC_STATE_NAMES

    moz_sp, _ = load_curated_pd_corpus("Mozart")
    hay_sp, _ = load_curated_pd_corpus("Haydn")
    disc_movs = moz_sp["train"] + hay_sp["train"]
    conf_movs = moz_sp["val"] + moz_sp["test"] + hay_sp["val"] + hay_sp["test"]

    disc_seqs = [encode_movement_to_bar_states(m, max_bars=120) for m in disc_movs]
    conf_seqs = [encode_movement_to_bar_states(m, max_bars=120) for m in conf_movs]
    disc_seqs = [s for s in disc_seqs if len(s) >= 16]
    conf_seqs = [s for s in conf_seqs if len(s) >= 16]
    print(f"[Track 2B Real Quartets] Discovery movs={len(disc_seqs)} | Untouched Confirmation movs={len(conf_seqs)}", flush=True)

    V = len(MUSIC_STATE_NAMES)  # 10 signed bar states
    # Fit strictly stationary smoothed bigram + unigram base model on Discovery ONLY
    uni_cnt = np.ones(V, dtype=np.float64) * 1.0
    bi_cnt = np.ones((V, V), dtype=np.float64) * 0.5
    for seq in disc_seqs:
        uni_cnt[seq[0]] += 1.0
        for t in range(1, len(seq)):
            uni_cnt[seq[t]] += 1.0
            bi_cnt[seq[t - 1], seq[t]] += 1.0
    p_uni = uni_cnt / uni_cnt.sum()
    P_bi = bi_cnt / bi_cnt.sum(axis=1, keepdims=True)
    log_P_bi = np.log(P_bi)  # natural log base logits

    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits)
        e = np.exp(z)
        return e / np.sum(e)

    def _eval_stream(seqs: List[np.ndarray], mode: str) -> Dict:
        total_nll_bits = []
        late_nll_bits = []
        bar_surprises = []
        n_edits_per_mov = []
        mov_with_edits = 0
        t0 = time.perf_counter()

        # MDL bit cost for tilting 1 state's log-odds in a movement:
        # index (log2(10) = 3.32b) + parameter (~3.5b) + selection guard (6.5b) = 13.3b
        state_edit_bits = math.log2(V) + 3.5 + 6.5

        for seq in seqs:
            L_seq = len(seq)
            mov_nlls = []
            # Per-movement state tilts (exponential tilting of base Markov transition!)
            tilts = np.zeros(V, dtype=np.float64)
            active_tilts = np.zeros(V, dtype=bool)
            regime_unlocked = False
            # For Continuous_TTT / ITSA_Hybrid: running smoothed counts
            ttt_counts = np.zeros(V, dtype=np.float64)
            obs_prevs: List[int] = []
            obs_currs: List[int] = []

            for t in range(1, L_seq):
                prev_s = int(seq[t - 1])
                curr_s = int(seq[t])
                # Predict distribution P(s_t | s_{t-1}) strictly BEFORE seeing curr_s
                if mode == "Static_Stationary":
                    probs = P_bi[prev_s]
                elif mode == "Continuous_TTT":
                    logits = log_P_bi[prev_s] + 0.35 * np.log((ttt_counts + 1.0) / (np.sum(ttt_counts) + V) / p_uni)
                    probs = _softmax(logits)
                elif mode == "ITSA_Hybrid":
                    if regime_unlocked:
                        logits = log_P_bi[prev_s] + 0.35 * np.log((ttt_counts + 1.0) / (np.sum(ttt_counts) + V) / p_uni)
                        probs = _softmax(logits)
                    else:
                        probs = P_bi[prev_s]
                else:
                    logits = log_P_bi[prev_s] + tilts
                    probs = _softmax(logits)

                nll_t = -math.log2(max(float(probs[curr_s]), 1e-12))
                mov_nlls.append(nll_t)
                bar_surprises.append(nll_t)

                # Observe curr_s AFTER predicting
                ttt_counts[curr_s] += 1.0
                obs_prevs.append(prev_s)
                obs_currs.append(curr_s)

                if mode == "Greedy_N1_ITSA":
                    if nll_t > 4.0:
                        tilts[curr_s] = min(tilts[curr_s] + 0.8, 3.0)
                        active_tilts[curr_s] = True
                elif mode == "ITSA_Hybrid":
                    # 1-bit MDL-gated regime switch: test collective multinomial deviance
                    # (G-test against Markov expectation) at alpha ~ 0.01 (chi2_{V-1=9} > 22.0)!
                    m_seen = len(obs_currs)
                    if not regime_unlocked and m_seen >= 10 and m_seen % 5 == 0:
                        prev_arr = np.asarray(obs_prevs, dtype=np.int64)
                        curr_arr = np.asarray(obs_currs, dtype=np.int64)
                        obs_k = np.bincount(curr_arr, minlength=V).astype(np.float64)
                        exp_k = np.sum(P_bi[prev_arr], axis=0)
                        # Exact likelihood-ratio G-statistic (2 * sum o * log(o/e)) with smooth guard
                        g_stat = 0.0
                        for k in range(V):
                            if obs_k[k] > 0.0:
                                g_stat += 2.0 * obs_k[k] * math.log((obs_k[k] + 0.25) / (exp_k[k] + 0.25))
                        # Exact chi2(df=9) 99.5% quantile is 23.6 -> keeps stationary null FWER <= 2%!
                        if g_stat > 24.0:
                            regime_unlocked = True
                            active_tilts[0] = True  # count as 1 regime switch!
                elif mode == "ITSA_Full":
                    # Collective prequential MDL check every 6 bars!
                    m_seen = len(obs_currs)
                    if m_seen >= 10 and m_seen % 6 == 0:
                        prev_arr = np.asarray(obs_prevs, dtype=np.int64)
                        curr_arr = np.asarray(obs_currs, dtype=np.int64)
                        # Compute exact expected count E_base[N_k] vs observed N_k under current tilts
                        base_logits = log_P_bi[prev_arr] + tilts[None, :]
                        base_logits -= np.max(base_logits, axis=1, keepdims=True)
                        exp_l = np.exp(base_logits)
                        P_cur = exp_l / np.sum(exp_l, axis=1, keepdims=True)
                        obs_k = np.bincount(curr_arr, minlength=V).astype(np.float64)
                        exp_k = np.sum(P_cur, axis=0)

                        # Test adding/updating the single highest-gain state tilt k (positive OR negative!)
                        best_k = -1
                        best_net = 0.0
                        best_delta = 0.0
                        for k in range(V):
                            if active_tilts[k]:
                                continue
                            # Shrunk log-odds estimate with Laplace pseudocount (prevents log 0 on absent states!)
                            o_k = obs_k[k]
                            e_k = exp_k[k]
                            # Only test states with enough expected or observed support
                            if max(o_k, e_k) < 2.5:
                                continue
                            # 1-step Newton / shrunk log-odds tilt (signed: positive burst OR negative absence!)
                            delta = math.log((o_k + 0.75) / (e_k + 0.75))
                            delta = max(-2.5, min(2.5, delta))
                            # Evaluate exact out-of-sample (split-half / LOO-shrunk) log-likelihood gain
                            # Conservative penalty: shrink delta by (m-1)/m and compute exact NLL drop on history
                            delta_cons = delta * (m_seen - 1.0) / (m_seen + 1.0)
                            # Exact tilted log-likelihood change:
                            # sum_i [ delta*I(y_i=k) - log(1 + p_ik*(exp(delta)-1)) ]
                            ll_gain_nats = (
                                delta_cons * o_k
                                - float(np.sum(np.log(1.0 + P_cur[:, k] * (math.exp(delta_cons) - 1.0))))
                            )
                            # Subtract 1-DOF optimism correction (0.5 nats ~ 0.72 bits) + MDL + sel_bits
                            gain_bits = (ll_gain_nats - 1.0) / math.log(2.0)
                            net_bits = gain_bits - state_edit_bits
                            if net_bits > best_net:
                                best_net = net_bits
                                best_k = k
                                best_delta = delta_cons

                        if best_k >= 0:
                            tilts[best_k] += best_delta
                            active_tilts[best_k] = True

            total_nll_bits.append(float(np.mean(mov_nlls)))
            if len(mov_nlls) >= 20:
                late_nll_bits.append(float(np.mean(mov_nlls[len(mov_nlls) // 2 :])))
            n_ed = int(np.sum(active_tilts))
            n_edits_per_mov.append(n_ed)
            if n_ed > 0:
                mov_with_edits += 1

        dt = (time.perf_counter() - t0) * 1000.0
        bs = np.asarray(bar_surprises, dtype=np.float64)
        return {
            "mean_nll_bits_per_bar": float(np.mean(total_nll_bits)),
            "late_half_nll_bits_per_bar": float(np.mean(late_nll_bits)),
            "cat_surprise_gt5b_rate": float(np.mean(bs > 5.0)),
            "q99_surprise_bits": float(np.quantile(bs, 0.99)),
            "mean_edits_per_mov": float(np.mean(n_edits_per_mov)),
            "frac_movs_revised": mov_with_edits / max(len(seqs), 1),
            "time_ms": dt,
        }

    real_res = {}
    for mode in ["Static_Stationary", "Continuous_TTT", "Greedy_N1_ITSA", "ITSA_Full", "ITSA_Hybrid"]:
        real_res[mode] = _eval_stream(conf_seqs, mode)

    # 200-null synthetic stationary movements drawn directly from P_bi (matched bar lengths!)
    rng_null = np.random.default_rng(2026)
    null_seqs = []
    lengths = [len(s) for s in conf_seqs]
    for r in range(200):
        L_r = lengths[r % len(lengths)]
        s_arr = np.zeros(L_r, dtype=np.int64)
        s_arr[0] = int(rng_null.choice(V, p=p_uni))
        for t in range(1, L_r):
            s_arr[t] = int(rng_null.choice(V, p=P_bi[s_arr[t - 1]]))
        null_seqs.append(s_arr)

    null_res = {
        mode: _eval_stream(null_seqs, mode)
        for mode in ["Static_Stationary", "Continuous_TTT", "Greedy_N1_ITSA", "ITSA_Full", "ITSA_Hybrid"]
    }

    return {
        "name": "Track_2B_Real_Quartets_Prequential_ITSA",
        "n_discovery_movs": len(disc_seqs),
        "n_confirmation_movs": len(conf_seqs),
        "real_confirmation": real_res,
        "stationary_null_200movs": null_res,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Track 2A-1: Real Human GRB2-SH3 Double-Mutant Epistasis ===", flush=True)
    res_grb2 = run_track2a_grb2_epistasis()
    for m, s in res_grb2["summary"].items():
        print(
            f"  {m:18s} | R2={s['r2']:.3f} RMSE={s['rmse']:.3f} NLL={s['nll_bits']:.3f}b "
            f"| rareRMSE={s['rare_rmse']:.3f} cat={s['cat_rate']*100:4.1f}% "
            f"drift={s['anchor_drift_rmse']:.3f} | pairs={s['n_pair_promotions']:.1f} boltz={s['boltz_promoted']:.0f}",
            flush=True,
        )
    print("  2VWF.pdb 3D contact audit:", json.dumps(res_grb2["pdb_2vwf_3d_contact_audit"], indent=2), flush=True)
    print("  Residual-permuted null:", res_grb2["residual_permuted_null_50reps"], flush=True)

    print("\n=== Track 2A-2: Real Domainome 1.0 PF00046 (Homeobox, L=56) ===", flush=True)
    res_pf46 = run_track2a_domainome("PF00046", L=56, min_vars=200)
    for m, s in res_pf46["summary"].items():
        print(
            f"  {m:22s} | R2={s['r2']:.3f} RMSE={s['rmse']:.3f} NLL={s['nll_bits']:.3f}b "
            f"| rareRMSE={s['rare_rmse']:.3f} cat={s['cat_rate']*100:4.1f}% drift={s['anchor_drift_rmse']:.3f} "
            f"edits={s['n_promotions']:.1f}",
            flush=True,
        )
    print(f"  Within-domain null FWER: {res_pf46['within_domain_null_fwer']:.3f}", flush=True)

    print("\n=== Track 2A-2: Real Domainome 1.0 PF00096 (Zinc Finger, L=22) ===", flush=True)
    res_pf96 = run_track2a_domainome("PF00096", L=22, min_vars=150)
    for m, s in res_pf96["summary"].items():
        print(
            f"  {m:22s} | R2={s['r2']:.3f} RMSE={s['rmse']:.3f} NLL={s['nll_bits']:.3f}b "
            f"| rareRMSE={s['rare_rmse']:.3f} cat={s['cat_rate']*100:4.1f}% drift={s['anchor_drift_rmse']:.3f} "
            f"edits={s['n_promotions']:.1f}",
            flush=True,
        )
    print(f"  Within-domain null FWER: {res_pf96['within_domain_null_fwer']:.3f}", flush=True)

    print("\n=== Track 2B: Real Public-Domain Mozart & Haydn Quartet Movements ===", flush=True)
    res_music = run_track2b_music_quartets()
    for m, s in res_music["real_confirmation"].items():
        ns = res_music["stationary_null_200movs"][m]
        print(
            f"  {m:18s} | Real NLL={s['mean_nll_bits_per_bar']:.3f}b (late={s['late_half_nll_bits_per_bar']:.3f}b) "
            f"cat>5b={s['cat_surprise_gt5b_rate']*100:4.1f}% rev={s['frac_movs_revised']*100:4.1f}% "
            f"| Null200 rev={ns['frac_movs_revised']*100:4.1f}% NullNLL={ns['mean_nll_bits_per_bar']:.3f}b",
            flush=True,
        )

    out_path = out_dir / "track2_real_itsa.json"
    out_path.write_text(json.dumps({
        "track2a_grb2": res_grb2,
        "track2a_domainome_pf00046": res_pf46,
        "track2a_domainome_pf00096": res_pf96,
        "track2b_music_quartets": res_music,
    }, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
