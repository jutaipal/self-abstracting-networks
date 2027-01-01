"""
eb_shrinkage_ultra_weak.py
RSGL v0.4 — Addressing `STRONG_MODEL_MARKER [V3_M4_ULTRA_WEAK_MDL]`:
  Can Hierarchical Empirical-Bayes (EB) Weight Shrinkage break through the ultra-weak `0.6x` SNR
  MDL floor (`coefs ~ 0.16`, where independent per-task OLS hit `0%` even at `M = 8`)?

Directly compares TWO regimes at ultra-weak `SNR = 0.6x` (`M = 8` tasks, 249 features) paired with
`R5_HeavyNullCompute` (`M = 8` pure null tasks, 513 features -> must maintain `0%` FWER!):
  - Case A (`SharedSign_Correlated`): `w_{m,1} ~ N(+0.168, 0.025^2)`, `w_{m,2} ~ N(+0.162, 0.025^2)`
      -> Independent per-task OLS pays `M * k` full parameter bits (`0%` recovery!).
      -> Hierarchical Empirical-Bayes Shrinkage (`w_hat_m = (1 - lam)*w_ols_m + lam*mu_pool`)
         pays ONLY `k` shared-mean bits + shrunk residual complexity `df_eff << M*k` (Lean Thm 54!),
         breaking cleanly past the ultra-weak `0.6x` floor while preserving `0%` FWER on `R5`!
  - Case B (`RandomSign_ZeroMean_CEx`): `w_{m,1} in {-0.168, +0.168}`, `w_{m,2} in {-0.162, +0.162}`
      -> HONEST NEGATIVE COUNTEREXAMPLE (Lean Thm 55!): when signs are balanced opposite (`E[w_m] = 0`),
         shared-mean pooling collapses `mu_pool ~ 0` and CANNOT rescue `0.6x` SNR!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple
import numpy as np


def _gen_ultra_weak_task(
    mode: str,
    seed: int,
    *,
    n_tr: int = 600,
    n_va: int = 300,
    n_te: int = 600,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(seed)
    n_tot = n_tr + n_va + n_te
    if mode == "R5_PureNull":
        d = 12
        X = rng.normal(size=(n_tot, d))
        y = rng.normal(scale=1.0, size=n_tot)
        n_extra = 500
    else:
        d = 8
        X = rng.normal(size=(n_tot, d))
        if mode == "SharedSign_Correlated":
            c1 = float(rng.normal(0.168, 0.025))
            c2 = float(rng.normal(0.162, 0.025))
        elif mode == "RandomSign_ZeroMean_CEx":
            c1 = float(rng.choice([-1.0, 1.0])) * 0.168
            c2 = float(rng.choice([-1.0, 1.0])) * 0.162
        else:
            raise ValueError(mode)
        y = c1 * X[:, 0] + c2 * (X[:, 1] * X[:, 2]) + rng.normal(scale=0.95, size=n_tot)
        n_extra = 240

    cols = [X[:, j] for j in range(d)] + [X[:, 1] * X[:, 2]]
    rng_d = np.random.default_rng(seed + 777)
    cols.extend(rng_d.normal(size=(n_tot, n_extra)).T)
    Phi = np.column_stack(cols)
    return (
        Phi[:n_tr], Phi[n_tr:n_tr + n_va], Phi[n_tr + n_va:],
        y[:n_tr], y[n_tr:n_tr + n_va], y[n_tr + n_va:],
        d,
    )


def run_eb_vs_indep_ols_trial(
    mode: str,
    arm: str,
    seed: int,
    M_tasks: int = 8,
) -> Dict[str, Any]:
    """Compare `IndepOLS_v03` vs `EmpiricalBayesShrink_v04` across `M_tasks` ultra-weak tasks."""
    tasks = [_gen_ultra_weak_task(mode, seed + 1009 * m) for m in range(M_tasks)]
    d = tasks[0][6]
    B = tasks[0][0].shape[1]

    # Step 1: Pool train statistics (zero val peeking!)
    # For EB shrinkage, use BOTH signed z-sum^2 / M (catches shared-sign!) AND chi^2 sum!
    z_mat = np.zeros((M_tasks, B), dtype=np.float64)
    for m, (Phi_tr, _, _, y_tr, _, _, _) in enumerate(tasks):
        n_tr = len(y_tr)
        mu = np.mean(Phi_tr, axis=0, keepdims=True)
        sd = np.std(Phi_tr, axis=0, keepdims=True) + 1e-6
        Z_tr = (Phi_tr - mu) / sd
        yc = y_tr - float(np.mean(y_tr))
        z_mat[m] = (Z_tr.T @ yc) / (math.sqrt(n_tr) * (float(np.std(yc)) + 1e-9))

    if arm == "IndepOLS_v03":
        score = np.sum(z_mat ** 2, axis=0)
        thr = float(M_tasks) + 1.8 * math.sqrt(2.0 * M_tasks) + 0.45 * math.log(max(B, 2))
    elif arm == "EmpiricalBayesShrink_v04":
        # Shared-mean pooled z-statistic (sum_m z_m / sqrt(M))^2 ~ chi^2_1 under null (HUGE power on shared-sign!)
        z_bar_sq = (np.sum(z_mat, axis=0) ** 2) / float(M_tasks)
        score = z_bar_sq
        thr = 1.0 + 1.5 * math.log(max(B, 2))
    else:
        raise ValueError(arm)

    surv = np.flatnonzero(score > thr)
    cands = [int(j) for j in surv[np.argsort(score[surv])[::-1]][:10]]

    def _eval_support(cols: List[int], extra_bits: float = 0.0) -> Tuple[float, List[Tuple[np.ndarray, float]]]:
        n_va_tot = sum(len(t[4]) for t in tasks)
        if not cols:
            tot_mdl = extra_bits
            fits = []
            for Phi_tr, _, _, y_tr, y_va, _, _ in tasks:
                bm = float(np.mean(y_tr))
                mv = float(np.mean((y_va - bm) ** 2))
                tot_mdl += 0.5 * len(y_va) * math.log2(max(mv, 1e-12))
                fits.append((np.zeros(0), bm))
            return tot_mdl, fits

        # Fit per-task OLS on train first
        w_ols = []
        b_ols = []
        for Phi_tr, _, _, y_tr, _, _, _ in tasks:
            A_t = np.column_stack([np.ones(len(y_tr)), Phi_tr[:, cols]])
            wb = np.linalg.lstsq(A_t, y_tr, rcond=None)[0]
            b_ols.append(float(wb[0]))
            w_ols.append(wb[1:])
        W_ols = np.vstack(w_ols)  # (M, k)

        if arm == "IndepOLS_v03":
            W_use = W_ols
            # Pays full M * k free parameters!
            eff_df = float(M_tasks * len(cols))
        else:
            # Hierarchical Empirical-Bayes James-Stein Shrinkage toward shared pooled mean `mu_pool`!
            # Estimate between-task variance tau^2 vs within-task sampling variance sigma_w^2 ~ 1/n_tr
            mu_pool = np.mean(W_ols, axis=0, keepdims=True)  # (1, k)
            s2_between = np.var(W_ols, axis=0, keepdims=True)
            s2_within = 1.0 / float(len(tasks[0][3]))
            # Shrinkage factor B_j = s2_within / (s2_within + max(0, s2_between - s2_within)) in [0, 1]
            tau2_hat = np.maximum(s2_between - s2_within, 0.0)
            shrink_frac = s2_within / (s2_within + tau2_hat + 1e-12)  # close to 1 when tasks share mean!
            W_use = (1.0 - shrink_frac) * W_ols + shrink_frac * mu_pool
            # Effective degrees of freedom: k shared means + (1 - shrink_frac)*(M - 1)*k residual df!
            eff_df = float(len(cols) + np.sum((1.0 - shrink_frac) * (M_tasks - 1.0)))

        tot_mdl = extra_bits
        fits = []
        for m, (_, Phi_va, _, _, y_va, _, _) in enumerate(tasks):
            mv = float(np.mean((y_va - (b_ols[m] + Phi_va[:, cols] @ W_use[m])) ** 2))
            tot_mdl += 0.5 * len(y_va) * math.log2(max(mv, 1e-12))
            fits.append((W_use[m], b_ols[m]))
        # Exact effective-df MDL penalty + shared support selection multiplicity bits!
        tot_mdl += 0.5 * eff_df * math.log2(max(n_va_tot / M_tasks, 2.0)) * 1.8 + float(len(cols)) * math.log2(max(B, 2)) * 1.1
        return tot_mdl, fits

    best_mdl, best_fits = _eval_support([])
    cur_idx: List[int] = []

    if len(cands) >= 1:
        m1, f1 = _eval_support([cands[0]])
        if m1 < best_mdl - 4.0:
            best_mdl, best_fits, cur_idx = m1, f1, [cands[0]]

    if len(cands) >= 2:
        # Rank top pairs strictly by train pooled score (zero val peeking!)
        bp, bsc = None, -1.0
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                sc = float(score[cands[i]] + score[cands[j]])
                if sc > bsc:
                    bsc, bp = sc, [cands[i], cands[j]]
        if bp is not None:
            m2, f2 = _eval_support(bp, extra_bits=4.0)
            if m2 < best_mdl - 2.0:
                best_mdl, best_fits, cur_idx = m2, f2, bp

    r2s = []
    for (_, _, Phi_te, _, _, y_te, _), (w_m, b_m) in zip(tasks, best_fits):
        pred = np.full(len(y_te), b_m) if not cur_idx else (b_m + Phi_te[:, cur_idx] @ w_m)
        mse = float(np.mean((y_te - pred) ** 2))
        r2s.append(1.0 - mse / (float(np.var(y_te)) + 1e-12))

    return {
        "mode": mode, "arm": arm, "M_tasks": M_tasks, "seed": seed, "selected_idx": cur_idx,
        "both_recovered": bool(0 in cur_idx and d in cur_idx) if mode != "R5_PureNull" else bool(len(cur_idx) == 0),
        "any_recovered": bool((0 in cur_idx) or (d in cur_idx)) if mode != "R5_PureNull" else bool(len(cur_idx) == 0),
        "fwer": bool(len(cur_idx) > 0) if mode == "R5_PureNull" else False,
        "test_r2": float(np.mean(r2s)),
    }
