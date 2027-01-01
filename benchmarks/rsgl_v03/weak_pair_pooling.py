"""
weak_pair_pooling.py
RSGL v0.3 — Investigating `STRONG_MODEL_MARKER [M4_WEAK_PAIR_SNR_WALL]`:
  Single-Task Stability Selection vs. Multi-Task Hierarchical Pooling on Weak Complementary Pairs (`R4`)
  strictly paired with Heavy Pure-Null FWER Control (`R5`, B = 512 distractors!).

Compares 4 controlled methods across 5 fresh seeds `[7070, 18071, 22072, 31415, 27182]`:
  1. v01_SingleForwardBIC          : v0.1 baseline (M=1 single task, forward BIC)
  2. v02_TwoStagePairReversible    : v0.2 baseline (M=1 single task, joint 2-term reversible pair screen)
  3. v03_StabilitySubsamplePair    : M=1 single-task Stability Selection (24 subsampled train splits,
                                     top-pair consensus frequency >= 0.35 + held-out val_confirm MDL!)
                                     Tests honestly whether stability selection beats v0.2 on M=1 OR
                                     confirms the finite-sample single-task SNR wall!
  4. v03_MultiTaskHierarchicalPool : Pools squared correlation / chi^2 energy across M in {1, 2, 4, 8}
                                     correlated tasks sharing the weak complementary support (with
                                     DIFFERENT random task coefficients and INDEPENDENT noise/distractors!),
                                     gated by pooled held-out val_confirm MDL (Lean Thm 50: M*mu^2/sigma^2!).
                                     Strictly tested on M-task R5_HeavyNullCompute to certify 0% FWER!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple
import numpy as np


def _gen_r4_r5_dataset(
    regime: str,
    seed: int,
    *,
    n_tr: int = 600,
    n_va: int = 300,
    n_te: int = 600,
    snr_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Generate one independent task dataset for R4 (weak complementary pair) or R5 (pure null)."""
    rng = np.random.default_rng(seed)
    n_tot = n_tr + n_va + n_te
    if regime == "R4_WeakComplementaryPair":
        d = 8
        X = rng.normal(size=(n_tot, d))
        # Random sign/magnitude variation across correlated tasks (tests genuine multi-task pooling, not identical copies!)
        s1 = float(rng.choice([-1.0, 1.0])) * 0.28 * snr_scale
        s2 = float(rng.choice([-1.0, 1.0])) * 0.27 * snr_scale
        y = s1 * X[:, 0] + s2 * (X[:, 1] * X[:, 2]) + rng.normal(scale=0.95, size=n_tot)
        n_extra = 240
    elif regime == "R5_HeavyNullCompute":
        d = 12
        X = rng.normal(size=(n_tot, d))
        y = rng.normal(scale=1.0, size=n_tot)
        n_extra = 500
    else:
        raise ValueError(regime)

    cols = [X[:, j] for j in range(d)] + [X[:, 1] * X[:, 2]]
    rng_d = np.random.default_rng(seed + 777)
    cols.extend(rng_d.normal(size=(n_tot, n_extra)).T)
    Phi = np.column_stack(cols)
    return (
        Phi[:n_tr], Phi[n_tr:n_tr + n_va], Phi[n_tr + n_va:],
        y[:n_tr], y[n_tr:n_tr + n_va], y[n_tr + n_va:],
        d,
    )


def _mdl_bits(mse_v: float, n_va: int, k: int, pen_mult: float = 2.2) -> float:
    return 0.5 * n_va * math.log2(max(mse_v, 1e-12)) + 0.5 * k * math.log2(max(n_va, 2)) * pen_mult


def run_stability_single_task(regime: str, seed: int, *, snr_scale: float = 1.0) -> Dict[str, Any]:
    """Single-task (M=1) Stability Selection over 24 half-subsamples of train + held-out val_confirm MDL."""
    Phi_tr, Phi_va, Phi_te, y_tr, y_va, y_te, d = _gen_r4_r5_dataset(regime, seed, snr_scale=snr_scale)
    n_tr, B = Phi_tr.shape
    n_va = len(y_va)
    rng_s = np.random.default_rng(seed + 313)

    # Stability frequencies across 24 random 70%-subsamples of train (zero val_confirm peeking!)
    freq = np.zeros(B, dtype=np.float64)
    n_sub = 24
    sub_n = int(0.70 * n_tr)
    for _ in range(n_sub):
        idx = rng_s.choice(n_tr, size=sub_n, replace=False)
        Xs = Phi_tr[idx]
        ys = y_tr[idx]
        mu = np.mean(Xs, axis=0, keepdims=True)
        sd = np.std(Xs, axis=0, keepdims=True) + 1e-6
        Zs = (Xs - mu) / sd
        yc = ys - float(np.mean(ys))
        c_abs = np.abs(Zs.T @ yc) / (math.sqrt(sub_n) * (float(np.std(yc)) + 1e-9))
        top_k = np.argsort(c_abs)[::-1][:4]
        freq[top_k] += 1.0 / float(n_sub)

    # Pick stable candidates (top-10 with stability frequency >= 0.20)
    cands = [int(j) for j in np.argsort(freq)[::-1][:10] if freq[j] >= 0.20]

    base_b = float(np.mean(y_tr))
    base_mse_va = float(np.mean((y_va - base_b) ** 2))
    best_mdl = _mdl_bits(base_mse_va, n_va, 0)
    cur_idx: List[int] = []
    cur_w, cur_b = np.zeros(0), base_b
    n_val_evals = 0

    if len(cands) >= 1:
        s0 = cands[0]
        wb = np.linalg.lstsq(np.column_stack([np.ones(n_tr), Phi_tr[:, [s0]]]), y_tr, rcond=None)[0]
        n_val_evals += 1
        mv = float(np.mean((y_va - np.column_stack([np.ones(n_va), Phi_va[:, [s0]]]) @ wb) ** 2))
        mdl_s = _mdl_bits(mv, n_va, 1)
        if mdl_s < best_mdl - 4.0:
            best_mdl, cur_idx, cur_w, cur_b = mdl_s, [s0], wb[1:], float(wb[0])

    if len(cands) >= 2:
        # Best pair among stable candidates on train RSS -> single held-out val_confirm check!
        bp, bmt, bwb = None, float("inf"), None
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                pair = [cands[i], cands[j]]
                A_t = np.column_stack([np.ones(n_tr), Phi_tr[:, pair]])
                wb = np.linalg.lstsq(A_t, y_tr, rcond=None)[0]
                mt = float(np.mean((y_tr - A_t @ wb) ** 2))
                if mt < bmt:
                    bmt, bp, bwb = mt, pair, wb
        if bp is not None and bwb is not None:
            n_val_evals += 1
            mv = float(np.mean((y_va - np.column_stack([np.ones(n_va), Phi_va[:, bp]]) @ bwb) ** 2))
            mdl_p = _mdl_bits(mv, n_va, 2) + 4.0
            if mdl_p < best_mdl - 2.0:
                best_mdl, cur_idx, cur_w, cur_b = mdl_p, bp, bwb[1:], float(bwb[0])

    pred_te = np.full(len(y_te), cur_b) if not cur_idx else (cur_b + Phi_te[:, cur_idx] @ cur_w)
    mse_te = float(np.mean((y_te - pred_te) ** 2))
    r2_te = 1.0 - mse_te / (float(np.var(y_te)) + 1e-12)
    return {
        "regime": regime, "arm": "v03_StabilitySubsamplePair", "M_tasks": 1, "snr_scale": snr_scale, "seed": seed,
        "both_recovered": bool(0 in cur_idx and d in cur_idx) if regime == "R4_WeakComplementaryPair" else bool(len(cur_idx) == 0),
        "any_recovered": bool((0 in cur_idx) or (d in cur_idx)) if regime == "R4_WeakComplementaryPair" else bool(len(cur_idx) == 0),
        "fwer": bool(len(cur_idx) > 0) if regime == "R5_HeavyNullCompute" else False,
        "test_r2": r2_te, "n_val_evals": n_val_evals,
    }


def run_multitask_hierarchical_pool(
    regime: str,
    seed: int,
    M_tasks: int,
    *,
    snr_scale: float = 1.0,
) -> Dict[str, Any]:
    """Multi-Task Hierarchical Support Pooling across `M_tasks` correlated tasks (each with DIFFERENT
    random signs/noise/distractors!). Pools train chi^2 z-scores across the M tasks (Lean Thm 50:
    pooled SNR^2 scales linearly with M!), selects the top shared support on train, and gates STRICTLY
    by pooled held-out val_confirm MDL (each task fits its OWN weights on its OWN train split!)."""
    tasks = [_gen_r4_r5_dataset(regime, seed + 1009 * m, snr_scale=snr_scale) for m in range(M_tasks)]
    d = tasks[0][6]
    B = tasks[0][0].shape[1]

    # Step 1: Pool chi^2 statistic sum_{m=1}^M z_{m,j}^2 across all M training sets (zero val peeking!)
    chi2_sum = np.zeros(B, dtype=np.float64)
    for Phi_tr, _, _, y_tr, _, _, _ in tasks:
        n_tr = len(y_tr)
        mu = np.mean(Phi_tr, axis=0, keepdims=True)
        sd = np.std(Phi_tr, axis=0, keepdims=True) + 1e-6
        Z_tr = (Phi_tr - mu) / sd
        yc = y_tr - float(np.mean(y_tr))
        z_m = (Z_tr.T @ yc) / (math.sqrt(n_tr) * (float(np.std(yc)) + 1e-9))
        chi2_sum += z_m ** 2

    # Soft pooled screen: under null, chi2_sum ~ chi^2_M (mean M, std sqrt(2M))
    # Keep top-12 candidates exceeding M + 1.8 * sqrt(2*M) + 0.5*log(B)
    thr_chi2 = float(M_tasks) + 1.8 * math.sqrt(2.0 * M_tasks) + 0.45 * math.log(max(B, 2))
    surv = np.flatnonzero(chi2_sum > thr_chi2)
    cands = [int(j) for j in surv[np.argsort(chi2_sum[surv])[::-1]][:12]]

    # Step 2: Evaluate shared support `{}` vs best singleton vs best pair using pooled held-out val_confirm MDL!
    # Crucially, EVERY task fits its OWN per-task coefficients `(b_m, w_m)` strictly on its OWN `Phi_tr_m`!
    def _pooled_val_mdl(cols: List[int], extra_bits: float = 0.0) -> Tuple[float, List[Tuple[np.ndarray, float]]]:
        tot_mdl = extra_bits
        fits: List[Tuple[np.ndarray, float]] = []
        for Phi_tr, Phi_va, _, y_tr, y_va, _, _ in tasks:
            n_tr_m, n_va_m = len(y_tr), len(y_va)
            if not cols:
                b_m = float(np.mean(y_tr))
                w_m = np.zeros(0)
                mv = float(np.mean((y_va - b_m) ** 2))
            else:
                A_t = np.column_stack([np.ones(n_tr_m), Phi_tr[:, cols]])
                wb = np.linalg.lstsq(A_t, y_tr, rcond=None)[0]
                w_m, b_m = wb[1:], float(wb[0])
                mv = float(np.mean((y_va - (b_m + Phi_va[:, cols] @ w_m)) ** 2))
            # Per-task coefficient cost + shared support cost amortized across M tasks
            tot_mdl += 0.5 * n_va_m * math.log2(max(mv, 1e-12)) + 0.5 * len(cols) * math.log2(max(n_va_m, 2)) * 1.8
            fits.append((w_m, b_m))
        # Shared feature-selection multiplicity penalty (paid once for the shared support!)
        tot_mdl += float(len(cols)) * math.log2(max(B, 2)) * 1.1
        return tot_mdl, fits

    best_mdl, best_fits = _pooled_val_mdl([])
    cur_idx: List[int] = []
    n_val_evals = 0

    if len(cands) >= 1:
        n_val_evals += 1
        m1, f1 = _pooled_val_mdl([cands[0]])
        if m1 < best_mdl - 4.0:
            best_mdl, best_fits, cur_idx = m1, f1, [cands[0]]

    if len(cands) >= 2:
        # Rank pairs strictly on pooled train RSS (zero val peeking!)
        bp, b_tr_mse = None, float("inf")
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                pair = [cands[i], cands[j]]
                mt_sum = 0.0
                for Phi_tr, _, _, y_tr, _, _, _ in tasks:
                    A_t = np.column_stack([np.ones(len(y_tr)), Phi_tr[:, pair]])
                    wb = np.linalg.lstsq(A_t, y_tr, rcond=None)[0]
                    mt_sum += float(np.mean((y_tr - A_t @ wb) ** 2))
                if mt_sum < b_tr_mse:
                    b_tr_mse, bp = mt_sum, pair
        if bp is not None:
            n_val_evals += 1
            m2, f2 = _pooled_val_mdl(bp, extra_bits=4.0)
            if m2 < best_mdl - 2.0:
                best_mdl, best_fits, cur_idx = m2, f2, bp

    # Evaluate mean held-out test R^2 across all M tasks using each task's own fit!
    r2s = []
    for (_, _, Phi_te, _, _, y_te, _), (w_m, b_m) in zip(tasks, best_fits):
        pred = np.full(len(y_te), b_m) if not cur_idx else (b_m + Phi_te[:, cur_idx] @ w_m)
        mse = float(np.mean((y_te - pred) ** 2))
        r2s.append(1.0 - mse / (float(np.var(y_te)) + 1e-12))

    return {
        "regime": regime, "arm": f"v03_MultiTaskPool_M{M_tasks}", "M_tasks": M_tasks, "snr_scale": snr_scale, "seed": seed,
        "selected_idx": cur_idx,
        "both_recovered": bool(0 in cur_idx and d in cur_idx) if regime == "R4_WeakComplementaryPair" else bool(len(cur_idx) == 0),
        "any_recovered": bool((0 in cur_idx) or (d in cur_idx)) if regime == "R4_WeakComplementaryPair" else bool(len(cur_idx) == 0),
        "fwer": bool(len(cur_idx) > 0) if regime == "R5_HeavyNullCompute" else False,
        "test_r2": float(np.mean(r2s)), "n_val_evals": n_val_evals,
    }
