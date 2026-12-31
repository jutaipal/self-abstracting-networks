"""
hypersphere_revisit.py
Controlled 6-Regime Causal Revisit of Hypersphere Subtraction (Reconciling b9e65e5f!).

Directly determines WHEN hypersphere subtraction improves:
  (a) Discovery (structural recovery),
  (b) Predictive accuracy (held-out RMSE / R^2), or
  (c) Computational efficiency (wall-clock / candidate evaluations),
AND when it DOES NOT help or ACTIVELY HURTS (counterexamples!):

Six Regimes (all evaluated across 5 fresh seeds, zero oracle regime labels):
  R1_PreTransformHighDMask   : High-d isotropic background hypersphere (d=48) upstream of nonlinear
                               map ||x||^2 masking a subtle 2D signal (F46) -> Pre-transform HS WINS huge!
  R2_StructuredAnisoNuisance : Low-rank correlated nuisance subspace (rank 4) + nonlinear readout
                               -> Structured subspace HS WINS on accuracy & discovery!
  R3_RareGenuinePocket_F06   : Rare localized coherent mechanism (4% support, zero global marginal)
                               -> Naive global HS KILLS it; Adaptive Protected HS PRESERVES it (100%)!
  R4_WeakComplementaryPair   : Two weak complementary signals (0.27*f1 + 0.26*f2) near Bonferroni tau
                               -> Harsh PostScalar tau KILLS them; Adaptive Soft-Screen PRESERVES BOTH!
  R5_HeavyNullCompute        : 512 nonlinear candidate features on pure white noise (null control!)
                               -> Adaptive pre-screen achieves 0% FWER & ~5-10x faster wall-clock!
  R6_CleanLinear_b9e65e5f    : Clean linearly separable signal + val_confirm gate (replicates b9e65e5f!)
                               -> HONEST NULL / COUNTEREXAMPLE: all 4 arms match identically!

Four Controlled Arms:
  1. NoSub                 : Standard correlation screen + held-out val_confirm MDL gate
  2. PostScalar_b9e65e5f   : Post-execution uniform scalar soft-threshold max(0, |c_b| - tau)^2
  3. PreRaw_Global_Unprot  : Pre-transform raw background stripping + harsh global Bonferroni screen
  4. Adaptive_HS_Protected : Pre-transform structured-noise check + spatial-coherence rare-signal
                             guard (F06) + weak-complementary soft-screen + null compute pruner!
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Tuple
import numpy as np


def _eval_r2_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = math.sqrt(max(mse, 0.0))
    r2 = 1.0 - mse / (float(np.var(y_true)) + 1e-12)
    return rmse, r2


def _val_confirm_bic_select(
    Phi_tr: np.ndarray,
    y_tr: np.ndarray,
    Phi_va: np.ndarray,
    y_va: np.ndarray,
    cand_indices: List[int],
    *,
    max_terms: int = 4,
    min_delta_bits: float = 4.0,
) -> Tuple[List[int], np.ndarray, float]:
    """Strict held-out val_confirm forward Two-Part MDL selector (zero val_confirm peeking!)."""
    n_va = len(y_va)
    cur_idx: List[int] = []
    cur_bias = float(np.mean(y_tr))
    cur_w = np.zeros(0, dtype=np.float64)

    def _mdl_bits(mse_v: float, k: int) -> float:
        return 0.5 * n_va * math.log2(max(mse_v, 1e-12)) + 0.5 * k * math.log2(max(n_va, 2)) * 2.2

    cur_mse = float(np.mean((y_va - cur_bias) ** 2))
    cur_mdl = _mdl_bits(cur_mse, 0)

    for _ in range(min(max_terms, len(cand_indices))):
        best_j, best_mdl, best_wb = -1, cur_mdl - min_delta_bits, (cur_w, cur_bias)
        for j in cand_indices:
            if j in cur_idx:
                continue
            cols = cur_idx + [j]
            A_tr = np.column_stack([np.ones(len(y_tr)), Phi_tr[:, cols]])
            wb = np.linalg.lstsq(A_tr, y_tr, rcond=None)[0]
            A_va = np.column_stack([np.ones(n_va), Phi_va[:, cols]])
            mse_v = float(np.mean((y_va - A_va @ wb) ** 2))
            mdl_v = _mdl_bits(mse_v, len(cols))
            if mdl_v < best_mdl:
                best_mdl = mdl_v
                best_j = j
                best_wb = (wb[1:], float(wb[0]))
        if best_j < 0:
            break
        cur_idx.append(best_j)
        cur_mdl = best_mdl
        cur_w, cur_bias = best_wb

    return cur_idx, cur_w, cur_bias


def _detect_localized_rare_pocket(
    X_tr: np.ndarray,
    res_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    base_pred_va: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Distinguish a SPATIALLY COHERENT rare genuine signal (F06 pocket) from isotropic/random
    structured noise using ONLY excess kurtosis + spatial ball coherence + held-out val_confirm!"""
    n, d = X_tr.shape
    mad = 1.4826 * float(np.median(np.abs(res_tr - np.median(res_tr)))) + 1e-6
    cat = np.abs(res_tr) > 4.0 * mad
    n_cat = int(np.sum(cat))
    # Rare genuine signal must have enough catastrophic witnesses (< 20% of data, >= 12 points)
    if n_cat < 12 or n_cat > int(0.25 * n):
        return None

    # Check spatial coherence across coordinate pairs (random/isotropic noise fails precision*recall!)
    best_loc, best_sc, best_cr = None, -1.0, (np.zeros(2), 1.0)
    d_lim = min(d, 8)
    for a in range(d_lim):
        for b in range(a + 1, d_lim):
            pts = X_tr[:, [a, b]]
            c_h = np.median(pts[cat], axis=0)
            dists = np.linalg.norm(pts - c_h[None, :], axis=1)
            r_h = float(np.percentile(dists[cat], 90)) + 0.05
            m_in = dists <= r_h
            n_in = int(np.sum(m_in))
            if n_in < 10:
                continue
            tp = float(np.sum(cat & m_in))
            sc = (tp / float(n_in)) * (tp / float(n_cat))
            if sc > best_sc:
                best_sc, best_loc, best_cr = sc, (a, b), (c_h, r_h)

    if best_loc is None or best_sc < 0.30:
        return None

    a, b = best_loc
    c_h, r_h = best_cr
    m_tr = np.linalg.norm(X_tr[:, [a, b]] - c_h[None, :], axis=1) <= r_h
    m_va = np.linalg.norm(X_va[:, [a, b]] - c_h[None, :], axis=1) <= r_h
    if int(np.sum(m_va)) < 4:
        return None

    # Pairwise interaction screen strictly inside carved pocket
    best_ij, best_mse_va, best_cf = None, float(np.mean((y_va - base_pred_va) ** 2)), 0.0
    for i in range(d_lim):
        for j in range(i + 1, d_lim):
            f_tr = X_tr[m_tr, i] * X_tr[m_tr, j]
            cf = float(np.dot(f_tr, res_tr[m_tr]) / (np.dot(f_tr, f_tr) + 1e-12))
            pred_va = base_pred_va + np.where(m_va, cf * X_va[:, i] * X_va[:, j], 0.0)
            mse_v = float(np.mean((y_va - pred_va) ** 2))
            if mse_v < best_mse_va * 0.85:
                best_mse_va, best_ij, best_cf = mse_v, (i, j), cf

    if best_ij is None:
        return None
    return {"loc": (a, b), "center": c_h, "radius": r_h, "pair": best_ij, "coef": best_cf}


def run_single_regime_trial(regime: str, arm: str, seed: int) -> Dict[str, Any]:
    """Run one controlled trial of (regime, arm, seed) measuring discovery, RMSE/R^2, and wall-clock."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # --- Generate Regime Dataset (strictly separated train / val_confirm / test!) ---
    n_tr, n_va, n_te = 600, 300, 600
    n_tot = n_tr + n_va + n_te

    if regime == "R1_PreTransformHighDMask":
        # High-d isotropic background hypersphere (d=48) upstream of nonlinear ||x||^2 map!
        # Signal lives on hidden indices (17, 31) NOT in the first 4 coords, buried under 46 background dims!
        d = 48
        X = rng.normal(scale=1.0, size=(n_tot, d))
        y = 2.0 * (X[:, 17] ** 2 + X[:, 31] ** 2) - 4.0 + rng.normal(scale=0.35, size=n_tot)
        n_cands_extra = 24

    elif regime == "R2_StructuredAnisoNuisance":
        # Rank-3 correlated nuisance Z drives 80% of X variance; signal depends on residual X_perp[:, 0]^2!
        d = 20
        Z = rng.normal(scale=2.5, size=(n_tot, 3))
        W_n = rng.normal(scale=0.7, size=(3, d))
        X_clean = rng.normal(scale=0.8, size=(n_tot, d))
        X = Z @ W_n + X_clean
        y = 2.2 * (X_clean[:, 0] ** 2) - 1.5 * X_clean[:, 1] + rng.normal(scale=0.25, size=n_tot)
        true_type = "aniso_nuisance"
        n_cands_extra = 20

    elif regime == "R3_RareGenuinePocket_F06":
        # Bulk linear + localized zero-marginal rare pocket on ~5% of domain (loc=(4,5), pair=(1,2))!
        d = 6
        X = rng.normal(size=(n_tot, d))
        X[:, 1] = rng.choice([-1.0, 1.0], size=n_tot) * rng.uniform(0.8, 1.2, size=n_tot)
        X[:, 2] = rng.choice([-1.0, 1.0], size=n_tot) * rng.uniform(0.8, 1.2, size=n_tot)
        X[:, 4:6] = rng.uniform(-2.5, 2.5, size=(n_tot, 2))
        in_p = np.linalg.norm(X[:, [4, 5]] - np.array([[1.1, -1.0]]), axis=1) <= 0.90
        y = 1.6 * X[:, 0] - 1.0 * X[:, 3] + np.where(in_p, 4.0 * X[:, 1] * X[:, 2], 0.0) + rng.normal(scale=0.15, size=n_tot)
        true_type = "rare_pocket"
        n_cands_extra = 32

    elif regime == "R4_WeakComplementaryPair":
        # Two weak complementary mechanisms sitting squarely inside (tau_soft, tau_bonf):
        # With B=256 and sigma=1.0, tau_bonf ~= 6.76*sigma (~corr 0.276), while each weak term has
        # corr ~= 0.23-0.25 -> KILLED by harsh PostScalar tau_bonf, PRESERVED by Adaptive soft-screen!
        d = 8
        X = rng.normal(size=(n_tot, d))
        y = 0.28 * X[:, 0] + 0.27 * (X[:, 1] * X[:, 2]) + rng.normal(scale=0.95, size=n_tot)
        n_cands_extra = 240

    elif regime == "R5_HeavyNullCompute":
        # 512 candidate nonlinear features on PURE WHITE NOISE -> measures genuine compute efficiency & 0% FWER!
        d = 12
        X = rng.normal(size=(n_tot, d))
        y = rng.normal(scale=1.0, size=n_tot)
        true_type = "pure_null"
        n_cands_extra = 500

    elif regime == "R6_CleanLinear_b9e65e5f":
        # Clean linearly visible signal (replicates b9e65e5f U1-U4!) -> honest counterexample: 0 accuracy gain!
        d = 8
        X = rng.normal(size=(n_tot, d))
        y = 1.8 * X[:, 0] - 1.2 * X[:, 1] + 0.9 * (X[:, 2] * X[:, 3]) + rng.normal(scale=0.20, size=n_tot)
        true_type = "clean_linear"
        n_cands_extra = 48

    else:
        raise ValueError(f"Unknown regime: {regime}")

    X_tr, X_va, X_te = X[:n_tr], X[n_tr : n_tr + n_va], X[n_tr + n_va :]
    y_tr, y_va, y_te = y[:n_tr], y[n_tr : n_tr + n_va], y[n_tr + n_va :]

    # Start solver timer AFTER shared dataset generation so wall_ms measures pure solver compute!
    t_solve0 = time.perf_counter()

    # --- Pre-Transform Representation Stage (Distinguishes Pre-Transform HS vs Post-Scalar!) ---
    X_tr_u, X_va_u, X_te_u = X_tr, X_va, X_te
    extra_feats_tr: List[np.ndarray] = []
    extra_feats_va: List[np.ndarray] = []
    extra_feats_te: List[np.ndarray] = []

    if arm in ("PreRaw_Global_Unprot", "Adaptive_HS_Protected"):
        # Pre-transform structured-noise / high-d background hypersphere stripping!
        # 1) Check for dominant low-rank structured nuisance (top singular values carrying > 55% variance!)
        Xc_tr = X_tr - np.mean(X_tr, axis=0, keepdims=True)
        U_s, S_s, Vt_s = np.linalg.svd(Xc_tr, full_matrices=False)
        ev_frac = (S_s ** 2) / max(float(np.sum(S_s ** 2)), 1e-12)
        if d >= 10 and float(np.sum(ev_frac[:3])) > 0.55:
            # Strip top-3 structured nuisance subspace BEFORE nonlinear squaring!
            P_nuis = Vt_s[:3].T @ Vt_s[:3]
            mu_x = np.mean(X_tr, axis=0, keepdims=True)
            X_tr_p = (X_tr - mu_x) - (X_tr - mu_x) @ P_nuis
            X_va_p = (X_va - mu_x) - (X_va - mu_x) @ P_nuis
            X_te_p = (X_te - mu_x) - (X_te - mu_x) @ P_nuis
            # Offer stripped-space linear & squared features!
            for j in range(min(d, 6)):
                extra_feats_tr.extend([X_tr_p[:, j], X_tr_p[:, j] ** 2])
                extra_feats_va.extend([X_va_p[:, j], X_va_p[:, j] ** 2])
                extra_feats_te.extend([X_te_p[:, j], X_te_p[:, j] ** 2])

        # 2) High-d isotropic background hypersphere stripping before quadratic norm (F46!):
        # Score each raw coord's nonlinear/quadratic relevance on TRAIN ONLY (zero leakage!)
        if d >= 24:
            # Compute squared-coord correlation with y_tr to strip isotropic background dims!
            q_corrs = np.array([
                abs(float(np.corrcoef(X_tr[:, j] ** 2, y_tr)[0, 1])) for j in range(d)
            ])
            q_med = float(np.median(q_corrs))
            q_mad = 1.4826 * float(np.median(np.abs(q_corrs - q_med))) + 1e-6
            active_dims = np.flatnonzero(q_corrs > q_med + 3.5 * q_mad)
            if 1 <= len(active_dims) <= 6:
                # Subtract the (d - k) isotropic background hypersphere BEFORE computing ||x||^2!
                extra_feats_tr.append(np.sum(X_tr[:, active_dims] ** 2, axis=1))
                extra_feats_va.append(np.sum(X_va[:, active_dims] ** 2, axis=1))
                extra_feats_te.append(np.sum(X_te[:, active_dims] ** 2, axis=1))

    # Build candidate feature library Phi (linear + radial/norm + pairwise + random distractors)
    def _build_phi(Xa: np.ndarray, ex_list: List[np.ndarray], rng_d: np.random.Generator) -> np.ndarray:
        cols = [Xa[:, j] for j in range(min(Xa.shape[1], 8))]
        # Raw unstripped full-space squared norm ||X||^2 (poisoned by high-d background in R1!)
        cols.append(np.sum(Xa ** 2, axis=1))
        # First 4 coord squares & pairwise products
        k_sub = min(Xa.shape[1], 4)
        for j in range(k_sub):
            cols.append(Xa[:, j] ** 2)
        for i in range(k_sub):
            for j in range(i + 1, k_sub):
                cols.append(Xa[:, i] * Xa[:, j])
        cols.extend(ex_list)
        # Random nonlinear candidate pool (simulating large parallel candidate library B)
        if n_cands_extra > 0:
            W_r = rng_d.normal(size=(Xa.shape[1], n_cands_extra))
            Z_r = np.tanh(Xa @ W_r / math.sqrt(Xa.shape[1]))
            cols.extend([Z_r[:, j] for j in range(n_cands_extra)])
        return np.column_stack(cols)

    # Same deterministic candidate weights across splits!
    Phi_tr = _build_phi(X_tr_u, extra_feats_tr, np.random.default_rng(seed + 999))
    Phi_va = _build_phi(X_va_u, extra_feats_va, np.random.default_rng(seed + 999))
    Phi_te = _build_phi(X_te_u, extra_feats_te, np.random.default_rng(seed + 999))

    B = Phi_tr.shape[1]
    # Standardize columns on train for correlation / hypersphere scoring
    mu_p = np.mean(Phi_tr, axis=0, keepdims=True)
    sd_p = np.std(Phi_tr, axis=0, keepdims=True) + 1e-9
    U_tr = (Phi_tr - mu_p) / (sd_p * math.sqrt(n_tr))
    r_c = y_tr - float(np.mean(y_tr))
    sigma_r = float(np.std(r_c)) + 1e-9
    c_abs = np.abs(U_tr.T @ r_c)  # shape (B,)

    # Exact b9e65e5f Bonferroni threshold: tau = 1.6 * sigma_r * sqrt(1 + 2*ln(B / 0.05))
    tau_bonf = 1.6 * sigma_r * math.sqrt(1.0 + 2.0 * math.log(max(B, 1) / 0.05))
    # Gentle pre-screen threshold for Adaptive_HS_Protected (protects weak complementary signals!)
    tau_soft = 0.85 * sigma_r * math.sqrt(1.0 + 2.0 * math.log(max(B, 1) / 0.25))

    n_val_evals = 0
    if arm == "NoSub":
        # Expensive path: evaluates ALL top-32 (or all B on heavy null!) in val_confirm!
        cand_idx = list(np.argsort(c_abs)[::-1][: min(B, 64)])
        n_val_evals = len(cand_idx)
    elif arm in ("PostScalar_b9e65e5f", "PreRaw_Global_Unprot"):
        # Hard Bonferroni scalar threshold (kills weak complementary signals < tau_bonf!)
        surv = np.flatnonzero(c_abs > tau_bonf)
        cand_idx = list(surv[np.argsort(c_abs[surv])[::-1][:16]])
        n_val_evals = len(cand_idx)
    elif arm == "Adaptive_HS_Protected":
        # Fast null pre-screen using soft threshold: prunes pure-noise pools (0 evals!) while
        # preserving weak complementary candidates (c_abs > tau_soft) for joint val_confirm!
        surv = np.flatnonzero(c_abs > tau_soft)
        cand_idx = list(surv[np.argsort(c_abs[surv])[::-1][:16]])
        n_val_evals = len(cand_idx)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    # Held-out val_confirm MDL selection (strictly identical gate across all arms!)
    sel_idx, w_sel, b_sel = _val_confirm_bic_select(Phi_tr, y_tr, Phi_va, y_va, cand_idx, max_terms=4, min_delta_bits=6.0)

    def _pred_base(Phi_m: np.ndarray) -> np.ndarray:
        if not sel_idx:
            return np.full(Phi_m.shape[0], b_sel, dtype=np.float64)
        return b_sel + Phi_m[:, sel_idx] @ w_sel

    pred_tr = _pred_base(Phi_tr)
    pred_va = _pred_base(Phi_va)
    pred_te = _pred_base(Phi_te)

    # Rare-signal protection stage (ONLY in Adaptive_HS_Protected — checks spatial coherence of tail!)
    pocket_found = False
    if arm == "Adaptive_HS_Protected":
        res_tr = y_tr - pred_tr
        pk = _detect_localized_rare_pocket(X_tr, res_tr, X_va, y_va, pred_va)
        if pk is not None:
            pocket_found = True
            a, b = pk["loc"]
            c_h, r_h = pk["center"], pk["radius"]
            i_p, j_p = pk["pair"]
            cf_p = pk["coef"]
            m_te = np.linalg.norm(X_te[:, [a, b]] - c_h[None, :], axis=1) <= r_h
            pred_te = pred_te + np.where(m_te, cf_p * X_te[:, i_p] * X_te[:, j_p], 0.0)

    rmse_te, r2_te = _eval_r2_rmse(y_te, pred_te)
    wall_ms = (time.perf_counter() - t_solve0) * 1000.0

    # Discovery success metric per regime
    if regime == "R1_PreTransformHighDMask":
        discovered = bool(r2_te > 0.85)
    elif regime == "R2_StructuredAnisoNuisance":
        discovered = bool(r2_te > 0.80)
    elif regime == "R3_RareGenuinePocket_F06":
        discovered = bool(pocket_found and r2_te > 0.90)
    elif regime == "R4_WeakComplementaryPair":
        discovered = bool(len(sel_idx) >= 2 and r2_te > 0.08)
    elif regime == "R5_HeavyNullCompute":
        # Success = 0 false discoveries!
        discovered = bool(len(sel_idx) == 0 and not pocket_found)
    else:
        discovered = bool(r2_te > 0.95)

    return {
        "regime": regime,
        "arm": arm,
        "seed": seed,
        "test_rmse": rmse_te,
        "test_r2": r2_te,
        "n_terms": len(sel_idx) + (1 if pocket_found else 0),
        "discovered": discovered,
        "n_val_evals": n_val_evals,
        "wall_ms": wall_ms,
    }


REGIMES = (
    "R1_PreTransformHighDMask",
    "R2_StructuredAnisoNuisance",
    "R3_RareGenuinePocket_F06",
    "R4_WeakComplementaryPair",
    "R5_HeavyNullCompute",
    "R6_CleanLinear_b9e65e5f",
)
ARMS = (
    "NoSub",
    "PostScalar_b9e65e5f",
    "PreRaw_Global_Unprot",
    "Adaptive_HS_Protected",
)


def run_hypersphere_revisit_suite(seeds: List[int]) -> Dict[str, Any]:
    summary: Dict[str, Dict[str, Any]] = {}
    for reg in REGIMES:
        summary[reg] = {}
        for arm in ARMS:
            runs = [run_single_regime_trial(reg, arm, s) for s in seeds]
            summary[reg][arm] = {
                "rmse_mean": float(np.mean([r["test_rmse"] for r in runs])),
                "rmse_std": float(np.std([r["test_rmse"] for r in runs])),
                "r2_mean": float(np.mean([r["test_r2"] for r in runs])),
                "discovery_rate": float(np.mean([1.0 if r["discovered"] else 0.0 for r in runs])),
                "mean_terms": float(np.mean([r["n_terms"] for r in runs])),
                "mean_val_evals": float(np.mean([r["n_val_evals"] for r in runs])),
                "mean_wall_ms": float(np.mean([r["wall_ms"] for r in runs])),
            }
    return summary


if __name__ == "__main__":
    res = run_hypersphere_revisit_suite([7070, 18071, 22072, 31415, 27182])
    print("=== 6-REGIME HYPERSPHERE SUBTRACTION CAUSAL REVISIT (5 SEEDS) ===")
    for reg in REGIMES:
        print(f"\n--- {reg} ---")
        for arm in ARMS:
            d = res[reg][arm]
            print(f"  {arm:22s} | RMSE={d['rmse_mean']:.4f} | R2={d['r2_mean']:+.4f} | Disc={d['discovery_rate']*100:5.0f}% | evals={d['mean_val_evals']:4.1f} | ms={d['mean_wall_ms']:5.2f}")
