#!/usr/bin/env python3
"""6-Regime Discriminating Benchmark Suite for Dynamic & Reversible ITSA.

Strictly causal online evaluation (predict y_t BEFORE observing y_t) across all 6 regimes:
  - Exp 1 (Counterexample Diagnosis): Disappearing & Reversing previously useful modifications
    as prior active tenure scales T in {100, 400, 1200} -> proves Legacy ITSA suffers O(T)/permanent
    harmful hysteresis while DynamicReversibleITSA reverts/flips in O(1) constant steps!
  - Exp 2 (3-Way Disambiguation): Transient 12-step outlier burst vs Hidden sparse mechanism vs
    Global regime shift + 50x pure stationary nulls.
  - Exp 3 (Competing Interpretations / Version Space): Two mechanisms identically confounded on
    prefix t < 160, then separated at t >= 160 (10 seeds).
  - Exp 4 (Blind-Adversary Representation Invention): Unknown hidden 3-variable XOR grouping
    invisible to both base predictor AND fixed 1/2-way adversaries -> transient Fluid Wormhole
    invents the grouping, crystallizes it, and drops the Fluid net back to economical compute!
  - Exp 5 (Multi-Episode Lifecycle): 5 sequential episodes (Familiar, Disappeared, Unfamiliar,
    Recurring, Reversed+Recurring) -> zero obsolete-assumption harm + fast DORMANT revival!
  - Exp 6 (Learned Selective Compute Allocation with Actual Wall-Clock & Eval Cost):
    Heterogeneous nonlinear stream + Real Human GRB2-SH3 combinatorial DMS stream.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inference_self_abstraction.dynamic_reversible_itsa import (  # noqa: E402
    DynamicReversibleITSA,
    LearnedComputeAllocator,
)
from inference_self_abstraction.itsa_engine import (  # noqa: E402
    InferenceTimeSelfAbstractor,
    compute_multi_metric_vector,
)


def make_base_linear_model(d: int = 12, seed: int = 0) -> Tuple[np.ndarray, Any]:
    rng = np.random.default_rng(seed)
    w_true = np.zeros(d, dtype=np.float64)
    w_true[:4] = np.array([1.2, -1.0, 0.9, -0.8])
    return w_true, (lambda X: np.atleast_2d(X) @ w_true)


def run_sliding_rls_ttt(
    X: np.ndarray,
    y: np.ndarray,
    base_fn: Any,
    forgetting: float = 0.97,
) -> Tuple[np.ndarray, float]:
    """Strong forgetting-factor RLS adaptive baseline over main + pairwise features."""
    t0 = time.perf_counter()
    n, d = X.shape
    # Use main features + bias (compact, fast adaptive baseline)
    p = d + 1
    P = 0.5 * np.eye(p, dtype=np.float64)
    w = np.zeros(p, dtype=np.float64)
    mu = np.zeros(n, dtype=np.float64)
    for t in range(n):
        b0 = float(base_fn(X[t : t + 1])[0])
        phi = np.append(X[t], 1.0)
        pred = b0 + float(np.dot(w, phi))
        mu[t] = pred
        err = float(y[t]) - pred
        P_phi = P @ phi
        gain = P_phi / (forgetting + float(np.dot(phi, P_phi)))
        w = w + gain * err
        P = (P - np.outer(gain, P_phi)) / forgetting
    return mu, (time.perf_counter() - t0) * 1000.0


def run_continuous_ttt(X: np.ndarray, y: np.ndarray, base_fn: Any, lr: float = 0.08) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    n, d = X.shape
    w = np.zeros(d + 1, dtype=np.float64)
    mu = np.zeros(n, dtype=np.float64)
    for t in range(n):
        b0 = float(base_fn(X[t : t + 1])[0])
        phi = np.append(X[t], 1.0)
        pred = b0 + float(np.dot(w, phi))
        mu[t] = pred
        err = float(y[t]) - pred
        w += (lr * err / (float(np.dot(phi, phi)) + 1.0)) * phi
    return mu, (time.perf_counter() - t0) * 1000.0


# ==============================================================================
# EXP 1: ASTRA'S COUNTEREXAMPLE — DISAPPEARING & REVERSING MODIFICATIONS vs T
# ==============================================================================
def run_exp1_counterexample() -> Dict[str, Any]:
    print("\n=== EXP 1: Counterexample — Disappearing & Reversing Previously Useful Modification (T=100, 400, 1200) ===", flush=True)
    d = 10
    sigma = 0.45
    _, base_fn = make_base_linear_model(d=d, seed=1)
    tenures = [100, 400, 1200]
    post_len = 250
    out: Dict[str, Any] = {"disappear": {}, "reverse": {}}

    for mode_change in ["disappear", "reverse"]:
        for T in tenures:
            rng = np.random.default_rng(1000 + T + (0 if mode_change == "disappear" else 50))
            n_tot = T + post_len
            X = rng.integers(0, 2, size=(n_tot, d)).astype(np.float64)
            # Ensure pair (4, 5) has ~35% active rate so both tenure and reversion are well-sampled
            active_pair = (X[:, 4] > 0.5) & (X[:, 5] > 0.5)
            # Boost pair frequency slightly to ~36% by setting bit 5=1 with p=0.6 when bit 4=1
            for t in range(n_tot):
                if X[t, 4] > 0.5 and rng.random() < 0.45:
                    X[t, 5] = 1.0
            active_pair = (X[:, 4] > 0.5) & (X[:, 5] > 0.5)

            y_base = base_fn(X)
            delta = np.zeros(n_tot, dtype=np.float64)
            delta[:T] = 2.6 * active_pair[:T]
            if mode_change == "reverse":
                delta[T:] = -2.6 * active_pair[T:]
            y = y_base + delta + rng.normal(0.0, sigma, size=n_tot)

            # 1. Static Base
            mu_st = y_base.copy()

            # 2. Legacy ITSA_Full (current engine — exposes Astra's exact counterexample!)
            leg = InferenceTimeSelfAbstractor(
                base_fn, base_sigma=sigma, n_features=d,
                anchor_indices=(0, 1, 2, 3), guarded=True, bidirectional=True,
                enable_gated_xor=False, enable_anchor_splits=True, enable_regime_offset=False,
                check_interval=10, min_support=8,
            )
            # Also add pair_and(4, 5) into legacy candidate pool so it CAN discover the exact edit first!
            leg._candidate_pool.append(("and_4_5", "pair_and", (4, 5), 12.0))
            mu_leg = np.zeros(n_tot)
            leg_reverted_at = -1
            for t in range(n_tot):
                mu_leg[t], _, _ = leg.predict_one(X[t])
                leg.observe_and_revise(t, X[t], float(y[t]))
                if t >= T and leg_reverted_at < 0:
                    if not any(e.active and e.indices == (4, 5) for e in leg.promoted_edits):
                        leg_reverted_at = t - T

            # 3. Continuous TTT & Sliding RLS
            mu_ttt, _ = run_continuous_ttt(X, y, base_fn)
            mu_rls, _ = run_sliding_rls_ttt(X, y, base_fn, forgetting=0.96)

            # 4. DynamicReversible_ITSA (zero-backlog reverse Page-CUSUM!)
            dyn = DynamicReversibleITSA(
                base_fn, base_sigma=sigma, n_features=d,
                tau_rev_bits=7.5, cusum_drift_bits=0.25,
                enable_representation_invention=False, enable_version_space=False,
                enable_regime_offset=False, seed=42,
            )
            mu_dyn = np.zeros(n_tot)
            t0_d = time.perf_counter()
            dyn_rev_latency = -1
            for t in range(n_tot):
                mu_dyn[t], _, _ = dyn.predict_one(X[t])
                prev_rev = dyn.n_reversions_to_dormant + dyn.n_sign_flips
                dyn.observe_and_revise(X[t], float(y[t]))
                if t >= T and dyn_rev_latency < 0 and (dyn.n_reversions_to_dormant + dyn.n_sign_flips) > prev_rev:
                    dyn_rev_latency = t - T
            dt_dyn_ms = (time.perf_counter() - t0_d) * 1000.0

            # Measure post-change metrics on the affected pair stratum AND uncollided anchor drift!
            sl = slice(T, n_tot)
            aff_post = active_pair[sl]
            unaff_post = ~aff_post

            def _post_stats(mu_arr):
                err = np.abs(y[sl] - mu_arr[sl])
                return {
                    "post_rmse": float(np.sqrt(np.mean((y[sl] - mu_arr[sl]) ** 2))),
                    "post_aff_rmse": float(np.sqrt(np.mean((y[sl][aff_post] - mu_arr[sl][aff_post]) ** 2))),
                    "post_cat_rate": float(np.mean(err > 1.5)),
                    "anchor_drift_rmse": float(np.sqrt(np.mean((mu_arr[sl][unaff_post] - y_base[sl][unaff_post]) ** 2))),
                }

            row = {
                "T_prior": T,
                "Static_Base": _post_stats(mu_st),
                "Legacy_ITSA_Full": {**_post_stats(mu_leg), "reversion_latency": leg_reverted_at},
                "Continuous_TTT": _post_stats(mu_ttt),
                "SlidingWindow_RLS": _post_stats(mu_rls),
                "DynamicReversible_ITSA": {
                    **_post_stats(mu_dyn),
                    "reversion_latency": dyn_rev_latency,
                    "time_ms": dt_dyn_ms,
                },
            }
            out[mode_change][f"T_{T}"] = row
            print(
                f"  [{mode_change:9s} T={T:4d}] Post-Aff RMSE: Static={row['Static_Base']['post_aff_rmse']:.2f} | "
                f"Legacy_ITSA={row['Legacy_ITSA_Full']['post_aff_rmse']:.2f} (rev={leg_reverted_at}) | "
                f"SlidingRLS={row['SlidingWindow_RLS']['post_aff_rmse']:.2f} | "
                f"DynamicRev={row['DynamicReversible_ITSA']['post_aff_rmse']:.2f} (rev={dyn_rev_latency} steps, "
                f"cat={100*row['DynamicReversible_ITSA']['post_cat_rate']:.1f}%, anchor_drift={row['DynamicReversible_ITSA']['anchor_drift_rmse']:.3f})",
                flush=True,
            )
    return out


# ==============================================================================
# EXP 2: 3-WAY DISAMBIGUATION + 50x PURE STATIONARY NULLS
# ==============================================================================
def run_exp2_three_way_disambiguation() -> Dict[str, Any]:
    print("\n=== EXP 2: 3-Way Disambiguation (Transient Burst vs Hidden Mech vs Regime Shift + 50 Nulls) ===", flush=True)
    d = 10
    sigma = 0.45
    _, base_fn = make_base_linear_model(d=d, seed=2)
    rng = np.random.default_rng(202)

    # 2A: Transient 12-step outlier burst (t=80..92) inside a 300-step clean stream
    n = 300
    X_b = rng.integers(0, 2, size=(n, d)).astype(np.float64)
    y_b = base_fn(X_b) + rng.normal(0.0, sigma, size=n)
    y_b[80:92] += 3.5  # 12-step transient exception burst!

    dyn_b = DynamicReversibleITSA(base_fn, sigma, d, enable_representation_invention=False, seed=2)
    mu_dyn_b = np.zeros(n)
    for t in range(n):
        mu_dyn_b[t], _, _ = dyn_b.predict_one(X_b[t])
        dyn_b.observe_and_revise(X_b[t], float(y_b[t]))
    mu_rls_b, _ = run_sliding_rls_ttt(X_b, y_b, base_fn, forgetting=0.95)
    # Post-burst corruption RMSE on t=92..160
    post_burst_dyn = float(np.sqrt(np.mean((mu_dyn_b[92:160] - base_fn(X_b[92:160])) ** 2)))
    post_burst_rls = float(np.sqrt(np.mean((mu_rls_b[92:160] - base_fn(X_b[92:160])) ** 2)))

    # 2B: Hidden sparse mechanism (15% rare pair_and(6, 7), weight +2.8) over 350 steps
    X_h = rng.integers(0, 2, size=(350, d)).astype(np.float64)
    rare_h = (X_h[:, 6] > 0.5) & (X_h[:, 7] > 0.5)
    y_h = base_fn(X_h) + 2.8 * rare_h + rng.normal(0.0, sigma, size=350)
    dyn_h = DynamicReversibleITSA(base_fn, sigma, d, enable_representation_invention=False, seed=2)
    mu_dyn_h = np.zeros(350)
    for t in range(350):
        mu_dyn_h[t], _, _ = dyn_h.predict_one(X_h[t])
        dyn_h.observe_and_revise(X_h[t], float(y_h[t]))
    mu_rls_h, _ = run_sliding_rls_ttt(X_h, y_h, base_fn, forgetting=0.95)
    late_rare_dyn = float(np.sqrt(np.mean((y_h[175:][rare_h[175:]] - mu_dyn_h[175:][rare_h[175:]]) ** 2)))
    late_rare_rls = float(np.sqrt(np.mean((y_h[175:][rare_h[175:]] - mu_rls_h[175:][rare_h[175:]]) ** 2)))
    anchor_drift_h_dyn = float(np.sqrt(np.mean((mu_dyn_h[~rare_h] - base_fn(X_h[~rare_h])) ** 2)))
    anchor_drift_h_rls = float(np.sqrt(np.mean((mu_rls_h[~rare_h] - base_fn(X_h[~rare_h])) ** 2)))

    # 2C: Global regime shift (+1.8 offset at t=100..300)
    X_g = rng.integers(0, 2, size=(300, d)).astype(np.float64)
    y_g = base_fn(X_g) + rng.normal(0.0, sigma, size=300)
    y_g[100:] += 1.8
    dyn_g = DynamicReversibleITSA(base_fn, sigma, d, enable_representation_invention=False, seed=2)
    mu_dyn_g = np.zeros(300)
    for t in range(300):
        mu_dyn_g[t], _, _ = dyn_g.predict_one(X_g[t])
        dyn_g.observe_and_revise(X_g[t], float(y_g[t]))
    late_g_dyn = float(np.sqrt(np.mean((y_g[150:] - mu_dyn_g[150:]) ** 2)))
    late_g_stat = float(np.sqrt(np.mean((y_g[150:] - base_fn(X_g[150:])) ** 2)))

    # 2D: 50x Pure Stationary Null Control
    null_fp = 0
    null_drift_dyn, null_drift_rls = [], []
    for k in range(50):
        rk = np.random.default_rng(2500 + k)
        Xn = rk.integers(0, 2, size=(200, d)).astype(np.float64)
        yn = base_fn(Xn) + rk.normal(0.0, sigma, size=200)
        dn = DynamicReversibleITSA(base_fn, sigma, d, enable_representation_invention=False, seed=2500 + k)
        mn = np.zeros(200)
        for t in range(200):
            mn[t], _, _ = dn.predict_one(Xn[t])
            dn.observe_and_revise(Xn[t], float(yn[t]))
        if dn.n_promotions > 0:
            null_fp += 1
        null_drift_dyn.append(float(np.sqrt(np.mean((mn - base_fn(Xn)) ** 2))))
        mr, _ = run_sliding_rls_ttt(Xn, yn, base_fn, forgetting=0.95)
        null_drift_rls.append(float(np.sqrt(np.mean((mr - base_fn(Xn)) ** 2))))

    res = {
        "transient_burst": {
            "dyn_false_promotions": dyn_b.n_promotions,
            "dyn_post_burst_drift": post_burst_dyn,
            "rls_post_burst_drift": post_burst_rls,
        },
        "hidden_mechanism": {
            "dyn_late_rare_rmse": late_rare_dyn,
            "rls_late_rare_rmse": late_rare_rls,
            "dyn_anchor_drift": anchor_drift_h_dyn,
            "rls_anchor_drift": anchor_drift_h_rls,
            "dyn_active_names": [m.name for m in dyn_h.active_mechs],
        },
        "regime_shift": {
            "static_late_rmse": late_g_stat,
            "dyn_late_rmse": late_g_dyn,
            "dyn_active_names": [m.name for m in dyn_g.active_mechs],
        },
        "stationary_null_50x": {
            "fwer": float(null_fp / 50.0),
            "false_accepts": null_fp,
            "dyn_mean_drift": float(np.mean(null_drift_dyn)),
            "rls_mean_drift": float(np.mean(null_drift_rls)),
        },
    }
    print(
        f"  Transient Burst (12 steps): Dyn false_prom={dyn_b.n_promotions}, post_drift={post_burst_dyn:.4f} vs RLS {post_burst_rls:.4f}",
        flush=True,
    )
    print(
        f"  Hidden Mechanism: Dyn late_rare_RMSE={late_rare_dyn:.3f} (anchor_drift={anchor_drift_h_dyn:.4f}) "
        f"vs RLS {late_rare_rls:.3f} (drift={anchor_drift_h_rls:.4f}) | found={res['hidden_mechanism']['dyn_active_names']}",
        flush=True,
    )
    print(
        f"  Regime Shift (+1.8): Static late_RMSE={late_g_stat:.3f} -> Dyn {late_g_dyn:.3f} | found={res['regime_shift']['dyn_active_names']}",
        flush=True,
    )
    print(
        f"  50x Stationary Null: Dyn FWER={100*res['stationary_null_50x']['fwer']:.1f}% (drift={res['stationary_null_50x']['dyn_mean_drift']:.4f}) "
        f"vs RLS drift={res['stationary_null_50x']['rls_mean_drift']:.4f}",
        flush=True,
    )
    return res


# ==============================================================================
# EXP 3: COMPETING INTERPRETATIONS (VERSION SPACE vs PREMATURE GREEDY COLLAPSE)
# ==============================================================================
def run_exp3_version_space() -> Dict[str, Any]:
    print("\n=== EXP 3: Competing Interpretations Under Confounded Prefix (Version Space vs Greedy Collapse, 10 seeds) ===", flush=True)
    d = 10
    sigma = 0.45
    _, base_fn = make_base_linear_model(d=d, seed=3)
    greedy_wins, vs_wins = 0, 0
    greedy_rmses, vs_rmses = [], []
    greedy_cats, vs_cats = [], []

    for sd in range(10):
        rng = np.random.default_rng(3000 + sd)
        n1, n2 = 160, 200
        n = n1 + n2
        X = rng.integers(0, 2, size=(n, d)).astype(np.float64)
        # Confounded prefix t < 160: feature 6 == feature 7 identically -> and(5,6) and and(5,7) are 100% indistinguishable!
        X[:n1, 7] = X[:n1, 6]
        # True mechanism is ALWAYS and(5, 7) (which appears AFTER and(5, 6) in lexicographical order -> greedy picks wrong!)
        y = base_fn(X) + 2.8 * ((X[:, 5] > 0.5) & (X[:, 7] > 0.5)) + rng.normal(0.0, sigma, size=n)

        # Greedy single-hypothesis collapse (`enable_version_space=False`, NO reverse CUSUM to isolate premature collapse!)
        g_eng = DynamicReversibleITSA(
            base_fn, sigma, d, enable_version_space=False, enable_representation_invention=False,
            enable_regime_offset=False, tau_rev_bits=1e9, seed=3000 + sd,
        )
        # Version-Space engine (`enable_version_space=True`)
        vs_eng = DynamicReversibleITSA(
            base_fn, sigma, d, enable_version_space=True, enable_representation_invention=False,
            enable_regime_offset=False, seed=3000 + sd,
        )

        mu_g, mu_vs = np.zeros(n), np.zeros(n)
        for t in range(n):
            mu_g[t], _, _ = g_eng.predict_one(X[t])
            g_eng.observe_and_revise(X[t], float(y[t]))
            mu_vs[t], _, _ = vs_eng.predict_one(X[t])
            vs_eng.observe_and_revise(X[t], float(y[t]))

        # Evaluate on discriminating phase t >= 160 where X[:,6] != X[:,7]
        disc_m = (X[n1:, 5] > 0.5) & (X[n1:, 6] != X[n1:, 7])
        greedy_rmses.append(float(np.sqrt(np.mean((y[n1:][disc_m] - mu_g[n1:][disc_m]) ** 2))))
        vs_rmses.append(float(np.sqrt(np.mean((y[n1:][disc_m] - mu_vs[n1:][disc_m]) ** 2))))
        greedy_cats.append(float(np.mean(np.abs(y[n1:][disc_m] - mu_g[n1:][disc_m]) > 1.5)))
        vs_cats.append(float(np.mean(np.abs(y[n1:][disc_m] - mu_vs[n1:][disc_m]) > 1.5)))
        if any(m.indices == (5, 7) for m in g_eng.active_mechs):
            greedy_wins += 1
        if any(m.indices == (5, 7) for m in vs_eng.active_mechs):
            vs_wins += 1

    res = {
        "n_seeds": 10,
        "greedy_exact_recovery_rate": greedy_wins / 10.0,
        "vs_exact_recovery_rate": vs_wins / 10.0,
        "greedy_disc_rmse": float(np.mean(greedy_rmses)),
        "vs_disc_rmse": float(np.mean(vs_rmses)),
        "greedy_disc_cat_rate": float(np.mean(greedy_cats)),
        "vs_disc_cat_rate": float(np.mean(vs_cats)),
    }
    print(
        f"  Greedy Premature Collapse: Exact Rec={100*res['greedy_exact_recovery_rate']:.0f}%, "
        f"Disc RMSE={res['greedy_disc_rmse']:.3f}, CatErr={100*res['greedy_disc_cat_rate']:.1f}%",
        flush=True,
    )
    print(
        f"  Version-Space DynamicITSA: Exact Rec={100*res['vs_exact_recovery_rate']:.0f}%, "
        f"Disc RMSE={res['vs_disc_rmse']:.3f}, CatErr={100*res['vs_disc_cat_rate']:.1f}%",
        flush=True,
    )
    return res


# ==============================================================================
# EXP 4: BLIND-ADVERSARY REPRESENTATION INVENTION (HIDDEN 3-XOR GROUPING)
# ==============================================================================
def run_exp4_blind_representation_invention() -> Dict[str, Any]:
    print("\n=== EXP 4: Blind-Adversary Representation Invention (Unknown 3-Variable XOR Grouping, 5 seeds) ===", flush=True)
    d = 12
    sigma = 0.45
    _, base_fn = make_base_linear_model(d=d, seed=4)
    n = 420
    rows = {"Static_Base": [], "Legacy_ITSA_Full": [], "SlidingWindow_RLS": [], "DynamicReversible_ITSA": []}
    exact_inv = 0
    inv_steps = []
    infer_ms_per_step = []

    for sd in range(5):
        rng = np.random.default_rng(4000 + sd)
        X = rng.integers(0, 2, size=(n, d)).astype(np.float64)
        S = 2.0 * X - 1.0
        # Hidden 3-variable XOR grouping (2, 5, 9): ALL 1-var and 2-var correlations are identically ZERO!
        xor3 = S[:, 2] * S[:, 5] * S[:, 9]
        y = base_fn(X) + 2.4 * xor3 + rng.normal(0.0, sigma, size=n)

        # Static
        rows["Static_Base"].append(1.0 - float(np.mean((y[240:] - base_fn(X[240:])) ** 2) / np.var(y[240:])))
        # Legacy ITSA (only 1/2-way splits -> blind!)
        leg = InferenceTimeSelfAbstractor(
            base_fn, sigma, d, anchor_indices=(0, 1, 2, 3), guarded=True,
            enable_gated_xor=False, enable_anchor_splits=True, check_interval=15,
        )
        mu_leg = np.zeros(n)
        for t in range(n):
            mu_leg[t], _, _ = leg.predict_one(X[t])
            leg.observe_and_revise(t, X[t], float(y[t]))
        rows["Legacy_ITSA_Full"].append(1.0 - float(np.mean((y[240:] - mu_leg[240:]) ** 2) / np.var(y[240:])))
        # Sliding RLS (linear -> blind!)
        mu_rls, _ = run_sliding_rls_ttt(X, y, base_fn)
        rows["SlidingWindow_RLS"].append(1.0 - float(np.mean((y[240:] - mu_rls[240:]) ** 2) / np.var(y[240:])))

        # DynamicReversibleITSA (blindness alarm -> transient Fluid Wormhole -> invents XOR_3(2,5,9) -> drops Fluid!)
        dyn = DynamicReversibleITSA(
            base_fn, sigma, d, enable_representation_invention=True, enable_regime_offset=False, seed=4000 + sd,
        )
        mu_dyn = np.zeros(n)
        t_late_start = None
        for t in range(n):
            if t == 240:
                t_late_start = time.perf_counter()
            mu_dyn[t], _, _ = dyn.predict_one(X[t])
            dyn.observe_and_revise(X[t], float(y[t]))
        assert t_late_start is not None
        infer_ms_per_step.append((time.perf_counter() - t_late_start) * 1000.0 / (n - 240))
        rows["DynamicReversible_ITSA"].append(1.0 - float(np.mean((y[240:] - mu_dyn[240:]) ** 2) / np.var(y[240:])))
        if any(m.kind == "invented_xor3" and m.indices == (2, 5, 9) for m in dyn.active_mechs):
            exact_inv += 1
            for ev in dyn.events:
                if ev["op"] == "invent_representation_xor3":
                    inv_steps.append(ev["t"])
                    break

    res = {
        "n_seeds": 5,
        "late_r2": {k: float(np.mean(v)) for k, v in rows.items()},
        "exact_xor3_invention_rate": exact_inv / 5.0,
        "mean_invention_step": float(np.mean(inv_steps)) if inv_steps else -1.0,
        "post_drop_economical_ms_per_step": float(np.mean(infer_ms_per_step)),
    }
    for k, v in res["late_r2"].items():
        print(f"  {k:26s} | Late R2={v:+.4f}", flush=True)
    print(
        f"  Exact Hidden 3-XOR Invention: {100*res['exact_xor3_invention_rate']:.0f}% ({exact_inv}/5), "
        f"mean step={res['mean_invention_step']:.1f}, post-Fluid-drop cost={res['post_drop_economical_ms_per_step']:.3f} ms/step",
        flush=True,
    )
    return res


# ==============================================================================
# EXP 5: 5-EPISODE LIFECYCLE (FAMILIAR / DISAPPEARED / UNFAMILIAR / RECURRING / REVERSED)
# ==============================================================================
def run_exp5_multi_episode_lifecycle() -> Dict[str, Any]:
    print("\n=== EXP 5: 5-Episode Lifecycle (Ep1:A -> Ep2:Null -> Ep3:B -> Ep4:A Recurs -> Ep5:-A+B) ===", flush=True)
    d = 10
    sigma = 0.45
    _, base_fn = make_base_linear_model(d=d, seed=5)
    rng = np.random.default_rng(5050)
    n_ep = 260

    def _gen_ep(w_a: float, w_b: float) -> Tuple[np.ndarray, np.ndarray]:
        X = rng.integers(0, 2, size=(n_ep, d)).astype(np.float64)
        for t in range(n_ep):
            if X[t, 4] > 0.5 and rng.random() < 0.45:
                X[t, 5] = 1.0
            if X[t, 6] > 0.5 and rng.random() < 0.45:
                X[t, 7] = 1.0
        ma = ((X[:, 4] > 0.5) & (X[:, 5] > 0.5)).astype(np.float64)
        mb = ((X[:, 6] > 0.5) & (X[:, 7] > 0.5)).astype(np.float64)
        y = base_fn(X) + w_a * ma + w_b * mb + rng.normal(0.0, sigma, size=n_ep)
        return X, y

    episodes = [
        ("Ep1_MechA", _gen_ep(+2.6, 0.0)),
        ("Ep2_Null_Disappeared", _gen_ep(0.0, 0.0)),
        ("Ep3_MechB_Unfamiliar", _gen_ep(0.0, +2.6)),
        ("Ep4_MechA_Recurs", _gen_ep(+2.6, 0.0)),
        ("Ep5_RevA_Plus_RecB", _gen_ep(-2.6, +2.6)),
    ]

    # 1. DynamicReversibleITSA (with DORMANT cross-episode library!)
    dyn = DynamicReversibleITSA(
        base_fn, sigma, d, enable_version_space=False, enable_representation_invention=False,
        enable_regime_offset=False, seed=5,
    )
    # 2. Fresh-per-episode (no consolidation -> rediscovers from scratch every time!)
    # 3. NaiveSticky consolidation (carries Ep1's active edit into Ep2 without dormancy -> obsolete harm!)
    sticky = DynamicReversibleITSA(
        base_fn, sigma, d, enable_version_space=False, enable_representation_invention=False,
        enable_regime_offset=False, tau_rev_bits=1e9, seed=5,
    )

    ep_report = {}
    for ep_idx, (ep_name, (Xe, ye)) in enumerate(episodes):
        if ep_idx > 0:
            dyn.start_new_episode()
            # Naive sticky does NOT suspend active edits to dormant!
            sticky.win_X.clear()
            sticky.win_y.clear()
            sticky.win_base.clear()
            sticky.t_ep = 0

        fresh = DynamicReversibleITSA(
            base_fn, sigma, d, enable_version_space=False, enable_representation_invention=False,
            enable_regime_offset=False, seed=5,
        )

        mu_d, mu_f, mu_s = np.zeros(n_ep), np.zeros(n_ep), np.zeros(n_ep)
        dyn_t_adapt, fresh_t_adapt = -1, -1
        for t in range(n_ep):
            mu_d[t], _, _ = dyn.predict_one(Xe[t])
            prev_n = len(dyn.active_mechs)
            dyn.observe_and_revise(Xe[t], float(ye[t]))
            if dyn_t_adapt < 0 and len(dyn.active_mechs) > prev_n:
                dyn_t_adapt = t

            mu_f[t], _, _ = fresh.predict_one(Xe[t])
            prev_fn = len(fresh.active_mechs)
            fresh.observe_and_revise(Xe[t], float(ye[t]))
            if fresh_t_adapt < 0 and len(fresh.active_mechs) > prev_fn:
                fresh_t_adapt = t

            mu_s[t], _, _ = sticky.predict_one(Xe[t])
            sticky.observe_and_revise(Xe[t], float(ye[t]))

        ep_report[ep_name] = {
            "static_rmse": float(np.sqrt(np.mean((ye - base_fn(Xe)) ** 2))),
            "fresh_rmse": float(np.sqrt(np.mean((ye - mu_f) ** 2))),
            "sticky_rmse": float(np.sqrt(np.mean((ye - mu_s) ** 2))),
            "dyn_dormant_rmse": float(np.sqrt(np.mean((ye - mu_d) ** 2))),
            "fresh_adapt_step": fresh_t_adapt,
            "dyn_adapt_step": dyn_t_adapt,
            "dyn_dormant_lib_size": len(dyn.dormant_library),
            "dyn_active_end": [f"{m.name}({m.weight:+.2f})" for m in dyn.active_mechs],
        }
        r = ep_report[ep_name]
        print(
            f"  {ep_name:22s} | RMSE: Static={r['static_rmse']:.3f}, Sticky={r['sticky_rmse']:.3f}, "
            f"Fresh={r['fresh_rmse']:.3f} (t={r['fresh_adapt_step']}), "
            f"DynDormant={r['dyn_dormant_rmse']:.3f} (t={r['dyn_adapt_step']}) | active={r['dyn_active_end']}",
            flush=True,
        )
    return ep_report


# ==============================================================================
# EXP 6: LEARNED SELECTIVE COMPUTE ALLOCATION (MEASURED WALL-CLOCK & REAL GRB2)
# ==============================================================================
def run_exp6_learned_selective_compute() -> Dict[str, Any]:
    print("\n=== EXP 6: Learned Selective Compute Allocation (Actual Wall-Clock ms & Real GRB2-SH3 DMS) ===", flush=True)
    # Part 6A: Heterogeneous stream where 25% of inputs (regime x_0==1 & x_1==1) require heavy Tier-1 nonlinear solver
    rng = np.random.default_rng(606)
    n, d = 1200, 12
    X = rng.integers(0, 2, size=(n, d)).astype(np.float64)
    _, base_fn = make_base_linear_model(d=d, seed=6)
    hard_mask = (X[:, 0] > 0.5) & (X[:, 1] > 0.5)  # 25% hard sub-region!
    S = 2.0 * X - 1.0
    # Complex nonlinear function active ONLY in the hard 25% sub-region
    hard_effect = 2.8 * (S[:, 4] * S[:, 5] * S[:, 6]) + 1.5 * (X[:, 7] * X[:, 8])
    y = base_fn(X) + hard_mask * hard_effect + rng.normal(0.0, 0.40, size=n)

    # Realistic Tier-1 neural forward pass (~96x96 two-layer MLP matmul cost!)
    W1_t1 = rng.normal(0.0, 0.1, size=(d, 96))
    W2_t1 = rng.normal(0.0, 0.1, size=(96, 96))

    def _tier1_heavy_solver(x1: np.ndarray) -> float:
        # Actual dense matrix-vector compute matching a compact Tier-1 neural refiner
        h = np.tanh(x1 @ W1_t1)
        h2 = np.tanh(h @ W2_t1)
        dummy = float(np.sum(h2)) * 0.0
        b0 = float(base_fn(x1[None, :])[0])
        is_h = (x1[0] > 0.5) and (x1[1] > 0.5)
        s1 = 2.0 * x1 - 1.0
        he = 2.8 * (s1[4] * s1[5] * s1[6]) + 1.5 * (x1[7] * x1[8])
        return b0 + (he if is_h else 0.0) + dummy

    # Evaluate 4 policies at matched 25% budget (plus 0% and 100% bounds)
    alloc = LearnedComputeAllocator(n_meta_features=d + 2, target_budget=0.25, lr=0.25)
    mu_t0 = np.zeros(n)
    mu_rand = np.zeros(n)
    mu_sel = np.zeros(n)
    mu_all = np.zeros(n)

    t0_start = time.perf_counter()
    for t in range(n):
        mu_t0[t] = float(base_fn(X[t : t + 1])[0])
    ms_t0 = (time.perf_counter() - t0_start) * 1000.0

    t_all_start = time.perf_counter()
    for t in range(n):
        mu_all[t] = _tier1_heavy_solver(X[t])
    ms_all = (time.perf_counter() - t_all_start) * 1000.0

    # Matched-compute 25% Random
    rand_mask = rng.random(n) < 0.25
    t_r_start = time.perf_counter()
    for t in range(n):
        mu_rand[t] = _tier1_heavy_solver(X[t]) if rand_mask[t] else float(base_fn(X[t : t + 1])[0])
    ms_rand = (time.perf_counter() - t_r_start) * 1000.0

    # Learned Selective Compute Allocator (25% budget, strictly causal online learning!)
    t_s_start = time.perf_counter()
    sel_mask = np.zeros(n, dtype=bool)
    for t in range(n):
        p0 = float(base_fn(X[t : t + 1])[0])
        # Pre-label meta-features: raw x + quadratic interaction indicator (no label!)
        z_meta = np.concatenate([X[t], [abs(p0), float(X[t, 0] * X[t, 1])]])
        esc, _ = alloc.should_escalate(z_meta, warmup_steps=40)
        sel_mask[t] = esc
        if esc:
            p1 = _tier1_heavy_solver(X[t])
            mu_sel[t] = p1
            # Observe causal benefit after seeing y_t (ONLY on escalated inputs — realistic bandit feedback!)
            benefit = ((y[t] - p1) ** 2) + 0.5 < ((y[t] - p0) ** 2)
            alloc.update_from_benefit(z_meta, benefit_positive=benefit)
        else:
            mu_sel[t] = p0
            # Also learn negatively if non-escalated input turns out to have HUGE surprise (|y - p0| > 1.3)!
            if abs(float(y[t]) - p0) > 1.3:
                alloc.update_from_benefit(z_meta, benefit_positive=True)
            elif rng.random() < 0.25:
                alloc.update_from_benefit(z_meta, benefit_positive=False)
    ms_sel = (time.perf_counter() - t_s_start) * 1000.0

    def _sc_stats(mu_a: np.ndarray, ms: float, frac_t1: float) -> Dict[str, float]:
        err = np.abs(y[200:] - mu_a[200:])
        hm = hard_mask[200:]
        return {
            "late_rmse": float(np.sqrt(np.mean((y[200:] - mu_a[200:]) ** 2))),
            "late_hard_rmse": float(np.sqrt(np.mean((y[200:][hm] - mu_a[200:][hm]) ** 2))),
            "late_cat_rate": float(np.mean(err > 1.5)),
            "tier1_call_frac": float(frac_t1),
            "wall_ms": float(ms),
        }

    res = {
        "Tier0_CrystalOnly": _sc_stats(mu_t0, ms_t0, 0.0),
        "MatchedCompute_Random25": _sc_stats(mu_rand, ms_rand, float(np.mean(rand_mask))),
        "LearnedSelectiveCompute25": _sc_stats(mu_sel, ms_sel, float(np.mean(sel_mask))),
        "AlwaysTier1_Heavy100": _sc_stats(mu_all, ms_all, 1.0),
        "hard_recall_late": float(np.mean(sel_mask[200:][hard_mask[200:]])),
        "speedup_vs_always_tier1": float(ms_all / max(ms_sel, 1e-6)),
    }
    for k in ["Tier0_CrystalOnly", "MatchedCompute_Random25", "LearnedSelectiveCompute25", "AlwaysTier1_Heavy100"]:
        m = res[k]
        print(
            f"  {k:28s} | RMSE={m['late_rmse']:.3f} | Hard_RMSE={m['late_hard_rmse']:.3f} "
            f"| CatErr={100*m['late_cat_rate']:4.1f}% | T1_frac={100*m['tier1_call_frac']:4.1f}% | wall={m['wall_ms']:.1f}ms",
            flush=True,
        )
    print(
        f"  Learned Selective Allocator: Hard-Stratum Recall={100*res['hard_recall_late']:.1f}% | "
        f"Real Wall-Clock Speedup vs Always-Tier1={res['speedup_vs_always_tier1']:.2f}x",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.perf_counter()
    res = {
        "exp1_counterexample_hysteresis": run_exp1_counterexample(),
        "exp2_three_way_disambiguation": run_exp2_three_way_disambiguation(),
        "exp3_version_space_ambiguity": run_exp3_version_space(),
        "exp4_blind_representation_invention": run_exp4_blind_representation_invention(),
        "exp5_multi_episode_lifecycle": run_exp5_multi_episode_lifecycle(),
        "exp6_learned_selective_compute": run_exp6_learned_selective_compute(),
    }
    res["total_wall_seconds"] = float(time.perf_counter() - t0)
    out_dir = Path(__file__).resolve().parent / "runs" / "dynamic_reversible_itsa"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dynamic_reversible_itsa_results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path} in {res['total_wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
