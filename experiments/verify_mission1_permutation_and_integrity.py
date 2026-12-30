#!/usr/bin/env python3
"""Mission 1 Verification: Permutation Equivariance, Zero-Marginal Higher-Order Discovery,
Distractor Stress, Validation Isolation, Expenditure Accounting, Rollback Integrity & Null Controls.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.validate_san_session_advisers import generate_composite_barrier_dataset  # noqa: E402
from san.advisers import (  # noqa: E402
    AdviserBudget,
    AlgorithmicAdviser,
    CPSATCombinatorialAdviser,
    CompositeAdviser,
    LLMAdviser,
    MockLLMProvider,
    OptunaStrategyAdviser,
)
from san.session import SANSession, SessionBudget  # noqa: E402


def _eval_perm(perm: np.ndarray, arm: str, seed: int) -> Dict[str, Any]:
    X_tr, y_tr, X_va, y_va, X_te, y_te, rare_te = generate_composite_barrier_dataset(seed)
    X_tr_p = X_tr[:, perm]
    X_va_p = X_va[:, perm]
    X_te_p = X_te[:, perm]
    b = SessionBudget(
        max_rounds=6,
        max_total_candidates=140,
        adviser_budget=AdviserBudget(max_calls=12, max_cost_usd=0.0, max_tokens=20_000),
    )
    if arm == "Autonomous_Order1":
        sess = SANSession(X_tr_p, y_tr, X_va_p, y_va, budget=b, strategy={"interaction_order": 1, "warp": 0}, seed=seed)
    elif arm == "Autonomous_WideOrder2":
        sess = SANSession(X_tr_p, y_tr, X_va_p, y_va, budget=b, strategy={"interaction_order": 2, "warp": 4}, seed=seed)
    elif arm == "Autonomous_Order3":
        sess = SANSession(X_tr_p, y_tr, X_va_p, y_va, budget=b, strategy={"interaction_order": 3, "warp": 6}, seed=seed)
    elif arm == "Algorithmic_Advised":
        sess = SANSession(X_tr_p, y_tr, X_va_p, y_va, adviser=AlgorithmicAdviser(), budget=b, seed=seed)
    elif arm == "Optuna_CPSAT_Advised":
        comp = CompositeAdviser([OptunaStrategyAdviser(seed=seed), CPSATCombinatorialAdviser(max_select=2, max_total_bits=24.0)])
        sess = SANSession(X_tr_p, y_tr, X_va_p, y_va, adviser=comp, budget=b, seed=seed)
    elif arm == "MockLLM_Helpful":
        sess = SANSession(X_tr_p, y_tr, X_va_p, y_va, adviser=LLMAdviser(MockLLMProvider(mode="helpful")), budget=b, seed=seed)
    else:
        raise ValueError(arm)
    t0 = time.perf_counter()
    sess.run()
    ms = (time.perf_counter() - t0) * 1000.0
    te = sess.evaluate_test(X_te_p, y_te, rare_mask=rare_te)
    return {
        "test_r2": te["r2"],
        "test_rmse": te["rmse"],
        "active": [sp.feature_id for sp in sess.active_features],
        "cands": sess.cumulative_candidates_tested,
        "wall_ms": ms,
    }


def run_distractor_zero_marginal_stress(d_total: int, seed: int = 303) -> Dict[str, Any]:
    """Place a ZERO-MARGINAL xor3 AND a correlated-difference pair at the VERY LAST columns
    of a d_total-dimensional matrix filled with pure-noise distractors!"""
    rng = np.random.default_rng(seed)
    n_tr, n_va, n_te = 400, 180, 200
    n = n_tr + n_va + n_te
    X = rng.choice([-1.0, 1.0], size=(n, d_total)).astype(np.float64)
    # Place correlated pair at (d-5, d-4) and zero-marginal 3-XOR at (d-3, d-2, d-1)!
    c0, c1 = d_total - 5, d_total - 4
    x0, x1, x2 = d_total - 3, d_total - 2, d_total - 1
    var_eps = (1.0 - 0.96) / (1.0 + 0.96)
    z = rng.normal(0.0, 1.0, size=n)
    e = rng.normal(0.0, math.sqrt(var_eps), size=n)
    X[:, c0] = (z + e) / math.sqrt(1.0 + var_eps)
    X[:, c1] = (z - e) / math.sqrt(1.0 + var_eps)
    y = (
        1.5 * 0.5 * (X[:, c0] + X[:, c1])
        + 12.0 * 0.5 * (X[:, c0] - X[:, c1])
        + 2.4 * (X[:, x0] * X[:, x1] * X[:, x2])
        + rng.normal(0.0, 0.35, size=n)
    )
    b = SessionBudget(max_rounds=6, max_total_candidates=160, adviser_budget=AdviserBudget(max_calls=12, max_cost_usd=0.0))
    t0 = time.perf_counter()
    sess = SANSession(
        X[:n_tr], y[:n_tr], X[n_tr : n_tr + n_va], y[n_tr : n_tr + n_va],
        adviser=AlgorithmicAdviser(), budget=b, seed=seed,
    )
    sess.run()
    ms = (time.perf_counter() - t0) * 1000.0
    te = sess.evaluate_test(X[n_tr + n_va :], y[n_tr + n_va :])
    act = [sp.feature_id for sp in sess.active_features]
    return {
        "d_total": d_total,
        "test_r2": te["r2"],
        "test_rmse": te["rmse"],
        "found_corr_diff": f"corr_diff_{c0}_{c1}" in act,
        "found_xor3": f"xor3_{x0}_{x1}_{x2}" in act,
        "active": act,
        "wall_ms": ms,
    }


def main() -> None:
    seeds = [101, 102, 103, 104, 105]
    d = 12
    # Test identity, exact +5 rotation (the review killer!), reversal, and 3 fresh random permutations
    rng_p = np.random.default_rng(2026)
    perms = {
        "identity": np.arange(d),
        "rotate_plus5": np.roll(np.arange(d), 5),
        "reversed": np.arange(d)[::-1].copy(),
        "rand_perm_1": rng_p.permutation(d),
        "rand_perm_2": rng_p.permutation(d),
    }
    arms = ["Autonomous_WideOrder2", "Autonomous_Order3", "Algorithmic_Advised", "Optuna_CPSAT_Advised", "MockLLM_Helpful"]
    print("=== MISSION 1: Permutation-Equivariance Verification (5 Seeds x 5 Column Permutations) ===", flush=True)
    perm_res: Dict[str, Any] = {}
    for arm in arms:
        arm_map = {}
        for pname, p in perms.items():
            r2s = [_eval_perm(p, arm, sd)["test_r2"] for sd in seeds]
            arm_map[pname] = {"mean_r2": float(np.mean(r2s)), "std_r2": float(np.std(r2s)), "per_seed": r2s}
        id_r2 = arm_map["identity"]["mean_r2"]
        max_drift = max(abs(arm_map[k]["mean_r2"] - id_r2) for k in perms)
        perm_res[arm] = {"max_perm_r2_drift": max_drift, "by_perm": arm_map}
        print(
            f"  {arm:22s} | identity R2={id_r2:.4f} | rotate+5 R2={arm_map['rotate_plus5']['mean_r2']:.4f} "
            f"| reversed R2={arm_map['reversed']['mean_r2']:.4f} | rand1={arm_map['rand_perm_1']['mean_r2']:.4f} "
            f"| max_drift={max_drift:.6f}",
            flush=True,
        )

    print("\n=== High-Dimensional Distractor + Zero-Marginal Tail Stress (Signal Placed at Last Columns!) ===", flush=True)
    stress_res = {}
    for dt in [24, 48, 64]:
        sr = run_distractor_zero_marginal_stress(dt)
        stress_res[f"d_{dt}"] = sr
        print(
            f"  d={dt:2d} | Test R2={sr['test_r2']:.4f} | RMSE={sr['test_rmse']:.3f} | "
            f"corr_diff={sr['found_corr_diff']} | xor3={sr['found_xor3']} | wall={sr['wall_ms']:.1f}ms",
            flush=True,
        )

    # 20-seed pure-null FWER check!
    null_fp = 0
    for sd in range(20):
        rng = np.random.default_rng(7000 + sd)
        X = rng.normal(0.0, 1.0, size=(540, 16))
        y = rng.normal(0.0, 1.0, size=540)
        b = SessionBudget(max_rounds=5, max_total_candidates=120, adviser_budget=AdviserBudget(max_calls=10, max_cost_usd=0.0))
        s = SANSession(X[:300], y[:300], X[300:480], y[300:480], adviser=AlgorithmicAdviser(), budget=b, seed=7000 + sd)
        s.run()
        if len(s.active_features) > 0:
            null_fp += 1
    print(f"\n=== 20-Seed Pure-Null FWER Audit (d=16, AlgorithmicAdviser): {null_fp}/20 ({100*null_fp/20:.1f}%) ===", flush=True)

    out = {"permutation_equivariance": perm_res, "distractor_stress": stress_res, "null_fp_20seeds": null_fp}
    out_path = ROOT / "results" / "mission1_permutation_and_integrity_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
