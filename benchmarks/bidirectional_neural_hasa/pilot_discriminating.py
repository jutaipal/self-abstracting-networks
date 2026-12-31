#!/usr/bin/env python3
"""Inexpensive discriminating pilot for Bidirectional Neural Residual Self-Abstraction.

Tests 5 crisp regimes at matched neural epoch budgets before scaling to the full benchmark:
  1. pure_null                 : zero false-discovery & Fluid deactivation check
  2. pure_symbolic_ood         : reversibility (Fluid alpha -> 0) & OOD extrapolation
  3. masked_weak_plus_dense    : weak symbolic mechanism masked by dense neural residual
  4. coupled_mult_synergy      : Crystal injection simplifies Fluid -> Fluid discovers composed law
  5. interaction_only_xor3     : zero-marginal higher-order interactions
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
torch.set_num_threads(1)

from san.hasa.bidirectional_residual import (
    BidirectionalConfig,
    BidirectionalResidualAbstractor,
)


def _dense_polygenic(X: np.ndarray, cols: slice, rng_seed: int = 999) -> np.ndarray:
    """Smooth non-symbolic dense neural ground truth on a subset of coordinates."""
    rng = np.random.default_rng(rng_seed)
    Xs = X[:, cols]
    d_sub = Xs.shape[1]
    W1 = rng.normal(0.0, 1.0 / np.sqrt(d_sub), size=(d_sub, 16))
    b1 = rng.normal(0.0, 0.35, size=(16,))
    W2 = rng.normal(0.0, 1.0 / np.sqrt(16), size=(16,))
    H = np.tanh(Xs @ W1 + b1)
    raw = H @ W2
    # Scale to unit-ish variance (std ~ 1.4)
    return 2.6 * raw


def make_pilot_dataset(name: str, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_tr, n_sc, n_cf, n_id, n_ood = 700, 220, 220, 400, 400
    n_tot = n_tr + n_sc + n_cf + n_id
    d = 12 if name != "masked_weak_plus_dense" else 14

    X_id = rng.normal(0.0, 1.0, size=(n_tot, d))
    X_ood = rng.normal(0.0, 1.0, size=(n_ood, d))

    if name == "pure_null":
        def f_true(X: np.ndarray) -> np.ndarray:
            return np.zeros(len(X), dtype=np.float64)
        noise_sd = 1.0
        cat_thr = 2.0
    elif name == "pure_symbolic_ood":
        X_ood[:, 0] = rng.normal(2.2, 0.8, size=n_ood)
        X_ood[:, 1] = rng.normal(2.0, 0.8, size=n_ood)
        X_ood[:, 3] = rng.normal(2.5, 0.8, size=n_ood)
        def f_true(X: np.ndarray) -> np.ndarray:
            return 2.0 * X[:, 0] * X[:, 1] + 1.5 * np.sin(X[:, 2]) - 1.2 * X[:, 3]
        noise_sd = 0.15
        cat_thr = 1.5
    elif name == "masked_weak_plus_dense":
        X_ood[:, 0] = rng.normal(1.8, 0.8, size=n_ood)
        X_ood[:, 1] = rng.normal(1.8, 0.8, size=n_ood)
        X_ood[:, 4] = rng.normal(2.5, 0.8, size=n_ood)
        def f_true(X: np.ndarray) -> np.ndarray:
            return (
                2.2 * X[:, 0] * X[:, 1]
                + 0.45 * X[:, 4]
                + 1.3 * _dense_polygenic(X, slice(5, 11), rng_seed=101)
            )
        noise_sd = 0.15
        cat_thr = 1.5
    elif name == "coupled_mult_synergy":
        X_ood[:, 0] = rng.normal(1.5, 0.7, size=n_ood)
        X_ood[:, 1] = rng.normal(1.5, 0.7, size=n_ood)
        X_ood[:, 2] = rng.normal(1.8, 0.7, size=n_ood)
        def f_true(X: np.ndarray) -> np.ndarray:
            p01 = X[:, 0] * X[:, 1]
            return (
                1.8 * p01
                + 1.5 * p01 * X[:, 2]
                + 1.1 * np.sin(p01)
                + 0.75 * _dense_polygenic(X, slice(5, 10), rng_seed=202)
            )
        noise_sd = 0.15
        cat_thr = 2.0
    elif name == "interaction_only_xor3":
        X_ood[:, 3] = rng.normal(1.8, 0.8, size=n_ood)
        X_ood[:, 4] = rng.normal(1.8, 0.8, size=n_ood)
        def f_true(X: np.ndarray) -> np.ndarray:
            s0 = np.where(X[:, 0] > 0.0, 1.0, -1.0)
            s1 = np.where(X[:, 1] > 0.0, 1.0, -1.0)
            s2 = np.where(X[:, 2] > 0.0, 1.0, -1.0)
            return 2.0 * (s0 * s1 * s2) + 1.5 * X[:, 3] * X[:, 4]
        noise_sd = 0.15
        cat_thr = 1.5
    else:
        raise ValueError(name)

    y_id = f_true(X_id) + rng.normal(0.0, noise_sd, size=n_tot)
    y_ood = f_true(X_ood) + rng.normal(0.0, noise_sd, size=n_ood)

    i0, i1, i2 = n_tr, n_tr + n_sc, n_tr + n_sc + n_cf
    return {
        "name": name,
        "X_tr": X_id[:i0], "y_tr": y_id[:i0],
        "X_sc": X_id[i0:i1], "y_sc": y_id[i0:i1],
        "X_cf": X_id[i1:i2], "y_cf": y_id[i1:i2],
        "X_id": X_id[i2:], "y_id": y_id[i2:],
        "X_ood": X_ood, "y_ood": y_ood,
        "cat_thr": cat_thr,
    }


def run_arm(arm: str, ds: Dict[str, Any], seed: int = 42) -> Tuple[Dict[str, Any], Dict[str, Any], Any]:
    """Run matched-budget arms (total Fluid epochs ~ 360 across all neural arms)."""
    base = dict(
        fluid_hidden_dim=64,
        fluid_depth=2,
        fluid_lr=1e-2,
        fluid_weight_decay=1e-3,
        cat_threshold=ds["cat_thr"],
        seed=seed,
    )
    if arm == "Bidirectional_HASA":
        cfg = BidirectionalConfig(
            max_rounds=3,
            crystal_steps_per_round=3,
            fluid_epochs_per_round=120,
            injection_mode="calibrated_gated",
            enable_fluid_to_crystal=True,
            enable_rebalance=True,
            enable_reversibility=True,
            **base,
        )
    elif arm == "Neural_Only":
        cfg = BidirectionalConfig(
            max_rounds=1,
            crystal_steps_per_round=0,
            max_crystal_accepts_per_round=0,
            fluid_epochs_per_round=360,
            fluid_patience=45,
            injection_mode="none",
            enable_fluid_to_crystal=False,
            enable_rebalance=False,
            enable_reversibility=False,
            **base,
        )
    elif arm == "Symbolic_Only":
        cfg = BidirectionalConfig(
            max_rounds=3,
            crystal_steps_per_round=4,
            max_crystal_accepts_per_round=3,
            fluid_epochs_per_round=1,
            fluid_retention_bits=1e9,  # never retain Fluid
            injection_mode="none",
            enable_fluid_to_crystal=False,
            enable_rebalance=True,
            enable_reversibility=True,
            **base,
        )
    elif arm == "Residual_Stacking":
        cfg = BidirectionalConfig(
            max_rounds=1,
            crystal_steps_per_round=6,
            max_crystal_accepts_per_round=3,
            fluid_epochs_per_round=360,
            fluid_patience=45,
            injection_mode="none",
            enable_fluid_to_crystal=False,
            enable_rebalance=True,
            enable_reversibility=True,
            **base,
        )
    elif arm == "OneWay_Injection":
        cfg = BidirectionalConfig(
            max_rounds=1,
            crystal_steps_per_round=6,
            max_crystal_accepts_per_round=3,
            fluid_epochs_per_round=360,
            fluid_patience=45,
            injection_mode="calibrated_gated",
            enable_fluid_to_crystal=False,
            enable_rebalance=True,
            enable_reversibility=True,
            **base,
        )
    else:
        raise ValueError(arm)

    model = BidirectionalResidualAbstractor(
        ds["X_tr"], ds["y_tr"], ds["X_sc"], ds["y_sc"], ds["X_cf"], ds["y_cf"],
        config=cfg,
    )
    rep = model.fit()
    ev_id = model.evaluate_split(ds["X_id"], ds["y_id"])
    ev_ood = model.evaluate_split(ds["X_ood"], ds["y_ood"])
    return ev_id, ev_ood, rep


def main() -> None:
    tasks = [
        "pure_null",
        "pure_symbolic_ood",
        "masked_weak_plus_dense",
        "coupled_mult_synergy",
        "interaction_only_xor3",
    ]
    arms = [
        "Neural_Only",
        "Symbolic_Only",
        "Residual_Stacking",
        "OneWay_Injection",
        "Bidirectional_HASA",
    ]

    for tname in tasks:
        ds = make_pilot_dataset(tname, seed=42)
        print(f"\n=== PILOT: {tname} ===")
        print(f"{'Arm':<20} | {'ID_RMSE':>8} | {'OOD_RMSE':>8} | {'OOD_Cat%':>8} | {'IC_var':>6} | {'alpha':>5} | {'H2_Hess':>8} | {'Crystal Features'}")
        print("-" * 115)
        for arm in arms:
            ev_id, ev_ood, rep = run_arm(arm, ds, seed=42)
            h2 = rep.rounds[-1].complexity.hessian_energy_h2 if rep.rounds else 0.0
            feats = ",".join(rep.final_crystal_features[:5])
            if len(rep.final_crystal_features) > 5:
                feats += f"...(+{len(rep.final_crystal_features)-5})"
            print(
                f"{arm:<20} | {ev_id['rmse']:8.3f} | {ev_ood['rmse']:8.3f} | "
                f"{100*ev_ood['cat_rate']:7.1f}% | {ev_id['interpretable_coverage_var']:6.2f} | "
                f"{rep.final_fluid_alpha:5.2f} | {h2:8.2f} | {feats}"
            )
            if arm == "Bidirectional_HASA":
                for rd in rep.rounds:
                    print(
                        f"   round {rd.round_idx}: acc={rd.accepted_this_round} orig={rd.accepted_origins} "
                        f"pruned={rd.pruned_this_round} alpha={rd.fluid_alpha_active:.2f} "
                        f"resid_var={rd.complexity.residual_var_ratio:.3f} H1={rd.complexity.grad_energy_h1:.2f} "
                        f"H2={rd.complexity.hessian_energy_h2:.2f} rank={rd.complexity.hidden_effective_rank:.1f}"
                    )


if __name__ == "__main__":
    main()
