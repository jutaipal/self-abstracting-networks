"""Unit tests for the Telescoping Kraft Guard, 4-Way Stopping Controller,
Problem-2 Fluid-vs-Crystal Switch, and Deployment ITSA Wrapper in `proposer_router.py`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np
import torch

_SAN_ROOT = Path(__file__).resolve().parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.proposer_router import (
    ComposedAbstractionModel,
    ITSADeploymentWrapper,
    PolygenicConvFluidAdapter,
    kraft_selection_bits,
    kraft_weight,
    run_mixed_self_abstraction,
)


def test_telescoping_kraft_weights_sum_below_one():
    """Verify exact telescoping sum sum_{t=1}^T 1/(t*(t+1)) == T/(T+1) < 1."""
    for T in (1, 5, 20, 100):
        s = sum(kraft_weight(t) for t in range(1, T + 1))
        assert abs(s - T / (T + 1.0)) < 1e-12
        assert s < 1.0
    # Monotone increasing selection surcharge with round index and candidate count
    assert kraft_selection_bits(20, 2, 0.05) > kraft_selection_bits(10, 2, 0.05)
    assert kraft_selection_bits(10, 3, 0.05) > kraft_selection_bits(10, 1, 0.05)


def test_polygenic_conv_fluid_rc_equivariance():
    """Verify PolygenicConvFluidAdapter is exactly reverse-complement invariant on 4-channel DNA."""
    torch.manual_seed(0)
    mod = PolygenicConvFluidAdapter(C_in=4, n_filters=12, kernel_size=6, rc_equivariant=True)
    # Give head nonzero weights for non-trivial equivariance check
    with torch.no_grad():
        mod.head.weight.normal_(0.0, 0.2)
    X = torch.zeros(8, 4, 32)
    idx = torch.randint(0, 4, (8, 32))
    X.scatter_(1, idx.unsqueeze(1), 1.0)
    X_rc = torch.flip(X, dims=[1, 2])
    y1 = mod(X)
    y2 = mod(X_rc)
    assert torch.max(torch.abs(y1 - y2)).item() < 1e-5


def test_kraft_gate_zero_false_discovery_on_pure_noise():
    """Pure Gaussian noise on 4-channel DNA must yield 0 accepted crystal/fluid terms under Kraft."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    N_tr, N_va, L = 240, 120, 24
    X_tr = torch.zeros(N_tr, 4, L)
    X_tr.scatter_(1, torch.from_numpy(rng.integers(0, 4, (N_tr, 1, L))), 1.0)
    X_va = torch.zeros(N_va, 4, L)
    X_va.scatter_(1, torch.from_numpy(rng.integers(0, 4, (N_va, 1, L))), 1.0)
    y_tr = torch.from_numpy(rng.normal(0.0, 1.0, N_tr).astype(np.float32))
    y_va = torch.from_numpy(rng.normal(0.0, 1.0, N_va).astype(np.float32))

    res = run_mixed_self_abstraction(
        lambda x: torch.zeros(x.shape[0], device=x.device),
        X_tr, y_tr, X_va, y_va,
        schedule=("simple",),
        gate_mode="kraft",
        kraft_alpha=0.05,
        sigma_noise=1.0,
        enable_fluid_switch=True,
        fluid_source="polygenic_conv",
        fluid_steps=60,
        seed=0,
    )
    assert res["n_accepted_terms"] == 0, f"Expected 0 false terms on pure noise, got {res['term_provenance']}"
    assert not res["fluid_unlocked"], f"Fluid switch must stay OFF on pure noise! History: {res['history']}"


def test_itsa_deployment_wrapper_stationary_vs_shifted():
    """Verify ITSADeploymentWrapper makes 0 promotions on stationary data and adapts on shifted data."""
    model = ComposedAbstractionModel(base_mean=1.0)
    rng = np.random.default_rng(7)
    X = torch.zeros(60, 4, 16)

    # 1. Stationary stream (y ~ N(1.0, 0.3)) -> 0 promotions
    w_stat = ITSADeploymentWrapper(model, base_sigma=0.3, alpha=0.05, check_interval=12, min_support=12)
    for t in range(60):
        w_stat.predict_one(X[t])
        w_stat.observe(X[t], float(1.0 + rng.normal(0.0, 0.3)))
    assert w_stat.n_promotions == 0

    # 2. Shifted stream (y ~ N(3.5, 0.3)) -> promotes recalibration cleanly
    w_shift = ITSADeploymentWrapper(model, base_sigma=0.3, alpha=0.05, check_interval=12, min_support=12)
    late_errs = []
    for t in range(60):
        mu, _ = w_shift.predict_one(X[t])
        y_t = float(3.5 + rng.normal(0.0, 0.3))
        if t >= 24:
            late_errs.append(abs(y_t - mu))
        w_shift.observe(X[t], y_t)
    assert w_shift.n_promotions >= 1 and w_shift.active_recal
    assert float(np.mean(late_errs)) < 0.45


def test_native_binary_bce_signal_and_null():
    """Verify native Bernoulli-BCE mode auto-detects {0, 1} targets, keeps probabilities in (0, 1),
    recovers real binary motif signal via BCE Fluid switch, and stays OFF on binary pure null."""
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    N_tr, N_va, L = 400, 200, 32

    def _make_bin(n: int, signal: bool):
        idx = rng.integers(0, 4, (n, L))
        y = np.zeros(n, dtype=np.float32)
        if signal:
            # Plant strong GC-rich motif "CGCGCG" in positives (y=1)
            for i in range(n):
                if rng.random() < 0.5:
                    y[i] = 1.0
                    pos = int(rng.integers(2, L - 8))
                    idx[i, pos : pos + 6] = [1, 2, 1, 2, 1, 2]
        else:
            y = rng.integers(0, 2, n).astype(np.float32)
        X = torch.zeros(n, 4, L)
        X.scatter_(1, torch.from_numpy(idx).unsqueeze(1), 1.0)
        return X, torch.from_numpy(y)

    # 1. Real binary motif signal -> unlocks BCE Fluid and outputs valid probabilities in (0, 1)
    X_tr, y_tr = _make_bin(N_tr, signal=True)
    X_va, y_va = _make_bin(N_va, signal=True)
    res_sig = run_mixed_self_abstraction(
        lambda x: 0.5 + 0.0 * x.sum(dim=(1, 2)),
        X_tr, y_tr, X_va, y_va,
        schedule=("simple",),
        gate_mode="kraft",
        target_type="auto",
        enable_fluid_switch=True,
        fluid_source="polygenic_conv",
        fluid_steps=120,
        seed=0,
    )
    assert res_sig["likelihood"] == "binary"
    assert res_sig["fluid_unlocked"] is True
    with torch.no_grad():
        p_va = res_sig["model"](X_va)
    assert float(p_va.min().item()) > 0.0 and float(p_va.max().item()) < 1.0
    assert res_sig["final_stats"]["nll_bits"] < 0.65

    # 2. Pure binary noise -> 0 terms & fluid OFF!
    X_tr_n, y_tr_n = _make_bin(N_tr, signal=False)
    X_va_n, y_va_n = _make_bin(N_va, signal=False)
    res_null = run_mixed_self_abstraction(
        lambda x: 0.5 + 0.0 * x.sum(dim=(1, 2)),
        X_tr_n, y_tr_n, X_va_n, y_va_n,
        schedule=("simple",),
        gate_mode="kraft",
        target_type="auto",
        enable_fluid_switch=True,
        fluid_source="polygenic_conv",
        fluid_steps=80,
        seed=0,
    )
    assert res_null["likelihood"] == "binary"
    assert res_null["n_accepted_terms"] == 0
    assert res_null["fluid_unlocked"] is False


if __name__ == "__main__":
    test_telescoping_kraft_weights_sum_below_one()
    test_polygenic_conv_fluid_rc_equivariance()
    test_kraft_gate_zero_false_discovery_on_pure_noise()
    test_itsa_deployment_wrapper_stationary_vs_shifted()
    test_native_binary_bce_signal_and_null()
    print("ALL 5 KRAFT + FLUID + ITSA + BINARY-BCE ROUTER TESTS PASSED!")
