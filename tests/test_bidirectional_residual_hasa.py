"""Unit & regression tests for Opt-In Bidirectional Neural Residual Self-Abstraction (`san.hasa.bidirectional_residual`)."""
from __future__ import annotations

import os
import numpy as np
import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from san.core.types import Prediction
from san.hasa import (
    BidirectionalConfig,
    BidirectionalResidualAbstractor,
    MissionSpec,
    Tier0Gatekeeper,
    compute_interpretable_coverage,
    effective_representation_rank,
    fit_kantorovich_fluid_alpha,
)


def _split(X: np.ndarray, y: np.ndarray, n_tr: int, n_sc: int, n_cf: int):
    i0, i1, i2 = n_tr, n_tr + n_sc, n_tr + n_sc + n_cf
    return (
        X[:i0], y[:i0],
        X[i0:i1], y[i0:i1],
        X[i1:i2], y[i1:i2],
        X[i2:], y[i2:],
    )


def test_finite_math_helpers_exact():
    rng = np.random.default_rng(7)
    y = rng.normal(size=200)
    fc = np.zeros_like(y)
    # Anti-correlated Fluid -> alpha == 0.0
    assert fit_kantorovich_fluid_alpha(y, fc, -y) == 0.0
    # Exact match -> alpha ~ 1.0
    assert fit_kantorovich_fluid_alpha(y, fc, y) > 0.99
    # Noisy Fluid (SNR=1) -> James-Stein shrinkage ~ 0.5
    noise = rng.normal(size=200)
    a_noisy = fit_kantorovich_fluid_alpha(y, fc, y + noise)
    assert 0.30 < a_noisy < 0.70

    # Interpretable coverage bounds
    ic_v, ic_r = compute_interpretable_coverage(y, y, np.zeros_like(y))
    assert ic_v == pytest.approx(1.0)
    assert ic_r == pytest.approx(1.0)
    ic_v0, ic_r0 = compute_interpretable_coverage(y, np.zeros_like(y), y)
    assert ic_v0 == pytest.approx(0.0, abs=1e-6)
    assert ic_r0 == pytest.approx(0.0, abs=1e-6)

    # Effective representation rank: rank-1 matrix has effective rank == 1.0
    u = rng.normal(size=(50, 1))
    v = rng.normal(size=(1, 12))
    assert effective_representation_rank(u @ v) == pytest.approx(1.0, abs=1e-4)
    # Orthonormal 4D basis has effective rank ~ 4.0
    Q, _ = np.linalg.qr(rng.normal(size=(50, 4)))
    assert effective_representation_rank(Q) == pytest.approx(4.0, abs=0.05)


def test_pure_null_zero_false_discoveries_and_fluid_deactivated():
    rng = np.random.default_rng(101)
    X = rng.normal(size=(900, 8))
    y = rng.normal(size=900)
    X_tr, y_tr, X_sc, y_sc, X_cf, y_cf, X_te, y_te = _split(X, y, 450, 150, 150)

    cfg = BidirectionalConfig(max_rounds=2, fluid_epochs_per_round=60, seed=101)
    model = BidirectionalResidualAbstractor(X_tr, y_tr, X_sc, y_sc, X_cf, y_cf, config=cfg)
    rep = model.fit()

    assert len(rep.final_crystal_features) == 0
    assert rep.final_fluid_retained is False
    assert rep.final_fluid_alpha == 0.0
    assert rep.rounds[-1].complexity.grad_energy_h1 == 0.0
    assert rep.rounds[-1].complexity.hessian_energy_h2 == 0.0
    pred = model.predict(X_te)
    assert isinstance(pred, Prediction)
    assert pred.mean.shape == (len(X_te),)


def test_pure_symbolic_reversibility_drops_fluid_and_extrapolates_ood():
    rng = np.random.default_rng(202)
    X = rng.normal(size=(1000, 8))
    y = 2.0 * X[:, 0] * X[:, 1] - 1.5 * X[:, 2] + rng.normal(0.0, 0.15, size=1000)
    X_tr, y_tr, X_sc, y_sc, X_cf, y_cf, _, _ = _split(X, y, 500, 180, 180)

    X_ood = rng.normal(0.0, 1.0, size=(200, 8))
    X_ood[:, 0] = rng.normal(2.5, 0.6, size=200)
    X_ood[:, 1] = rng.normal(2.2, 0.6, size=200)
    y_ood = 2.0 * X_ood[:, 0] * X_ood[:, 1] - 1.5 * X_ood[:, 2] + rng.normal(0.0, 0.15, size=200)

    cfg = BidirectionalConfig(max_rounds=2, fluid_epochs_per_round=80, seed=202)
    model = BidirectionalResidualAbstractor(X_tr, y_tr, X_sc, y_sc, X_cf, y_cf, config=cfg)
    rep = model.fit()
    ev_ood = model.evaluate_split(X_ood, y_ood)

    assert "pair_prod_0_1" in rep.final_crystal_features
    assert "linear_2" in rep.final_crystal_features
    assert rep.final_fluid_retained is False
    assert rep.final_fluid_alpha == 0.0
    assert ev_ood["interpretable_coverage_var"] == pytest.approx(1.0)
    assert ev_ood["rmse"] < 0.25


def test_confounder_guard_strict_zero_invariance_and_hasa_pillar_bridge():
    rng = np.random.default_rng(303)
    X = rng.normal(size=(950, 8))
    f_true = 1.8 * X[:, 0] * X[:, 1] + np.tanh(X[:, 2] - X[:, 3])
    # Strong spurious confounder on column 7
    X[:, 7] = 0.9 * f_true + rng.normal(0.0, 0.2, size=950)
    y = f_true + rng.normal(0.0, 0.15, size=950)
    X_tr, y_tr, X_sc, y_sc, X_cf, y_cf, X_te, y_te = _split(X, y, 500, 150, 150)

    cfg = BidirectionalConfig(
        max_rounds=2,
        fluid_epochs_per_round=80,
        protected_feature_indices=(7,),
        enable_confounder_guard=True,
        seed=303,
    )
    model = BidirectionalResidualAbstractor(X_tr, y_tr, X_sc, y_sc, X_cf, y_cf, config=cfg)
    rep = model.fit()

    # Protected column 7 must never appear in Crystal rules
    assert all("7" not in fid for fid in rep.final_crystal_features)
    assert rep.confounder_standalone_r2 > 0.70

    # Strict invariance under arbitrary perturbation of protected channel 7!
    X_pert = X_te.copy()
    X_pert[:, 7] += 100.0
    p_orig = model.predict(X_te).mean
    p_pert = model.predict(X_pert).mean
    assert np.allclose(p_orig, p_pert, atol=1e-10)

    # Seamless integration with H-ASA Tier0Gatekeeper via to_pillar_proposal()
    prop = model.to_pillar_proposal(name="BiDirTest", cycle_idx=1)
    mission = MissionSpec(mission_name="bidir_gate_test", objective="test", max_overfit_flags=None)
    gate = Tier0Gatekeeper(mission, y_cf, y_screen=y_sc, X_confirm=X_cf)
    ev = gate.evaluate_and_gate(prop, cycle_idx=1)
    assert ev.accepted is True
    assert len(model.get_rules()) == len(rep.final_crystal_features)


def test_bidirectional_xor3_discovery_neither_achieves_alone():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(1340, 10))
    s0 = np.where(X[:, 0] > 0.0, 1.0, -1.0)
    s1 = np.where(X[:, 1] > 0.0, 1.0, -1.0)
    s2 = np.where(X[:, 2] > 0.0, 1.0, -1.0)
    y = 2.0 * (s0 * s1 * s2) + 1.5 * X[:, 3] * X[:, 4] + rng.normal(0.0, 0.15, size=1340)
    X_tr, y_tr, X_sc, y_sc, X_cf, y_cf, X_te, y_te = _split(X, y, 700, 220, 220)

    cfg = BidirectionalConfig(
        max_rounds=2,
        crystal_steps_per_round=3,
        fluid_epochs_per_round=120,
        fluid_min_epochs=40,
        fluid_patience=25,
        seed=42,
    )
    model = BidirectionalResidualAbstractor(X_tr, y_tr, X_sc, y_sc, X_cf, y_cf, config=cfg)
    rep = model.fit()
    ev = model.evaluate_split(X_te, y_te)

    assert "xor3_0_1_2" in rep.final_crystal_features
    assert "pair_prod_3_4" in rep.final_crystal_features
    assert ev["rmse"] < 0.25
    assert rep.final_fluid_retained is False
    assert ev["interpretable_coverage_var"] == pytest.approx(1.0)


def test_mdl_forced_generalization_and_hypersphere_stripping():
    from san.hasa import (
        compute_crystal_mdl_bits,
        compute_fluid_mdl_bits,
        fit_mdl_kantorovich_fluid_alpha,
    )

    # 1. Exact Fluid MDL helper checks: alpha=0 -> 0 bits; lower variance -> strictly fewer bits!
    svd_p = np.array([0.4, 0.3, 0.2, 0.1])
    b0, g0 = compute_fluid_mdl_bits(0.0, 2.0, 0.1, svd_p, 1.0, 1.0, 200)
    assert b0 == 0.0 and g0 == 0.0
    b_lo, g_lo = compute_fluid_mdl_bits(0.5, 0.1, 0.1, svd_p, 0.2, 0.2, 200)
    b_hi, g_hi = compute_fluid_mdl_bits(1.0, 4.0, 0.1, svd_p, 5.0, 10.0, 200)
    assert b_hi > b_lo > 0.0 and g_hi > g_lo > 0.0

    # Pure noise Fluid gets heavily shrunk by MDL Kantorovich (alpha <= 0.04, rejected by Kraft gate!)
    rng = np.random.default_rng(77)
    y_n = rng.normal(size=200)
    g_n = rng.normal(size=200)
    a_null, _, _ = fit_mdl_kantorovich_fluid_alpha(y_n, np.zeros_like(y_n), g_n, svd_p, 1.0, 1.0)
    assert a_null <= 0.04

    # 2. End-to-end MDL + Hypersphere Stripping on R8-like sign-shift problem
    rng = np.random.default_rng(46)
    X = rng.normal(size=(1340, 10))
    y = 1.8 * np.abs(X[:, 0] - X[:, 1]) - 1.4 * X[:, 2] + 0.9 * np.cos(X[:, 3]) + rng.normal(0.0, 0.15, size=1340)
    X_tr, y_tr, X_sc, y_sc, X_cf, y_cf, _, _ = _split(X, y, 700, 220, 220)
    X_ood = rng.normal(size=(300, 10))
    X_ood[:, 0] = rng.normal(-2.0, 1.0, size=300)
    X_ood[:, 1] = rng.normal(1.5, 1.0, size=300)
    X_ood[:, 2] = rng.normal(-2.2, 1.0, size=300)
    y_ood = 1.8 * np.abs(X_ood[:, 0] - X_ood[:, 1]) - 1.4 * X_ood[:, 2] + 0.9 * np.cos(X_ood[:, 3]) + rng.normal(0.0, 0.15, size=300)

    cfg = BidirectionalConfig(
        max_rounds=3,
        crystal_steps_per_round=3,
        fluid_epochs_per_round=100,
        mdl_force_interpretable=True,
        mdl_enable_surrogate_escape=True,
        hypersphere_strip_fluid=True,
        seed=46,
    )
    model = BidirectionalResidualAbstractor(X_tr, y_tr, X_sc, y_sc, X_cf, y_cf, config=cfg)
    rep = model.fit()
    ev_ood = model.evaluate_split(X_ood, y_ood)
    assert "abs_diff_0_1" in rep.final_crystal_features
    assert ev_ood["rmse"] < 0.30
    assert compute_crystal_mdl_bits(model.active_features, len(y_cf)) > 0.0


def test_bug019_and_bug020_high_r2_fluid_absorption_and_ood_x_saturation():
    """Verify BUG-019 (Crystal absorbs exact symbolic laws from high-R^2 Fluid without linear-
    deflation veto) and BUG-020 (CalibratedFluidMLP smoothly saturates extreme 75-sigma x_std spikes)."""
    import torch
    from san.hasa.bidirectional_residual import _build_fluid_mlp

    # BUG-020: 75-sigma input spike stays strictly bounded near c=8.0 saturation envelope
    torch.manual_seed(0)
    mlp = _build_fluid_mlp(d_x=6, d_phi=0, hidden_dim=32, depth=2, injection_mode="calibrated_gated", injection_clip=8.0)
    mlp.eval()
    with torch.no_grad():
        y_in = mlp(torch.zeros((4, 6), dtype=torch.float32)).numpy()
        y_spike = mlp(torch.full((4, 6), 75.0, dtype=torch.float32)).numpy()
        y_cap = mlp(torch.full((4, 6), 8.0, dtype=torch.float32)).numpy()
    assert np.all(np.isfinite(y_spike))
    assert float(np.max(np.abs(y_spike))) <= 1.5 * float(np.max(np.abs(y_cap))) + float(np.max(np.abs(y_in))) + 1e-4

    # BUG-019: Exact 3-term Lorentz law recovers all 3 terms, deactivates Fluid, and hits OOD R^2 > 0.999
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, (1200, 9))
    y = X[:, 0] + X[:, 4] * X[:, 8] - X[:, 5] * X[:, 7] + 0.02 * rng.normal(size=1200)
    X_ood = rng.normal(0.0, 2.5, (300, 9))
    y_ood = X_ood[:, 0] + X_ood[:, 4] * X_ood[:, 8] - X_ood[:, 5] * X_ood[:, 7] + 0.02 * rng.normal(size=300)
    cfg = BidirectionalConfig(max_rounds=3, fluid_epochs_per_round=80, device="cpu", seed=42)
    model = BidirectionalResidualAbstractor(
        X[:600], y[:600], X[600:790], y[600:790], X[790:950], y[790:950], config=cfg
    )
    rep = model.fit()
    assert set(rep.final_crystal_features) == {"linear_0", "pair_prod_4_8", "pair_prod_5_7"}
    assert rep.final_fluid_retained is False and rep.final_fluid_alpha == 0.0
    assert model.evaluate_split(X_ood, y_ood)["r2"] > 0.999

