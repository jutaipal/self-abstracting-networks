"""Tests for `LongTailPWMStabilizer` on realistic `PWM500` long-tail benchmarks:
  - 500 Zipf-frequency PWMs (8 common linear+Hill2, 10 rare 2-3.5% long-tail TFs,
    2 chromatin-gated epistatic pairs, 480 pure null decoys),
  - Head-to-head vs. Flat Ridge-500 & Common-Crystal-Only,
  - Exact orthogonal prior injection (`<f_C, f_prior^perp> = 0`),
  - Corrupted adversarial prior rejection (`prior_alpha == 0.0`),
  - Zero-signal pure-noise FWER check!"""
from __future__ import annotations

import numpy as np

from san.hasa import (
    LongTailPWMStabilizer,
    make_pwm500_long_tail_benchmark,
)


def test_pwm500_long_tail_dormant_recovery_context_gate_and_beats_ridge():
    data = make_pwm500_long_tail_benchmark(n_samples=1200, n_pwms=500, noise_std=0.25, seed=2027)
    X_all, y_noisy, y_clean = data["X"], data["y_noisy"], data["y_clean"]
    X_tr, y_tr = X_all[:960], y_noisy[:960]
    X_te, y_te = X_all[960:], y_clean[960:]

    # Baseline: Flat Ridge-500 on all 500 PWMs
    A_tr = np.hstack([np.ones((len(X_tr), 1)), X_tr])
    A_te = np.hstack([np.ones((len(X_te), 1)), X_te])
    eye = np.eye(A_tr.shape[1])
    eye[0, 0] = 0.0
    w_ridge = np.linalg.solve(A_tr.T @ A_tr + 20.0 * eye, A_tr.T @ y_tr)
    pred_ridge = A_te @ w_ridge
    r2_ridge = 1.0 - float(np.mean((y_te - pred_ridge) ** 2)) / float(np.var(y_te))

    # Our Reversible Dormant Peeling + Context-Gate Stabilizer (zero prior!)
    stab = LongTailPWMStabilizer(fwer_alpha=0.05)
    rep = stab.fit(X_tr, y_tr, seed=2027)
    pred_stab = stab.predict(X_te)
    r2_stab = 1.0 - float(np.mean((y_te - pred_stab) ** 2)) / float(np.var(y_te))

    # 1. Strictly beats Flat Ridge-500 on unseen test sequences!
    assert r2_stab > 0.96
    assert r2_stab > r2_ridge + 0.05

    # 2. High recall on rare 2–3.5% long-tail motifs AND recovers chromatin-gated pairs!
    rare_hits = set(rep.dormant_recovered_indices) & set(data["rare_true"])
    assert len(rare_hits) >= 7  # At least 7/10 rare 2-3.5% motifs recovered!
    assert (20, 0) in rep.context_gate_pairs and (21, 1) in rep.context_gate_pairs

    # 3. Strict FWER control on the 480 pure null decoy motifs!
    null_fps = set(rep.all_selected_feature_indices()) & set(data["null_decoys"])
    assert len(null_fps) <= 2

    # 4. Dormant recovery strictly improves untouched confirm RMSE & Two-Part MDL monotonically!
    assert rep.confirm_rmse_after_dormant < rep.confirm_rmse_crystal_only
    assert rep.confirm_rmse_final < rep.confirm_rmse_after_dormant
    assert rep.mdl_monotone_ok is True
    assert rep.confirm_mdl_final_bits < rep.confirm_mdl_after_gates_bits < rep.confirm_mdl_crystal_bits < rep.confirm_mdl_null_bits
    assert abs((rep.alpha_budget_gates + rep.alpha_budget_dormant + rep.alpha_budget_prior) - rep.fwer_alpha_global) < 1e-12


def test_pwm500_orthogonal_prior_injection_helps_good_and_blocks_corrupted():
    # Small-N / high-noise regime (`n_tr=320`, `noise=0.95`) where ultra-rare 2% TFs only appear
    # ~4-8 times and cannot all pass Bonferroni from data alone -> *in vitro* prior supplies genuine
    # orthogonal residual signal while corrupted priors are still strictly rejected (`alpha == 0.0`)!
    data = make_pwm500_long_tail_benchmark(n_samples=520, n_pwms=500, noise_std=0.95, seed=2028)
    X_tr, y_tr = data["X"][:320], data["y_noisy"][:320]
    X_te, y_te = data["X"][320:], data["y_clean"][320:]

    stab_none = LongTailPWMStabilizer(fwer_alpha=0.05)
    stab_none.fit(X_tr, y_tr, prior_weights=None, seed=2028)
    rmse_none = float(np.sqrt(np.mean((y_te - stab_none.predict(X_te)) ** 2)))

    # 1. Good *in vitro* prior -> orthogonally deflated (`dot < 1e-9`) & improves test RMSE!
    stab_good = LongTailPWMStabilizer(fwer_alpha=0.05)
    rep_good = stab_good.fit(X_tr, y_tr, prior_weights=data["w_prior_good"], seed=2028)
    rmse_good = float(np.sqrt(np.mean((y_te - stab_good.predict(X_te)) ** 2)))
    assert rep_good.prior_orthogonality_dot < 1e-8
    assert rep_good.prior_injection_alpha > 0.05
    assert rmse_good < rmse_none

    # 2. Corrupted adversarial prior -> REJECTED (`alpha == 0.0`), zero destabilization!
    stab_bad = LongTailPWMStabilizer(fwer_alpha=0.05)
    rep_bad = stab_bad.fit(X_tr, y_tr, prior_weights=data["w_prior_bad"], seed=2028)
    assert rep_bad.prior_injection_alpha == 0.0
    rmse_bad = float(np.sqrt(np.mean((y_te - stab_bad.predict(X_te)) ** 2)))
    assert abs(rmse_bad - rmse_none) < 1e-9

    # 3. Pure-noise target -> zero runaway false positives across all 500 PWMs!
    rng = np.random.default_rng(2029)
    y_null = rng.normal(0.0, 1.0, size=(len(X_tr),))
    stab_null = LongTailPWMStabilizer(fwer_alpha=0.05)
    rep_null = stab_null.fit(X_tr, y_null, seed=2029)
    assert len(rep_null.all_selected_feature_indices()) <= 1
