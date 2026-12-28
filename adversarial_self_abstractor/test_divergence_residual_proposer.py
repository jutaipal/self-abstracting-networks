#!/usr/bin/env python3
"""Synthetic unit tests for Asymmetric Divergence Residual Mining and Exact
1D Semi-Markov Boltzmann Transfer Matrix (public, zero external data)."""
from __future__ import annotations

import math
import numpy as np

from adversarial_self_abstractor.divergence_residual_proposer import (
    AutonomousDivergenceProposer,
    SemiMarkov1DStatMech,
    compute_ai_advantage_residual,
    divergence_quadrant_audit,
)


def test_ai_advantage_proposer_recovers_truth_and_rejects_ai_false_positives():
    """Verify that AutonomousDivergenceProposer extracts genuine mechanisms
    from an imperfect AI without copying the AI's overfit spurious features."""
    rng = np.random.default_rng(42)
    N_tr, N_va, N_te = 1200, 600, 800
    F = 40
    X_tr = rng.normal(size=(N_tr, F))
    X_va = rng.normal(size=(N_va, F))
    X_te = rng.normal(size=(N_te, F))

    # Ground truth depends on 3 genuine features: f_2 (+1.4), f_7 (-1.1), f_15 (+0.8)
    def true_fn(X):
        return 1.4 * X[:, 2] - 1.1 * X[:, 7] + 0.8 * X[:, 15]

    y_tr = true_fn(X_tr) + 0.35 * rng.normal(size=N_tr)
    y_va = true_fn(X_va) + 0.35 * rng.normal(size=N_va)
    y_te = true_fn(X_te) + 0.35 * rng.normal(size=N_te)

    # Imperfect AI captures true_fn well on train, PLUS overfits two spurious
    # decoy features (f_25, f_31) that do NOT predict ground truth on val/test!
    y_ai_tr = true_fn(X_tr) + 0.75 * X_tr[:, 25] - 0.65 * X_tr[:, 31] + 0.15 * rng.normal(size=N_tr)
    y_ai_te = true_fn(X_te) + 0.75 * X_te[:, 25] - 0.65 * X_te[:, 31] + 0.15 * rng.normal(size=N_te)

    # Verify AI-Advantage residual zeroes out points where AI is worse than G
    r0 = compute_ai_advantage_residual(y_tr, np.zeros_like(y_tr), y_ai_tr)
    assert np.all(np.sign(r0[r0 != 0]) == np.sign(y_tr[r0 != 0]))

    prop = AutonomousDivergenceProposer(min_val_mse_gain=1e-3)
    prop.fit_rounds(X_tr, y_tr, y_ai_tr, X_va, y_va, max_rounds=8)

    # Must recover all 3 genuine features and MUST NOT copy AI's overfit decoys!
    assert {2, 7, 15}.issubset(set(prop.selected_indices))
    assert 25 not in prop.selected_indices
    assert 31 not in prop.selected_indices

    # On locked test, G must beat the overfit AI cleanly!
    p_te = prop.predict(X_te)
    audit = divergence_quadrant_audit(y_te, p_te, y_ai_te, active_thresh=0.5, margin=0.2)
    assert audit["G_r"] > 0.96
    assert audit["G_mse"] < audit["AI_mse"] * 0.30
    assert audit["G_wins_frac"] > audit["AI_wins_frac"]


def test_semimarkov_1d_exact_parity_with_bruteforce():
    """Verify exact numerical parity (< 1e-12) between SemiMarkov1DStatMech
    Forward-DP and exhaustive brute-force enumeration over ALL valid alternating
    configurations on a short sequence."""
    L = 12
    obj_w = [3, 4]
    L_max = 5
    V_link = np.array([0.0, -1.8, -0.9, -0.4, -0.8, -1.5], dtype=np.float64)
    V_tail = -0.7
    rng = np.random.default_rng(7)
    score_obj = rng.normal(loc=0.5, scale=0.6, size=(2, L))
    y_obs = rng.integers(0, 2, size=L).astype(np.float64)
    p_open = rng.uniform(0.55, 0.85, size=L)
    p_closed = rng.uniform(0.03, 0.12, size=L)

    sm = SemiMarkov1DStatMech(obj_w, V_link, V_tail_step=V_tail)
    _, _, logZ_dp = sm.forward_prior(score_obj)
    ll_dp = sm.exact_marginal_ll(score_obj, y_obs, p_open, p_closed)

    # Brute-force enumerate EVERY valid alternating path from 0 to L
    prior_weights = []
    joint_weights = []
    ll_op = y_obs * np.log(p_open) + (1.0 - y_obs) * np.log(1.0 - p_open)
    ll_cl = y_obs * np.log(p_closed) + (1.0 - y_obs) * np.log(1.0 - p_closed)

    def _dfs(pos: int, last_state: str, lp: float, le: float):
        if pos == L:
            prior_weights.append(lp)
            joint_weights.append(lp + le)
            return
        # If start or last was OPEN, can place an OBJECT
        if last_state in ("START", "O"):
            for k, w in enumerate(obj_w):
                if pos + w <= L:
                    _dfs(pos + w, "P", lp + float(score_obj[k, pos]), le + float(ll_cl[pos : pos + w].sum()))
        # If start or last was PROT, can place an OPEN spacer of length 1..L_max
        if last_state in ("START", "P"):
            for l in range(1, min(L - pos, L_max) + 1):
                _dfs(pos + l, "O", lp + float(V_link[l]), le + float(ll_op[pos : pos + l].sum()))
        # If already in OPEN and pos >= L_max, can extend open tail by 1 bp (matching DP transition)
        if last_state == "O" and pos >= L_max:
            _dfs(pos + 1, "O", lp + V_tail, le + float(ll_op[pos]))

    _dfs(0, "START", 0.0, 0.0)
    m_p = max(prior_weights)
    logZ_bf = m_p + math.log(sum(math.exp(v - m_p) for v in prior_weights))
    m_j = max(joint_weights)
    ll_bf = m_j + math.log(sum(math.exp(v - m_j) for v in joint_weights)) - logZ_bf

    assert abs(logZ_dp - logZ_bf) < 1e-12, f"logZ mismatch: {logZ_dp} vs {logZ_bf}"
    assert abs(ll_dp - ll_bf) < 1e-12, f"marginal LL mismatch: {ll_dp} vs {ll_bf}"

    # Verify zero-peeking sampling distinguishes true V_link from anti-phased decoy via exact marginal LL!
    V_true = np.array([0.0, -5.0, -5.0, -0.3, -0.3, -4.0], dtype=np.float64)
    V_decoy = np.array([0.0, -0.2, -5.0, -5.0, -5.0, -5.0], dtype=np.float64)
    sm_true = SemiMarkov1DStatMech([4], V_true, V_tail_step=-2.0)
    sm_decoy = SemiMarkov1DStatMech([4], V_decoy, V_tail_step=-2.0)
    sc_long = np.zeros((1, 80), dtype=np.float64)
    cfgs = sm_true.sample_configs(sc_long, n_samples=40, seed=123)
    po = np.full(80, 0.80); pc = np.full(80, 0.04)
    ll_t, ll_d = 0.0, 0.0
    for f in range(40):
        probs = np.where(cfgs[f] >= 0, pc, po)
        ys = (rng.random(80) < probs).astype(np.float64)
        ll_t += sm_true.exact_marginal_ll(sc_long, ys, po, pc)
        ll_d += sm_decoy.exact_marginal_ll(sc_long, ys, po, pc)
    assert ll_t > ll_d + 20.0
