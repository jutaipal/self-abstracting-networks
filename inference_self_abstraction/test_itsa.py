"""Unit tests verifying core algebraic & statistical invariants of ITSA (`itsa_engine.py`)."""
from __future__ import annotations

import numpy as np

from inference_self_abstraction.itsa_engine import (
    InferenceTimeSelfAbstractor,
    SignedAutoseedAnomalyDetector,
    StructuralEdit,
)


def test_anchor_preserving_local_split_zero_forgetting():
    """Verify Theorem 8 & 9: anchor-preserving local split leaves all uncollided inputs untouched."""
    ed = StructuralEdit("split_0_if_4_5", "anchor_split", (0, 4, 5), -3.8, 12.0, 20, 50.0, 8.0)
    rng = np.random.default_rng(0)
    X = (rng.random((200, 10)) < 0.5).astype(np.float64)
    c = ed.eval_basis(X)
    uncollided = ~((X[:, 0] > 0.5) & (X[:, 4] > 0.5) & (X[:, 5] > 0.5))
    assert np.all(c[uncollided] == 0.0), "Local split must be identically zero on uncollided anchors!"
    assert np.all(c[~uncollided] == X[~uncollided, 0])


def test_signed_autoseed_multiplicative_skirt_immunity():
    """Verify Theorem 19 & 20: independent product skirt has ~0 anomaly while depleted crater fires."""
    rng = np.random.default_rng(1)
    n = 4000
    # Features 0,1 independent; features 2,3 strongly repulsive (1,1 depleted 10x)
    X = (rng.random((n, 6)) < 0.4).astype(np.float64)
    u = rng.random(n)
    x2 = np.zeros(n)
    x3 = np.zeros(n)
    x2[(u >= 0.30) & (u < 0.645)] = 1.0
    x3[(u >= 0.645) & (u < 0.99)] = 1.0
    x2[u >= 0.99] = 1.0
    x3[u >= 0.99] = 1.0
    X[:, 2] = x2
    X[:, 3] = x3
    det = SignedAutoseedAnomalyDetector().fit(X)

    normal_x = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    crater_x = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    sc_norm, _ = det.score_input(normal_x)
    sc_crat, det_info = det.score_input(crater_x)
    assert sc_norm < 0.5, f"Expected near-zero score on independent skirt, got {sc_norm}"
    assert sc_crat > 2.5, f"Expected strong crater score (>2.5 bits), got {sc_crat}"
    assert (int(det_info["worst_i"]), int(det_info["worst_j"])) == (2, 3)


def test_guarded_itsa_zero_promotions_on_pure_noise():
    """Verify Theorem 12 & 15: guarded ITSA makes 0 promotions under stationary pure noise."""
    rng = np.random.default_rng(42)
    X = (rng.random((250, 8)) < 0.5).astype(np.float64)
    base_fn = lambda Xq: 1.5 * Xq[:, 0] - 1.0 * Xq[:, 1]
    y = base_fn(X) + rng.normal(0.0, 0.4, size=250)
    eng = InferenceTimeSelfAbstractor(
        base_predict_fn=base_fn,
        base_sigma=0.4,
        n_features=8,
        anchor_indices=(0, 1),
        guarded=True,
        sel_bits=12.0,
        min_support=8,
        check_interval=15,
    )
    for t in range(250):
        eng.predict_one(X[t])
        eng.observe_and_revise(t, X[t], y[t])
    assert eng.n_promotions == 0, f"Expected 0 false promotions on pure noise, got {eng.n_promotions}"


def test_guarded_itsa_recovers_rare_xor_during_inference():
    """Verify Theorem 14: guarded ITSA recovers a rare masked XOR shift online."""
    rng = np.random.default_rng(7)
    n = 450
    X = (rng.random((n, 8)) < 0.5).astype(np.float64)
    X[:, 4] = (rng.random(n) < 0.12).astype(np.float64)
    base_fn = lambda Xq: 1.5 * Xq[:, 0] - 1.0 * Xq[:, 1]
    xor_s = np.where((X[:, 5].astype(int) ^ X[:, 6].astype(int)) == 1, 1.0, -1.0)
    y = base_fn(X) + 3.5 * X[:, 4] * xor_s + rng.normal(0.0, 0.3, size=n)

    eng = InferenceTimeSelfAbstractor(
        base_predict_fn=base_fn,
        base_sigma=0.3,
        n_features=8,
        anchor_indices=(0, 1),
        guarded=True,
        bidirectional=True,
        sel_bits=12.0,
        min_support=8,
        check_interval=10,
    )
    for t in range(n):
        eng.predict_one(X[t])
        eng.observe_and_revise(t, X[t], y[t])
    active_keys = {(e.kind, e.indices) for e in eng.promoted_edits if e.active}
    assert ("gated_xor", (4, 5, 6)) in active_keys, f"Missed rare XOR! Active: {active_keys}"


def test_dynamic_reversible_itsa_zero_backlog_reversion_and_dormancy():
    """Verify DynamicReversibleITSA solves the counterexample:
      1. Promotes active pair_and(4, 5) during T=250 active steps,
      2. Reverts/suspends to DORMANT within O(1) steps (< 25) after disappearance,
      3. Zero false promotions on a pure stationary null episode,
      4. Revives from DORMANT rapidly when the mechanism recurs in a new episode!
    """
    from inference_self_abstraction.dynamic_reversible_itsa import DynamicReversibleITSA

    rng = np.random.default_rng(19)
    d = 8
    base_fn = lambda Xq: 1.2 * Xq[:, 0] - 0.8 * Xq[:, 1]
    eng = DynamicReversibleITSA(
        base_fn, base_sigma=0.4, n_features=d,
        enable_representation_invention=False, enable_version_space=False,
        enable_regime_offset=False, seed=19,
    )

    # Episode 1: active for T=250, then disappears for 120 steps
    n1 = 370
    X1 = rng.integers(0, 2, size=(n1, d)).astype(np.float64)
    for t in range(n1):
        if X1[t, 4] > 0.5 and rng.random() < 0.5:
            X1[t, 5] = 1.0
    m1 = ((X1[:, 4] > 0.5) & (X1[:, 5] > 0.5)).astype(np.float64)
    y1 = base_fn(X1) + np.where(np.arange(n1) < 250, 2.5 * m1, 0.0) + rng.normal(0.0, 0.4, size=n1)

    rev_step = -1
    for t in range(n1):
        eng.predict_one(X1[t])
        prev_r = eng.n_reversions_to_dormant
        eng.observe_and_revise(X1[t], float(y1[t]))
        if t >= 250 and rev_step < 0 and eng.n_reversions_to_dormant > prev_r:
            rev_step = t - 250
    assert 0 <= rev_step <= 25, f"Expected O(1) fast reversion, got {rev_step}"
    assert len(eng.active_mechs) == 0
    assert ("pair_and", (4, 5)) in eng.dormant_library

    # Episode 2: pure null -> zero false revivals/promotions!
    eng.start_new_episode()
    X2 = rng.integers(0, 2, size=(150, d)).astype(np.float64)
    y2 = base_fn(X2) + rng.normal(0.0, 0.4, size=150)
    for t in range(150):
        eng.predict_one(X2[t])
        eng.observe_and_revise(X2[t], float(y2[t]))
    assert len(eng.active_mechs) == 0

    # Episode 3: mechanism recurs -> fast revival from DORMANT (< 35 steps)!
    eng.start_new_episode()
    X3 = rng.integers(0, 2, size=(100, d)).astype(np.float64)
    for t in range(100):
        if X3[t, 4] > 0.5 and rng.random() < 0.5:
            X3[t, 5] = 1.0
    m3 = ((X3[:, 4] > 0.5) & (X3[:, 5] > 0.5)).astype(np.float64)
    y3 = base_fn(X3) + 2.5 * m3 + rng.normal(0.0, 0.4, size=100)
    revived_at = -1
    for t in range(100):
        eng.predict_one(X3[t])
        prev_rv = eng.n_dormant_revivals
        eng.observe_and_revise(X3[t], float(y3[t]))
        if revived_at < 0 and eng.n_dormant_revivals > prev_rv:
            revived_at = t
    assert 0 <= revived_at <= 35, f"Expected fast dormant revival, got {revived_at}"


def test_hierarchical_correlated_difference_recovery():
    """Verify Theorems 1-3: lossless general+particular pair basis recovers r=0.96 contrast with 0 pre-shift drift."""
    from inference_self_abstraction.hierarchical_tri_permission_itsa import (
        HierarchicalTriPermissionITSA,
        discover_correlated_pair_groups,
    )

    rng = np.random.default_rng(101)
    n_pre, n_post, d = 150, 180, 6
    n = n_pre + n_post
    var_eps = (1.0 - 0.96) / (1.0 + 0.96)
    z = rng.normal(0.0, 1.0, size=n)
    e = rng.normal(0.0, np.sqrt(var_eps), size=n)
    X = rng.normal(0.0, 1.0, size=(n, d))
    X[:, 0] = (z + e) / np.sqrt(1.0 + var_eps)
    X[:, 1] = (z - e) / np.sqrt(1.0 + var_eps)

    base_fn = lambda Xq: 1.5 * 0.5 * (np.atleast_2d(Xq)[:, 0] + np.atleast_2d(Xq)[:, 1])
    diff_true = 0.5 * (X[:, 0] - X[:, 1])
    y = base_fn(X) + np.where(np.arange(n) >= n_pre, 14.0 * diff_true, 0.0) + rng.normal(0.0, 0.4, size=n)

    groups = discover_correlated_pair_groups(X[:120], corr_thresh=0.75)
    assert len(groups) == 1 and (groups[0].i, groups[0].j) == (0, 1)

    eng = HierarchicalTriPermissionITSA(
        base_fn, base_sigma=0.4, n_features=d, corr_groups=groups,
        enable_invention=False, seed=101,
    )
    mu = np.zeros(n)
    for t in range(n):
        mu[t], _, _ = eng.predict_one(X[t])
        eng.observe_and_revise(X[t], float(y[t]))

    pre_drift = float(np.sqrt(np.mean((mu[:n_pre] - base_fn(X[:n_pre])) ** 2)))
    post_late_rmse = float(np.sqrt(np.mean((y[n_pre + 60 :] - mu[n_pre + 60 :]) ** 2)))
    assert pre_drift == 0.0, f"Expected 0 pre-shift null drift, got {pre_drift}"
    assert "corr_fam_0_1_diff" in eng.predict_mechs, f"Missed orthogonal diff: {list(eng.predict_mechs)}"
    assert post_late_rmse < 0.65, f"Expected low post-shift RMSE, got {post_late_rmse}"


def test_tri_permission_blocks_misleading_early_prefix():
    """Verify Theorem 8: staged RETAIN -> PREDICT confirmation blocks spurious early bias (t < 28)."""
    from inference_self_abstraction.hierarchical_tri_permission_itsa import HierarchicalTriPermissionITSA

    rng = np.random.default_rng(3305)
    n, d = 200, 8
    X = rng.integers(0, 2, size=(n, d)).astype(np.float64)
    base_fn = lambda Xq: 1.1 * np.atleast_2d(Xq)[:, 0] - 0.9 * np.atleast_2d(Xq)[:, 1]
    y = base_fn(X) + rng.normal(0.0, 0.45, size=n)
    y[:28] += 2.0 * X[:28, 3]

    eng = HierarchicalTriPermissionITSA(
        base_fn, base_sigma=0.45, n_features=d,
        staged_confirmation=True, min_confirm_hits=12, tau_confirm_bits=10.0,
        enable_invention=False, check_interval=10, seed=3305,
    )
    mu = np.zeros(n)
    for t in range(n):
        mu[t], _, _ = eng.predict_one(X[t])
        eng.observe_and_revise(X[t], float(y[t]))

    assert eng.n_retain_only_events >= 1, "Expected misleading prefix to trigger RETAIN"
    assert eng.n_predict_promotions == 0, f"Expected 0 false PREDICT promotions, got {eng.n_predict_promotions}"
    contam = float(np.sqrt(np.mean((mu[28:120] - base_fn(X[28:120])) ** 2)))
    assert contam == 0.0, f"Expected 0.0 post-prefix contamination, got {contam}"


def test_hierarchical_dormant_tree_compression_and_eig_selector():
    """Verify Theorems 4-6 & 13: hierarchical memory compression + active EIG picks discriminating query."""
    from inference_self_abstraction.hierarchical_tri_permission_itsa import (
        HierarchicalDormantTree,
        HierarchicalMechanism,
        select_next_query_eig,
    )

    tree = HierarchicalDormantTree()
    for g in range(3):
        tree.retain(HierarchicalMechanism(f"feat_{g}", f"fam_{g}", True, "linear_feat", (g,), 2.0, 2.0))
        for c in range(3):
            tree.retain(HierarchicalMechanism(f"and_{g}_{c+4}", f"fam_{g}", False, "pair_and", (g, c + 4), 2.0, 2.0))
    assert tree.memory_bits_hierarchical() < tree.memory_bits_flat_equivalent()

    # Pool with 2 confounded points and 1 discriminating point (index 2)
    X_pool = np.array([
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
    ])
    hyp_fns = [
        lambda Xq: 2.0 * (Xq[:, 0] * Xq[:, 1]),
        lambda Xq: 2.0 * (Xq[:, 0] * Xq[:, 2]),
    ]
    best_i, eigs = select_next_query_eig(X_pool, hyp_fns, np.array([0.5, 0.5]), sigma_noise=0.5)
    assert best_i == 2 and eigs[2] > 0.5 and eigs[0] == 0.0 and eigs[1] == 0.0


if __name__ == "__main__":
    test_anchor_preserving_local_split_zero_forgetting()
    test_signed_autoseed_multiplicative_skirt_immunity()
    test_guarded_itsa_zero_promotions_on_pure_noise()
    test_guarded_itsa_recovers_rare_xor_during_inference()
    test_dynamic_reversible_itsa_zero_backlog_reversion_and_dormancy()
    test_hierarchical_correlated_difference_recovery()
    test_tri_permission_blocks_misleading_early_prefix()
    test_hierarchical_dormant_tree_compression_and_eig_selector()
    print("ALL 8 ITSA UNIT TESTS PASSED!")
