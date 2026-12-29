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


if __name__ == "__main__":
    test_anchor_preserving_local_split_zero_forgetting()
    test_signed_autoseed_multiplicative_skirt_immunity()
    test_guarded_itsa_zero_promotions_on_pure_noise()
    test_guarded_itsa_recovers_rare_xor_during_inference()
    print("ALL 4 ITSA UNIT TESTS PASSED!")
