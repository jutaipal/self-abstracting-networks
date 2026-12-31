"""Audit & Counterexample Tests for Astra's Discovery/Verification Re-Architecture of TopologicalPeeler."""
from __future__ import annotations

import numpy as np

from san.hasa import ReversibleTopologicalPeeler
from san.hasa.topology import _rank_gauss


def test_audit_fix1_tied_rank_midrank_eliminates_spurious_binary_correlation():
    """Counterexample caught by Astra's audit:
    Two COMPLETELY INDEPENDENT sparse binary features (90% zeros) suffered fake correlation > 0.70
    under naive `np.argsort` tie-breaking in `_rank_gauss`. Fixed midrank `_rank_gauss` eliminates it!
    """
    rng = np.random.default_rng(1101)
    n = 300
    a = (rng.uniform(0, 1, n) < 0.10).astype(np.float64)
    b = (rng.uniform(0, 1, n) < 0.10).astype(np.float64)
    X_bin = np.column_stack([a, b])

    # Verify naive argsort tie-breaking DOES create huge fake correlation (confirming the counterexample!)
    grid = np.linspace(-2.5, 2.5, n)
    naive = np.zeros_like(X_bin)
    for j in range(2):
        naive[np.argsort(X_bin[:, j]), j] = grid
    naive_corr = float(np.corrcoef(naive[:, 0], naive[:, 1])[0, 1])
    assert naive_corr > 0.65, f"Expected naive argsort tie bug > 0.65, got {naive_corr:.3f}"

    # Verify fixed midrank `_rank_gauss` produces near-zero true correlation!
    fixed = _rank_gauss(X_bin)
    fixed_corr = float(np.corrcoef(fixed[:, 0], fixed[:, 1])[0, 1])
    assert abs(fixed_corr) < 0.20, f"Midrank _rank_gauss still has spurious correlation: {fixed_corr:.3f}"


def test_audit_fix2_cumulative_orthogonal_peeling_and_exact_reversibility():
    """Verifies strictly orthogonal cumulative peeling (`U_cum^T U_cum == I`), exact reconstruction
    `reconstruct() == X_std_train_`, and exact reversible `unpeel(manifold_id)`!"""
    rng = np.random.default_rng(1102)
    n = 240
    z1 = rng.normal(0, 1, n)
    z2_raw = rng.normal(0, 1, n)
    z2 = z2_raw - (np.dot(z2_raw, z1) / np.dot(z1, z1)) * z1  # genuinely orthogonal second manifold
    X = np.column_stack([
        z1 + rng.normal(0, 0.1, n),
        0.9 * z1 + rng.normal(0, 0.1, n),
        -0.8 * z1 + rng.normal(0, 0.1, n),
        z2 + rng.normal(0, 0.1, n),
        0.85 * z2 + rng.normal(0, 0.1, n),
        -0.75 * z2 + rng.normal(0, 0.1, n),
        rng.normal(0, 1.0, (n, 10)),
    ])
    peeler = ReversibleTopologicalPeeler(alpha=0.05, audit_each_topology=True, gate="bh_fdr").fit(X)
    assert len(peeler.manifolds_) >= 2
    assert peeler.U_cum_ is not None and peeler.U_cum_.shape[1] > 0
    # Strict cumulative orthogonality check
    gram = peeler.U_cum_.T @ peeler.U_cum_
    assert np.allclose(gram, np.eye(gram.shape[0]), atol=1e-8)
    # Exact additive reversibility
    assert np.allclose(peeler.reconstruct(), peeler.X_std_train_, atol=1e-10)
    # Conservation of active + dormant == total dim
    assert int(np.sum(peeler.mask_)) + len(peeler.dormant_indices_) == X.shape[1]

    # Unpeel manifold 1 -> exact reconstruction still holds and its dims return to dormant pool!
    m1_dims = set(peeler.manifolds_[0].dims)
    assert peeler.unpeel(peeler.manifolds_[0].manifold_id) is True
    assert np.allclose(peeler.reconstruct(), peeler.X_std_train_, atol=1e-10)
    assert m1_dims.issubset(set(peeler.dormant_indices_))


def test_audit_fix3_dormant_recovery_rescues_independent_and_xor_complementary_features():
    """Counterexample caught by Astra's audit:
    `x0, x1, x2, ..., x15` are i.i.d. N(0, 1) (zero unsupervised coupling -> ALL placed in dormant pool!).
    Yet `y = 2.0 * (x0 * x1) + 1.8 * x2 + eps` has BOTH a complementary XOR-like pair AND an isolated
    univariate cause! `recover_from_dormant` wakes BOTH via permissive discovery + strict holdout confirm,
    while maintaining valid FWER on pure noise WITHOUT assuming perfect Layer-1 rejection!
    """
    rng = np.random.default_rng(1103)
    d = 16
    X_tr = rng.normal(0, 1.0, (240, d))
    X_sc = rng.normal(0, 1.0, (160, d))
    X_cf = rng.normal(0, 1.0, (160, d))
    fn = lambda X: 2.0 * (X[:, 0] * X[:, 1]) + 1.8 * X[:, 2]
    y_tr = fn(X_tr) + rng.normal(0, 0.3, len(X_tr))
    y_sc = fn(X_sc) + rng.normal(0, 0.3, len(X_sc))
    y_cf = fn(X_cf) + rng.normal(0, 0.3, len(X_cf))

    peeler = ReversibleTopologicalPeeler(alpha=0.05, audit_each_topology=False, gate="holm").fit(X_tr)
    # Unsupervised peeler puts independent features into dormant pool (confirming Astra's blind spot!)
    assert 0 in peeler.dormant_indices_ and 1 in peeler.dormant_indices_ and 2 in peeler.dormant_indices_

    # Adversarial discarded-information recovery wakes BOTH `(0, 1)` complementary product & `(2,)` linear!
    rec = peeler.recover_from_dormant(
        X_tr, y_tr, X_sc, y_sc, X_cf, y_cf,
        retention_budget_B=8,
        confirm_alpha=0.05,
        include_complementary_pairs=True,
    )
    found = {(r.kind, r.indices) for r in rec.recovered}
    assert ("dormant_pair_prod", (0, 1)) in found, f"Missed complementary pair (0,1): {found}"
    assert ("dormant_linear", (2,)) in found, f"Missed isolated univariate (2,): {found}"
    # Coordinates woken into active mask!
    assert peeler.mask_[0] and peeler.mask_[1] and peeler.mask_[2]

    # Final-layer holdout FWER check on PURE NOISE (even when Layer 1 proposes B=8 false positives!):
    false_alarm_runs = 0
    for s in range(20):
        r_n = np.random.default_rng(5000 + s)
        yn_tr = r_n.normal(0, 1.0, len(X_tr))
        yn_sc = r_n.normal(0, 1.0, len(X_sc))
        yn_cf = r_n.normal(0, 1.0, len(X_cf))
        p_null = ReversibleTopologicalPeeler(alpha=0.05, audit_each_topology=False, gate="holm").fit(X_tr)
        rep_n = p_null.recover_from_dormant(
            X_tr, yn_tr, X_sc, yn_sc, X_cf, yn_cf,
            retention_budget_B=8, confirm_alpha=0.05,
        )
        # Layer 1 IS allowed to propose exploratory candidates (`n_candidates_proposed_to_confirm > 0`),
        # while Layer 2 independent confirm keeps FWER <= ~0.05!
        if rep_n.n_verified_recovered > 0:
            false_alarm_runs += 1
    assert false_alarm_runs <= 2, f"Holdout FWER violated on pure noise: {false_alarm_runs}/20"


def test_audit_fix4_topology_directed_features_and_recursive_representation_peeling():
    """Verifies topology actually directs exploratory feature generation (radial/angular on rings,
    PCs on convex blocks) AND works recursively on a representation/specialist matrix `Z_rep`!"""
    rng = np.random.default_rng(1104)
    n = 260
    # Manifold 1 (dims 0, 1): hollow ring (r = 3.0) with angular target `cos(theta)`!
    th = rng.uniform(0, 2 * np.pi, n)
    X_ring = np.column_stack([3.0 * np.cos(th) + rng.normal(0, 0.08, n), 3.0 * np.sin(th) + rng.normal(0, 0.08, n)])
    # Manifold 2 (dims 2, 3, 4): correlated convex linear cluster
    z = rng.normal(0, 1.0, n)
    X_lin = np.column_stack([z + rng.normal(0, 0.1, n), 0.9 * z + rng.normal(0, 0.1, n), -0.85 * z + rng.normal(0, 0.1, n)])
    X_all = np.hstack([X_ring, X_lin, rng.normal(0, 1.0, (n, 8))])

    peeler = ReversibleTopologicalPeeler(alpha=0.05, audit_each_topology=True, gate="bh_fdr").fit(X_all)
    peeler.fit_topology_directed_generators(X_all)
    td = peeler.generate_topology_directed_features(X_all)
    assert td.is_exploratory_heuristic is True
    assert td.X_features.shape[0] == n and td.X_features.shape[1] >= 4
    # Must emit radial/angular ring features because topology detected the hollow ring!
    assert any("ring_r" in nm for nm in td.feature_names), f"Topology failed to emit ring features: {td.feature_names}"

    # Verify recursive application to a 10-specialist representation space `Z_rep`:
    #   Specialists 0..3 = echo cluster A; Specialists 4..6 = echo cluster B; Specialist 7 = unique isolated signal!
    sA = rng.normal(0, 1.0, n)
    sB = rng.normal(0, 1.0, n)
    s_iso = rng.normal(0, 1.0, n)
    Z_rep = np.column_stack([
        sA + rng.normal(0, 0.05, n), sA + rng.normal(0, 0.05, n), sA + rng.normal(0, 0.05, n), sA + rng.normal(0, 0.05, n),
        sB + rng.normal(0, 0.05, n), sB + rng.normal(0, 0.05, n), sB + rng.normal(0, 0.05, n),
        s_iso,
        rng.normal(0, 1.0, (n, 2)),
    ])
    y_rep = 2.0 * s_iso + rng.normal(0, 0.2, n)
    rep_peeler = ReversibleTopologicalPeeler(alpha=0.05, audit_each_topology=False, gate="bh_fdr").fit(Z_rep[:140])
    assert 7 in rep_peeler.dormant_indices_  # Isolated orthogonal specialist sits in dormant pool!
    rec_rep = rep_peeler.recover_from_dormant(
        Z_rep[:140], y_rep[:140], Z_rep[140:200], y_rep[140:200], Z_rep[200:], y_rep[200:],
        retention_budget_B=4, confirm_alpha=0.05, include_complementary_pairs=False,
    )
    assert any(r.indices == (7,) for r in rec_rep.recovered)
