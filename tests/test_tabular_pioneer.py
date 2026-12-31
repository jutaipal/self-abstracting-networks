"""Unit tests for the Generalized Tabular Neural Pioneer (`san.hasa.tabular_pioneer`)."""
from __future__ import annotations

import sys
import numpy as np


def test_tabular_pioneer_hessian_discovers_l2_norm_and_aborts_on_null():
    from san.hasa import TabularNeuralPioneerAdviser
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(1201)
    X_tr = rng.uniform(-2.0, 2.0, size=(700, 5))
    X_va = rng.uniform(-2.0, 2.0, size=(350, 5))
    X_ood = rng.uniform(-4.0, 4.0, size=(300, 5))
    fn = lambda X: -np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)
    y_tr = fn(X_tr) + rng.normal(0.0, 0.06, len(X_tr))
    y_va = fn(X_va) + rng.normal(0.0, 0.06, len(X_va))

    pioneer = TabularNeuralPioneerAdviser(
        X_train=X_tr, y_train=y_tr, X_val_screen=X_va, y_val_screen=y_va,
        feature_units=["e", "e", "n1", "n2", "n3"],
        min_critic_val_r2=0.05, max_proposals_per_call=6, seed=1201,
    )
    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=pioneer, consult_every=1,
        feature_units=["e", "e", "n1", "n2", "n3"],
        strategy={"interaction_order": 2},
        budget=SessionBudget(max_rounds=6),
        seed=1201,
    )
    pioneer.bind_session(sess)
    sess.run(max_rounds=6)
    assert any(sp.kind == "compose" and sp.params.get("op") == "l2_norm" for sp in sess.active_features)
    assert sess.evaluate_test(X_ood, fn(X_ood))["r2"] > 0.98

    # Null abort: pure noise -> Pioneer aborts with 0 proposals and SAN accepts 0 features
    y_ntr = rng.normal(0.0, 1.0, len(X_tr))
    y_nva = rng.normal(0.0, 1.0, len(X_va))
    pn = TabularNeuralPioneerAdviser(
        X_train=X_tr, y_train=y_ntr, X_val_screen=X_va, y_val_screen=y_nva,
        min_critic_val_r2=0.05, seed=1202,
    )
    sn = SANSession(
        X_tr, y_ntr, X_va, y_nva,
        adviser=pn, consult_every=1,
        strategy={"interaction_order": 2},
        budget=SessionBudget(max_rounds=4),
        seed=1202,
    )
    pn.bind_session(sn)
    sn.run(max_rounds=4)
    assert len(sn.active_features) == 0
    assert all(a.aborted_low_signal for a in pn.audit_log)
