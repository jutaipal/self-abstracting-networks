"""Integration & Overfitting-Safety Tests for `TopologicalPeelerAdviser` and `build_topological_peeler_pillar`."""
from __future__ import annotations

import numpy as np

from san.hasa import (
    HASAOrchestrator,
    MissionSpec,
    ParallelEKIScoutWorker,
    SymbolicASAWorker,
    TopologicalPeelerAdviser,
    build_topological_peeler_pillar,
)
from san.session import SANSession, SessionBudget


def _make_concentric_shell_dataset(rng: np.random.Generator, n: int, d_noise: int = 18):
    n1 = n // 2
    n2 = n - n1
    th1 = rng.uniform(0, 2 * np.pi, n1)
    th2 = rng.uniform(0, 2 * np.pi, n2)
    X_ring = np.vstack([
        np.column_stack([1.0 * np.cos(th1) + rng.normal(0, 0.08, n1), 1.0 * np.sin(th1) + rng.normal(0, 0.08, n1)]),
        np.column_stack([5.0 * np.cos(th2) + rng.normal(0, 0.15, n2), 5.0 * np.sin(th2) + rng.normal(0, 0.15, n2)]),
    ])
    X = np.hstack([X_ring, rng.normal(0, 1.0, (n, d_noise))])
    perm = rng.permutation(n)
    X = X[perm]
    r = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)
    y = 2.0 * r + rng.normal(0, 0.25, n)
    return X, y


def test_topological_peeler_adviser_gigo_zero_overfit_on_pure_noise():
    """Pure 35D Gaussian noise -> TopologicalPeelerAdviser aborts with 0 proposals and SAN accepts 0 features."""
    rng = np.random.default_rng(701)
    X_tr = rng.normal(0, 1.0, (200, 35))
    y_tr = rng.normal(0, 1.0, 200)
    X_va = rng.normal(0, 1.0, (160, 35))
    y_va = rng.normal(0, 1.0, 160)

    adv = TopologicalPeelerAdviser(
        X_train=X_tr, y_train=y_tr, X_val_screen=X_va, y_val_screen=y_va, seed=701
    )
    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=adv, consult_every=1,
        strategy={"interaction_order": 2},
        budget=SessionBudget(max_rounds=4),
        seed=701,
    )
    adv.bind_session(sess)
    sess.run(max_rounds=4)

    assert adv.gigo_is_noise_ is True
    assert all(a.gigo_aborted and a.n_proposed == 0 for a in adv.audit_log)
    assert len(sess.active_features) == 0


def test_topological_peeler_adviser_recovers_concentric_shell_in_noise():
    """Zero-mean concentric rings buried in 18D Gaussian noise -> recovers radial l2_norm via Kraft MDL!"""
    rng = np.random.default_rng(702)
    X_tr, y_tr = _make_concentric_shell_dataset(rng, 240, d_noise=18)
    X_va, y_va = _make_concentric_shell_dataset(rng, 200, d_noise=18)
    X_te, y_te = _make_concentric_shell_dataset(rng, 200, d_noise=18)

    adv = TopologicalPeelerAdviser(
        X_train=X_tr, y_train=y_tr, X_val_screen=X_va, y_val_screen=y_va, seed=702
    )
    sess = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=adv, consult_every=1,
        strategy={"interaction_order": 2},
        budget=SessionBudget(max_rounds=5),
        seed=702,
    )
    adv.bind_session(sess)
    sess.run(max_rounds=5)

    assert not adv.gigo_is_noise_
    assert 0 in adv.signal_indices_ and 1 in adv.signal_indices_
    test_r2 = sess.evaluate_test(X_te, y_te)["r2"]
    assert test_r2 > 0.95, f"Expected concentric-shell test R^2 > 0.95, got {test_r2:.4f}"


def test_hasa_orchestrator_with_topological_pillar_helps_shells_and_never_hurts_univariate():
    """End-to-end HASAOrchestrator audit:
       (A) Concentric shell in 20D noise -> TopologicalPeeler pillar unlocks R^2 > 0.95 on untouched confirm/test!
       (B) Isolated univariate cause x_7 -> TopologicalPeeler safely abstains, Crystal still recovers R^2 > 0.90!
    """
    # Case A: Concentric shell buried in 20D noise (linear correlation with y is ~0!)
    rng = np.random.default_rng(703)
    X_tr, y_tr = _make_concentric_shell_dataset(rng, 220, d_noise=20)
    X_sc, y_sc = _make_concentric_shell_dataset(rng, 140, d_noise=20)
    X_cf, y_cf = _make_concentric_shell_dataset(rng, 140, d_noise=20)
    X_te, y_te = _make_concentric_shell_dataset(rng, 160, d_noise=20)

    pillar_a = build_topological_peeler_pillar(X_tr, y_tr, X_sc, y_sc, seed=703)
    assert pillar_a.provenance["gigo_abstained"] is False

    sess_a = SANSession(
        X_tr, y_tr, X_sc, y_sc,
        strategy={"interaction_order": 1},
        budget=SessionBudget(max_rounds=3),
        seed=703,
    )
    orch_a = HASAOrchestrator(
        MissionSpec(mission_name="topo_shell", objective="Recover concentric shell radius", max_cycles=5, rbb_ceiling_threshold=0.95),
        X_train=X_tr, y_train=y_tr,
        X_screen=X_sc, y_screen=y_sc,
        X_confirm=X_cf, y_confirm=y_cf,
        asa_worker=SymbolicASAWorker(sess_a, rounds_per_dispatch=2, warm_start_ridge_block=True),
        parallel_eki_worker=ParallelEKIScoutWorker([pillar_a]),
    )
    rep_a = orch_a.run()
    assert rep_a.champion_eval is not None and rep_a.champion_eval.confirm_r2 > 0.95, f"Expected confirm R^2 > 0.95, got {rep_a.champion_eval}"
    # Verify on completely untouched test set
    pred_te = pillar_a.predictor_fn(X_te)
    te_r2 = float(1.0 - np.mean((y_te - pred_te) ** 2) / np.var(y_te))
    assert te_r2 > 0.95

    # Case B: Isolated univariate cause (x_7 uncorrelated with all other 24 Gaussian features)
    # Unsupervised peeler MUST NOT degrade HASA — it abstains and Crystal still wins cleanly!
    rng_b = np.random.default_rng(704)
    Xb_tr = rng_b.normal(0, 1.0, (220, 25))
    Xb_sc = rng_b.normal(0, 1.0, (140, 25))
    Xb_cf = rng_b.normal(0, 1.0, (140, 25))
    yb_tr = 2.5 * Xb_tr[:, 7] + rng_b.normal(0, 0.3, 220)
    yb_sc = 2.5 * Xb_sc[:, 7] + rng_b.normal(0, 0.3, 140)
    yb_cf = 2.5 * Xb_cf[:, 7] + rng_b.normal(0, 0.3, 140)

    pillar_b = build_topological_peeler_pillar(Xb_tr, yb_tr, Xb_sc, yb_sc, seed=704)
    assert pillar_b.provenance.get("gigo_abstained") or pillar_b.provenance.get("screen_abstained")

    sess_b = SANSession(
        Xb_tr, yb_tr, Xb_sc, yb_sc,
        strategy={"interaction_order": 1},
        budget=SessionBudget(max_rounds=4),
        seed=704,
    )
    orch_b = HASAOrchestrator(
        MissionSpec(mission_name="univariate_nonreg", objective="Recover isolated linear cause without regression", max_cycles=5),
        X_train=Xb_tr, y_train=yb_tr,
        X_screen=Xb_sc, y_screen=yb_sc,
        X_confirm=Xb_cf, y_confirm=yb_cf,
        asa_worker=SymbolicASAWorker(sess_b, rounds_per_dispatch=3, warm_start_ridge_block=True),
        parallel_eki_worker=ParallelEKIScoutWorker([pillar_b]),
    )
    rep_b = orch_b.run()
    assert rep_b.champion_eval is not None and rep_b.champion_eval.confirm_r2 > 0.95, f"Univariate non-regression failed: {rep_b.champion_eval}"
