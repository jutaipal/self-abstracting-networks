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


def test_topological_peeler_adviser_blocks_quadratic_blowup_on_heavy_tailed_drawdown():
    """Financial PanelA `y_maxdd_21d` stress test:
       Heavy-tailed realized volatility (`rvol_21d`) + coupled stress factor (`NFCI`) where
       OOS test contains an extreme 2020/2022 volatility crash (`6x` normal vol!).
       - Default `allow_unbounded_quadratic="auto"` MUST detect heavy tails strictly on `X_train`,
         block `square` / `sq_diff` proposals, propose safe bounded/sub-linear features (`linear`,
         `log_pos`, `l2_norm`, `abs_diff`), and avoid catastrophic negative OOS R^2 on the crash!
       - `build_topological_peeler_pillar(..., allow_unbounded_quadratic="auto")` MUST likewise
         replace unbounded `r^2` with bounded Hill `r^2/(1+r^2)` on heavy-tailed groups!
    """
    rng = np.random.default_rng(705)

    def _make_vol_panel(n: int, crash_regime: bool = False):
        # Heavy-tailed positive realized vol (lognormal + occasional stress spikes)
        rvol = np.exp(rng.normal(-2.2, 0.55, n))
        # Inject realistic volatility tail spikes even in train (kurtosis >> 3)
        spike_mask = rng.random(n) < 0.03
        rvol[spike_mask] *= rng.uniform(3.0, 5.0, int(np.sum(spike_mask)))
        if crash_regime:
            # 2020/2022 OOS crash regime: extreme 5x-9x vol bursts!
            crash_mask = rng.random(n) < 0.12
            rvol[crash_mask] *= rng.uniform(4.5, 8.5, int(np.sum(crash_mask)))
        nfci = 1.6 * np.log1p(rvol * 5.0) + rng.normal(0.0, 0.25, n)
        hl_range = 1.2 * rvol + rng.normal(0.0, 0.03, n)
        noise = rng.normal(0.0, 1.0, (n, 8))
        X = np.column_stack([rvol, nfci, hl_range, noise])
        # True drawdown scales sub-linearly / linearly with volatility (bounded at -1.0, NOT quadratic!)
        y = -0.35 * np.log1p(4.0 * rvol) - 0.08 * nfci + rng.normal(0.0, 0.04, n)
        return X, y

    X_tr, y_tr = _make_vol_panel(320, crash_regime=False)
    X_va, y_va = _make_vol_panel(220, crash_regime=False)
    X_oos, y_oos = _make_vol_panel(260, crash_regime=True)

    # 1. Default auto-guarded TopologicalPeelerAdviser: detects heavy tail & emits ZERO square/sq_diff!
    adv_safe = TopologicalPeelerAdviser(
        X_train=X_tr, y_train=y_tr, X_val_screen=X_va, y_val_screen=y_va,
        allow_unbounded_quadratic="auto", seed=705,
    )
    advice = adv_safe.advise({"round_idx": 1}, [], None)
    assert 0 in adv_safe.heavy_tailed_indices_
    assert advice is not None and len(advice.actions) > 0
    kinds = {a.params["kind"] for a in advice.actions}
    assert "square" not in kinds and "sq_diff" not in kinds
    assert adv_safe.audit_log[-1].blocked_quadratic_proposals > 0

    # End-to-end SANSession with safe adviser avoids catastrophic negative OOS R^2 on crash!
    sess_safe = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=adv_safe, consult_every=1,
        strategy={"interaction_order": 1},
        budget=SessionBudget(max_rounds=4),
        seed=705,
    )
    adv_safe.bind_session(sess_safe)
    sess_safe.run(max_rounds=4)
    active_kinds = {f.kind for f in sess_safe.active_features}
    assert "square" not in active_kinds and "sq_diff" not in active_kinds
    r2_oos_safe = sess_safe.evaluate_test(X_oos, y_oos)["r2"]
    assert r2_oos_safe > 0.85, f"Expected safe OOS R^2 > 0.85 on crash regime, got {r2_oos_safe:.4f}"

    # Compare against unguarded unbounded-quadratic SANSession on the same crash!
    adv_unb = TopologicalPeelerAdviser(
        X_train=X_tr, y_train=y_tr, X_val_screen=X_va, y_val_screen=y_va,
        allow_unbounded_quadratic="always", seed=705,
    )
    sess_unb = SANSession(
        X_tr, y_tr, X_va, y_va,
        adviser=adv_unb, consult_every=1,
        strategy={"interaction_order": 1, "heavy_tail_quadratic_guard": False},
        budget=SessionBudget(max_rounds=4),
        seed=705,
    )
    adv_unb.bind_session(sess_unb)
    sess_unb.run(max_rounds=4)
    r2_oos_unb = sess_unb.evaluate_test(X_oos, y_oos)["r2"]
    assert r2_oos_safe > r2_oos_unb + 0.15, f"Expected safe SAN ({r2_oos_safe:.4f}) >> unbounded ({r2_oos_unb:.4f}) on crash!"

    # 2. Pillar comparison: auto-guarded pillar beats unbounded r^2 pillar on the 2020/2022 crash OOS!
    pillar_safe = build_topological_peeler_pillar(
        X_tr, y_tr, X_va, y_va, allow_unbounded_quadratic="auto", seed=705
    )
    pillar_unbounded = build_topological_peeler_pillar(
        X_tr, y_tr, X_va, y_va, allow_unbounded_quadratic="always", seed=705
    )
    assert 0 in pillar_safe.provenance["heavy_tailed_indices"]
    r2_p_safe = float(1.0 - np.mean((y_oos - pillar_safe.predictor_fn(X_oos)) ** 2) / np.var(y_oos))
    r2_p_unb = float(1.0 - np.mean((y_oos - pillar_unbounded.predictor_fn(X_oos)) ** 2) / np.var(y_oos))
    assert r2_p_safe > 0.75, f"Safe pillar should hold up on crash OOS, got {r2_p_safe:.4f}"
    assert r2_p_safe > r2_p_unb + 0.04, f"Expected safe pillar ({r2_p_safe:.4f}) > unbounded r^2 ({r2_p_unb:.4f}) on crash!"
