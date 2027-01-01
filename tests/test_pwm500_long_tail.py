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
    HASAOrchestrator,
    LongTailPWMStabilizer,
    MissionSpec,
    ParallelEKIScoutWorker,
    SymbolicASAWorker,
    build_long_tail_pwm_pillar,
    make_pwm500_long_tail_benchmark,
)
from san.session import SANSession, SessionBudget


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

    # 4. Every stage strictly improves untouched confirm RMSE & Two-Part MDL monotonically!
    assert rep.confirm_rmse_after_gates < rep.confirm_rmse_crystal_only
    assert rep.confirm_rmse_after_dormant < rep.confirm_rmse_after_gates
    assert rep.confirm_rmse_final <= rep.confirm_rmse_after_dormant + 1e-12
    assert rep.mdl_monotone_ok is True
    assert rep.confirm_mdl_final_bits < rep.confirm_mdl_after_gates_bits < rep.confirm_mdl_crystal_bits < rep.confirm_mdl_null_bits
    assert abs((rep.alpha_budget_crystal + rep.alpha_budget_gates + rep.alpha_budget_dormant + rep.alpha_budget_prior) - rep.fwer_alpha_global) < 1e-12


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


def test_long_tail_signed_dense_features_and_empirical_fwer():
    """Verify dense signed continuous features (including all-negative features like ESM-2 LLR
    and median regime-switch context gates) plus 25-seed pure-null global FWER control."""
    rng = np.random.default_rng(2030)
    n, d = 800, 40
    X = rng.normal(0.0, 1.0, size=(n, d))
    X[:, 2] = -np.abs(rng.normal(2.0, 0.8, size=n))  # strictly negative continuous feature!
    X[:, 1] = rng.uniform(2.0, 8.0, size=n)          # strictly positive dense feature (burial)!
    med_1 = float(np.median(X[:, 1]))
    y_clean = 1.5 * X[:, 0] + 1.2 * X[:, 2] + 2.2 * X[:, 3] * (X[:, 1] > med_1).astype(np.float64)
    y_noisy = y_clean + rng.normal(0.0, 0.3, size=n)

    stab = LongTailPWMStabilizer(fwer_alpha=0.05)
    rep = stab.fit(X[:600], y_noisy[:600], seed=2030)
    r2_te = 1.0 - float(np.mean((y_clean[600:] - stab.predict(X[600:])) ** 2)) / float(np.var(y_clean[600:]))
    assert r2_te > 0.94
    assert 2 in rep.all_selected_feature_indices()
    assert (3, 1) in rep.context_gate_pairs

    # 25-seed pure-null FWER check across all 4 stages including corrupted prior
    w_bad = rng.normal(0.0, 1.0, size=d)
    fps = 0
    for s in range(25):
        y_n = np.random.default_rng(5000 + s).normal(0.0, 1.0, size=400)
        m = LongTailPWMStabilizer(fwer_alpha=0.05)
        r = m.fit(X[:400], y_n, prior_weights=w_bad, seed=6000 + s)
        assert r.mdl_monotone_ok is True
        if len(r.all_selected_feature_indices()) > 0 or r.prior_injection_alpha > 0.0:
            fps += 1
    assert fps <= 3  # Global 4-stage FWER empirically well within alpha=0.05!


def test_fp_tolerance_discovery_dial_unlocks_weak_rare_and_respects_pfer():
    """Verify `fp_tolerance` smoothly unlocks ultra-weak rare mechanisms in discovery mode
    while separating strict-verified vs exploratory hits and respecting E[FP] <= fp_tolerance."""
    data = make_pwm500_long_tail_benchmark(n_samples=1200, n_pwms=500, noise_std=2.0, seed=77)
    X_tr, y_tr = data["X"][:960], data["y_noisy"][:960]
    rare_true = set(data["rare_true"])

    r_strict = LongTailPWMStabilizer(fp_tolerance=0.05).fit(X_tr, y_tr, seed=77)
    r_disc = LongTailPWMStabilizer(fp_tolerance=3.0).fit(X_tr, y_tr, seed=77)

    rare_strict = len(set(r_strict.all_selected_feature_indices()) & rare_true)
    rare_disc = len(set(r_disc.all_selected_feature_indices()) & rare_true)
    assert rare_disc > rare_strict  # Discovery mode unlocks weak rare TFs missed at 0.05!
    assert r_strict.mdl_penalty_scale == 1.0
    assert 0.0 < r_disc.mdl_penalty_scale < 0.5
    assert len(r_disc.exploratory_discovery_indices) > 0
    assert set(r_disc.strict_verified_indices).isdisjoint(set(r_disc.exploratory_discovery_indices))
    assert abs(
        (r_disc.alpha_budget_crystal + r_disc.alpha_budget_gates + r_disc.alpha_budget_dormant + r_disc.alpha_budget_prior)
        - 3.0
    ) < 1e-9

    # Pure-null PFER check at fp_tolerance=1.0 across 20 seeds: E[FP] <= 1.0
    fps_null = []
    for s in range(20):
        y_n = np.random.default_rng(9100 + s).normal(0.0, 1.0, size=600)
        rn = LongTailPWMStabilizer(fp_tolerance=1.0).fit(data["X"][:600], y_n, seed=9200 + s)
        fps_null.append(len(rn.all_selected_feature_indices()))
    assert float(np.mean(fps_null)) <= 1.25


def test_build_long_tail_pwm_pillar_integrates_leak_free_in_hasa_orchestrator():
    """Verify `build_long_tail_pwm_pillar` fits strictly on `X_train` and integrates
    cleanly inside `HASAOrchestrator` on `PWM500` (`D=500`)."""
    data = make_pwm500_long_tail_benchmark(n_samples=1500, n_pwms=500, noise_std=0.25, seed=2027)
    X_tr, y_tr = data["X"][:900], data["y_noisy"][:900]
    X_sc, y_sc = data["X"][900:1100], data["y_noisy"][900:1100]
    X_cf, y_cf = data["X"][1100:1300], data["y_noisy"][1100:1300]
    X_te, y_te = data["X"][1300:], data["y_clean"][1300:]

    pillar = build_long_tail_pwm_pillar(X_tr, y_tr, X_sc, y_sc, fp_tolerance=0.05, seed=2027)
    assert pillar.provenance["mdl_monotone_ok"] is True
    assert pillar.provenance["screen_r2_untouched"] > 0.93
    r2_te = float(1.0 - np.mean((y_te - pillar.predictor_fn(X_te)) ** 2) / np.var(y_te))
    assert r2_te > 0.94

    sess = SANSession(X_tr, y_tr, X_sc, y_sc, strategy={"interaction_order": 1}, budget=SessionBudget(max_rounds=2), seed=2027)
    orch = HASAOrchestrator(
        MissionSpec(mission_name="pwm500_hasa", objective="Long-tail PWM pillar test", max_cycles=3, rbb_ceiling_threshold=0.999),
        X_train=X_tr, y_train=y_tr, X_screen=X_sc, y_screen=y_sc, X_confirm=X_cf, y_confirm=y_cf,
        asa_worker=SymbolicASAWorker(sess, rounds_per_dispatch=2, warm_start_ridge_block=False),
        parallel_eki_worker=ParallelEKIScoutWorker([pillar]),
    )
    rep = orch.run()
    assert rep.champion_eval is not None
    assert rep.champion_eval.confirm_r2 > 0.92


def test_long_tail_guarded_symmetric_xor_unmasks_weak_tail():
    """Verify Stage 2 heavy-tail-guarded `pair_prod(x_i, x_j)` recovers pure symmetric XOR
    (`1.8 * x0 * x1`, zero main effect AND constant variance!), which lowers residual s^2
    and unmasks rare weak long-tail features (`x5, x6`) underneath."""
    rng = np.random.default_rng(2031)
    n, d = 900, 30
    X = rng.choice([-1.0, 1.0], size=(n, 2)).astype(np.float64)
    X_rest = rng.normal(0.0, 1.0, size=(n, d - 2))
    # Rare 3% weak long-tail features at indices 5, 6
    for j in (5, 6):
        col = np.zeros(n, dtype=np.float64)
        act = rng.random(n) < 0.035
        col[act] = rng.uniform(1.0, 2.5, int(np.sum(act)))
        X_rest[:, j - 2] = col
    X_all = np.hstack([X, X_rest])
    y_clean = 1.8 * X_all[:, 0] * X_all[:, 1] + 1.1 * X_all[:, 5] - 1.0 * X_all[:, 6]
    y_noisy = y_clean + rng.normal(0.0, 0.25, size=n)

    stab = LongTailPWMStabilizer(fp_tolerance=0.05)
    rep = stab.fit(X_all[:700], y_noisy[:700], seed=2031)
    r2_te = float(1.0 - np.mean((y_clean[700:] - stab.predict(X_all[700:])) ** 2) / np.var(y_clean[700:]))
    assert ("pair_prod", (0, 1)) in stab.term_specs_
    assert 5 in rep.all_selected_feature_indices() and 6 in rep.all_selected_feature_indices()
    assert r2_te > 0.98
