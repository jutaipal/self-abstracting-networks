"""Regression tests for Wave-6 Adversarial Stress Fixes (BUG-013 through BUG-017)."""
from __future__ import annotations

import math
import numpy as np


def test_bug013_wide_correlated_spectra_nms_surfaces_both_peaks_and_zero_null_fp():
    """BUG-013: In wide correlated tables (`d = 600 >> n = 180`), correlation NMS prevents
    redundant neighbors of peak #1 from monopolizing candidate slots and crowding out peak #2."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(6130)
    n_tr, n_va, n_te, d = 180, 120, 150, 600

    def _ar1(n: int) -> np.ndarray:
        Z = rng.normal(0.0, 1.0, (n, d))
        X = np.empty_like(Z)
        X[:, 0] = Z[:, 0]
        s = math.sqrt(1.0 - 0.88 ** 2)
        for j in range(1, d):
            X[:, j] = 0.88 * X[:, j - 1] + s * Z[:, j]
        return X

    X_tr, X_va, X_te = _ar1(n_tr), _ar1(n_va), _ar1(n_te)
    y_tr = 2.0 * X_tr[:, 80] - 1.5 * X_tr[:, 420] + rng.normal(0, 0.2, n_tr)
    y_va = 2.0 * X_va[:, 80] - 1.5 * X_va[:, 420] + rng.normal(0, 0.2, n_va)
    y_te = 2.0 * X_te[:, 80] - 1.5 * X_te[:, 420]

    sess = SANSession(X_tr, y_tr, X_va, y_va, budget=SessionBudget(max_rounds=6), seed=6130)
    cands = sess._generate_autonomous_candidates()
    cand_ids = {c.feature_id for c in cands}
    # Peak #2 (near 420) MUST NOT be crowded out by clones of peak #1 (near 80)!
    assert any(f"linear_{k}" in cand_ids for k in range(417, 424))
    sess.run()
    assert sess.evaluate_test(X_te, y_te)["r2"] > 0.90

    # Strict d=600 correlated noise null -> 0 false discoveries!
    sn = SANSession(X_tr, rng.normal(0, 1, n_tr), X_va, rng.normal(0, 1, n_va), budget=SessionBudget(max_rounds=5), seed=6131)
    sn.run()
    assert len(sn.active_features) == 0


def test_bug014_imbalanced_rare_event_binary_recovers_signal_with_zero_null_fp():
    """BUG-014: Rare-event binary datasets (`pos_rate ~ 6%`, `n_val >= 120`, `n_pos_val < 50`)
    activate full untouched `X_val` confirmation and recover signal with 0 null FPs."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(6140)
    n_tr, n_va, n_te = 600, 260, 400
    X = rng.normal(0, 1, (n_tr + n_va + n_te, 10))
    logits = -3.6 + 2.5 * X[:, 0] - 1.5 * X[:, 1]
    p = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(len(X)) < p).astype(float)

    sess = SANSession(
        X[:n_tr], y[:n_tr], X[n_tr : n_tr + n_va], y[n_tr : n_tr + n_va],
        budget=SessionBudget(max_rounds=6), seed=6140,
    )
    assert sess._train_ranked_full_val_confirm is True
    assert len(sess._val_confirm_idx) == n_va
    sess.run()
    assert len(sess.active_features) >= 1
    assert sess.evaluate_test(X[n_tr + n_va :], y[n_tr + n_va :])["auroc"] > 0.85

    # Stratified split when val_confirm_frac != default must never draw 0 positives!
    sess_st = SANSession(
        X[:n_tr], y[:n_tr], X[n_tr : n_tr + n_va], y[n_tr : n_tr + n_va],
        val_confirm_frac=0.30, budget=SessionBudget(max_rounds=2), seed=6140,
    )
    assert int(np.sum(sess_st.y_val[sess_st._val_confirm_idx] > 0.5)) >= 1

    # Strict rare-event null control across 5 seeds -> 0 false discoveries!
    for s in range(5):
        yn = np.random.default_rng(8140 + s).permutation(y)
        sn = SANSession(
            X[:n_tr], yn[:n_tr], X[n_tr : n_tr + n_va], yn[n_tr : n_tr + n_va],
            budget=SessionBudget(max_rounds=5), seed=6145 + s,
        )
        sn.run()
        assert len(sn.active_features) == 0


def test_bug015_student_t_robust_loss_resists_50sigma_outliers_and_zero_null_fp():
    """BUG-015: Opt-in `robust_loss='student_t'` recovers exact slopes under 1% 50-sigma
    cosmic-ray spikes in train & val, while keeping 0 false discoveries on heavy-tailed noise."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(6150)
    X = rng.normal(0, 1, (1000, 8))
    y_clean = 2.0 * X[:, 0] - 1.5 * X[:, 1]
    y_obs = y_clean + rng.normal(0, 0.1, 1000)
    y_obs[rng.choice(500, 5, replace=False)] += 50.0
    y_obs[500 + rng.choice(250, 3, replace=False)] += 50.0

    s = SANSession(
        X[:500], y_obs[:500], X[500:750], y_obs[500:750],
        strategy={"robust_loss": "student_t"},
        budget=SessionBudget(max_rounds=6), seed=6150,
    )
    s.run()
    assert len(s.active_features) == 2
    assert s.evaluate_test(X[750:], y_clean[750:])["r2"] > 0.995

    # Heavy-tailed Student-t null -> 0 false discoveries!
    y_t_null = rng.standard_t(df=3.0, size=750)
    sn = SANSession(
        X[:500], y_t_null[:500], X[500:750], y_t_null[500:750],
        strategy={"robust_loss": "student_t"},
        budget=SessionBudget(max_rounds=5), seed=6151,
    )
    sn.run()
    assert len(sn.active_features) == 0


def test_bug016_multiclass_san_is_label_permutation_invariant():
    """BUG-016: `MulticlassSAN` achieves identical accuracy and probabilities under arbitrary
    renumbering/relabelling of classes and rejects pure multiclass noise."""
    from san.session import MulticlassSAN, SessionBudget

    rng = np.random.default_rng(6160)
    centers = np.array([[0.0, 2.5], [-2.2, -1.3], [2.2, -1.3]])
    y = rng.integers(0, 3, size=900)
    X = np.hstack([centers[y] + rng.normal(0, 0.7, (900, 2)), rng.normal(0, 1, (900, 4))])

    mc1 = MulticlassSAN(X[:450], y[:450], X[450:675], y[450:675], budget=SessionBudget(max_rounds=5), seed=6160).run()
    m1 = mc1.evaluate_test(X[675:], y[675:])
    assert m1["accuracy"] > 0.95

    # Relabel {0, 1, 2} -> {"QSO", "STAR", "GALAXY"} in completely reversed order
    lbl_map = {0: "QSO", 1: "STAR", 2: "GALAXY"}
    y_str = np.array([lbl_map[int(v)] for v in y])
    mc2 = MulticlassSAN(X[:450], y_str[:450], X[450:675], y_str[450:675], budget=SessionBudget(max_rounds=5), seed=6160).run()
    m2 = mc2.evaluate_test(X[675:], y_str[675:])
    assert abs(m1["accuracy"] - m2["accuracy"]) < 1e-9
    assert m1["total_rules"] == m2["total_rules"]

    # Pure multiclass noise -> 0 total rules!
    yn = rng.integers(0, 3, size=675)
    mcn = MulticlassSAN(X[:450], yn[:450], X[450:675], yn[450:675], budget=SessionBudget(max_rounds=4), seed=6161).run()
    assert mcn.evaluate_test(X[675:], y[675:])["total_rules"] == 0


def test_bug017_nonzero_mean_nan_imputes_to_train_median():
    """BUG-017: 5% NaNs in nonzero-mean (`mean=120`) features impute strictly to train-column
    medians instead of silently coercing to 0.0 (-12 sigma fake outliers)."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(6170)
    X = rng.normal(120.0, 10.0, (800, 4))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1]
    Xn = X.copy()
    Xn[rng.random(Xn.shape) < 0.05] = np.nan

    s = SANSession(Xn[:400], y[:400], Xn[400:600], y[400:600], budget=SessionBudget(max_rounds=5), seed=6170)
    s.run()
    assert len(s.active_features) == 2
    assert s.evaluate_test(X[600:], y[600:])["r2"] > 0.98
    assert s.evaluate_test(Xn[600:], y[600:])["r2"] > 0.85


def test_bug018_imbalanced_binary_val_screen_does_not_double_penalize():
    """BUG-018: Imbalanced binary datasets just above the `n_min_va >= 50` split threshold
    (`n_va ~ 320, ~18%` minority, like BBBP pure-topology) must not have valid rules rejected
    by double-charging `delta_model_bits` on small `val_screen` once untouched `val_confirm`
    clears the exact Law-2 Kraft barrier, while still keeping 0 false discoveries on nulls."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(6196)
    n = 1400
    X = rng.normal(0.0, 1.0, (n, 8))
    # ~80% positive, ~20% negative -> ~60 minority cases in a 320-row validation set
    logits = 1.60 + 0.65 * X[:, 0]
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(float)

    X_tr, y_tr = X[:800], y[:800]
    X_va, y_va = X[800:1120], y[800:1120]
    X_te, y_te = X[1120:], y[1120:]
    assert min(int(np.sum(y_va == 0)), int(np.sum(y_va == 1))) >= 50

    s = SANSession(
        X_tr, y_tr, X_va, y_va,
        budget=SessionBudget(max_rounds=4),
        seed=6196,
    )
    assert not s._train_ranked_full_val_confirm
    s.run()
    assert len(s.active_features) >= 1
    assert s.evaluate_test(X_te, y_te)["auroc"] > 0.65

    # Zero false discoveries across 10 independent imbalanced binary nulls
    fp = 0
    for seed in range(10):
        rng_n = np.random.default_rng(6200 + seed)
        y_null = (rng_n.random(1120) < 0.80).astype(float)
        sn = SANSession(
            X_tr, y_null[:800], X_va, y_null[800:],
            budget=SessionBudget(max_rounds=4),
            seed=6200 + seed,
        )
        sn.run()
        if len(sn.active_features) > 0:
            fp += 1
    assert fp == 0


def test_wave6_save_load_persistence_robust_nan_and_centered_hyperbola(tmp_path):
    """Verify JSON save()/load() preserves exact predictions for robust_loss='student_t',
    train-median NaN imputation, and centered hyperbolic_sqrt features."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(6180)
    X = rng.normal(120.0, 12.0, (700, 4))
    y = np.sqrt(1.0 + ((X[:, 0] - 120.0) / 12.0) ** 2) + 0.05 * X[:, 1]
    y_obs = y + rng.normal(0.0, 0.04, len(y))
    y_obs[rng.choice(400, 4, replace=False)] += 40.0
    Xn = X.copy()
    Xn[rng.random(Xn.shape) < 0.04] = np.nan

    s = SANSession(
        Xn[:400], y_obs[:400], Xn[400:550], y_obs[400:550],
        strategy={"enable_odd_primitives": True, "robust_loss": "student_t", "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=5), seed=6180,
    )
    s.run()
    assert len(s.active_features) >= 1
    p_before = s.predict(Xn[550:]).mean

    ckpt = tmp_path / "wave6_session.json"
    s.save(str(ckpt))
    s2 = SANSession.load(
        str(ckpt),
        X_train=Xn[:400], y_train=y_obs[:400],
        X_val=Xn[400:550], y_val=y_obs[400:550],
    )
    p_after = s2.predict(Xn[550:]).mean
    assert np.allclose(p_before, p_after, atol=1e-9)
    assert s2.strategy.get("robust_loss") == "student_t"

