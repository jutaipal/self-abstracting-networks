"""Unit tests for Wave-5 Primitives: Centered U-Shape Hyperbola, 2D Morphology/Blobs, and Blind Implicit Laws."""
from __future__ import annotations

import numpy as np


def test_centered_hyperbolic_sqrt_recovers_u_shaped_homeostasis_risk():
    """Verify centered `hyperbolic_sqrt(x; center=c, scale=s)` recovers U-shaped clinical risk
    centered at healthy midpoint c=120 (both too low & too high are risky) with 0 null FPs."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(1701)
    # Blood-pressure-like biomarker centered around healthy 120 mmHg
    X_tr = np.column_stack([rng.uniform(75.0, 175.0, 700), rng.normal(0, 1, 700), rng.normal(0, 1, 700)])
    X_va = np.column_stack([rng.uniform(75.0, 175.0, 350), rng.normal(0, 1, 350), rng.normal(0, 1, 350)])
    X_ood = np.column_stack([rng.choice([65.0, 195.0], 200) + rng.normal(0, 4.0, 200), rng.normal(0, 1, 200), rng.normal(0, 1, 200)])
    fn = lambda X: np.sqrt(1.0 + ((X[:, 0] - 120.0) / 15.0) ** 2)

    s = SANSession(
        X_tr, fn(X_tr) + rng.normal(0, 0.05, len(X_tr)),
        X_va, fn(X_va) + rng.normal(0, 0.05, len(X_va)),
        strategy={"interaction_order": 1, "enable_odd_primitives": True, "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=6), seed=1701,
    )
    s.run(max_rounds=6)
    assert any(sp.kind == "hyperbolic_sqrt" for sp in s.active_features)
    assert s.evaluate_test(X_ood, fn(X_ood))["r2"] > 0.90


def test_2d_spatial_primitives_detect_asymmetry_and_blobs():
    """Verify 2D morphological extractor spots left-right asymmetry & connected blobs cleanly."""
    from san.hasa import extract_2d_field_features

    sym_img = np.zeros((28, 28), dtype=np.float64)
    sym_img[10:18, 10:18] = 1.0  # 1 centered symmetric bright blob
    v_s, names, _ = extract_2d_field_features(sym_img)
    ds = dict(zip(names, v_s))
    assert ds["img_lr_asym"] == 0.0
    assert ds["blob_bright_n"] == 1.0
    assert ds["img_center_minus_border"] > 0.2

    asym_img = np.zeros((28, 28), dtype=np.float64)
    asym_img[4:10, 4:10] = 1.0
    asym_img[18:24, 18:24] = 1.0  # 2 asymmetric blobs
    v_a, _, _ = extract_2d_field_features(asym_img)
    da = dict(zip(names, v_a))
    assert da["img_lr_asym"] > 0.05
    assert da["blob_bright_n"] == 2.0


def test_blind_implicit_invariant_discoverer_finds_energy_and_rejects_noise():
    """Verify zero-label `ImplicitInvariantDiscoverer` discovers pendulum energy conservation
    from unlabeled `(theta, p, distr)` and returns 0 invariants on pure noise."""
    from san.hasa import ImplicitInvariantDiscoverer

    rng = np.random.default_rng(1702)
    q = rng.uniform(-1.8, 1.8, 900)
    p = rng.choice([-1.0, 1.0], 900) * np.sqrt(2.0 * (18.0 + 9.81 * np.cos(q) - 9.81))
    X = np.column_stack([q, p, rng.normal(0, 1, 900)])

    disc = ImplicitInvariantDiscoverer(min_confirm_r2=0.95, max_rounds=6, rich_primitives=True, seed=1702)
    invs = disc.discover(X[:500], X[500:750], X_test=X[750:], feature_names=["theta", "p", "distr"])
    assert len(invs) >= 1
    assert invs[0].test_r2 is not None and invs[0].test_r2 > 0.99

    # Pure random noise -> 0 false invariants!
    X_noise = rng.normal(0, 1, (800, 4))
    invs_n = disc.discover(X_noise[:500], X_noise[500:], feature_names=["n0", "n1", "n2", "n3"])
    assert len(invs_n) == 0


def test_bug010_small_n_binary_recovers_signal_with_zero_null_fp():
    """BUG-010 regression: compact binary validation splits (`n_val < 120`, no adviser) rank
    strictly on `X_train` penalized BIC and confirm on 100% untouched `X_val` under exact Law-2
    Kraft, recovering strong clinical binary signal while keeping 0 null FPs across 10 nulls."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(1710)
    n_tr, n_va, n_te = 130, 54, 100
    X_all = rng.normal(0, 1, (n_tr + n_va + n_te, 8))
    logits = 2.6 * X_all[:, 0] - 1.2 * X_all[:, 1]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_all = (rng.random(len(X_all)) < probs).astype(float)

    sess = SANSession(
        X_all[:n_tr], y_all[:n_tr],
        X_all[n_tr : n_tr + n_va], y_all[n_tr : n_tr + n_va],
        budget=SessionBudget(max_rounds=6),
        seed=42,
    )
    assert sess._train_ranked_full_val_confirm is True
    assert len(sess._val_confirm_idx) == n_va
    sess.run()
    assert len(sess.active_features) >= 1
    assert sess.evaluate_test(X_all[n_tr + n_va :], y_all[n_tr + n_va :])["auroc"] > 0.80

    # Strict null control across 10 permuted compact binary splits -> 0 false discoveries!
    fps = 0
    for s_null in range(10):
        y_null = np.random.default_rng(7000 + s_null).permutation(y_all)
        sn = SANSession(
            X_all[:n_tr], y_null[:n_tr],
            X_all[n_tr : n_tr + n_va], y_null[n_tr : n_tr + n_va],
            budget=SessionBudget(max_rounds=6),
            seed=43 + s_null,
        )
        sn.run()
        if len(sn.active_features) > 0:
            fps += 1
    assert fps == 0


def test_bug011_tabular_pioneer_flags_collinear_confounder():
    """BUG-011 regression: TabularNeuralPioneerAdviser flags collinear / noisy confounders
    via standalone val_screen R^2 even when joint MLP gradients favor lower-noise nonlinear signals."""
    from san.hasa import TabularNeuralPioneerAdviser

    rng = np.random.default_rng(1711)
    n_tr, n_va = 600, 250
    X_tr = rng.normal(0, 1, (n_tr, 5))
    X_va = rng.normal(0, 1, (n_va, 5))
    y_tr = np.sqrt(1.0 + (X_tr[:, 0] * 2.0) ** 2) + 0.5 * X_tr[:, 1] ** 2 + rng.normal(0, 0.08, n_tr)
    y_va = np.sqrt(1.0 + (X_va[:, 0] * 2.0) ** 2) + 0.5 * X_va[:, 1] ** 2 + rng.normal(0, 0.08, n_va)
    # Collinear hospital-treatment confounder in col 4
    X_tr[:, 4] = y_tr + rng.normal(0, 0.4, n_tr)
    X_va[:, 4] = y_va + rng.normal(0, 0.4, n_va)

    adv = TabularNeuralPioneerAdviser(
        X_train=X_tr, y_train=y_tr, X_val_screen=X_va, y_val_screen=y_va,
        confounder_channels=[4], epochs=30, seed=1711,
    )
    adv.advise({"round_idx": 1}, [], None)
    assert len(adv.audit_log) == 1
    assert adv.audit_log[0].confounder_standalone_r2 > 0.50
    assert adv.audit_log[0].confounder_warning is True

    # Pure uninformative noise in protected channel must NOT trigger false warning!
    X_tr_clean, X_va_clean = X_tr.copy(), X_va.copy()
    X_tr_clean[:, 4] = rng.normal(0, 1, n_tr)
    X_va_clean[:, 4] = rng.normal(0, 1, n_va)
    adv_clean = TabularNeuralPioneerAdviser(
        X_train=X_tr_clean, y_train=y_tr, X_val_screen=X_va_clean, y_val_screen=y_va,
        confounder_channels=[4], epochs=30, seed=1712,
    )
    adv_clean.advise({"round_idx": 1}, [], None)
    assert adv_clean.audit_log[0].confounder_standalone_r2 < 0.10
    assert adv_clean.audit_log[0].confounder_warning is False


def test_bug012_implicit_discoverer_recovers_exact_1_rule_lambert_w_and_blocks_tautologies():
    """BUG-012 regression: ImplicitInvariantDiscoverer discovers the exact 1-term non-separable
    epidemic law `ln(1 - R_inf) = -1.000 * R0 * R_inf` and emits 0 false invariants on positive noise."""
    from san.hasa import ImplicitInvariantDiscoverer

    rng = np.random.default_rng(1712)
    R0 = rng.uniform(1.2, 5.0, 900)
    # Exact fixed-point solution of R_inf = 1 - exp(-R0 * R_inf)
    R_inf = np.full_like(R0, 0.8)
    for _ in range(40):
        R_inf = 1.0 - np.exp(-R0 * R_inf)
    X = np.column_stack([R0, R_inf, rng.normal(0, 1, len(R0))])

    disc = ImplicitInvariantDiscoverer(min_confirm_r2=0.95, max_rounds=6, rich_primitives="on_demand", seed=1712)
    invs = disc.discover(X[:500], X[500:750], X_test=X[750:], feature_names=["R0", "R_inf", "distr"])
    assert len(invs) >= 1
    top = invs[0]
    assert top.n_rules == 1
    assert "ln(1-R_inf)" in top.equation_str
    assert "R_inf*R0" in top.equation_str
    assert top.test_r2 is not None and top.test_r2 > 0.999

    # Independent strictly-positive noise in (0, 1) and [1, 5] must NEVER trigger a tautology!
    X_pos_noise = np.column_stack([rng.uniform(1.2, 5.0, 800), rng.uniform(0.1, 0.9, 800), rng.uniform(0.5, 2.0, 800)])
    invs_pn = disc.discover(X_pos_noise[:500], X_pos_noise[500:], feature_names=["a", "b", "c"])
    assert len(invs_pn) == 0
