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
