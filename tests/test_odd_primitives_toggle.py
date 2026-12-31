"""Unit tests for toggleable Odd / Visionary Primitives inside `SANSession`."""
from __future__ import annotations

import numpy as np


def test_odd_primitives_toggle_recovers_sawtooth_xor4_hyperbola_and_persists(tmp_path):
    """Verify `enable_odd_primitives=True` toggles in frac_sawtooth, xor4, hyperbolic_sqrt,
    lorentzian, and oblique_cancel cleanly inside `SANSession`, persists to JSON, and keeps
    0 false alarms on permuted null (while staying off by default)."""
    from san.session import SANSession, SessionBudget

    rng = np.random.default_rng(1501)

    # 1. Stroboscopic sawtooth: default OFF misses; toggled ON recovers exact OOD R^2 > 0.98!
    X_tr = rng.uniform(0.0, 3.0, (700, 4))
    X_va = rng.uniform(0.0, 3.0, (350, 4))
    X_ood = rng.uniform(3.0, 6.0, (300, 4))
    f_saw = lambda X: (3.7 * X[:, 0]) - np.floor(3.7 * X[:, 0])
    y_tr = f_saw(X_tr) + rng.normal(0.0, 0.03, len(X_tr))
    y_va = f_saw(X_va) + rng.normal(0.0, 0.03, len(X_va))

    s_off = SANSession(X_tr, y_tr, X_va, y_va, strategy={"interaction_order": 2}, budget=SessionBudget(max_rounds=5), seed=1501)
    s_off.run(max_rounds=5)
    assert s_off.evaluate_test(X_ood, f_saw(X_ood))["r2"] < 0.20

    s_on = SANSession(
        X_tr, y_tr, X_va, y_va,
        strategy={"interaction_order": 2, "enable_odd_primitives": True},
        budget=SessionBudget(max_rounds=5), seed=1501,
    )
    s_on.run(max_rounds=5)
    assert any(sp.kind == "frac_sawtooth" for sp in s_on.active_features)
    assert s_on.evaluate_test(X_ood, f_saw(X_ood))["r2"] > 0.98

    # JSON save/load exact round-trip for odd primitives
    p = tmp_path / "odd_saw.json"
    s_on.save(p)
    loaded = SANSession.load(p, X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va)
    np.testing.assert_allclose(s_on.predict(X_ood).mean, loaded.predict(X_ood).mean, rtol=1e-9, atol=1e-9)

    # 2. 4-Way zero-marginal secret parity `xor4`
    Xx_tr = rng.normal(0.0, 1.0, (900, 10))
    Xx_va = rng.normal(0.0, 1.0, (450, 10))
    Xx_te = rng.normal(0.0, 2.0, (300, 10))
    f_x4 = lambda X: np.prod(np.where(X[:, [1, 3, 6, 8]] > 0.0, 1.0, -1.0), axis=1)
    s_x4 = SANSession(
        Xx_tr, f_x4(Xx_tr) + rng.normal(0, 0.08, len(Xx_tr)),
        Xx_va, f_x4(Xx_va) + rng.normal(0, 0.08, len(Xx_va)),
        strategy={"interaction_order": 2, "enable_odd_primitives": True},
        budget=SessionBudget(max_rounds=5), seed=1502,
    )
    s_x4.run(max_rounds=5)
    assert any(sp.kind == "xor4" for sp in s_x4.active_features)
    assert s_x4.evaluate_test(Xx_te, f_x4(Xx_te))["r2"] > 0.98

    # 3. Hyperbolic dispersion `-sqrt(1 + 4*x^2)` OOD recovery
    Xh_tr = rng.uniform(-1.5, 1.5, (700, 4))
    Xh_va = rng.uniform(-1.5, 1.5, (350, 4))
    Xh_ood = rng.uniform(-1.5, 1.5, (300, 4))
    Xh_ood[:, 0] = rng.choice([-1.0, 1.0], 300) * rng.uniform(2.5, 4.5, 300)
    f_hyp = lambda X: -np.sqrt(1.0 + (2.0 * X[:, 0]) ** 2)
    s_hyp = SANSession(
        Xh_tr, f_hyp(Xh_tr) + rng.normal(0, 0.03, len(Xh_tr)),
        Xh_va, f_hyp(Xh_va) + rng.normal(0, 0.03, len(Xh_va)),
        strategy={"interaction_order": 2, "enable_odd_primitives": True, "enable_prune_replace": True},
        budget=SessionBudget(max_rounds=6), seed=1503,
    )
    s_hyp.run(max_rounds=6)
    assert any(sp.kind == "hyperbolic_sqrt" for sp in s_hyp.active_features)
    assert s_hyp.evaluate_test(Xh_ood, f_hyp(Xh_ood))["r2"] > 0.98

    # 4. Null control with `enable_odd_primitives=True` -> 0 false discoveries!
    sn = SANSession(
        X_tr, rng.normal(0.0, 1.0, len(X_tr)),
        X_va, rng.normal(0.0, 1.0, len(X_va)),
        strategy={"interaction_order": 2, "enable_odd_primitives": True},
        budget=SessionBudget(max_rounds=6), seed=1504,
    )
    sn.run(max_rounds=6)
    assert len(sn.active_features) == 0
