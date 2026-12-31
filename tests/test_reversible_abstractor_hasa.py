"""Tests for `san.hasa.reversible_abstractor` (`KantorovichNovozhilovAbstractor`)."""
from __future__ import annotations

import subprocess
import sys
import numpy as np

from san.hasa import KantorovichNovozhilovAbstractor


def _make_ctx(n: int, d: int, weights: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, d))
    z = np.zeros(n, dtype=np.float64)
    for j, w in weights.items():
        z += w * X[:, j]
    z += rng.normal(0.0, 0.45, size=n)
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -18.0, 18.0)))
    return X, (rng.random(n) < p).astype(np.float64)


def test_reversible_abstractor_is_strictly_zero_torch_and_zero_scipy() -> None:
    code = (
        "import sys, san, san.hasa; from san.hasa import KantorovichNovozhilovAbstractor; "
        "assert 'torch' not in sys.modules; assert 'scipy' not in sys.modules; "
        "print('ZERO_HEAVY_DEPS_REVERSIBLE_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "ZERO_HEAVY_DEPS_REVERSIBLE_OK" in out


def test_reversible_abstractor_splits_trap_and_revises_under_drift() -> None:
    d = 10
    tr = {
        "C1": _make_ctx(45, d, {0: +2.1, 1: +1.6}, 101),
        "C2": _make_ctx(45, d, {0: +2.1, 1: +1.6}, 102),
        "C3_Trap": _make_ctx(55, d, {0: -2.2, 3: +1.9}, 103),
    }
    rsa = KantorovichNovozhilovAbstractor(max_capacity=3, alpha_fwer=0.05, novozhilov_split_bits=2.0, seed=42)
    rep = rsa.fit(tr)
    # Trap context must be split into its own singleton cluster!
    assert any(cl == ["C3_Trap"] for cl in rep.clusters.values())
    assert rep.n_reversible_splits >= 1

    # Now drift C2 to opposite law and verify reversible revision!
    X_drift, y_drift = _make_ctx(70, d, {0: -2.2, 4: +2.1}, 202)
    revised, stale_nll, rev_nll = rsa.revise_on_new_batch("C2", X_drift, y_drift)
    assert revised is True
    assert rev_nll < stale_nll
    assert rsa.contexts_["C2"].revision_count == 1


def test_reversible_abstractor_recovers_uncertain_direction_and_zero_null_fps() -> None:
    d = 10
    X_tr, y_tr = _make_ctx(90, d, {0: +2.2, 2: -2.3}, 303)
    rsa = KantorovichNovozhilovAbstractor(max_capacity=3, alpha_fwer=0.05, seed=42)
    rep = rsa.fit({"BothSigns": (X_tr, y_tr)})
    assert 0 in rep.per_context_active_features["BothSigns"]
    assert 2 in rep.per_context_active_features["BothSigns"]

    # Pure null control -> 0 spurious features!
    null_data = {f"N{i}": _make_ctx(60, d, {}, 500 + i) for i in range(3)}
    rsa_n = KantorovichNovozhilovAbstractor(max_capacity=3, alpha_fwer=0.05, seed=42)
    rep_n = rsa_n.fit(null_data)
    assert sum(len(v) for v in rep_n.per_context_active_features.values()) == 0


def test_manifold_preserving_isometry_and_rank1_collapse():
    import numpy as np
    from san.hasa import (
        ManifoldShapeAudit,
        audit_trajectory_manifold,
        project_manifold_preserving,
    )
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 2.0 * np.pi, 16)
    Z_host = np.column_stack([
        np.sin(t), np.cos(t), np.sin(2 * t), np.cos(1.5 * t),
        rng.normal(0, 0.6, 16), rng.normal(0, 0.5, 16), np.linspace(-1, 1, 16), np.sin(3 * t) * 0.5,
    ])
    mu_t = np.array([1.5, -0.8, 0.5, 0.2, 0.0, 0.0, 0.8, 0.3])
    u = np.array([1.0, -0.5, 0.3, 0.0, 0.0, 0.0, 0.4, 0.0])
    a_host = audit_trajectory_manifold(Z_host, ref_mu=np.zeros(8), ref_sd=np.ones(8))
    Z_naive = 0.05 * Z_host + 0.95 * mu_t[None, :]
    a_naive = audit_trajectory_manifold(Z_naive, Z_ref=Z_host, ref_mu=np.zeros(8), ref_sd=np.ones(8))
    Z_pres = project_manifold_preserving(Z_host, u, mu_t, strength=1.0)
    a_pres = audit_trajectory_manifold(Z_pres, Z_ref=Z_host, ref_mu=np.zeros(8), ref_sd=np.ones(8))
    assert isinstance(a_pres, ManifoldShapeAudit)
    assert a_naive.collapsed and a_naive.shadow_price_collapse > 0.0
    assert not a_pres.collapsed and a_pres.shadow_price_collapse == 0.0
    assert abs(a_pres.d_eff - a_host.d_eff) < 1e-6
    assert abs(a_pres.top3_geom_vol - a_host.top3_geom_vol) < 1e-6
    assert abs(a_pres.shape_curvature - a_host.shape_curvature) < 1e-6
    assert a_pres.shape_fidelity > 0.9999


def test_pareto_compression_and_orthogonal_visionary_escape():
    import numpy as np
    from san.hasa import audit_trajectory_manifold, project_manifold_preserving
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 2.0 * np.pi, 16)
    Z_host = np.column_stack([
        np.sin(t), np.cos(t), np.sin(2 * t), np.cos(1.5 * t),
        rng.normal(0, 0.6, 16), rng.normal(0, 0.5, 16), np.linspace(-1, 1, 16), np.sin(3 * t) * 0.5,
    ])
    mu_t = np.array([1.5, -0.8, 0.5, 0.2, 0.0, 0.0, 0.8, 0.3])
    u = np.array([1.0, -0.5, 0.3, 0.0, 0.0, 0.0, 0.4, 0.0])
    v_vis = np.array([0.4, 0.9, -0.6, 0.8, 0.2, -0.5, 0.1, 0.7])
    Z_par = project_manifold_preserving(Z_host, u, mu_t, strength=1.0, compress_along_u=0.22)
    Z_esc = project_manifold_preserving(Z_host, u, mu_t, strength=1.0, compress_along_u=0.22, visionary_dir=v_vis, visionary_radius=1.8)
    u_hat = u / np.linalg.norm(u)
    assert abs(float(np.mean(Z_esc @ u_hat)) - float(np.mean(Z_par @ u_hat))) < 1e-9
    assert float(np.linalg.norm(np.mean(Z_esc, axis=0) - np.mean(Z_par, axis=0))) > 1.4
    assert not audit_trajectory_manifold(Z_esc, ref_mu=np.zeros(8), ref_sd=np.ones(8)).collapsed


def test_riemannian_sigma_inv_reduces_mahalanobis_stress():
    import numpy as np
    from san.hasa import project_manifold_preserving
    rng = np.random.default_rng(11)
    A = rng.normal(0, 1, (8, 8))
    cov = A @ A.T + 0.3 * np.eye(8)
    cov_inv = np.linalg.inv(cov)
    u = np.array([1.0, -0.5, 0.3, 0.0, 0.2, 0.0, 0.4, -0.1])
    u = u / np.linalg.norm(u)
    v = np.array([0.2, 0.8, -0.6, 0.7, 0.1, -0.5, 0.2, 0.6])
    Z0 = rng.normal(0, 0.5, (16, 8))
    Z_euc = project_manifold_preserving(Z0, u, u * 1.2, strength=1.0, visionary_dir=v, visionary_radius=1.0)
    Z_riem = project_manifold_preserving(Z0, u, u * 1.2, strength=1.0, visionary_dir=v, visionary_radius=1.0, manifold_cov=cov)
    d_euc = np.mean(Z_euc, axis=0) - np.mean(Z0, axis=0)
    d_riem = np.mean(Z_riem, axis=0) - np.mean(Z0, axis=0)
    assert abs(float(np.dot(u, d_euc)) - float(np.dot(u, d_riem))) < 1e-9
    p_euc = d_euc - np.dot(u, d_euc) * u
    p_riem = d_riem - np.dot(u, d_riem) * u
    assert float(p_riem @ cov_inv @ p_riem) < float(p_euc @ cov_inv @ p_euc)


def test_bug004_revise_on_new_batch_handles_unseen_ood_context():
    """Regression test for BUG-004: unseen context_id passed to revise_on_new_batch routes to the
    best-fitting existing cluster and reversibly splits if the new OOD law differs."""
    rng = np.random.default_rng(404)
    X_a = rng.normal(size=(160, 5))
    y_a = (2.0 * X_a[:, 0] + rng.normal(0, 0.4, 160) > 0).astype(float)
    X_ood = rng.normal(size=(160, 5))
    # OOD context flips law onto feature 2 -> should register AND trigger split/revision cleanly!
    y_ood = (2.2 * X_ood[:, 2] + rng.normal(0, 0.4, 160) > 0).astype(float)

    kn = KantorovichNovozhilovAbstractor(max_capacity=3, alpha_fwer=0.05, seed=404)
    kn.fit({"train_ctx": (X_a, y_a)})
    revised, stale_nll, rev_nll = kn.revise_on_new_batch("unseen_ood_ctx", X_ood[:100], y_ood[:100])
    assert "unseen_ood_ctx" in kn.contexts_
    assert revised is True and rev_nll < stale_nll
    p_ood = kn.predict_proba("unseen_ood_ctx", X_ood[100:])
    assert float(np.mean((p_ood >= 0.5) == (y_ood[100:] >= 0.5))) > 0.85

