"""Unit tests for `san.hasa.topology` (FeaturePatternPrefilter, Betti homology & GeodesicLinearHybrid)."""
import numpy as np

from san.hasa import (
    FeaturePatternPrefilter,
    GeodesicLinearHybrid,
    HolmManifoldPeeler,
    TopologicalPeeler,
    audit_manifold_topology,
    build_fuzzy_simplicial_graph,
)


def _make_linked_rings(n_per: int = 100, noise_dims: int = 60, seed: int = 11):
    rng = np.random.default_rng(seed)
    t1 = rng.uniform(0, 2 * np.pi, n_per)
    t2 = rng.uniform(0, 2 * np.pi, n_per)
    r1 = np.column_stack([2.4 * np.cos(t1), 2.4 * np.sin(t1), rng.normal(0, 0.16, n_per), rng.normal(0, 0.16, n_per)])
    r2 = np.column_stack([2.4 + 2.4 * np.cos(t2), rng.normal(0, 0.16, n_per), 2.4 * np.sin(t2), rng.normal(0, 0.16, n_per)])
    X_sig = np.vstack([r1, r2])
    y = np.array([0] * n_per + [1] * n_per)
    if noise_dims > 0:
        X = np.hstack([X_sig, rng.normal(0, 1.0, (2 * n_per, noise_dims))])
    else:
        X = X_sig
    return X, y


def test_feature_pattern_prefilter_recovers_ring_and_rejects_noise():
    X, _ = _make_linked_rings(n_per=120, noise_dims=80, seed=7)
    # Add two constant zero-variance columns to ensure zero division warnings
    X = np.hstack([X, np.zeros((len(X), 2))])
    pf = FeaturePatternPrefilter(z_thresh=3.5).fit(X)
    rep = pf.report_
    assert rep is not None
    # True ring dims 0..2 have strong ring/coherent structure; >=3 of 4 signal dims recovered
    assert sum(1 for i in range(4) if pf.mask_[i]) >= 3
    # Vast majority of the 80 pure Gaussian noise dims + 2 constant dims rejected
    assert sum(1 for i in range(4, 84) if pf.mask_[i]) <= 8
    assert pf.feature_types_[-1] == "constant" and not pf.mask_[-1]
    assert "ring_curved" in pf.feature_types_[:4] or "bimodal_shard" in pf.feature_types_[:4]


def test_topology_audit_detects_circle_hole_and_splintered_shards():
    rng = np.random.default_rng(19)
    # 1. Pure circle S^1 -> beta_0 == 1, beta_1 == 1, hollow shell!
    th = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    X_circle = np.column_stack([2.0 * np.cos(th), 2.0 * np.sin(th), rng.normal(0, 0.05, 90)])
    rep_c = audit_manifold_topology(X_circle, prefilter=False, quantiles=(0.12, 0.18, 0.25))
    assert rep_c.meso_beta_0 == 1
    assert rep_c.meso_beta_1 >= 1
    assert rep_c.is_hollow_shell is True

    # 2. Three well-separated shards -> beta_0 == 3!
    X_shards = np.vstack([
        rng.normal([0, 0, 0], 0.25, (40, 3)),
        rng.normal([6, 0, 0], 0.25, (40, 3)),
        rng.normal([0, 6, 0], 0.25, (40, 3)),
    ])
    rep_s = audit_manifold_topology(X_shards, prefilter=False, quantiles=(0.12, 0.18, 0.25))
    assert rep_s.meso_beta_0 == 3
    assert "splintered" in rep_s.topological_form


def test_geodesic_linear_hybrid_beats_linear_on_noisy_rings_and_is_safe_on_gaussian():
    # A. Noisy linked rings (64D) -> prefilter + geodesic hybrid crushes pure linear!
    X, y = _make_linked_rings(n_per=120, noise_dims=60, seed=21)
    rng = np.random.default_rng(21)
    perm = rng.permutation(len(y))
    tr, te = perm[:180], perm[180:]

    lin_only = GeodesicLinearHybrid(alpha=0.0, use_prefilter=False).fit(X[tr], y[tr])
    hyb = GeodesicLinearHybrid(alpha=None, use_prefilter=True, z_thresh=3.4).fit(X[tr], y[tr])
    acc_lin = float(np.mean(lin_only.predict(X[te]) == y[te]))
    acc_hyb = float(np.mean(hyb.predict(X[te]) == y[te]))
    assert hyb.alpha_ >= 0.45
    assert acc_hyb >= acc_lin + 0.20, f"Expected hybrid ({acc_hyb:.3f}) >> linear ({acc_lin:.3f})"

    # B. Pure convex Gaussian ball (10D) -> hybrid stays safe (matches linear accuracy within margin)
    Xg = np.vstack([rng.normal(0, 1.0, (120, 10)), rng.normal(0, 1.0, (120, 10)) + np.array([1.2, 0.8, 0, 0, 0, 0, 0, 0, 0, 0])])
    yg = np.array([0] * 120 + [1] * 120)
    pg = rng.permutation(len(yg))
    gtr, gte = pg[:180], pg[180:]
    lin_g = GeodesicLinearHybrid(alpha=0.0, use_prefilter=False).fit(Xg[gtr], yg[gtr])
    hyb_g = GeodesicLinearHybrid(alpha=None, use_prefilter=False).fit(Xg[gtr], yg[gtr])
    assert float(np.mean(hyb_g.predict(Xg[gte]) == yg[gte])) >= float(np.mean(lin_g.predict(Xg[gte]) == yg[gte])) - 0.05


def test_holm_manifold_peeler_fwer_on_high_dim_noise_and_separates_two_buried_manifolds():
    rng = np.random.default_rng(42)
    # 1. Pure high-dimensional Gaussian noise (D=600, N=250): Holm FWER stops noise grabbing (vs fixed z-threshold!)
    Xn = rng.normal(0.0, 1.0, (250, 600))
    hp_null = HolmManifoldPeeler(alpha=0.05, audit_each_topology=False).fit(Xn)
    assert hp_null.report_ is not None
    assert hp_null.report_.n_kept <= 6, f"Holm grabbed too much pure noise: {hp_null.report_.n_kept}/600"

    # 2. Two independent buried manifolds (2D Ring [0,1] + 2D Bimodal Shard [2,3]) inside 250D noise (254D total!)
    N = 240
    th = rng.uniform(0, 2 * np.pi, N)
    cl = rng.integers(0, 2, N)
    X_two = np.hstack([
        np.column_stack([2.2 * np.cos(th) + rng.normal(0, 0.08, N), 2.2 * np.sin(th) + rng.normal(0, 0.08, N)]),
        np.column_stack([np.where(cl == 0, -2.5, 2.5) + rng.normal(0, 0.3, N), np.where(cl == 0, -2.2, 2.2) + rng.normal(0, 0.3, N)]),
        rng.normal(0, 1.0, (N, 250)),
    ])
    hp = HolmManifoldPeeler(alpha=0.05, audit_each_topology=True).fit(X_two)
    rep = hp.report_
    assert rep is not None
    assert rep.n_manifolds >= 2
    assert set(rep.manifolds[0].dims) == {0, 1} or set(rep.manifolds[1].dims) == {0, 1}
    assert set(rep.manifolds[0].dims) == {2, 3} or set(rep.manifolds[1].dims) == {2, 3}
    # Verify exact topology detected on the ring manifold (beta_1 >= 1) and zero noise flooding
    ring_m = next(m for m in rep.manifolds if set(m.dims) == {0, 1})
    assert ring_m.beta_1 >= 1
    assert sum(1 for i in rep.kept_indices if i >= 4) <= 4


def test_topological_peeler_bh_fdr_gigo_and_umap_fuzzy_simplicial_equalization():
    rng = np.random.default_rng(77)
    # 1. UMAP fuzzy simplicial t-conorm: symmetric, unit-closed, equalizes 5x density contrast!
    th1 = rng.uniform(0, 2 * np.pi, 60)
    th2 = rng.uniform(0, 2 * np.pi, 60)
    X_vd = np.vstack([
        np.column_stack([1.0 * np.cos(th1), 1.0 * np.sin(th1)]),
        np.column_stack([5.5 * np.cos(th2), 5.5 * np.sin(th2)]),
    ])
    P_f, W_f = build_fuzzy_simplicial_graph(X_vd, k_neighbors=8)
    assert np.allclose(P_f, P_f.T)
    assert float(P_f.min()) >= 0.0 and float(P_f.max()) <= 1.0
    assert float(np.diag(W_f).max()) == 0.0
    ratio = float(np.mean(P_f[:60].sum(axis=1)) / max(np.mean(P_f[60:].sum(axis=1)), 1e-6))
    assert 0.85 <= ratio <= 1.15, f"Expected density-equalized fuzzy degrees near 1.0, got {ratio:.3f}"

    # 2. TopologicalPeeler (BH-FDR q=0.05) preserves GIGO under pure high-dim Gaussian noise!
    Xn = rng.normal(0.0, 1.0, (220, 400))
    tp = TopologicalPeeler(alpha=0.05, audit_each_topology=False, gate="bh_fdr").fit(Xn)
    assert tp.report_ is not None and tp.report_.n_kept <= 6


