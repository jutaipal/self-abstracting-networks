"""Unit tests for High-Dimensional Intrinsic Dimensionality & Jacobian-Rank Algebraic Codimension."""
from __future__ import annotations

import math
import numpy as np


def _embed_orthonormal(X_low: np.ndarray, D: int, rng: np.random.Generator) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, (D, X_low.shape[1])))
    return X_low @ Q.T


def test_intrinsic_dimension_smooth_high_d_manifolds_up_to_15d_in_r80():
    """Verify TwoNN recovers intrinsic dimension of curved manifolds embedded in R^20..R^80."""
    from san.hasa import IntrinsicDimensionDiscoverer

    rng = np.random.default_rng(8101)
    disc = IntrinsicDimensionDiscoverer(max_points=1800, seed=8101)

    # 1D twisted curve in R^20
    t = rng.uniform(0, 2 * np.pi, 1400)
    X1 = _embed_orthonormal(np.column_stack([np.cos(t), np.sin(t), 0.3 * np.cos(3 * t), 0.3 * np.sin(3 * t)]), 20, rng)
    r1 = disc.discover(X1)
    assert abs(r1.twonn_dim - 1.0) < 0.12

    # 3-Sphere S^3 in R^30
    Z4 = rng.normal(0, 1, (1800, 4))
    Z4 /= np.linalg.norm(Z4, axis=1, keepdims=True)
    r3 = disc.discover(_embed_orthonormal(Z4, 30, rng))
    assert abs(r3.twonn_dim - 3.0) < 0.25

    # Flat 9D subspace in R^50 (exact zero-curvature high-D check!)
    r9_flat = disc.discover(_embed_orthonormal(rng.normal(0, 1, (1800, 9)), 50, rng))
    assert abs(r9_flat.twonn_dim - 9.0) < 0.75

    # Curved 9-Sphere S^9 in R^50 (slight negative Ricci curvature bias at N=1800 is expected)
    Z10 = rng.normal(0, 1, (1800, 10))
    Z10 /= np.linalg.norm(Z10, axis=1, keepdims=True)
    r9 = disc.discover(_embed_orthonormal(Z10, 50, rng))
    assert 7.5 < r9.twonn_dim < 9.6

    # Flat 15D subspace in R^80 (only ~1.65 pts/axis at N=1800!)
    r15 = disc.discover(_embed_orthonormal(rng.normal(0, 1, (1800, 15)), 80, rng))
    assert 12.2 < r15.twonn_dim < 16.2


def test_intrinsic_dimension_fractals_sierpinski_and_lorenz_in_r15():
    """Verify non-integer fractal dimensions (Sierpinski 1.585 & Lorenz ~2.06) in R^15."""
    from san.hasa import IntrinsicDimensionDiscoverer

    rng = np.random.default_rng(8102)
    disc = IntrinsicDimensionDiscoverer(max_points=1800, seed=8102)

    # Sierpinski gasket (true Hausdorff dimension = log2(3) = 1.585)
    verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]])
    pts = np.zeros((1800, 2))
    p = np.array([0.2, 0.2])
    for i in range(1850):
        p = 0.5 * (p + verts[rng.integers(0, 3)])
        if i >= 50:
            pts[i - 50] = p
    rs = disc.discover(_embed_orthonormal(pts, 15, rng))
    assert abs(rs.twonn_dim - math.log2(3.0)) < 0.15

    # Lorenz chaotic attractor (RK4 trajectory, true fractal dimension ~2.06)
    def _lorenz_rhs(s):
        return np.array([10.0 * (s[1] - s[0]), s[0] * (28.0 - s[2]) - s[1], s[0] * s[1] - (8.0 / 3.0) * s[2]])

    st = np.array([1.0, 1.0, 1.0])
    dt = 0.01
    traj = []
    for step in range(9000):
        k1 = _lorenz_rhs(st)
        k2 = _lorenz_rhs(st + 0.5 * dt * k1)
        k3 = _lorenz_rhs(st + 0.5 * dt * k2)
        k4 = _lorenz_rhs(st + dt * k3)
        st = st + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if step >= 1000 and step % 4 == 0:
            traj.append(st.copy())
    X_lor = _embed_orthonormal(np.asarray(traj[:1800]), 15, rng)
    rl = disc.discover(X_lor)
    assert 1.80 < rl.twonn_dim < 2.25


def test_kaluza_klein_rolled_up_extra_dimension_scale_crossover():
    """Verify SAN's multi-scale log-log hinge detects a compactified 2D cylinder in R^15
    looking 2D at small scales (r < 0.4) and 1D at large scales (r > 1.0)."""
    from san.hasa import IntrinsicDimensionDiscoverer

    rng = np.random.default_rng(8103)
    z = rng.uniform(-10.0, 10.0, 2000)
    th = rng.uniform(0.0, 2 * np.pi, 2000)
    X_kk = _embed_orthonormal(np.column_stack([z, 0.4 * np.cos(th), 0.4 * np.sin(th)]), 15, rng)

    rep = IntrinsicDimensionDiscoverer(max_points=1800, seed=8103).discover(X_kk)
    assert rep.has_scale_crossover is True
    assert rep.multiscale_d_small > 1.65
    assert rep.multiscale_d_large < 1.20
    assert rep.crossover_radius is not None and 0.15 < rep.crossover_radius < 1.20


def test_jacobian_rank_algebraic_codimension_deduplicates_sphere_and_finds_plane_and_null():
    """Verify Jacobian-rank deduplication in `ImplicitInvariantDiscoverer`:
      - S^3 in R^4 -> 1 independent constraint (not 4 redundant copies!) -> algebraic_dim = 3
      - 2D plane in R^5 -> 3 independent constraints -> algebraic_dim = 2
      - Full isotropic Gaussian noise in R^5 -> 0 constraints -> algebraic_dim = 5
    """
    from san.hasa import ImplicitInvariantDiscoverer

    rng = np.random.default_rng(8104)
    disc = ImplicitInvariantDiscoverer(min_confirm_r2=0.95, max_rounds=6, rich_primitives=False, seed=8104)

    # 1. 3-Sphere S^3 in R^4 (true codim = 1, dim = 3)
    Z4 = rng.normal(0, 1, (1200, 4))
    Z4 /= np.linalg.norm(Z4, axis=1, keepdims=True)
    res_s3 = disc.estimate_algebraic_dimension(Z4[:800], Z4[800:])
    assert res_s3["n_independent_invariants"] == 1
    assert res_s3["algebraic_dim"] == 3

    # 2. Tilted 2D plane in R^5 (true codim = 3, dim = 2)
    U = rng.normal(0, 1, (900, 2))
    A = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, -1.2], [-0.5, 0.9], [1.1, 0.4]])
    X_pl = U @ A.T + rng.normal(0, 0.005, (900, 5))
    res_pl = disc.estimate_algebraic_dimension(X_pl[:600], X_pl[600:])
    assert res_pl["n_independent_invariants"] == 3
    assert res_pl["algebraic_dim"] == 2

    # 3. Full 5D isotropic Gaussian noise -> 0 constraints, dim = 5!
    X_n = rng.normal(0, 1, (900, 5))
    res_n = disc.estimate_algebraic_dimension(X_n[:600], X_n[600:])
    assert res_n["n_independent_invariants"] == 0
    assert res_n["algebraic_dim"] == 5


def test_astra_disjoint_chords_high_d_32_in_r1024_and_hadamard_nested_mixture():
    """Verify Astra-benchmarked fast fallbacks inside IntrinsicDimensionDiscoverer:
      1. High-D d=32 in R^1024 (only 256 pts): TwoNN underestimates, local_chord_dim & recommended_dim nail ~32!
      2. Nested subspace mixture (d=2, 8, 32 sharing origin in R^256): Hadamard check detects mixture & cuts,
         while a covariance-matched single Gaussian control triggers ZERO false mixture detections!
    """
    from san.hasa import IntrinsicDimensionDiscoverer

    rng = np.random.default_rng(8105)
    disc = IntrinsicDimensionDiscoverer(max_points=1200, seed=8105)

    # 1. High-D d=32 in R^1024 with small N=256 (classic TwoNN downward bias regime!)
    Q32, _ = np.linalg.qr(rng.normal(0.0, 1.0, (1024, 32)))
    X32 = rng.normal(0.0, 1.0, (256, 32)) @ Q32.T
    r32 = disc.discover(X32)
    assert abs(r32.local_chord_dim - 32.0) < 3.5
    assert r32.regime_diagnosis == "high_d_undersampled_prefer_chords"
    assert abs(r32.recommended_dim - 32.0) < 3.5
    assert r32.mixture_detected is False

    # 2. Nested subspace mixture (d=2, 8, 32 sharing origin in R^256)
    Q_mix, _ = np.linalg.qr(rng.normal(0.0, 1.0, (256, 32)))
    parts = []
    for n_g, d_g in ((260, 2), (140, 8), (112, 32)):
        z = rng.normal(0.0, 1.0, (n_g, d_g)) / math.sqrt(d_g)
        parts.append(z @ Q_mix[:, :d_g].T)
    X_mix = np.vstack(parts)
    r_mix = disc.discover(X_mix)
    assert r_mix.mixture_detected is True
    assert 2 in r_mix.spectral_block_dims and 8 in r_mix.spectral_block_dims

    # 3. Matched-covariance single Gaussian control -> MUST NOT falsely trigger mixture_detected!
    # Draw IID zero-mean Gaussian rows with the EXACT same empirical covariance as X_mix!
    C_emp = (X_mix.T @ X_mix) / len(X_mix)
    ev, V = np.linalg.eigh(C_emp)
    ev = np.maximum(ev, 0.0)
    X_gauss_ctrl = (rng.normal(0.0, 1.0, (len(X_mix), 256)) * np.sqrt(ev)[None, :]) @ V.T
    r_ctrl = disc.discover(X_gauss_ctrl)
    assert r_ctrl.mixture_detected is False

