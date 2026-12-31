"""Unit tests for `NeuralTopologyProbe` (concentric shells + GIGO) and `ThreeCreativityVectors`."""
import numpy as np

from san.hasa import NeuralTopologyProbe
from san.visionary import ThreeCreativityVectors


def test_neural_topology_probe_detects_zero_mean_concentric_rings_and_respects_gigo():
    rng = np.random.default_rng(101)
    # 1. Zero-mean concentric rings (r=1.0 vs r=5.5) buried in 20D Gaussian noise!
    #    Previously missed by signed pairwise corr(x^2, y^2) because inner/outer cancelled!
    th1 = rng.uniform(0, 2 * np.pi, 110)
    th2 = rng.uniform(0, 2 * np.pi, 110)
    X_conc = np.vstack([
        np.column_stack([1.0 * np.cos(th1) + rng.normal(0, 0.05, 110), 1.0 * np.sin(th1) + rng.normal(0, 0.05, 110)]),
        np.column_stack([5.5 * np.cos(th2) + rng.normal(0, 0.15, 110), 5.5 * np.sin(th2) + rng.normal(0, 0.15, 110)]),
    ])
    X_noisy = np.hstack([X_conc, rng.normal(0, 1.0, (220, 20))])
    probe = NeuralTopologyProbe(latent_dim=4, hidden_dim=32, r2_thresh=0.10, seed=11).fit(X_noisy)
    rep = probe.report_
    assert rep is not None
    assert not rep.gigo_is_noise
    # Both true concentric coordinates (0 and 1) must be recovered via nonlinear |x_j| prediction!
    assert probe.mask_[0] and probe.mask_[1], f"Failed to detect concentric ring dims: r2={probe.feature_r2_[:6]}"
    assert sum(1 for i in range(2, 22) if probe.mask_[i]) <= 2

    # 2. Pure 25D Gaussian noise -> GIGO guard triggers (gigo_is_noise=True, 0 hallucinated manifold!)
    Xn = rng.normal(0, 1.0, (200, 25))
    probe_n = NeuralTopologyProbe(latent_dim=4, hidden_dim=24, r2_thresh=0.10, seed=11).fit(Xn)
    assert probe_n.report_ is not None
    assert probe_n.report_.gigo_is_noise is True
    assert probe_n.report_.latent_form == "gigo_pure_noise"


def test_three_creativity_vectors_separates_ordinary_associative_visionary_and_gigo():
    rng = np.random.default_rng(2026)
    # Construct 3 distinct shards in dims 0..2 (so Associative centroid span = 2D!),
    # plus coherent within-shard Ordinary tangent variation in dim 3,
    # plus coherent orthogonal Visionary variation in dims 4..5, plus noise in dims 6..9!
    N_c = 70
    c_centers = [np.array([4.0, 0.0, 0.0]), np.array([-2.0, 3.5, 0.0]), np.array([-2.0, -3.5, 0.0])]
    X_list, labels = [], []
    for ci, ctr in enumerate(c_centers):
        z = np.zeros((N_c, 10))
        z[:, :3] = ctr + rng.normal(0, 0.25, (N_c, 3))
        z[:, 3] = rng.normal(0, 1.2 if ci == 0 else 0.1, N_c)  # Shard-0 Ordinary tangent axis
        # Coherent orthogonal Visionary structure shared in dims 4..5 (ring/coupled!)
        ang = rng.uniform(0, 2 * np.pi, N_c)
        z[:, 4] = 2.5 * np.cos(ang) + rng.normal(0, 0.1, N_c)
        z[:, 5] = 2.5 * np.sin(ang) + rng.normal(0, 0.1, N_c)
        z[:, 6:] = rng.normal(0, 0.4, (N_c, 4))
        X_list.append(z)
        labels.extend([f"S{ci}"] * N_c)
    X = np.vstack(X_list)

    tcv = ThreeCreativityVectors(ordinary_rank=2).fit(X, shard_labels=labels)
    rep = tcv.report_
    assert rep is not None
    assert not rep.gigo_is_pure_noise
    assert rep.associative_subspace_dim == 2
    assert rep.visionary_subspace_dim >= 1

    # Exact 4-way Pythagorean variance partition sums to 1.0
    tot_share = (
        rep.variance_in_ordinary
        + rep.variance_in_associative
        + rep.variance_in_visionary
        + rep.variance_in_noise_floor
    )
    assert abs(tot_share - 1.0) < 1e-6

    x0 = X[0]
    # 1. Pure Ordinary step (within-shard craft tangent in V_ord) -> ordinary_share > 0.99
    x_ord = tcv.synthesize_step(x0, ordinary_w=1.0, shard_a="S0", shard_b="S1", step_size=1.5)
    d_ord = tcv.decompose_displacement(x_ord - x0, shard_id="S0")
    assert d_ord.dominant_mode == "ordinary" and d_ord.ordinary_share > 0.99
    assert d_ord.associative_share < 1e-6 and d_ord.visionary_share < 1e-6

    # 2. Pure Associative step (between shard centroids in V_assoc) -> associative_share > 0.99
    x_assoc = tcv.synthesize_step(x0, associative_w=1.0, shard_a="S0", shard_b="S1", step_size=1.5)
    d_assoc = tcv.decompose_displacement(x_assoc - x0, shard_id="S0")
    assert d_assoc.dominant_mode == "associative" and d_assoc.associative_share > 0.99
    assert d_assoc.ordinary_share < 1e-6 and d_assoc.visionary_share < 1e-6

    # 3. Pure Visionary step (strictly orthogonal to BOTH V_assoc AND V_ord!) -> visionary_share > 0.99
    x_vis = tcv.synthesize_step(x0, visionary_w=1.0, shard_a="S0", shard_b="S1", step_size=1.5)
    d_vis = tcv.decompose_displacement(x_vis - x0, shard_id="S0")
    assert d_vis.dominant_mode == "visionary" and d_vis.visionary_share > 0.99
    assert d_vis.associative_share < 1e-6 and d_vis.ordinary_share < 1e-6

    # 3. GIGO check on pure isotropic 40D Gaussian noise (no labels) -> refuses to hallucinate vectors!
    X_noise = rng.normal(0, 1.0, (220, 40))
    tcv_n = ThreeCreativityVectors().fit(X_noise)
    assert tcv_n.gigo_is_noise_ is True
    assert np.allclose(tcv_n.synthesize_step(X_noise[0], visionary_w=1.0), X_noise[0])
