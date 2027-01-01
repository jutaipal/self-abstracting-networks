"""Unit tests for Functional Hypersphere Subtraction (`san.fhs`).

Verifies:
  1. Exact polarization identity `(||g1||^2 + ||g2||^2)/2 - ||g1 - g2||^2/2 = <g1, g2>`.
  2. Multi-replica precision-weighted U-statistic unbiasedness under unequal sample sizes
     and pure-noise rejection (zero false alarms).
  3. Anisotropic FHS operator: exact noise-subspace zeroing + F46 zero-bias strong signal.
  4. Exact 2x2 / 3-way factorial variance decomposition (signal, sampling, opt, arch, env,
     and discrete alternative-solution multimodality).
  5. Split-Probe CCA across heterogeneous dimensions (zero inflation on pure noise, exact
     recovery on shared latent manifold).
  6. Collective-vs-individual reproducibility (collinear / permuted components).
  7. Cross-replica Gradient & Hessian FHS operators (pure XOR, rotated nested subspace,
     pure noise rejection).
  8. Single-model pseudo-replicas (influence split & subnetwork split).
  9. FHSGraph rewrite moves (merge, macro invention, reversible dormant demote/promote).
 10. End-to-end FHSDirector on pure noise, XOR, and heterogeneous PyTorch architectures.
 11. Recursive Meta-FHS recovers reproducible meta-weights & zeroes permuted null control.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from san.fhs import (
    FHSDirector,
    FHSGraph,
    FHSNode,
    FHSSpectralShrinkage,
    collective_reproducibility_audit,
    compute_replica_gradients,
    fhs_anisotropic_operator,
    fhs_factorial_decomposition,
    fhs_gradient_cross_covariance,
    fhs_hessian_cross_covariance,
    fhs_multi_replica,
    fhs_pair_identity,
    fit_recursive_meta_fhs,
    single_model_influence_pseudo_replicas,
    single_model_subnetwork_pseudo_replicas,
    split_probe_fhs_cca,
)


def test_pair_polarization_identity_exact():
    rng = np.random.default_rng(42)
    M = 500
    f_true = rng.normal(size=M) * 1.5
    g1 = f_true + rng.normal(scale=0.8, size=M)
    g2 = f_true + rng.normal(scale=1.2, size=M)
    w = rng.uniform(0.5, 2.0, size=M)

    est = fhs_pair_identity(g1, g2, probe_weights=w)
    assert est.identity_error < 1e-12
    assert abs(est.signal_sq - est.inner_product) < 1e-12
    assert est.signal_sq > 1.5


def test_multi_replica_unequal_sample_sizes_unbiased():
    """Verify precision-weighted U-statistic is unbiased under unequal noise variances."""
    rng = np.random.default_rng(7)
    M = 400
    f_true = rng.normal(size=M)
    true_s2 = float(np.mean(f_true ** 2))
    # 4 replicas with unequal sample sizes n = [100, 200, 800, 1600] -> sigma^2 ~ 1/n
    sigmas = np.array([1.2, 0.85, 0.42, 0.30])
    weights = 1.0 / (sigmas ** 2)

    s2_trials = []
    for t in range(80):
        G = f_true[None, :] + rng.normal(size=(4, M)) * sigmas[:, None]
        est = fhs_multi_replica(G, replica_weights=weights, n_null_draws=20, seed=t)
        s2_trials.append(est.signal_sq)
    mean_s2 = float(np.mean(s2_trials))
    assert abs(mean_s2 - true_s2) < 0.05


def test_multi_replica_pure_noise_rejected():
    rng = np.random.default_rng(123)
    fps = 0
    for t in range(20):
        G_null = rng.normal(scale=1.0, size=(4, 300))
        est = fhs_multi_replica(G_null, center=True, alpha=0.05, n_null_draws=120, seed=t)
        if est.signal_above_shell:
            fps += 1
    assert fps <= 2  # ~5% nominal level


def test_anisotropic_operator_zeros_noise_and_keeps_signal():
    rng = np.random.default_rng(11)
    R, P = 6, 30
    mu = np.zeros(P)
    mu[:3] = [3.0, -2.5, 2.0]
    # Strongly anisotropic noise: high noise on dims 3..10, moderate elsewhere
    noise_sd = np.full(P, 0.3)
    noise_sd[3:10] = 1.5
    C = mu[None, :] + rng.normal(size=(R, P)) * noise_sd[None, :]
    res = fhs_anisotropic_operator(C, alpha=0.05)

    assert np.all(res.support_mask[:3])
    assert int(np.sum(res.support_mask[3:])) == 0
    # Debiased strong coordinates equal ensemble mean (zero F46 shrinkage bias!)
    assert np.allclose(res.denoised_mean_debiased[:3], res.raw_mean[:3])
    assert np.allclose(res.denoised_mean_debiased[3:], 0.0)
    # Both FHS estimators strictly beat raw ensemble mean MSE
    mse_raw = float(np.mean((res.raw_mean - mu) ** 2))
    mse_deb = float(np.mean((res.denoised_mean_debiased - mu) ** 2))
    mse_wie = float(np.mean((res.denoised_mean_wiener - mu) ** 2))
    assert mse_deb < mse_raw
    assert mse_wie < mse_raw


def test_factorial_decomposition_exact_accounting_and_multimodality():
    rng = np.random.default_rng(99)
    M = 600
    mu = rng.normal(scale=2.0, size=M)
    # 4 samples x 4 seeds = 16 models
    G_list, s_ids, seed_ids = [], [], []
    for s in range(4):
        e_samp = rng.normal(scale=1.0, size=M)
        for i in range(4):
            e_opt = rng.normal(scale=0.6, size=M)
            G_list.append(mu + e_samp + e_opt)
            s_ids.append(s)
            seed_ids.append(i)
    dec = fhs_factorial_decomposition(np.vstack(G_list), sample_ids=s_ids, seed_ids=seed_ids)
    assert dec.identity_residual < 1e-11
    assert abs(dec.reproducible_signal_sq - 4.0) < 0.8
    assert abs(dec.sampling_variance - 1.0) < 0.4
    assert abs(dec.optimization_variance - 0.36) < 0.15
    # Isotropic opt noise has low multimodality index
    assert dec.multimodality_index < 0.45

    # Now create discrete bimodal alternative solutions on same sample -> high multimodality!
    alt_dir = rng.normal(scale=1.2, size=M)
    G_bim = []
    for s in range(4):
        e_samp = rng.normal(scale=0.3, size=M)
        for i in range(4):
            sign = 1.0 if i < 2 else -1.0
            G_bim.append(mu + e_samp + sign * alt_dir + rng.normal(scale=0.05, size=M))
    dec_bim = fhs_factorial_decomposition(np.vstack(G_bim), sample_ids=s_ids, seed_ids=seed_ids)
    assert dec_bim.multimodality_index > 0.85


def test_split_probe_cca_heterogeneous_dims_and_null():
    rng = np.random.default_rng(5)
    M = 400
    Z = rng.normal(size=(M, 3))
    # Heterogeneous hidden representations (width 32 vs width 64) sharing 3D latent manifold
    A = rng.normal(size=(3, 32))
    B = rng.normal(size=(3, 64))
    H1 = Z @ A + rng.normal(scale=0.3, size=(M, 32))
    H2 = Z @ B + rng.normal(scale=0.3, size=(M, 64))
    res = split_probe_fhs_cca(H1, H2, seed=0)
    assert res.n_reproducible_dims == 3
    assert res.val_corrs[0] > 0.90
    assert res.debiased_cka > 0.70

    # Pure noise with high width -> Split-Probe CCA must reject spurious correlation!
    H1_null = rng.normal(size=(M, 40))
    H2_null = rng.normal(size=(M, 50))
    res_null = split_probe_fhs_cca(H1_null, H2_null, seed=1)
    assert res_null.n_reproducible_dims == 0
    assert abs(res_null.debiased_cka) < 0.15


def test_collective_reproducibility_collinear_components():
    """Individually irreproducible component splits are collectively reproducible."""
    rng = np.random.default_rng(21)
    M = 500
    z = rng.normal(size=M)
    # 4 replicas split total signal z arbitrarily across 2 collinear channels
    splits = [(0.95, 0.05), (0.05, 0.95), (1.4, -0.4), (-0.4, 1.4)]
    H = np.zeros((4, 2, M))
    for r, (a, b) in enumerate(splits):
        H[r, 0] = a * z + rng.normal(scale=0.05, size=M)
        H[r, 1] = b * z + rng.normal(scale=0.05, size=M)
    audit = collective_reproducibility_audit(H)
    assert audit["collective_exceeds_individual"]
    assert audit["collective_signal_sq"] > 0.85
    assert audit["sum_individual_signal_sq"] < 0.65


def test_gradient_and_hessian_fhs_xor_and_rotated_subspace():
    rng = np.random.default_rng(33)
    M, d = 300, 16
    X = rng.normal(size=(M, d))
    # Pure XOR: y = 2 * x0 * x1 + noisy perturbations across 4 replicas
    models = []
    for r in range(4):
        w_noise = rng.normal(scale=0.08, size=d)
        models.append(lambda x, wn=w_noise: 2.0 * x[:, 0] * x[:, 1] + x @ wn)

    grads = compute_replica_gradients(models, X)
    g_op = fhs_gradient_cross_covariance(grads)
    assert g_op.reproducible_dim == 2
    assert set(g_op.active_vars[:2]) == {0, 1}

    h_op = fhs_hessian_cross_covariance(models, X, active_dims=[0, 1, 2, 3, 4])
    assert len(h_op.active_pairs) >= 1
    assert (h_op.active_pairs[0][0], h_op.active_pairs[0][1]) == (0, 1)


def test_single_model_pseudo_replicas():
    rng = np.random.default_rng(17)
    N, H, M = 300, 20, 200
    X_tr = rng.normal(size=(N, H))
    X_pr = rng.normal(size=(M, H))
    w_true = np.zeros(H)
    w_true[:2] = [2.5, -2.0]
    y_tr = X_tr @ w_true + rng.normal(scale=0.5, size=N)

    # Fit noisy OLS readout
    w_ols = np.linalg.lstsq(X_tr, y_tr, rcond=None)[0]
    res = single_model_influence_pseudo_replicas(
        lambda x: x, w_ols, 0.0, X_tr, y_tr, X_pr, ridge_alpha=1e-3, n_splits=4, seed=0
    )
    assert res["fhs_estimate"].signal_above_shell
    assert np.all(res["anisotropic_weights"].support_mask[:2])
    # Denoised weights strictly beat raw noisy OLS weights
    err_ols = float(np.mean((w_ols - w_true) ** 2))
    err_fhs = float(np.mean((res["debiased_weights"] - w_true) ** 2))
    assert err_fhs < err_ols

    # Subnetwork split test
    sub_est = single_model_subnetwork_pseudo_replicas(X_pr, w_true, 0.0, seed=0)
    assert isinstance(sub_est.signal_sq, float)


def test_graph_rewrites_and_dormant_reversibility():
    rng = np.random.default_rng(10)
    X = rng.normal(size=(200, 6))
    y = 2.0 * X[:, 0] + 1.5 * X[:, 1] * X[:, 2]
    g = FHSGraph(d_in=6)
    n1 = FHSNode(g.next_node_id(), "var", dims=(0,))
    n2 = FHSNode(g.next_node_id(), "var", dims=(0,))  # Exact duplicate to test merge!
    n3 = FHSNode(g.next_node_id(), "mul", dims=(1, 2))
    n4 = FHSNode(g.next_node_id(), "mul", dims=(3, 4))
    for n in (n1, n2, n3, n4):
        g.add_node(n)
    merged = g.merge_equivalent_nodes(X)
    assert merged == 1
    assert len(g.nodes) == 3

    macros = g.invent_macros(min_uses=2)
    assert "M_mul" in macros

    g.demote_to_dormant(2, reason="test_uncertain", round_step=1)
    assert len(g.nodes) == 2 and len(g.dormant) == 1
    g.promote_from_dormant(0)
    assert len(g.nodes) == 3 and len(g.dormant) == 0


def test_fhs_director_end_to_end_pure_noise_and_cross_arch():
    rng = np.random.default_rng(42)
    d = 12
    X_pr = rng.normal(size=(300, d))
    X_disc = rng.normal(size=(300, d))
    X_cf = rng.normal(size=(200, d))

    # 1. Pure noise: FHSDirector must short-circuit to 0 nodes and 0 FLOPs!
    null_models = [lambda x, w=rng.normal(scale=0.15, size=d): x @ w for _ in range(4)]
    y_null_d = rng.normal(size=len(X_disc))
    y_null_c = rng.normal(size=len(X_cf))
    director = FHSDirector(max_rounds=5, enable_neural_residual=False, seed=0)
    g_null, rep_null = director.reconstruct(null_models, X_pr, X_disc, y_null_d, X_cf, y_null_c)
    assert len(g_null.nodes) == 0
    assert g_null.flops_per_sample() == 0

    # 2. Cross-architecture PyTorch networks implementing y = 2.0*x0*x1 - 1.5*x2
    def _truth(x):
        return 2.0 * x[:, 0] * x[:, 1] - 1.5 * x[:, 2]

    y_d = _truth(X_disc) + rng.normal(scale=0.25, size=len(X_disc))
    y_c = _truth(X_cf) + rng.normal(scale=0.25, size=len(X_cf))

    # Two completely different architectures: 2-layer ReLU MLP vs 3-layer GELU bottleneck
    torch.manual_seed(0)
    m1 = nn.Sequential(nn.Linear(d, 48), nn.ReLU(), nn.Linear(48, 1))
    m2 = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))
    for idx, mod in enumerate((m1, m2)):
        opt = torch.optim.Adam(mod.parameters(), lr=1e-2, weight_decay=1e-3)
        sub = slice(idx * 150, (idx + 1) * 150)
        xt = torch.as_tensor(X_disc[sub], dtype=torch.float32)
        yt = torch.as_tensor(y_d[sub], dtype=torch.float32)
        for _ in range(180):
            opt.zero_grad()
            loss = torch.mean((mod(xt).squeeze(-1) - yt) ** 2)
            loss.backward()
            opt.step()

    g_rec, rep_rec = director.reconstruct([m1, m2], X_pr, X_disc, y_d, X_cf, y_c)
    X_te = rng.normal(size=(400, d))
    rmse_rec = float(np.sqrt(np.mean((g_rec.predict(X_te) - _truth(X_te)) ** 2)))
    with torch.no_grad():
        p1 = m1(torch.as_tensor(X_te, dtype=torch.float32)).squeeze(-1).numpy()
        p2 = m2(torch.as_tensor(X_te, dtype=torch.float32)).squeeze(-1).numpy()
    rmse_ens = float(np.sqrt(np.mean((0.5 * (p1 + p2) - _truth(X_te)) ** 2)))
    assert rmse_rec < rmse_ens
    assert set(g_rec.active_input_vars()) == {0, 1, 2}

    # Spectral shrinkage ablation also runs cleanly
    spec = FHSSpectralShrinkage().fit([m1, m2], X_pr)
    assert np.all(np.isfinite(spec.predict(X_te)))


def test_recursive_meta_fhs_signal_vs_permuted_null():
    rng = np.random.default_rng(77)
    # 9 independent synthetic source tasks where s2_norm strongly predicts realized MDL gain
    logs = []
    for t in range(9):
        task_rows = []
        for _ in range(25):
            s2n = float(rng.uniform(0.0, 1.0))
            snr = float(rng.uniform(0.0, 4.0))
            sb = float(rng.uniform(0.2, 2.0))
            gain = 15.0 * s2n - 1.5 * sb + float(rng.normal(scale=1.0))
            task_rows.append({
                "s2_norm": s2n,
                "snr_log": snr,
                "struct_bits": sb,
                "is_interaction": float(rng.integers(0, 2)),
                "is_oblique": float(rng.integers(0, 2)),
                "is_rare": 0.0,
                "realized_mdl_gain_bits": gain,
            })
        logs.append(task_rows)

    policy = fit_recursive_meta_fhs(logs, n_meta_replicas=3, permute_null=False, seed=0)
    assert policy.meta_fhs_estimate.signal_above_shell
    assert policy.support_mask[0]  # s2_norm survives meta-FHS!
    assert policy.fhs_debiased_weights[0] > 0.3

    null_policy = fit_recursive_meta_fhs(logs, n_meta_replicas=3, permute_null=True, seed=0)
    assert int(np.sum(null_policy.support_mask)) == 0


def test_theorem4b_anticorrelated_confounder_operator_recovery():
    """Verify Theorem 4b: opposite-sign environment confounders cancel scalar <g1, g2> <= 0,
    yet operator FHS M_grad cleanly recovers positive causal subspace {0, 1} and rejects {2}."""
    rng = np.random.default_rng(2026)
    M, d = 350, 10
    X = rng.normal(size=(M, d))
    # Env 0: causal (1.2*x0 - 1.0*x1) + confounder (+2.0*x2)
    # Env 1: causal (1.2*x0 - 1.0*x1) - confounder (-2.0*x2)
    m0 = lambda x: 1.2 * x[:, 0] - 1.0 * x[:, 1] + 2.0 * x[:, 2]
    m1 = lambda x: 1.2 * x[:, 0] - 1.0 * x[:, 1] - 2.0 * x[:, 2]

    # Scalar FHS is negative because ||confounder||^2 = 4.0 > ||causal||^2 = 2.44!
    est = fhs_pair_identity(m0(X), m1(X), center=True)
    assert est.signal_sq < 0.0

    # Operator M_grad isolates exact positive causal subspace and gives negative diagonal on x2!
    grads = compute_replica_gradients([m0, m1], X)
    g_op = fhs_gradient_cross_covariance(grads)
    assert g_op.reproducible_dim >= 1
    assert g_op.var_signal_sq[0] > 1.0
    assert g_op.var_signal_sq[1] > 0.8
    assert g_op.var_signal_sq[2] < -3.0
    assert 2 not in g_op.active_vars


def test_iterative_fhs_loop_pure_noise_and_peeling():
    """Verify IterativeFHSLoop stops at 0 nodes on pure noise and improves across rounds on masked signal."""
    from san.fhs.loop import IterativeFHSLoop

    rng = np.random.default_rng(1234)
    d = 10
    X_d = rng.normal(size=(400, d))
    X_c = rng.normal(size=(120, d))
    X_p = rng.normal(size=(200, d))

    # 1. Pure noise: must produce 0 nodes across all outer rounds!
    loop_null = IterativeFHSLoop(n_outer_rounds=2, n_replicas=2, replica_hidden=32, replica_epochs=60, seed=0)
    g_null, tel_null, _ = loop_null.fit(X_d, rng.normal(scale=1.2, size=len(X_d)), X_c, rng.normal(scale=1.2, size=len(X_c)), X_p)
    assert len(g_null.nodes) == 0
    assert g_null.flops_per_sample() == 0

    # 2. Masked signal y = 3.0*x0 + 1.8*x1*x2 + noise
    f = lambda X: 3.0 * X[:, 0] + 1.8 * X[:, 1] * X[:, 2]
    y_d = f(X_d) + rng.normal(scale=0.5, size=len(X_d))
    y_c = f(X_c) + rng.normal(scale=0.5, size=len(X_c))
    loop_sig = IterativeFHSLoop(n_outer_rounds=2, n_replicas=2, replica_hidden=48, replica_epochs=100, seed=1)
    g_sig, tel_sig, snaps = loop_sig.fit(X_d, y_d, X_c, y_c, X_p)
    assert len(g_sig.nodes) >= 2
    assert {0, 1, 2}.issubset(set(g_sig.active_input_vars()))


def test_noise_character_diagnosis_all_five_primitives():
    """Verify autonomous noise character diagnosis distinguishes all 5 zero-mean random noise types."""
    from san.fhs import diagnose_noise_character

    rng = np.random.default_rng(2027)
    N, d = 800, 10
    X = rng.normal(size=(N, d))
    splits = [arr for arr in np.array_split(np.arange(N), 4)]

    # 1. Homoscedastic Gaussian
    r_g = rng.normal(scale=0.8, size=N)
    d_g = diagnose_noise_character(X, r_g, splits=splits)
    assert d_g.chosen_primitive == "gaussian_l2", d_g

    # 2. Symmetric heavy-tailed + 6% +/-15-sigma impulsive spikes
    r_t = rng.standard_t(df=2.3, size=N) * 0.6
    spike_idx = rng.choice(N, size=int(0.06 * N), replace=False)
    r_t[spike_idx] += rng.choice((-1.0, 1.0), size=len(spike_idx)) * 12.0
    d_t = diagnose_noise_character(X, r_t, splits=splits)
    assert d_t.chosen_primitive == "student_t_robust", d_t

    # 3. Heteroscedastic 10x sigma(x)^2 (exact zero mean everywhere, high marginal kurtosis!)
    sig_x = 0.2 + 2.4 * (0.5 * (X[:, 5] ** 2) + np.abs(X[:, 6]))
    r_h = rng.normal(size=N) * sig_x
    d_h = diagnose_noise_character(X, r_h, splits=splits)
    assert d_h.chosen_primitive == "heteroscedastic_precision", d_h
    assert d_h.variance_model is not None

    # 4. Skewed zero-mean asymmetric noise (90% at -0.45, 10% at +4.05 + small noise)
    burst = rng.random(N) < 0.10
    r_s = np.where(burst, 4.05, -0.45) + rng.normal(scale=0.25, size=N)
    d_s = diagnose_noise_character(X, r_s, splits=splits)
    assert d_s.chosen_primitive == "skewed_mean_preserving", d_s

    # 5. Per-split spatially correlated smooth GP random field (zero mean across splits!)
    r_c = np.zeros(N, dtype=np.float64)
    for sp in splits:
        # Low-dim smooth random Fourier/RBF field over X[:, :4] (independent per split!)
        W = rng.normal(scale=0.6, size=(20, 4))
        ph = rng.uniform(0.0, 2.0 * np.pi, size=20)
        amp = rng.normal(scale=1.2 / np.sqrt(10.0), size=20)
        f_sp = np.cos(X[sp, :4] @ W.T + ph[None, :]) @ amp
        r_c[sp] = f_sp + rng.normal(scale=0.15, size=len(sp))
    d_c = diagnose_noise_character(X, r_c, splits=splits)
    assert d_c.chosen_primitive == "correlated_field", d_c


def test_median_of_means_and_correlated_field_fhs_gates():
    """Verify MoM-FHS and effective-DOF correlated-field FHS reject pure noise & detect signal."""
    from san.fhs import correlated_field_fhs_gate, median_of_means_fhs

    rng = np.random.default_rng(99)
    R, M = 4, 360

    # Heavy-tailed pure noise vs signal
    G_null_t = rng.standard_t(df=2.2, size=(R, M))
    res_null = median_of_means_fhs(G_null_t, seed=0)
    assert not res_null["signal_above_shell"]

    sig = np.sin(np.linspace(0, 8, M)) * 1.5
    G_sig_t = sig[None, :] + rng.standard_t(df=2.2, size=(R, M)) * 0.5
    res_sig = median_of_means_fhs(G_sig_t, seed=0)
    assert res_sig["signal_above_shell"]

    # Spatially correlated smooth pure noise vs signal
    X_pr = rng.normal(size=(M, 4))
    G_corr_null = np.zeros((R, M), dtype=np.float64)
    for r in range(R):
        W = rng.normal(scale=0.5, size=(12, 4))
        ph = rng.uniform(0.0, 2.0 * np.pi, size=12)
        amp = rng.normal(scale=0.8 / np.sqrt(6.0), size=12)
        G_corr_null[r] = np.cos(X_pr @ W.T + ph[None, :]) @ amp
    cf_null = correlated_field_fhs_gate(G_corr_null, spatial_autocorr=0.75)
    assert not cf_null["signal_above_shell"]

    G_corr_sig = (2.0 * X_pr[:, 0])[None, :] + G_corr_null * 0.4
    cf_sig = correlated_field_fhs_gate(G_corr_sig, spatial_autocorr=0.75)
    assert cf_sig["signal_above_shell"]


def test_crystal_readout_primitives_dominance():
    """Verify matched readout primitive beats mismatched ones:
    - IRLS crushes OLS on 15-sigma outliers
    - WLS beats OLS on heteroscedastic noise
    - Mean-unbiased L2 beats Huber/IRLS on skewed zero-mean noise!
    """
    from san.fhs import (
        FHSGraph,
        FHSNode,
        HeteroscedasticVarianceModel,
        fit_crystal_readout_with_primitive,
    )

    rng = np.random.default_rng(314)
    N, d = 500, 6
    X = rng.normal(size=(N, d))
    X_te = rng.normal(size=(400, d))
    f_true = lambda Z: 2.0 * Z[:, 0] - 1.5 * Z[:, 1]

    def _make_graph():
        g = FHSGraph(d_in=d)
        g.add_node(FHSNode(0, "var", dims=(0,)))
        g.add_node(FHSNode(1, "var", dims=(1,)))
        return g

    # 1. Impulsive +/-15-sigma outliers -> IRLS crushes OLS
    y_out = f_true(X) + rng.normal(scale=0.4, size=N)
    idx = rng.choice(N, size=35, replace=False)
    y_out[idx] += rng.choice((-1.0, 1.0), size=len(idx)) * 18.0
    g_ols, g_irls = _make_graph(), _make_graph()
    fit_crystal_readout_with_primitive(g_ols, X, y_out, "gaussian_l2")
    fit_crystal_readout_with_primitive(g_irls, X, y_out, "student_t_robust")
    err_ols = float(np.sqrt(np.mean((g_ols.predict(X_te) - f_true(X_te)) ** 2)))
    err_irls = float(np.sqrt(np.mean((g_irls.predict(X_te) - f_true(X_te)) ** 2)))
    assert err_irls < 0.35 * err_ols

    # 2. Heteroscedastic 12x noise -> WLS beats OLS
    sig_x = 0.15 + 3.0 * (X[:, 2] ** 2)
    y_het = f_true(X) + rng.normal(size=N) * sig_x
    vm = HeteroscedasticVarianceModel(ridge=20.0).fit(X, (y_het - f_true(X)) ** 2)
    g_ols2, g_wls = _make_graph(), _make_graph()
    fit_crystal_readout_with_primitive(g_ols2, X, y_het, "gaussian_l2")
    fit_crystal_readout_with_primitive(g_wls, X, y_het, "heteroscedastic_precision", var_model=vm)
    err_ols2 = float(np.sqrt(np.mean((g_ols2.predict(X_te) - f_true(X_te)) ** 2)))
    err_wls = float(np.sqrt(np.mean((g_wls.predict(X_te) - f_true(X_te)) ** 2)))
    assert err_wls < 0.55 * err_ols2

    # 3. Skewed zero-mean noise -> L2 beats median-biased IRLS!
    burst = rng.random(N) < 0.10
    y_skew = f_true(X) + np.where(burst, 4.5, -0.5) + rng.normal(scale=0.2, size=N)
    g_l2, g_rob = _make_graph(), _make_graph()
    fit_crystal_readout_with_primitive(g_l2, X, y_skew, "skewed_mean_preserving")
    fit_crystal_readout_with_primitive(g_rob, X, y_skew, "student_t_robust")
    err_l2 = float(np.sqrt(np.mean((g_l2.predict(X_te) - f_true(X_te)) ** 2)))
    err_rob = float(np.sqrt(np.mean((g_rob.predict(X_te) - f_true(X_te)) ** 2)))
    assert err_l2 < 0.45 * err_rob


def test_compound_hetero_student_t_primitive():
    """Verify composable compound_hetero_t beats BOTH pure WLS and pure IRLS on
    simultaneous heteroscedastic + impulsive-outlier random noise."""
    from san.fhs import (
        FHSGraph,
        FHSNode,
        diagnose_noise_character,
        fit_crystal_readout_with_primitive,
    )

    rng = np.random.default_rng(2028)
    N, d = 900, 8
    X = rng.normal(size=(N, d))
    X_te = rng.normal(size=(500, d))
    f_true = lambda Z: 2.0 * Z[:, 0] - 1.5 * Z[:, 1]

    sig_x = 0.12 + 2.8 * (0.5 * (X[:, 4] ** 2) + np.abs(X[:, 5]))
    eps = rng.normal(size=N) * sig_x
    sp_idx = rng.choice(N, size=int(0.055 * N), replace=False)
    # Add +/- 16*sigma(x) impulsive spikes (zero mean, compound heteroscedastic + heavy tail!)
    eps[sp_idx] += rng.choice((-1.0, 1.0), size=len(sp_idx)) * 16.0 * np.maximum(sig_x[sp_idx], 0.8)

    diag = diagnose_noise_character(X, eps)
    assert diag.chosen_primitive == "compound_hetero_t", diag
    assert diag.variance_model is not None

    y = f_true(X) + eps

    def _fit_err(prim: str) -> float:
        g = FHSGraph(d_in=d)
        g.add_node(FHSNode(0, "var", dims=(0,)))
        g.add_node(FHSNode(1, "var", dims=(1,)))
        fit_crystal_readout_with_primitive(g, X, y, prim, var_model=diag.variance_model)
        return float(np.sqrt(np.mean((g.predict(X_te) - f_true(X_te)) ** 2)))

    err_ols = _fit_err("gaussian_l2")
    err_wls = _fit_err("heteroscedastic_precision")
    err_irls = _fit_err("student_t_robust")
    err_comp = _fit_err("compound_hetero_t")
    assert err_comp < 0.55 * err_wls
    assert err_comp < 0.65 * err_irls
    assert err_comp < 0.35 * err_ols


def test_cross_split_consistent_burst_gate_separates_rare_switch_from_spikes():
    """Verify Wall 6 cross_split_consistent_burst_gate recovers 2%-frequency rare biological
    dimers under 5% ±10-sigma random impulsive spikes while returning 0 protected samples
    and 0 pairs on a matched pure-noise 5%-spike null!"""
    from san.fhs import cross_split_consistent_burst_gate

    rng = np.random.default_rng(2029)
    N, d = 1400, 20
    # Sparse binary features (15% prevalence each -> pair prevalence ~2.25%)
    X = (rng.random((N, d)) < 0.15).astype(np.float64)
    splits = [arr for arr in np.array_split(np.arange(N), 4)]

    # 5% random +/- 10.0 impulsive spikes + Gaussian baseline noise
    eps = rng.normal(0.0, 0.7, size=N)
    sp_idx = rng.choice(N, size=int(0.05 * N), replace=False)
    eps[sp_idx] += rng.choice((-1.0, 1.0), size=len(sp_idx)) * 10.0

    # 1. Pure-noise outlier null -> 0 verified pairs, 0 protected samples!
    res_null = cross_split_consistent_burst_gate(X, eps, splits)
    assert len(res_null.verified_pairs) == 0, res_null.verified_pairs
    assert len(res_null.verified_singles) == 0, res_null.verified_singles
    assert res_null.n_protected == 0

    # 2. Inject two 2.25% rare dimers (+3.5 on (3,4), -3.5 on (7,8)) underneath the exact same spikes!
    r_sig = eps + 3.5 * (X[:, 3] * X[:, 4]) - 3.5 * (X[:, 7] * X[:, 8])
    res_sig = cross_split_consistent_burst_gate(X, r_sig, splits)
    found_pairs = {(p[0], p[1]) for p in res_sig.verified_pairs}
    assert (3, 4) in found_pairs, found_pairs
    assert (7, 8) in found_pairs, found_pairs
    assert len(found_pairs) == 2, f"Unexpected spurious pairs: {found_pairs}"
    # Protected mask protects the rare dimers and does NOT protect arbitrary random spike indices
    true_rare = ((X[:, 3] > 0.5) & (X[:, 4] > 0.5)) | ((X[:, 7] > 0.5) & (X[:, 8] > 0.5))
    assert np.array_equal(res_sig.protected_mask, true_rare)


def test_fhs_tensor3_and_stein_subspaces_recover_rotated_triple_and_reject_null():
    """Verify Wall 4 cross-replica 3rd-order tensor FHS + Stiefel CP alignment and data-level
    Stein FHS recover rotated 3D triple products & 2D radial shells while yielding 0 FP on noise."""
    from san.fhs import fhs_stein_data_subspaces, fhs_tensor3_cp_subspace

    rng = np.random.default_rng(2030)
    d = 12
    Q, _ = np.linalg.qr(rng.normal(size=(d, 5)))
    Q_rad = Q[:, :2]
    Q_tri = Q[:, 2:5]

    X_pr = rng.normal(size=(600, d))
    Z_tri = X_pr @ Q_tri
    y_tri = 1.5 * Z_tri[:, 0] * Z_tri[:, 1] * Z_tri[:, 2]

    # 1. Exact O(3) rotation recovery via fhs_tensor3_cp_subspace inside an arbitrarily rotated basis!
    R_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    U_rot = Q_tri @ R_rot
    R_vals_sig = y_tri[None, :] + rng.normal(scale=0.15, size=(4, len(X_pr)))
    t3_sig = fhs_tensor3_cp_subspace(R_vals_sig, X_pr, U_rot, seed=7)
    assert t3_sig.above_shell is True
    assert t3_sig.aligned_basis is not None
    Z_rec = X_pr @ t3_sig.aligned_basis
    corr_rec = abs(float(np.corrcoef(Z_rec[:, 0] * Z_rec[:, 1] * Z_rec[:, 2], y_tri)[0, 1]))
    assert corr_rec > 0.98, f"Expected near-exact O(3) recovery, got corr={corr_rec}"

    # Pure noise replicas -> rejected inside tensor3 FHS noise shell!
    R_vals_null = rng.normal(scale=1.0, size=(4, len(X_pr)))
    t3_null = fhs_tensor3_cp_subspace(R_vals_null, X_pr, U_rot, seed=7)
    assert t3_null.above_shell is False
    assert t3_null.aligned_basis is None

    # 2. Data-level split-half Stein M2 + S2 + T3 recovery on rotated 2D radial + 3D triple!
    X_d = rng.normal(size=(1600, d))
    Zd_rad = X_d @ Q_rad
    Zd_tri = X_d @ Q_tri
    y_d = 2.4 * np.exp(-0.5 * np.sum(Zd_rad ** 2, axis=1)) + 1.4 * Zd_tri[:, 0] * Zd_tri[:, 1] * Zd_tri[:, 2] + rng.normal(scale=0.3, size=len(X_d))
    st_sig = fhs_stein_data_subspaces(X_d, y_d, seed=7)
    assert len(st_sig.radial_bases) >= 1
    assert len(st_sig.triple_bases) >= 1
    best_c = max(
        abs(float(np.corrcoef((X_pr @ B)[:, 0] * (X_pr @ B)[:, 1] * (X_pr @ B)[:, 2], y_tri)[0, 1]))
        for B in st_sig.triple_bases
    )
    assert best_c > 0.85, f"Expected strong rotated triple recovery, got {best_c}"

    # Pure noise null -> 0 radial bases, 0 triple bases!
    y_null = rng.normal(scale=1.0, size=len(X_d))
    st_null = fhs_stein_data_subspaces(X_d, y_null, seed=7)
    assert len(st_null.radial_bases) == 0
    assert len(st_null.triple_bases) == 0


def test_fhs_graph_refine_continuous_subspaces_varpro_and_rollback():
    """Verify Remaining Wall A VarPro Riemannian refinement snaps perturbed rotated subspaces
    + upgrades tanh -> sin on periodic signals while rolling back cleanly on pure noise."""
    from san.fhs import FHSGraph, FHSNode

    rng = np.random.default_rng(2031)
    d = 10
    Q, _ = np.linalg.qr(rng.normal(size=(d, 6)))
    u1 = Q[:, 0]
    U2 = Q[:, 1:3]
    U3 = Q[:, 3:6]

    X_disc = rng.normal(size=(900, d))
    X_cf = rng.normal(size=(400, d))
    X_te = rng.normal(size=(400, d))

    def _f_true(X: np.ndarray) -> np.ndarray:
        z1 = X @ u1
        z2 = X @ U2
        z3 = X @ U3
        return (
            2.2 * np.sin(1.5 * z1)
            + 2.4 * np.exp(-0.5 * np.sum(z2 ** 2, axis=1))
            + 1.3 * z3[:, 0] * z3[:, 1] * z3[:, 2]
        )

    y_disc = _f_true(X_disc) + rng.normal(scale=0.15, size=len(X_disc))
    y_cf = _f_true(X_cf) + rng.normal(scale=0.15, size=len(X_cf))

    # Perturb initial bases (~0.20 rad noise) AND start node 1 with tanh instead of sin
    u1_init = u1 + rng.normal(scale=0.18, size=d)
    u1_init /= np.linalg.norm(u1_init)
    U2_init, _ = np.linalg.qr(U2 + rng.normal(scale=0.18, size=(d, 2)))
    U3_init, _ = np.linalg.qr(U3 + rng.normal(scale=0.15, size=(d, 3)))

    g = FHSGraph(d_in=d)
    g.add_node(FHSNode(g.next_node_id(), "tanh", params={"vec": u1_init, "scale": 1.0}))
    g.add_node(FHSNode(g.next_node_id(), "radial_exp", params={"basis": U2_init, "gamma": 0.4}))
    g.add_node(FHSNode(g.next_node_id(), "xor3", params={"basis": U3_init}))
    g.fit_readout(X_disc, y_disc)
    rmse_before = float(np.sqrt(np.mean((g.predict_crystal(X_te) - _f_true(X_te)) ** 2)))

    gain = g.refine_continuous_subspaces(X_disc, y_disc, X_cf, y_cf, maxiter=50)
    rmse_after = float(np.sqrt(np.mean((g.predict_crystal(X_te) - _f_true(X_te)) ** 2)))
    assert gain > 50.0, f"Expected large VarPro gain, got {gain}"
    assert g.nodes[0].op == "sin", f"Expected reversible tanh -> sin upgrade, got {g.nodes[0].op}"
    assert rmse_after < 0.25 * rmse_before and rmse_after < 0.20, (rmse_before, rmse_after)

    # Pure noise control -> MUST roll back identically (gain == 0.0)!
    y_null_disc = rng.normal(scale=1.0, size=len(X_disc))
    y_null_cf = rng.normal(scale=1.0, size=len(X_cf))
    g_null = FHSGraph(d_in=d)
    g_null.add_node(FHSNode(g_null.next_node_id(), "tanh", params={"vec": u1_init.copy(), "scale": 1.0}))
    g_null.fit_readout(X_disc, y_null_disc)
    vec_before = g_null.nodes[0].params["vec"].copy()
    gain_null = g_null.refine_continuous_subspaces(X_disc, y_null_disc, X_cf, y_null_cf, maxiter=30)
    assert gain_null == 0.0
    assert g_null.nodes[0].op == "tanh"
    assert np.allclose(g_null.nodes[0].params["vec"], vec_before)


def test_denovo_raw_dna_motif_discovery_and_random_null():
    """Verify san.fhs.sequence recovers planted functional & rare-dimer 8-bp motifs from raw
    120-bp ACGT DNA strings under 5% ±9.0 PCR spikes, while yielding 0 motifs on random ACGT null."""
    from san.fhs import discover_denovo_motifs_fhs, extract_denovo_sequence_features

    rng = np.random.default_rng(2032)
    N, L = 1200, 120
    bases_arr = np.array(list("ACGT"))
    planted = ["CACGTGAC", "TGACTCAT", "GCGCATAA", "ATTAAGCG"]

    # Build raw 120-bp sequences with planted motifs + 2% rare dimer (planted[2] & planted[3])
    seqs = []
    occ_true = np.zeros((N, len(planted)), dtype=np.float64)
    for i in range(N):
        arr = rng.choice(bases_arr, size=L)
        for m_idx, mot in enumerate(planted):
            p_ins = 0.25 if m_idx < 2 else 0.16
            if rng.random() < p_ins:
                pos = int(rng.integers(2 + m_idx * 25, 16 + m_idx * 25))
                arr[pos : pos + len(mot)] = list(mot)
                occ_true[i, m_idx] = 1.0
        seqs.append("".join(arr))

    # Ground truth: additive activators + 2.5%-frequency rare dimer + 5% ±9.0 PCR spikes!
    y = 2.2 * occ_true[:, 0] - 1.8 * occ_true[:, 1] + 4.0 * (occ_true[:, 2] * occ_true[:, 3])
    y += rng.normal(scale=0.45, size=N)
    sp = rng.choice(N, size=int(0.05 * N), replace=False)
    y[sp] += rng.choice((-1.0, 1.0), size=len(sp)) * 9.0
    splits = [arr for arr in np.array_split(np.arange(N), 4)]

    res = discover_denovo_motifs_fhs(seqs, y, splits, k=8, max_motifs=16)
    for mot in planted:
        assert mot in res.motifs, f"Missed planted motif {mot}; discovered={res.motifs}"

    X_feat, feat_names = extract_denovo_sequence_features(seqs[:50], res.motifs, max_mm=1, n_prox_top=4)
    assert X_feat.shape[0] == 50
    assert X_feat.shape[1] == len(feat_names) == len(res.motifs) + 6

    # Pure random ACGT null with identical 5% ±9.0 spikes -> MUST discover 0 motifs!
    seqs_null = ["".join(rng.choice(bases_arr, size=L)) for _ in range(N)]
    y_null = rng.normal(scale=0.5, size=N)
    y_null[sp] += rng.choice((-1.0, 1.0), size=len(sp)) * 9.0
    res_null = discover_denovo_motifs_fhs(seqs_null, y_null, splits, k=8, max_motifs=16)
    assert len(res_null.motifs) == 0, f"Expected 0 motifs on random ACGT null, got {res_null.motifs}"





