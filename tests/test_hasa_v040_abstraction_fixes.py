"""Comprehensive deterministic unit tests for H-ASA v0.4.0 abstraction fixes."""
from __future__ import annotations

import math
import numpy as np
import pytest

from san.eval.metrics import evaluate_predictor_f45
from san.hasa import (
    CrystalFluidConsolidator,
    ExternalEKIPillar,
    HASAOrchestrator,
    MissionSpec,
    NeuralStatePotential,
    NuisanceFactorizedModel,
    ParallelEKIScoutWorker,
    PillarProposal,
    SymbolicASAWorker,
    SymbolicStatePotential,
    build_all_pairs_site_dataset,
    discover_residual_artifacts_hypersphere,
    law_of_total_variance_sigma,
    tobit_nll_and_grad,
)
from san.session import SANSession


def _gaussian_nll_bits(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    s = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-6)
    nll_nats = 0.5 * np.log(2.0 * math.pi * (s ** 2)) + 0.5 * ((y - mu) / s) ** 2
    return float(np.mean(nll_nats) / math.log(2.0))


# ---------------------------------------------------------------------------
# Fix 4: Law of Total Variance uncertainty in ParallelEKIScoutWorker & Consolidator
# ---------------------------------------------------------------------------

def test_law_of_total_variance_beats_epistemic_only_nll_and_det_auroc():
    rng = np.random.default_rng(101)
    n_sc, n_cf = 600, 600
    d = 4
    X_sc = rng.normal(size=(n_sc, d))
    X_cf = rng.normal(size=(n_cf, d))

    # Heteroscedastic noise driven strongly by |X[:, 0]|
    def _true_sig(X: np.ndarray) -> np.ndarray:
        return 0.15 + 0.90 * (np.abs(X[:, 0]) > 1.0).astype(np.float64)

    def _f_true(X: np.ndarray) -> np.ndarray:
        return 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.6 * X[:, 2]

    y_sc = _f_true(X_sc) + rng.normal(size=n_sc) * _true_sig(X_sc)
    y_cf = _f_true(X_cf) + rng.normal(size=n_cf) * _true_sig(X_cf)

    # Two accurate, complementary pillars that AGREE closely on hard high-noise points
    # (so epistemic-only std(P) collapses and blows up NLL + ruins DetAUROC!)
    def p1_fn(X: np.ndarray) -> np.ndarray:
        return 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.1 * X[:, 2]

    def p2_fn(X: np.ndarray) -> np.ndarray:
        return 1.2 * X[:, 0] - 0.2 * X[:, 1] + 0.6 * X[:, 2]

    def s1_fn(X: np.ndarray) -> np.ndarray:
        return np.sqrt(_true_sig(X) ** 2 + (0.5 * X[:, 2]) ** 2)

    def s2_fn(X: np.ndarray) -> np.ndarray:
        return np.sqrt(_true_sig(X) ** 2 + (0.6 * X[:, 1]) ** 2)

    worker = ParallelEKIScoutWorker(
        [
            ExternalEKIPillar("P1", p1_fn, sigma_fn=s1_fn, struct_bits=6.0),
            ExternalEKIPillar("P2", p2_fn, sigma_fn=s2_fn, struct_bits=6.0),
        ]
    )
    props, _ = worker.run(X_sc, y_sc, X_cf, cycle_idx=1)
    conv_prop = [p for p in props if p.name.startswith("ParallelEKI_Convex")][0]

    # Compare against buggy epistemic-only std(P) baseline
    P_sc = np.column_stack([p1_fn(X_sc), p2_fn(X_sc)])
    P_cf = np.column_stack([p1_fn(X_cf), p2_fn(X_cf)])
    epist_sc = np.std(P_sc, axis=1) + 1e-4
    epist_cf = np.std(P_cf, axis=1) + 1e-4
    scale_bug = float(np.mean(np.abs(y_sc - conv_prop.pred_screen)) / np.mean(epist_sc))
    nll_bug = _gaussian_nll_bits(y_cf, conv_prop.pred_confirm, scale_bug * epist_cf)
    nll_ltv = _gaussian_nll_bits(y_cf, conv_prop.pred_confirm, conv_prop.sigma_confirm)

    assert nll_ltv < nll_bug - 0.5, f"Expected LTV NLL ({nll_ltv:.3f}) << epistemic-only ({nll_bug:.3f})"
    assert conv_prop.provenance["uncertainty_mode"] == "law_of_total_variance"
    assert conv_prop.sigma_fn is not None
    assert np.allclose(conv_prop.sigma_fn(X_cf), conv_prop.sigma_confirm, atol=1e-10)

    # DetAUROC on catastrophic errors (|e| > 1.2) must be strong!
    from san.core.types import Prediction, UncertaintyEstimate
    f45 = evaluate_predictor_f45(
        lambda _x: Prediction(
            mean=conv_prop.pred_confirm,
            uncertainty=UncertaintyEstimate(total_std=conv_prop.sigma_confirm),
        ),
        X_cf,
        y_cf,
        cat_threshold=1.2,
    )
    assert f45["cat_detection_auroc"] > 0.80

    # Also verify screen-MSE fallback when sigma_fn is None (no NLL explosion!)
    sig_sc_fb, sig_cf_fb, sig_fn_fb, _ = law_of_total_variance_sigma(
        y_sc,
        [p1_fn(X_sc), p2_fn(X_sc)],
        [p1_fn(X_cf), p2_fn(X_cf)],
        [None, None],
        [None, None],
        np.array([0.5, 0.5]),
        conv_prop.pred_screen,
        conv_prop.pred_confirm,
        predictor_fns=[p1_fn, p2_fn],
        sigma_fns=[None, None],
    )
    assert _gaussian_nll_bits(y_cf, conv_prop.pred_confirm, sig_cf_fb) < nll_bug
    assert sig_fn_fb is not None and np.allclose(sig_fn_fb(X_cf), sig_cf_fb, atol=1e-10)

    # Verify zero_intercept=True preserves exact 0.000 self-bias across ContrastRidge fusion
    z_probe = np.zeros(n_cf, dtype=np.float64)
    worker_zi = ParallelEKIScoutWorker(
        [
            ExternalEKIPillar("P1", p1_fn, sigma_fn=s1_fn, struct_bits=6.0, pred_self_mutation=z_probe),
            ExternalEKIPillar("P2", p2_fn, sigma_fn=s2_fn, struct_bits=6.0, pred_self_mutation=z_probe),
        ],
        zero_intercept=True,
    )
    props_zi, _ = worker_zi.run(X_sc, y_sc + 0.5, X_cf, cycle_idx=1)
    cr_prop = [p for p in props_zi if p.name.startswith("ParallelEKI_ContrastRidge")][0]
    assert cr_prop.provenance["intercept"] == 0.0
    assert cr_prop.pred_self_mutation is not None and float(np.max(np.abs(cr_prop.pred_self_mutation))) == 0.0


# ---------------------------------------------------------------------------
# Fix 1: Crystal warm-start beats cold-start, stays GIGO-safe on pure noise,
#        and makes full H-ASA strictly beat ParallelEKI_Only_NoASA!
# ---------------------------------------------------------------------------

def test_warm_start_physical_basis_gigo_safe_and_permutation_equivariant():
    rng = np.random.default_rng(202)
    # Pure noise: warm-start MUST admit 0 features!
    X_n_tr = rng.normal(size=(300, 30))
    y_n_tr = rng.normal(size=300)
    X_n_va = rng.normal(size=(200, 30))
    y_n_va = rng.normal(size=200)
    sess_noise = SANSession(X_n_tr, y_n_tr, X_n_va, y_n_va, seed=11)
    rep_noise = sess_noise.warm_start_physical_basis()
    assert not rep_noise["admitted"]
    assert len(sess_noise.active_features) == 0

    # Dense correlated 24-feature linear signal: permutation-equivariant admission!
    X_tr = rng.normal(size=(600, 24))
    X_va = rng.normal(size=(400, 24))
    w_true = np.linspace(-0.5, 0.5, 24)
    y_tr = X_tr @ w_true + 0.3 * rng.normal(size=600)
    y_va = X_va @ w_true + 0.3 * rng.normal(size=400)

    perm = rng.permutation(24)
    s1 = SANSession(X_tr, y_tr, X_va, y_va, seed=19)
    s2 = SANSession(X_tr[:, perm], y_tr, X_va[:, perm], y_va, seed=19)
    r1 = s1.warm_start_physical_basis()
    r2 = s2.warm_start_physical_basis()
    assert r1["admitted"] and r2["admitted"]
    assert r1["n_features"] == r2["n_features"]
    assert np.allclose(s1.predict(X_va).mean, s2.predict(X_va[:, perm]).mean, atol=1e-6)


def test_hasa_warm_crystal_beats_parallel_eki_only_no_asa():
    rng = np.random.default_rng(303)
    d = 24
    X_tr = rng.normal(size=(800, d))
    X_sc = rng.normal(size=(400, d))
    X_cf = rng.normal(size=(400, d))
    X_te = rng.normal(size=(400, d))

    # Ground truth = dense physical linear basis + strong nonlinear interaction x0*x1 + external EKI factor
    w_phys = np.linspace(0.15, 0.40, d) * np.where(np.arange(d) % 2 == 0, 1.0, -1.0)

    def _y_true(X: np.ndarray, noise_rng: np.random.Generator) -> np.ndarray:
        return (X @ w_phys) + 0.85 * (X[:, 0] * X[:, 1]) + 0.25 * noise_rng.normal(size=len(X))

    y_tr = _y_true(X_tr, rng)
    y_sc = _y_true(X_sc, rng)
    y_cf = _y_true(X_cf, rng)
    y_te = _y_true(X_te, rng)

    # First check: warm-started SymbolicASAWorker strongly beats cold-start SymbolicASAWorker
    sess_cold = SANSession(X_tr, y_tr, X_sc, y_sc, seed=42)
    w_cold = SymbolicASAWorker(sess_cold, rounds_per_dispatch=3, warm_start_ridge_block=False)
    p_cold = w_cold.run(X_tr, y_tr, X_sc, y_sc, X_cf, cycle_idx=1)

    sess_warm = SANSession(X_tr, y_tr, X_sc, y_sc, seed=42)
    w_warm = SymbolicASAWorker(sess_warm, rounds_per_dispatch=3, warm_start_ridge_block=True)
    p_warm = w_warm.run(X_tr, y_tr, X_sc, y_sc, X_cf, cycle_idx=1)

    mae_cold = float(np.mean(np.abs(y_cf - p_cold.pred_confirm)))
    mae_warm = float(np.mean(np.abs(y_cf - p_warm.pred_confirm)))
    assert mae_warm < 0.5 * mae_cold, f"Warm Crystal ({mae_warm:.4f}) should crush cold Crystal ({mae_cold:.4f})"

    # Now build two realistic full-scale external EKI pillars that capture linear structure + distinct noise
    # (missing the nonlinear x0*x1 interaction discovered by Warm Crystal!)
    def eki1_fn(X: np.ndarray) -> np.ndarray:
        return (X @ w_phys) + 0.55 * X[:, 0]

    def eki2_fn(X: np.ndarray) -> np.ndarray:
        return (X @ w_phys) - 0.55 * X[:, 0] + 0.35 * X[:, 1]

    pillars = [
        ExternalEKIPillar("EKI_PillarA", eki1_fn, struct_bits=8.0),
        ExternalEKIPillar("EKI_PillarB", eki2_fn, struct_bits=8.0),
    ]
    mission = MissionSpec(
        mission_name="test_hasa_beats_eki_only",
        objective="verify Crystal contributes real gain over ParallelEKI_Only_NoASA",
        max_cycles=6,
        max_overfit_flags=None,
        hard_block_flags=("ood_uncertainty_inversion", "wt_self_mutation_bias", "antisymmetry_violation"),
        eki_resistance_bits=0.0,
        enable_active_doubt=False,
        maintain_prior_independent_shadow=False,
    )

    # Arm A: ParallelEKI_Only_NoASA
    orch_eki = HASAOrchestrator(
        mission,
        X_train=X_tr, y_train=y_tr, X_screen=X_sc, y_screen=y_sc, X_confirm=X_cf, y_confirm=y_cf,
        parallel_eki_worker=ParallelEKIScoutWorker(pillars),
    )
    orch_eki.run()
    res_eki = orch_eki.evaluate_locked_vault("test", X_te, y_te)

    # Arm B: Full H-ASA (Warm Crystal + ParallelEKI + Tier 3 Consolidator)
    sess_full = SANSession(X_tr, y_tr, X_sc, y_sc, seed=42)
    orch_full = HASAOrchestrator(
        mission,
        X_train=X_tr, y_train=y_tr, X_screen=X_sc, y_screen=y_sc, X_confirm=X_cf, y_confirm=y_cf,
        asa_worker=SymbolicASAWorker(sess_full, rounds_per_dispatch=4, warm_start_ridge_block=True),
        parallel_eki_worker=ParallelEKIScoutWorker(pillars),
        consolidator=CrystalFluidConsolidator(),
    )
    orch_full.run()
    res_full = orch_full.evaluate_locked_vault("test", X_te, y_te)

    assert res_full["f45"]["mae"] < res_eki["f45"]["mae"] - 0.05


# ---------------------------------------------------------------------------
# Fix 2: WT-identity-free StatePotential (Symbolic & Neural) + All-Pairs + Tobit
# ---------------------------------------------------------------------------

def test_tobit_nll_analytical_gradient_matches_finite_diff():
    rng = np.random.default_rng(404)
    mu = np.array([-3.0, -1.0, 0.2, 1.5, 4.0, 28.0])
    y = np.array([-2.5, -1.2, 0.5, 1.2, 1.5, -3.0])
    censor = np.array([-1, 0, 0, 1, 1, -1], dtype=np.int8)
    w = np.array([1.0, 1.0, 0.5, 1.0, 0.5, 1.0])
    log_sig = math.log(0.75)

    loss0, g_mu, g_lsig = tobit_nll_and_grad(mu, y, censor, math.exp(log_sig), sample_weight=w)
    eps = 1e-6
    for i in range(len(mu)):
        m_p = mu.copy(); m_p[i] += eps
        m_m = mu.copy(); m_m[i] -= eps
        lp, _, _ = tobit_nll_and_grad(m_p, y, censor, math.exp(log_sig), sample_weight=w)
        lm, _, _ = tobit_nll_and_grad(m_m, y, censor, math.exp(log_sig), sample_weight=w)
        fd = (lp - lm) / (2.0 * eps)
        assert abs(fd - g_mu[i]) < 1e-5, f"mu[{i}] grad mismatch: fd={fd}, ana={g_mu[i]}"

    lp_s, _, _ = tobit_nll_and_grad(mu, y, censor, math.exp(log_sig + eps), sample_weight=w)
    lm_s, _, _ = tobit_nll_and_grad(mu, y, censor, math.exp(log_sig - eps), sample_weight=w)
    fd_s = (lp_s - lm_s) / (2.0 * eps)
    assert abs(fd_s - g_lsig) / max(abs(fd_s), 1.0) < 1e-6


def test_state_potential_exact_symmetry_cycle_closure_and_tobit_recovery():
    rng = np.random.default_rng(505)
    n_sites = 60
    n_states = 8
    d_c, d_s = 4, 5
    # Generate per-site contexts and state descriptors
    site_ctx = rng.normal(size=(n_sites, d_c))
    state_vecs = rng.normal(size=(n_states, d_s))
    w_lin = rng.normal(scale=0.6, size=d_s)
    W_int = rng.normal(scale=0.45, size=(d_c, d_s))

    def _true_energy(c: np.ndarray, s: np.ndarray) -> np.ndarray:
        return (s @ w_lin) + np.sum((c @ W_int) * s, axis=1)

    # Skewed WT-like sampling: pick near-optimal state A at each site so 85%+ of mutations are negative!
    sids, C_l, Sa_l, Sb_l, y_true_l = [], [], [], [], []
    for i in range(n_sites):
        energies = np.array([float(_true_energy(site_ctx[i:i+1], state_vecs[a:a+1])[0]) for a in range(n_states)])
        wt = int(np.argmax(energies))  # WT is highest stability -> all mutations destabilizing!
        for mut in range(n_states):
            if mut == wt:
                continue
            sids.append(i)
            C_l.append(site_ctx[i])
            Sa_l.append(state_vecs[wt])
            Sb_l.append(state_vecs[mut])
            y_true_l.append(float(energies[mut] - energies[wt]))

    C = np.asarray(C_l)
    Sa = np.asarray(Sa_l)
    Sb = np.asarray(Sb_l)
    y_unc = np.asarray(y_true_l) + rng.normal(scale=0.15, size=len(y_true_l))
    # Apply left censoring at -2.0 (simulating MegaScale proteolysis floor!)
    y_cens = np.maximum(y_unc, -2.0)

    # Check all-pairs dataset exact 50/50 stabilizing balance
    ds = build_all_pairs_site_dataset(sids, C, Sa, Sb, y_cens, tobit_bounds=(-2.0, None))
    assert abs(ds.stabilizing_fraction - 0.5) < 1e-9
    assert abs(float(np.mean(ds.y))) < 1e-12
    assert ds.n_mutant_pairs > 0

    # Fit SymbolicStatePotential with Tobit vs without Tobit
    sym_tobit = SymbolicStatePotential(ridge_alpha=1.0, tobit_bounds=(-2.0, None), all_pairs=True)
    sym_tobit.fit(C, Sa, Sb, y_cens, site_ids=sids)
    sym_tobit.fit_symmetric_sigma(C, Sa, Sb, y_cens)

    sym_naive = SymbolicStatePotential(ridge_alpha=1.0, tobit_bounds=None, all_pairs=False)
    sym_naive.fit(C, Sa, Sb, y_cens, site_ids=sids)

    # 1. Exact 0.000000 self-bias, antisymmetry, and thermodynamic cycle closure
    p_self = sym_tobit.predict(C, Sa, Sa)
    p_fwd = sym_tobit.predict(C, Sa, Sb)
    p_rev = sym_tobit.predict(C, Sb, Sa)
    sig_fwd = sym_tobit.predict_sigma(C, Sa, Sb)
    sig_rev = sym_tobit.predict_sigma(C, Sb, Sa)
    assert float(np.max(np.abs(p_self))) < 1e-12
    assert float(np.max(np.abs(p_fwd + p_rev))) < 1e-12
    assert float(np.max(np.abs(sig_fwd - sig_rev))) < 1e-12

    # Hess's law cycle closure: (A->B) + (B->C) == (A->C)
    Sc = state_vecs[(np.arange(len(C)) + 3) % n_states]
    cyc_err = sym_tobit.predict(C, Sa, Sb) + sym_tobit.predict(C, Sb, Sc) - sym_tobit.predict(C, Sa, Sc)
    assert float(np.max(np.abs(cyc_err))) < 1e-12

    # 2. Tobit + all-pairs recovers true uncensored latent ddG more accurately than uncensored fit!
    mae_tobit_latent = float(np.mean(np.abs(y_true_l - p_fwd)))
    mae_naive_latent = float(np.mean(np.abs(y_true_l - sym_naive.predict(C, Sa, Sb))))
    assert mae_tobit_latent < mae_naive_latent

    # 3. NeuralStatePotential also achieves exact 0.000000 self-bias & antisymmetry
    nn_pot = NeuralStatePotential(
        hidden_dim=32, n_seeds=2, epochs=12, batch_size=128,
        tobit_bounds=(-2.0, None), all_pairs=True, device="cpu", seed=7,
    )
    nn_pot.fit(C, Sa, Sb, y_cens, site_ids=sids, val_screen=(C, Sa, Sb, y_cens))
    mu_self, _ = nn_pot.predict_with_sigma(C[:20], Sa[:20], Sa[:20])
    mu_f, s_f = nn_pot.predict_with_sigma(C[:20], Sa[:20], Sb[:20])
    mu_r, s_r = nn_pot.predict_with_sigma(C[:20], Sb[:20], Sa[:20])
    assert float(np.max(np.abs(mu_self))) < 1e-6
    assert float(np.max(np.abs(mu_f + mu_r))) < 1e-6
    assert float(np.max(np.abs(s_f - s_r))) < 1e-6


# ---------------------------------------------------------------------------
# Fix 3: Residual Hypersphere Artifact Discovery & NuisanceFactorizedModel
# ---------------------------------------------------------------------------

def test_hypersphere_artifact_gigo_safe_and_reverses_negative_transfer():
    rng = np.random.default_rng(606)
    # 1. Pure noise residuals must shrink to exact 0.0 inside noise hypersphere (GIGO-safe!)
    r_noise = rng.normal(size=500)
    X_nuis_noise = rng.normal(size=(500, 12))
    pred_n, w_n, rep_n = discover_residual_artifacts_hypersphere(r_noise, X_nuis_noise, sphere_gamma=2.5)
    assert rep_n.shrinkage_factor == 0.0
    assert float(np.max(np.abs(w_n))) == 0.0
    assert float(np.max(np.abs(pred_n))) == 0.0

    # 2. Cross-assay transfer: training assay has strong correlated surface/proteolysis nuisance
    #    that flips sign in the target OOD assay (simulating MegaScale -> Domainome negative transfer!)
    n_tr, n_ood = 1500, 800
    u_tr = rng.normal(size=(n_tr, 4))
    u_ood = rng.normal(size=(n_ood, 4))
    # Nuisance feature z0 is correlated with u[:, 0] (like surface K/R cleavage correlated with charge/hydropathy!)
    z_tr = np.column_stack([0.75 * u_tr[:, 0] + 0.65 * rng.normal(size=n_tr), rng.normal(size=(n_tr, 3))])
    z_ood = np.column_stack([0.75 * u_ood[:, 0] + 0.65 * rng.normal(size=n_ood), rng.normal(size=(n_ood, 3))])

    w_univ_true = np.array([0.8, -0.7, 0.5, -0.4])
    y_tr = (u_tr @ w_univ_true) - 1.6 * z_tr[:, 0] + 0.5 * z_tr[:, 1] + 0.2 * rng.normal(size=n_tr)
    # Target OOD assay has NO trypsin cleavage (or opposite sign!)
    y_ood = (u_ood @ w_univ_true) + 0.2 * rng.normal(size=n_ood)

    # Naive universal-only ridge gets contaminated by -1.6 * 0.75 = -1.2 bias on u[:, 0]!
    w_naive = np.linalg.solve(u_tr.T @ u_tr + 1.0 * np.eye(4), u_tr.T @ y_tr)
    pred_naive_ood = u_ood @ w_naive

    # NuisanceFactorizedModel absorbs z_tr during training and drops g_nuis cleanly at inference!
    nf = NuisanceFactorizedModel(univ_ridge_alpha=1.0, nuis_ridge_alpha=5.0, sphere_gamma=2.0)
    nf.fit(u_tr, z_tr, y_tr, nuis_names=["surface_KR", "term_flex", "noise1", "noise2"])
    pred_nf_ood = nf.predict_universal(u_ood)

    assert nf.artifact_report_ is not None and nf.artifact_report_.shrinkage_factor > 0.5
    mae_naive = float(np.mean(np.abs(y_ood - pred_naive_ood)))
    mae_nf = float(np.mean(np.abs(y_ood - pred_nf_ood)))
    assert mae_nf < 0.35 * mae_naive, f"Expected NuisanceFactorized ({mae_nf:.4f}) << naive ({mae_naive:.4f}) on OOD assay!"


def test_continuous_kantorovich_group_mixer_and_tier3_integration():
    """Verify Red Plenty continuous-regression Kantorovich mixer protects worst-case groups,
    rejects harmful priors, preserves exact 0.000 symmetry, and integrates cleanly in Tier 3."""
    from san.hasa import (
        apply_kantorovich_continuous_mixer,
        fit_kantorovich_continuous_mixer,
    )

    rng = np.random.default_rng(707)
    # 6 groups: secondary pillar improves ALL groups slightly (orthogonal noise reduction)
    groups = np.repeat(np.arange(6), 60)
    y = rng.normal(0.0, 1.5, size=len(groups))
    p_fluid = y + rng.normal(0.0, 0.55, size=len(groups))
    p_crys = y + rng.normal(0.0, 0.65, size=len(groups))
    mix = fit_kantorovich_continuous_mixer(p_fluid, p_crys, y, groups=groups)
    assert not mix.prior_rejected
    assert 0.15 <= mix.alpha_star <= 0.70
    assert mix.mixed_obj_mse < mix.primary_obj_mse

    # Harmful / inverted secondary pillar on worst group must be rejected (alpha_star -> 0)
    p_poison = y.copy()
    p_poison[groups == 5] = -y[groups == 5] + 4.0  # destroys worst cluster!
    mix_bad = fit_kantorovich_continuous_mixer(p_fluid, p_poison, y, groups=groups, worst_group_weight=0.5)
    assert mix_bad.alpha_star < 0.25

    # Tier-3 CrystalFluidConsolidator proposes HASA_CrystalFluid_KantorovichGroup when groups_screen is passed
    z_self = np.zeros(len(y), dtype=np.float64)
    fl_prop = PillarProposal("Fluid", "2B_parallel_eki_scout", p_fluid, p_fluid, pred_self_mutation=z_self)
    cr_prop = PillarProposal("Crystal", "2A_symbolic_asa", p_crys, p_crys, pred_self_mutation=z_self)
    cons_props, _ = CrystalFluidConsolidator().consolidate(cr_prop, fl_prop, y, cycle_idx=2, groups_screen=groups)
    k_props = [p for p in cons_props if "KantorovichGroup" in p.name]
    assert len(k_props) == 1
    assert k_props[0].pred_self_mutation is not None and float(np.max(np.abs(k_props[0].pred_self_mutation))) == 0.0
    assert np.allclose(k_props[0].pred_screen, apply_kantorovich_continuous_mixer(mix, p_fluid, p_crys))


# ---------------------------------------------------------------------------
# H-ASA v0.5.1 Fixes (Exposed by Blind Mission 2 v0.5.0 Audit)
# ---------------------------------------------------------------------------

def test_state_potential_asa_worker_passes_strict_symmetry_gate_in_orchestrator():
    """Verify StatePotentialASAWorker runs natively as Tier 2A Crystal under strict
    require_zero_self_bias=True & require_antisymmetry=True, anchoring the shadow and
    consolidating cleanly in Tier 3 without being forced into Tier 2B."""
    from san.hasa import StatePotentialASAWorker

    rng = np.random.default_rng(801)
    d_c, d_s = 3, 4

    def _pack(n: int) -> Tuple[np.ndarray, np.ndarray]:
        c = rng.normal(size=(n, d_c))
        sa = rng.normal(size=(n, d_s))
        sb = rng.normal(size=(n, d_s))
        X = np.hstack([c, sa, sb])
        # Exact state potential E(c, s) = s0 - 0.8*s1 + 0.7*c0*s0 - 0.5*c1*s2
        e_a = sa[:, 0] - 0.8 * sa[:, 1] + 0.7 * c[:, 0] * sa[:, 0] - 0.5 * c[:, 1] * sa[:, 2]
        e_b = sb[:, 0] - 0.8 * sb[:, 1] + 0.7 * c[:, 0] * sb[:, 0] - 0.5 * c[:, 1] * sb[:, 2]
        y = (e_b - e_a) + 0.25 * rng.normal(size=n)
        return X, y

    X_tr, y_tr = _pack(400)
    X_sc, y_sc = _pack(250)
    X_cf, y_cf = _pack(250)
    X_te, y_te = _pack(250)

    def _extract(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return X[:, :d_c], X[:, d_c : d_c + d_s], X[:, d_c + d_s :]

    asa_sp = StatePotentialASAWorker(
        _extract,
        model_kwargs={"ridge_alpha": 1.0, "all_pairs": True, "seed": 11},
        struct_bits=10.0,
        name="Crystal_StatePot",
    )

    # Orthogonal external Fluid pillar (also exact 0.000 self-bias, missing c1*s2 term but lower noise on c0*s0)
    def _fluid_fn(X: np.ndarray) -> np.ndarray:
        c, sa, sb = _extract(X)
        return (sb[:, 0] - sa[:, 0]) - 0.8 * (sb[:, 1] - sa[:, 1]) + 0.7 * c[:, 0] * (sb[:, 0] - sa[:, 0])

    z_cf = np.zeros(len(y_cf), dtype=np.float64)
    eki_worker = ParallelEKIScoutWorker(
        [ExternalEKIPillar("Fluid_Partial", _fluid_fn, struct_bits=6.0, pred_self_mutation=z_cf)],
        zero_intercept=True,
    )

    mission = MissionSpec(
        mission_name="v051_state_potential_tier2a",
        objective="strict zero-self-bias Crystal in Tier 2A",
        require_zero_self_bias=True,
        require_antisymmetry=True,
        max_overfit_flags=None,
        max_cycles=5,
        eki_resistance_bits=0.0,
    )
    orch = HASAOrchestrator(
        mission,
        X_train=X_tr, y_train=y_tr, X_screen=X_sc, y_screen=y_sc, X_confirm=X_cf, y_confirm=y_cf,
        asa_worker=asa_sp,
        parallel_eki_worker=eki_worker,
        consolidator=CrystalFluidConsolidator(),
    )
    rep = orch.run()
    assert rep.crystal_name is not None and rep.crystal_name.startswith("Crystal_StatePot")
    assert rep.prior_independent_shadow_name is not None and rep.prior_independent_shadow_name.startswith("Crystal_StatePot")
    # Crystal accepted natively on Cycle 1 under strict symmetry gates!
    ev_c1 = [e for e in rep.evaluations if e.role == "2A_symbolic_asa"][0]
    assert ev_c1.accepted is True
    assert "wt_self_mutation_bias" not in ev_c1.overfit_flags
    assert "antisymmetry_violation" not in ev_c1.overfit_flags
    res_te = orch.evaluate_locked_vault("test", X_te, y_te)
    assert res_te["f45"]["r2"] > 0.90


def test_ltv_missing_sigma_heteroscedastic_proxy_prevents_dilution():
    """Verify law_of_total_variance_sigma fits a sign-symmetric heteroscedastic proxy for
    pillars with sigma_fn=None instead of diluting sibling heteroscedastic sigmas with a flat MSE."""
    from san.core.types import Prediction, UncertaintyEstimate

    rng = np.random.default_rng(802)
    n_sc, n_cf = 800, 800
    x_sc = rng.normal(size=(n_sc, 3))
    x_cf = rng.normal(size=(n_cf, 3))

    # Strong magnitude-dependent heteroscedasticity (like buried-core large |ddG| mutations!)
    def _signal(X: np.ndarray) -> np.ndarray:
        return 1.8 * X[:, 0] - 0.9 * X[:, 1]

    def _noise_sd(X: np.ndarray) -> np.ndarray:
        return 0.15 + 0.55 * np.abs(_signal(X))

    y_sc = _signal(x_sc) + rng.normal(size=n_sc) * _noise_sd(x_sc)
    y_cf = _signal(x_cf) + rng.normal(size=n_cf) * _noise_sd(x_cf)

    # Pillar 1: accurate with sharp heteroscedastic sigma_fn
    p1_fn = lambda X: 1.8 * X[:, 0] - 0.7 * X[:, 1]
    s1_fn = lambda X: _noise_sd(X)
    # Pillar 2: complementary auxiliary pillar with sigma_fn=None (like MGnify_dG_FiniteDiff!)
    p2_fn = lambda X: 1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.5 * X[:, 2]

    w = np.array([0.65, 0.35])
    ens_sc = w[0] * p1_fn(x_sc) + w[1] * p2_fn(x_sc)
    ens_cf = w[0] * p1_fn(x_cf) + w[1] * p2_fn(x_cf)

    sig_sc, sig_cf, sig_fn, _ = law_of_total_variance_sigma(
        y_sc,
        [p1_fn(x_sc), p2_fn(x_sc)],
        [p1_fn(x_cf), p2_fn(x_cf)],
        [s1_fn(x_sc), None],
        [s1_fn(x_cf), None],
        w,
        ens_sc,
        ens_cf,
        predictor_fns=[p1_fn, p2_fn],
        sigma_fns=[s1_fn, None],
    )
    assert sig_fn is not None
    assert np.allclose(sig_fn(x_cf), sig_cf, atol=1e-10)
    # Sign-symmetry invariance: flipping X -> -X flips mu -> -mu while sigma(-X) == sigma(X)!
    assert np.allclose(sig_fn(-x_cf), sig_cf, atol=1e-10)

    # Compare against old flat homoscedastic fallback for Pillar 2
    fb_mse2 = float(np.mean((y_sc - p2_fn(x_sc)) ** 2))
    mu_b_cf = ens_cf
    ep_cf = w[0] * (p1_fn(x_cf) - mu_b_cf) ** 2 + w[1] * (p2_fn(x_cf) - mu_b_cf) ** 2
    raw_old_sc = w[0] * s1_fn(x_sc) ** 2 + w[1] * fb_mse2 + (
        w[0] * (p1_fn(x_sc) - ens_sc) ** 2 + w[1] * (p2_fn(x_sc) - ens_sc) ** 2
    )
    c_old = float(np.sqrt(np.mean(((y_sc - ens_sc) ** 2) / raw_old_sc)))
    sig_old_cf = c_old * np.sqrt(w[0] * s1_fn(x_cf) ** 2 + w[1] * fb_mse2 + ep_cf)

    nll_new = _gaussian_nll_bits(y_cf, ens_cf, sig_cf)
    nll_old = _gaussian_nll_bits(y_cf, ens_cf, sig_old_cf)
    f45_new = evaluate_predictor_f45(
        lambda _x: Prediction(mean=ens_cf, uncertainty=UncertaintyEstimate(total_std=sig_cf)),
        x_cf, y_cf, cat_threshold=1.5,
    )
    f45_old = evaluate_predictor_f45(
        lambda _x: Prediction(mean=ens_cf, uncertainty=UncertaintyEstimate(total_std=sig_old_cf)),
        x_cf, y_cf, cat_threshold=1.5,
    )
    assert nll_new < nll_old - 0.05, f"Expected heteroscedastic proxy NLL ({nll_new:.4f}) < flat fallback ({nll_old:.4f})"
    assert f45_new["cat_detection_auroc"] >= f45_old["cat_detection_auroc"] - 0.005
    assert f45_new["cat_detection_auroc"] > 0.84


def test_nuisance_collinearity_guard_blocks_universal_signal_theft():
    """Verify NuisanceFactorizedModel detects and orthogonalizes collinear nuisance columns
    (e.g. surf_d_hydro overlapping universal d_hydro) so g_nuis cannot steal universal signal."""
    rng = np.random.default_rng(803)
    n_tr, n_te = 1200, 600
    Xu_tr = rng.normal(size=(n_tr, 4))
    Xu_te = rng.normal(size=(n_te, 4))
    w_true = np.array([1.2, -0.9, 0.6, -0.5])

    # X_nuis[:, 0] is a near-duplicate of Xu[:, 0] (R^2 ~ 0.96 -> accidental universal signal theft!)
    # X_nuis[:, 1] is a genuine orthogonal assay artifact present ONLY during training!
    Xn_tr = np.column_stack([
        Xu_tr[:, 0] + 0.15 * rng.normal(size=n_tr),
        rng.normal(size=n_tr),
    ])
    y_tr = (Xu_tr @ w_true) + 1.1 * Xn_tr[:, 1] + 0.2 * rng.normal(size=n_tr)
    # OOD target assay has NO Xn[:, 1] artifact — only pure universal signal Xu @ w_true!
    y_te = (Xu_te @ w_true) + 0.2 * rng.normal(size=n_te)

    nf_guarded = NuisanceFactorizedModel(
        univ_ridge_alpha=50.0, nuis_ridge_alpha=2.0, sphere_gamma=2.0,
        orthogonalize_collinear_nuisance=True, max_collinearity_r2=0.75,
    )
    nf_guarded.fit(Xu_tr, Xn_tr, y_tr, nuis_names=["collinear_hydro_dup", "true_assay_nuis"])

    nf_unguarded = NuisanceFactorizedModel(
        univ_ridge_alpha=50.0, nuis_ridge_alpha=2.0, sphere_gamma=2.0,
        orthogonalize_collinear_nuisance=False,
    )
    nf_unguarded.fit(Xu_tr, Xn_tr, y_tr, nuis_names=["collinear_hydro_dup", "true_assay_nuis"])

    assert nf_guarded.collinearity_report_ is not None
    assert nf_guarded.collinearity_report_["nuisance_signal_theft_warning"] is True
    assert "collinear_hydro_dup" in nf_guarded.collinearity_report_["orthogonalized_features"]
    assert "true_assay_nuis" not in nf_guarded.collinearity_report_["orthogonalized_features"]

    mae_guarded = float(np.mean(np.abs(y_te - nf_guarded.predict_universal(Xu_te))))
    mae_unguarded = float(np.mean(np.abs(y_te - nf_unguarded.predict_universal(Xu_te))))
    assert mae_guarded < mae_unguarded - 0.15, (
        f"Guarded NuisanceFactorized ({mae_guarded:.4f}) should prevent signal theft vs unguarded ({mae_unguarded:.4f})"
    )
