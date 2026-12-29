"""Unit and integration tests for `adversarial_self_abstractor.discovery_engine`."""
from __future__ import annotations

import numpy as np

from adversarial_self_abstractor.discovery_engine import (
    DiscriminatorArena,
    DynamicResidualTargetedDiscriminator,
    ExperimentalDesigner,
    HypothesisPool,
    InterpretableGenerativeModel,
    OperatorTerm,
    ResidualAnalyzer,
    ResidualSpaceNeuralMLPDiscriminator,
    ReusableHoldoutGate,
    VarianceTerm,
)
from adversarial_self_abstractor.discovery_engine.dna_adapter import DNADiscriminatorArena
from adversarial_self_abstractor.discovery_engine.synthetic_benchmark import (
    HiddenSyntheticOracle,
    run_synthetic_discovery_benchmark,
)


def test_interpretable_generative_model_and_4way_uncertainty():
    rng = np.random.default_rng(7)
    X_tr = rng.normal(0, 1, size=(250, 3))
    X_tr[:, 1] = 0.96 * X_tr[:, 0] + rng.normal(0, 0.05, size=250)
    y_tr = 1.5 * np.tanh(1.2 * X_tr[:, 0]) + rng.normal(0, 0.25, size=250)
    X_dv = rng.normal(0, 1, size=(120, 3))
    X_dv[:, 1] = 0.96 * X_dv[:, 0] + rng.normal(0, 0.05, size=120)
    y_dv = 1.5 * np.tanh(1.2 * X_dv[:, 0]) + rng.normal(0, 0.25, size=120)

    m0 = InterpretableGenerativeModel(
        terms=[OperatorTerm("tanh", (0,), (1.2, 0.0))],
        variance_terms=[VarianceTerm("abs", 2)],
    ).fit(X_tr, y_tr, seed=0)

    pool = HypothesisPool()
    pool.discover_collinear_rivals(m0, X_tr, y_tr, X_dv, y_dv, seed=0)
    assert len(pool.hypotheses) >= 2, "Should maintain collinear rival hypotheses"

    # On observational data, structural variance is tiny; on decorrelated intervention (x0=+2, x1=-2), structural variance spikes!
    X_obs_q = np.array([[1.5, 1.5, 0.0]])
    X_int_q = np.array([[1.8, -1.8, 0.0]])
    u_obs = pool.decompose_uncertainty(X_obs_q)
    u_int = pool.decompose_uncertainty(X_int_q)
    assert float(u_int.structural_var[0]) > 5.0 * float(u_obs.structural_var[0])
    assert float(u_int.ood_score[0]) > float(u_obs.ood_score[0])

    ac = m0.anti_copying_audit(X_tr, y_tr, X_dv, y_dv, seed=1)
    assert ac["passed_anti_copying"]


def test_discriminator_invention_when_linear_fails():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(0, 1, size=(400, 3))
    X_dv = rng.normal(0, 1, size=(200, 3))
    # Pure symmetric nonlinear + heteroscedastic discrepancy: mean is 0 linearly, so D0 linear fails!
    y_tr = 1.2 * np.sin(2.5 * X_tr[:, 0]) + rng.normal(0, 0.2 + 0.5 * np.abs(X_tr[:, 1]))
    y_dv = 1.2 * np.sin(2.5 * X_dv[:, 0]) + rng.normal(0, 0.2 + 0.5 * np.abs(X_dv[:, 1]))

    m_const = InterpretableGenerativeModel(terms=[OperatorTerm("linear", (2,), ())]).fit(X_tr, y_tr, seed=0)
    arena = DiscriminatorArena(auroc_threshold=0.56, alpha=0.01)
    ev0 = arena.evaluate_active(m_const, X_tr, y_tr, X_dv, y_dv, seed=0)
    assert not ev0["any_succeeded"], f"Expected Stage 0 linear critic to fail on symmetric sin/het, got {ev0}"

    # Invent next discriminators until one succeeds!
    succeeded = False
    while arena.has_unexplored_inventions():
        inv = arena.invent_next_discriminator(m_const, X_tr, y_tr, X_dv, y_dv, seed=1)
        if inv["succeeded"]:
            succeeded = True
            break
    assert succeeded, "Newly invented discriminator should succeed where Stage 0 failed"
    assert len(arena.regression_bank) >= 1


def test_oof_residual_analyzer_and_dossier_fields():
    oracle = HiddenSyntheticOracle(seed=99)
    X_tr = oracle.sample_observational_inputs(350, seed=1)
    y_tr = oracle.observe(X_tr, seed=2)
    X_dv = oracle.sample_observational_inputs(150, seed=3)
    y_dv = oracle.observe(X_dv, seed=4)

    m0 = InterpretableGenerativeModel(terms=[OperatorTerm("linear", (0,), ())]).fit(X_tr, y_tr, seed=0)
    rep = ResidualAnalyzer(n_folds=4).analyze(m0, X_tr, y_tr, X_dv, y_dv, seed=0)
    assert rep.best_oof_r2 > 0.25
    assert len(rep.candidate_mean_terms) >= 1

    pool = HypothesisPool()
    pool.discover_collinear_rivals(m0, X_tr, y_tr, X_dv, y_dv, seed=0)
    dossiers = ExperimentalDesigner().propose_experiments(
        pool, X_tr, noise_floor_diagnosis=rep.noise_floor_diagnosis, batch_size=16, seed=0
    )
    assert len(dossiers) >= 1
    d0 = dossiers[0].to_dict()
    for key in (
        "what_remains_unknown",
        "why_existing_data_cannot_resolve",
        "competing_hypotheses_distinguished",
        "predictions_by_hypothesis",
        "required_measurements",
        "approximate_sample_size",
        "expected_information_gain_bits",
        "expected_uncertainty_reduction",
        "expected_decision_loss_reduction",
        "experimental_cost",
        "falsification_criteria",
    ):
        assert key in d0


def test_full_synthetic_6_cycles_end_to_end():
    rep = run_synthetic_discovery_benchmark(
        out_dir=None, n_train=700, n_dev=300, n_confirm=600, exp_budget=72, seed=2026
    )
    cycles = rep["cycle_verification_summary"]
    assert cycles["cycle1_discriminator_exposes_omitted_mechanism"]
    assert cycles["cycle2_existing_discriminator_fails_and_invented_succeeds"]
    assert cycles["cycle3_oof_residual_analysis_reveals_predictive_structure"]
    assert cycles["cycle4_identifies_unresolvable_question_requiring_new_data"]
    assert cycles["cycle5_proposed_experiments_beat_random_sampling"]
    assert cycles["cycle6_new_observations_improve_recovery_and_calibrated_prediction"]
    assert rep["mechanism_recovery_audit"]["post_experiment"]["mechanisms_recovered_count_out_of_5"] == 5
    assert rep["validation_controls"]["negative_control_real_vs_real_discriminators"]["passed"]
    assert rep["validation_controls"]["negative_control_shuffled_oof_residuals"]["passed"]
    assert rep["validation_controls"]["deliberately_introduced_deficiency"]["passed"]
    assert rep["validation_controls"]["anti_copying_final_model"]["passed_anti_copying"]


def test_dynamic_synthesized_discriminator_and_reusable_holdout_gate():
    rng = np.random.default_rng(123)
    X_tr = rng.normal(0, 1, size=(400, 4))
    X_dv = rng.normal(0, 1, size=(200, 4))
    # Pure 3-way interaction + heteroscedasticity -> zero marginal correlation
    y_tr = 1.4 * X_tr[:, 0] * X_tr[:, 1] * X_tr[:, 2] + rng.normal(0, 0.3 + 0.4 * np.abs(X_tr[:, 3]))
    y_dv = 1.4 * X_dv[:, 0] * X_dv[:, 1] * X_dv[:, 2] + rng.normal(0, 0.3 + 0.4 * np.abs(X_dv[:, 3]))

    m0 = InterpretableGenerativeModel(terms=[OperatorTerm("linear", (0,), ())]).fit(X_tr, y_tr, seed=0)
    y_g_tr = m0.sample_conditional(X_tr, seed=1)
    y_g_dv = m0.sample_conditional(X_dv, seed=2)

    d6 = DynamicResidualTargetedDiscriminator()
    r6 = d6.evaluate(X_tr, y_tr, y_g_tr, X_dv, y_dv, y_g_dv, m0, auroc_threshold=0.56, alpha=0.01, seed=0)
    assert r6.succeeded, f"Dynamic synthesized critic should detect 3-way/het discrepancy, got {r6.to_dict()}"
    assert (0, 1, 2) in r6.diagnostics["synthesized_spec"]["top_triples"]

    d5 = ResidualSpaceNeuralMLPDiscriminator()
    r5 = d5.evaluate(X_tr, y_tr, y_g_tr, X_dv, y_dv, y_g_dv, m0, auroc_threshold=0.56, alpha=0.01, seed=0)
    assert r5.neg_control_passed

    gate = ReusableHoldoutGate(base_margin_nats=1.0, multiplicity_coef=0.35)
    m_before = gate.current_margin_nats(1)
    gate.record_queries(50)
    m_after = gate.current_margin_nats(10)
    assert m_after > m_before


def test_dna_discriminator_arena_positional_signal():
    rng = np.random.default_rng(17)
    bases = np.array(list("ACGT"))
    # Generate 80-bp sequences where real has a strong TSS positional signal at pos 39-40 (C/G) and gen is uniform
    arr_real = rng.integers(0, 4, size=(400, 80))
    arr_real[:, 39] = 1  # C
    arr_real[:, 40] = 2  # G
    arr_gen = rng.integers(0, 4, size=(400, 80))
    real_s = ["".join(bases[row]) for row in arr_real]
    gen_s = ["".join(bases[row]) for row in arr_gen]

    arena = DNADiscriminatorArena(auroc_threshold=0.55, alpha=0.01)
    res = arena.evaluate_all(real_s[:250], gen_s[:250], real_s[250:], gen_s[250:], stranded=True, seed=0)
    assert res["DNA_D1_PositionalProfileGBDT"]["auroc"] > 0.90
    assert res["DNA_D1_PositionalProfileGBDT"]["succeeded"]
    assert abs(res["DNA_D1_PositionalProfileGBDT"]["neg_control_auroc"] - 0.5) < 0.12


def test_epistatic_operators_and_catastrophic_metrics():
    from adversarial_self_abstractor.discovery_engine.epistatic_powerlaw_benchmark import (
        HiddenPowerLawEpistaticOracle,
        compute_epistatic_and_catastrophic_metrics,
    )

    oracle = HiddenPowerLawEpistaticOracle(seed=77)
    X_co, masks = oracle.sample_interventional_and_rare_confirmation(300, seed=78)
    y_clean = oracle.true_mean_noiseless(X_co)
    y_obs = oracle.observe(X_co, seed=79)

    # Exact mechanistic model using new epistatic operators recovers noiseless truth exactly
    exact_terms = [
        OperatorTerm("prod", (0, 1), ()),
        OperatorTerm("prod", (2, 3), ()),
        OperatorTerm("repression", (4, 5), (4.0,)),
        OperatorTerm("and_not_triple", (6, 7, 8), ()),
        OperatorTerm("linear", (9,), ()),
        OperatorTerm("linear", (10,), ()),
        OperatorTerm("linear", (11,), ()),
        OperatorTerm("linear", (12,), ()),
        OperatorTerm("prod", (13, 14), ()),
        OperatorTerm("prod", (15, 16), ()),
    ]
    X_tr = oracle.sample_observational_inputs(600, seed=80)
    y_tr = oracle.observe(X_tr, seed=81)
    m = InterpretableGenerativeModel(terms=exact_terms).fit(X_tr, y_tr, seed=0)
    met = compute_epistatic_and_catastrophic_metrics(y_obs, y_clean, m.predict_mean(X_co), masks)
    assert met["noiseless_r2"] > 0.995
    assert met["catastrophic_error_rate_gt1p5"] == 0.0


def test_wu2016_gb1_four_site_model_and_f45_metrics():
    from adversarial_self_abstractor.discovery_engine.wu2016_gb1_benchmark import (
        EpistaticExtrapolationCalibrator,
        FourSiteEpistaticModel,
        compute_3way_novelty,
        compute_f45_gb1_metrics,
        encode_4site_compact_phys,
        encode_4site_features,
    )

    rng = np.random.default_rng(31)
    X_idx = rng.integers(0, 20, size=(120, 4), dtype=np.int64)
    assert encode_4site_features(X_idx).shape == (120, 100)
    assert encode_4site_compact_phys(X_idx).shape == (120, 20)
    nov_va = compute_3way_novelty(X_idx[:80], X_idx[80:100])
    nov_te = compute_3way_novelty(X_idx[:80], X_idx[100:])
    assert np.all((nov_te >= 0.0) & (nov_te <= 1.0))

    # Synthetic positive heavy-tailed fitness with a strong pairwise epistatic peak
    y = np.maximum(0.0, 0.3 * (X_idx[:, 0] == 1) + 0.3 * (X_idx[:, 1] == 2) + 3.8 * ((X_idx[:, 0] < 5) & (X_idx[:, 1] < 5)))
    m0 = FourSiteEpistaticModel(order=0).fit_data(X_idx[:80], y[:80], X_idx[80:100], y[80:100], epochs=40, seed=0, device="cpu")
    m3 = FourSiteEpistaticModel(order=3).fit_data(X_idx[:80], y[:80], X_idx[80:100], y[80:100], epochs=40, seed=0, device="cpu")
    p0 = m0.predict(X_idx[100:])
    p3_va = m3.predict(X_idx[80:100])
    p3 = m3.predict(X_idx[100:])
    cal = EpistaticExtrapolationCalibrator().fit(y[80:100], p3_va, np.full_like(p3_va, 0.05), nov_va)
    v_te = cal.predict_var(p3, np.full_like(p3, 0.05), nov_te)
    assert np.all(v_te > 0.0)
    met = compute_f45_gb1_metrics(y[100:], p3, p0, pred_var_te=v_te)
    for key in (
        "overall_r",
        "overall_r2",
        "catastrophic_error_rate_gt1p5",
        "p99_abs_error",
        "top100_peak_recall_at_200",
        "confirm_nll_bits",
        "cov_95",
    ):
        assert key in met


def test_epistatic_dna_pwm_oracle_and_syntax_features():
    from adversarial_self_abstractor.discovery_engine.epistatic_dna_pwm_benchmark import (
        HiddenPowerLawDNAOracle,
        extract_dna_syntax_features,
    )

    oracle = HiddenPowerLawDNAOracle(seq_len=120, sigma=0.2, seed=19)
    seqs, y_obs, y_clean, masks = oracle.sample_sequences(100, seed=21, interventional=True)
    assert len(seqs) == 100
    assert all(len(s) == 120 for s in seqs)
    X, names = extract_dna_syntax_features(seqs)
    assert X.shape == (100, 33)
    assert "M0" in names and "prox_M0_M1" in names and "prox_M2_M3" in names
    assert masks["spacing_gated_dimer"].sum() > 0
    assert masks["three_tf_and_not"].sum() > 0
    assert masks["rare_catastrophic_dimer"].sum() > 0
    assert np.isfinite(y_obs).all() and np.isfinite(y_clean).all()


def test_denovo_residual_kmer_mining_and_pos_order2_bridge():
    from adversarial_self_abstractor.discovery_engine.denovo_epistatic_dna_benchmark import (
        extract_denovo_dna_features,
        mine_denovo_motifs_from_residuals,
    )
    from adversarial_self_abstractor.discovery_engine.epistatic_dna_pwm_benchmark import (
        HiddenPowerLawDNAOracle,
    )
    from adversarial_self_abstractor.genint_syntax_ext import (
        _bridge_pos_specific_order2,
        _fit_bg_mixture,
        _fit_pos_specific_bg,
    )

    # 1. Verify de novo residual miner discovers hidden motifs without any motif list
    oracle = HiddenPowerLawDNAOracle(seq_len=120, sigma=0.2, seed=55)
    seqs, y_obs, _, _ = oracle.sample_sequences(600, seed=56, interventional=False)
    found = mine_denovo_motifs_from_residuals(seqs, y_obs - float(np.mean(y_obs)), [])
    assert len(found) >= 4
    X_dn, names_dn, pp = extract_denovo_dna_features(seqs[:50], [d["consensus"] for d in found], prox_top_k=4)
    X_dn2, _, _ = extract_denovo_dna_features(seqs[50:80], [d["consensus"] for d in found], prox_pairs=pp)
    assert X_dn.shape[1] == X_dn2.shape[1] == len(names_dn)

    # 2. Verify GC-stratified position-specific order-2 exact forward-backward bridge preserves fixed sites
    rng = np.random.default_rng(13)
    codes = [rng.integers(0, 4, size=30, dtype=np.uint8) for _ in range(120)]
    bg_mix = _fit_bg_mixture(codes, markov_order=2, bg_components=3, both_strands=False)
    pos_bg = _fit_pos_specific_bg(codes, pseudocount=1.0, markov_order=2, bg_mix=bg_mix)
    assert pos_bg["order"] == 2 and pos_bg["trans2"] is not None
    assert pos_bg["clusters"] is not None and len(pos_bg["clusters"]) == 3

    fixed = np.full((16, 30), 4, dtype=np.uint8)
    fixed[:, 5:10] = np.array([0, 1, 2, 3, 1], dtype=np.uint8)
    fixed[:, 20:24] = np.array([3, 3, 0, 2], dtype=np.uint8)
    sampled = _bridge_pos_specific_order2(rng, fixed, pos_bg["mono"], pos_bg["trans"], pos_bg["trans2"])
    assert sampled.shape == (16, 30)
    assert np.all((sampled >= 0) & (sampled <= 3))
    assert np.all(sampled[:, 5:10] == fixed[:, 5:10])
    assert np.all(sampled[:, 20:24] == fixed[:, 20:24])
