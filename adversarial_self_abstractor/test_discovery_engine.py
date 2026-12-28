"""Unit and integration tests for `adversarial_self_abstractor.discovery_engine`."""
from __future__ import annotations

import numpy as np

from adversarial_self_abstractor.discovery_engine import (
    DiscriminatorArena,
    ExperimentalDesigner,
    HypothesisPool,
    InterpretableGenerativeModel,
    OperatorTerm,
    ResidualAnalyzer,
    VarianceTerm,
)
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
