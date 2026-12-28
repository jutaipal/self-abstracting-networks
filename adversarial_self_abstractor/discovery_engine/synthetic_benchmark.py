"""Section 7 Synthetic Scientific Discovery Benchmark & Strictly Isolated Independent Evaluator.

Ground truth (`HiddenSyntheticOracle`) is NEVER passed to the discovery system; it is
accessible ONLY to `IndependentEvaluator`.

Hidden ground-truth system (6 observed variables x0..x5 + 1 unobserved latent variable u):
  - M1 (underdetermined in D0 due to collinearity x1 ~ 0.97*x0):  1.6 * tanh(1.2 * x0)
  - M2 (concealed oscillatory mechanism):                        0.95 * sin(2.3 * x2)
  - M3 (concealed bilinear interaction):                         0.85 * x2 * x3
  - M4 (rare localized corner interaction, ~3-4% of data):       2.6 * sigma(8*(x3-1.10))*sigma(8*(x4-1.10))
  - M5 (missing / unobserved latent variable u ~ N(0,1)):        0.45 * u
  - Noise: measurement noise sigma_meas = 0.16 + heteroscedastic intrinsic stochasticity
    sigma_het(x4) = 0.78 * max(0, |x4| - 0.6)

Evaluates all 6 required cycles + negative controls + deliberately introduced deficiency test
+ uncertainty calibration + prospective matched-budget active-learning baseline comparison.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import kstest, norm

from .controller import ActionType, RecursiveDiscoveryController
from .discriminator_arena import DiscriminatorArena
from .experimental_design import compare_active_learning_baselines
from .generative_model import HypothesisPool, InterpretableGenerativeModel, OperatorTerm
from .residual_analyzer import ResidualAnalyzer


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class HiddenSyntheticOracle:
    """Opaque ground-truth experimental system (inaccessible to the discovery engine)."""

    def __init__(self, seed: int = 2026):
        self._rng = np.random.default_rng(seed)
        self.n_vars = 6
        self.var_names = ["x0", "x1", "x2", "x3", "x4", "x5"]
        self.domain_bounds = (-2.5, 2.5)
        self.sigma_meas = 0.16
        self.sigma_latent_u = 0.45

    def _true_mean_noiseless(self, X: np.ndarray) -> np.ndarray:
        x0, x2, x3, x4 = X[:, 0], X[:, 2], X[:, 3], X[:, 4]
        m1 = 1.6 * np.tanh(1.2 * x0)
        m2 = 0.95 * np.sin(2.3 * x2)
        m3 = 0.85 * x2 * x3
        m4_rare = 2.6 * _sigmoid(8.0 * (x3 - 1.10)) * _sigmoid(8.0 * (x4 - 1.10))
        return (m1 + m2 + m3 + m4_rare).astype(np.float64)

    def _true_heteroscedastic_sd(self, X: np.ndarray) -> np.ndarray:
        x4 = X[:, 4]
        het = 0.78 * np.maximum(0.0, np.abs(x4) - 0.6)
        return np.sqrt(self.sigma_meas ** 2 + het ** 2)

    def _true_total_irreducible_var_given_X(self, X: np.ndarray) -> np.ndarray:
        sd_eps = self._true_heteroscedastic_sd(X)
        return (sd_eps ** 2 + self.sigma_latent_u ** 2).astype(np.float64)

    def sample_observational_inputs(self, n: int, seed: int) -> np.ndarray:
        """Initial observational regime D0 where x0 and x1 are strongly collinear (underdetermined!)."""
        rng = np.random.default_rng(seed)
        X = rng.normal(0.0, 1.0, size=(n, self.n_vars))
        # Strong collinearity: x1 tracks x0 closely in observational data
        X[:, 1] = 0.97 * X[:, 0] + rng.normal(0.0, 0.06, size=n)
        return np.clip(X, self.domain_bounds[0], self.domain_bounds[1])

    def sample_interventional_inputs(self, n: int, seed: int) -> np.ndarray:
        """Independent interventional confirmation regime breaking x0~x1 collinearity + covering rare corners."""
        rng = np.random.default_rng(seed)
        n_uni = int(0.8 * n)
        n_rare = n - n_uni
        X_u = rng.uniform(self.domain_bounds[0], self.domain_bounds[1], size=(n_uni, self.n_vars))
        # Ensure rare corner (x3 > 1.1, x4 > 1.1) is represented in interventional confirmation
        X_r = rng.uniform(self.domain_bounds[0], self.domain_bounds[1], size=(n_rare, self.n_vars))
        X_r[:, 3] = rng.uniform(1.15, 2.3, size=n_rare)
        X_r[:, 4] = rng.uniform(1.15, 2.3, size=n_rare)
        return np.vstack([X_u, X_r])

    def observe(self, X: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
        """Query noisy experimental observations Y(X) with unobserved latent variable u and heteroscedastic noise."""
        rng = np.random.default_rng(seed) if seed is not None else self._rng
        X = np.asarray(X, dtype=np.float64)
        mu = self._true_mean_noiseless(X)
        u = rng.normal(0.0, 1.0, size=len(X))
        sd_eps = self._true_heteroscedastic_sd(X)
        eps = rng.normal(0.0, sd_eps)
        return (mu + self.sigma_latent_u * u + eps).astype(np.float64)

    def observe_replicates(self, X: np.ndarray, n_replicates: int = 3, seed: Optional[int] = None) -> Dict[str, Any]:
        """Technical replicates holding each unit's latent state u fixed while resampling measurement noise."""
        rng = np.random.default_rng(seed) if seed is not None else self._rng
        X = np.asarray(X, dtype=np.float64)
        mu = self._true_mean_noiseless(X)
        u_unit = rng.normal(0.0, 1.0, size=len(X))
        # Replicate measurements at the same unit have measurement noise sigma_meas (plus local intrinsic noise)
        reps = np.zeros((len(X), n_replicates), dtype=np.float64)
        for r in range(n_replicates):
            reps[:, r] = mu + self.sigma_latent_u * u_unit + rng.normal(0.0, self.sigma_meas, size=len(X))
        within_vars = np.var(reps, axis=1, ddof=1)
        return {
            "n_conditions": len(X),
            "n_replicates_per_condition": int(n_replicates),
            "n_measurements": int(len(X) * n_replicates),
            "estimated_measurement_noise_var": round(float(np.mean(within_vars)), 5),
            "estimated_measurement_noise_sd": round(float(math.sqrt(max(float(np.mean(within_vars)), 1e-8))), 5),
        }


def _check_recovered_mechanisms(model: InterpretableGenerativeModel) -> Dict[str, Any]:
    """Evaluator-only mechanistic audit against hidden ground truth."""
    has_x0_main = any(t.vars == (0,) and t.kind in ("tanh", "linear", "sigmoid") for t in model.terms)
    has_x1_spurious = any(t.vars == (1,) for t in model.terms)
    has_x0_tanh = any(t.vars == (0,) and t.kind == "tanh" for t in model.terms)
    has_sin_x2 = any(t.vars == (2,) and t.kind in ("sin", "cos") for t in model.terms)
    has_prod_x2x3 = any(set(t.vars) == {2, 3} and t.kind == "prod" for t in model.terms)
    has_rare_x3x4 = any(set(t.vars) == {3, 4} and t.kind == "threshold_pair" for t in model.terms)
    has_het_x4 = any(vt.var == 4 for vt in model.variance_terms)
    has_noise_var_x5 = any(5 in t.vars for t in model.terms)
    n_recovered = int(has_x0_main and not has_x1_spurious) + int(has_sin_x2) + int(has_prod_x2x3) + int(has_rare_x3x4) + int(has_het_x4)
    return {
        "recovered_true_causal_driver_x0_without_x1": bool(has_x0_main and not has_x1_spurious),
        "recovered_saturating_tanh_x0": bool(has_x0_tanh),
        "recovered_oscillatory_sin_x2": bool(has_sin_x2),
        "recovered_bilinear_x2x3": bool(has_prod_x2x3),
        "recovered_rare_corner_x3x4": bool(has_rare_x3x4),
        "recovered_heteroscedasticity_x4": bool(has_het_x4),
        "false_positive_noise_var_x5": bool(has_noise_var_x5),
        "mechanisms_recovered_count_out_of_5": n_recovered,
    }


def _evaluate_confirmation(
    model: InterpretableGenerativeModel,
    pool: Optional[HypothesisPool],
    X_conf: np.ndarray,
    y_conf: np.ndarray,
    oracle_noiseless: np.ndarray,
    oracle_irred_var: np.ndarray,
) -> Dict[str, Any]:
    mu = model.predict_mean(X_conf)
    v_ale = model.predict_aleatoric_var(X_conf)
    v_par = model.predict_param_var(X_conf)
    v_tot = v_ale + v_par
    if pool is not None:
        unc = pool.decompose_uncertainty(X_conf)
        v_tot = unc.total_var
        mu_eval = unc.mean
    else:
        mu_eval = mu

    mse_y = float(np.mean((y_conf - mu_eval) ** 2))
    r2_y = 1.0 - mse_y / max(float(np.var(y_conf)), 1e-12)
    mse_noiseless = float(np.mean((oracle_noiseless - mu_eval) ** 2))
    r2_noiseless = 1.0 - mse_noiseless / max(float(np.var(oracle_noiseless)), 1e-12)
    nll = float(np.mean(0.5 * (np.log(2.0 * np.pi * np.maximum(v_tot, 1e-6)) + (y_conf - mu_eval) ** 2 / np.maximum(v_tot, 1e-6))))
    bayes_opt_nll = float(np.mean(0.5 * (np.log(2.0 * np.pi * oracle_irred_var) + (y_conf - oracle_noiseless) ** 2 / oracle_irred_var)))

    z = (y_conf - mu_eval) / np.sqrt(np.maximum(v_tot, 1e-6))
    pit_ks, pit_p = kstest(norm.cdf(z), "uniform")
    cov_68 = float(np.mean(np.abs(z) <= 1.0))
    cov_95 = float(np.mean(np.abs(z) <= 1.96))
    return {
        "confirm_mse": round(mse_y, 5),
        "confirm_r2": round(r2_y, 4),
        "noiseless_truth_mse": round(mse_noiseless, 5),
        "noiseless_truth_r2": round(r2_noiseless, 4),
        "confirm_nll_nats": round(nll, 4),
        "oracle_bayes_nll_nats": round(bayes_opt_nll, 4),
        "nll_gap_to_oracle_nats": round(nll - bayes_opt_nll, 4),
        "cov_68": round(cov_68, 4),
        "cov_95": round(cov_95, 4),
        "pit_ks_stat": round(float(pit_ks), 4),
        "pit_ks_p": float(f"{float(pit_p):.3e}"),
    }


def run_synthetic_discovery_benchmark(
    out_dir: Optional[Path] = None,
    n_train: int = 700,
    n_dev: int = 300,
    n_confirm: int = 800,
    exp_budget: int = 72,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run the full Section 7 synthetic discovery benchmark + Section 6 validation suite."""
    oracle = HiddenSyntheticOracle(seed=seed)

    # 1. Generate strictly independent train, dev, and untouched confirmation datasets
    X_train = oracle.sample_observational_inputs(n_train, seed=seed + 1)
    y_train = oracle.observe(X_train, seed=seed + 2)
    X_dev = oracle.sample_observational_inputs(n_dev, seed=seed + 3)
    y_dev = oracle.observe(X_dev, seed=seed + 4)

    X_conf_obs = oracle.sample_observational_inputs(n_confirm, seed=seed + 5)
    y_conf_obs = oracle.observe(X_conf_obs, seed=seed + 6)
    X_conf_int = oracle.sample_interventional_inputs(n_confirm, seed=seed + 7)
    y_conf_int = oracle.observe(X_conf_int, seed=seed + 8)

    # Simpler baseline: OLS linear model on all 6 variables (Section 6 comparison against simpler approach)
    simple_linear = InterpretableGenerativeModel(
        terms=[OperatorTerm("linear", (j,), (), provenance="simple_baseline") for j in range(oracle.n_vars)],
        var_names=oracle.var_names,
        name="Baseline_Linear6",
    ).fit(X_train, y_train, seed=seed)

    # 2. Run Phase A (existing observational data ONLY — zero new experiments) to snapshot pre-experiment state
    #    for matched-budget prospective active-learning baseline comparison!
    ctrl_pre = RecursiveDiscoveryController(
        var_names=oracle.var_names,
        domain_bounds=oracle.domain_bounds,
        max_iterations=14,
        experimental_budget=0,  # no experiments yet -> inspect pre-experiment competing hypotheses!
        seed=seed,
    )
    pre_res = ctrl_pre.run(X_train, y_train, X_dev, y_dev)
    pre_model = pre_res["final_model"]
    pre_pool = ctrl_pre.pool

    # 3. Prospective matched-budget active-learning comparison (Section 6 & Cycle 5)
    #    Evaluate how efficiently each strategy resolves competing hypotheses on untouched interventional confirmation!
    r_oof_pre, _, _ = ctrl_pre.residual_analyzer._compute_oof_model_residuals(pre_model, X_train, y_train, seed=seed)
    query_counter = {"n": 0}

    def _al_oracle_fn(Xq: np.ndarray) -> np.ndarray:
        query_counter["n"] += 1
        return oracle.observe(Xq, seed=seed + 5000 + query_counter["n"])

    def _is_true_x0_driver(m: InterpretableGenerativeModel) -> bool:
        return any(t.vars == (0,) for t in m.terms) and not any(t.vars == (1,) for t in m.terms)

    al_comparison = compare_active_learning_baselines(
        pool_initial=pre_pool,
        X_train_init=X_train,
        y_train_init=y_train,
        X_dev=X_dev,
        y_dev=y_dev,
        X_confirm_interventional=X_conf_int,
        y_confirm_interventional=y_conf_int,
        oracle_query_fn=_al_oracle_fn,
        true_driver_var_fn=_is_true_x0_driver,
        budget=12,
        domain_bounds=oracle.domain_bounds,
        r_oof_init=r_oof_pre,
        seed=seed + 101,
    )

    # 4. Run FULL autonomous recursive discovery controller WITH opaque experimental oracle hooks!
    obs_call = {"k": 0}

    def _opaque_obs_hook(Xq: np.ndarray) -> np.ndarray:
        obs_call["k"] += 1
        return oracle.observe(Xq, seed=seed + 7000 + obs_call["k"])

    def _opaque_rep_hook(Xq: np.ndarray, n_rep: int) -> Dict[str, Any]:
        return oracle.observe_replicates(Xq, n_replicates=n_rep, seed=seed + 8000)

    ctrl_full = RecursiveDiscoveryController(
        var_names=oracle.var_names,
        domain_bounds=oracle.domain_bounds,
        max_iterations=24,
        experimental_budget=exp_budget,
        batch_size=36,
        seed=seed,
    )
    full_res = ctrl_full.run(
        X_train,
        y_train,
        X_dev,
        y_dev,
        oracle_obs_fn=_opaque_obs_hook,
        oracle_replicate_fn=_opaque_rep_hook,
    )
    final_model = full_res["final_model"]
    final_pool = ctrl_full.pool

    # 5. Section 6 Validation Controls
    # 5a. Negative Control 1: Real vs Real discriminator calibration check (must NOT falsely trigger)
    neg_arena = DiscriminatorArena(auroc_threshold=0.57, alpha=0.005)
    # Swap generated with an independent real sample from the exact same observational law!
    y_real_tr2 = oracle.observe(X_train, seed=seed + 9101)
    y_real_dv2 = oracle.observe(X_dev, seed=seed + 9102)
    neg_disc_results = []
    for idx, cls in enumerate(neg_arena.invention_catalog[:4]):
        d_inst = cls()
        r_nc = d_inst.evaluate(
            X_train, y_train, y_real_tr2, X_dev, y_dev, y_real_dv2, final_model,
            auroc_threshold=neg_arena.auroc_threshold, alpha=neg_arena.alpha, seed=seed + 9200 + idx,
        )
        neg_disc_results.append({"name": r_nc.name, "dev_auroc": round(r_nc.dev_auroc, 4), "succeeded": r_nc.succeeded})
    neg_control_disc_passed = all(not item["succeeded"] for item in neg_disc_results)

    # 5b. Negative Control 2: Label-shuffled null OOF residual check (reproducible predictable fraction must be ~0)
    rng_null = np.random.default_rng(seed + 9300)
    y_shuf_tr = rng_null.permutation(y_train)
    y_shuf_dv = rng_null.permutation(y_dev)
    null_m = InterpretableGenerativeModel(terms=[], var_names=oracle.var_names, name="NullMean").fit(X_train, y_shuf_tr, seed=seed)
    null_res = ResidualAnalyzer(n_folds=4).analyze(null_m, X_train, y_shuf_tr, X_dev, y_shuf_dv, seed=seed + 9301)
    neg_control_resid_passed = bool(null_res.best_oof_r2 < 0.03 and null_res.reproducible_predictable_fraction < 0.02)

    # 5c. Deliberately Introduced Deficiency Check (Section 6):
    #     Delete a true discovered term (preferring sin(x2) or prod(x2,x3)) and verify discriminator + OOF residual detect & recover it!
    deliberate_deficiency = {"tested": False}
    drop_idx = next((i for i, t in enumerate(final_model.terms) if t.kind in ("sin", "prod")), None)
    if drop_idx is not None:
        dropped_term = final_model.terms[drop_idx]
        crippled_terms = [t for i, t in enumerate(final_model.terms) if i != drop_idx]
        crippled = InterpretableGenerativeModel(
            terms=crippled_terms,
            variance_terms=list(final_model.variance_terms),
            var_names=oracle.var_names,
            name="CrippledModel",
        ).fit(full_res["final_X_train"], full_res["final_y_train"], seed=seed + 9400)
        def_arena = DiscriminatorArena()
        # Use residual-space discriminator to check detection immediately
        def_arena.active_discriminators.append(def_arena.invention_catalog[2]())
        def_disc = def_arena.evaluate_active(
            crippled, full_res["final_X_train"], full_res["final_y_train"],
            full_res["final_X_dev"], full_res["final_y_dev"], seed=seed + 9401,
        )
        def_res = ResidualAnalyzer(n_folds=4).analyze(
            crippled, full_res["final_X_train"], full_res["final_y_train"],
            full_res["final_X_dev"], full_res["final_y_dev"], seed=seed + 9402,
        )
        recovered_sig = any(t.signature() == dropped_term.signature() for t, _, _ in def_res.candidate_mean_terms)
        deliberate_deficiency = {
            "tested": True,
            "removed_term": dropped_term.format_expr(oracle.var_names),
            "discriminator_detected": bool(def_disc["any_succeeded"]),
            "discriminator_best_auroc": def_disc["best_discriminator"]["dev_auroc"],
            "oof_residual_r2_exposed": round(def_res.best_oof_r2, 4),
            "exact_mechanism_reproposed": bool(recovered_sig),
            "passed": bool(def_disc["any_succeeded"] and def_res.best_oof_r2 > 0.08 and recovered_sig),
        }

    # 6. Independent Evaluator Audit of ALL 6 Required Cycles (Section 7)
    eval_baseline_obs = _evaluate_confirmation(
        simple_linear, None, X_conf_obs, y_conf_obs,
        oracle._true_mean_noiseless(X_conf_obs), oracle._true_total_irreducible_var_given_X(X_conf_obs),
    )
    eval_baseline_int = _evaluate_confirmation(
        simple_linear, None, X_conf_int, y_conf_int,
        oracle._true_mean_noiseless(X_conf_int), oracle._true_total_irreducible_var_given_X(X_conf_int),
    )
    eval_pre_obs = _evaluate_confirmation(
        pre_model, pre_pool, X_conf_obs, y_conf_obs,
        oracle._true_mean_noiseless(X_conf_obs), oracle._true_total_irreducible_var_given_X(X_conf_obs),
    )
    eval_pre_int = _evaluate_confirmation(
        pre_model, pre_pool, X_conf_int, y_conf_int,
        oracle._true_mean_noiseless(X_conf_int), oracle._true_total_irreducible_var_given_X(X_conf_int),
    )
    eval_final_obs = _evaluate_confirmation(
        final_model, final_pool, X_conf_obs, y_conf_obs,
        oracle._true_mean_noiseless(X_conf_obs), oracle._true_total_irreducible_var_given_X(X_conf_obs),
    )
    eval_final_int = _evaluate_confirmation(
        final_model, final_pool, X_conf_int, y_conf_int,
        oracle._true_mean_noiseless(X_conf_int), oracle._true_total_irreducible_var_given_X(X_conf_int),
    )

    mech_pre = _check_recovered_mechanisms(pre_model)
    mech_final = _check_recovered_mechanisms(final_model)

    # Check Cycle 1: Discriminator exposed omitted mechanism and model improved
    cycle1_pass = any(
        h["chosen_action"] == ActionType.IMPROVE_MODEL.value and h["outcome"].get("accepted")
        for h in full_res["history"]
    )
    # Check Cycle 2: An existing discriminator FAILED and a newly invented discriminator SUCCEEDED
    cycle2_pass = any(
        inv.get("invented") and inv.get("succeeded")
        for inv in full_res["discriminator_invention_history"]
    )
    # Check Cycle 3: OOF residual analysis revealed previously unrecognized predictive structure (R^2 > 0.15)
    cycle3_pass = any(
        h["chosen_action"] == ActionType.EXTRACT_RESIDUAL_STRUCTURE.value
        and float(h["outcome"].get("best_oof_r2", 0.0)) > 0.15
        for h in full_res["history"]
    )
    # Check Cycle 4: System identified a question that cannot be resolved using existing data
    cycle4_pass = bool(
        len(full_res["experiment_dossiers_issued"]) >= 1
        and any(h["chosen_action"] == ActionType.ACQUIRE_EXPERIMENTAL_DATA.value for h in full_res["history"])
    )
    # Check Cycle 5: Proposed experiments distinguish competing explanations more efficiently than random sampling
    al_rand = al_comparison["strategies"]["random"]
    al_prop = al_comparison["strategies"]["discovery_eig_optimized"]
    bf_prop = al_prop.get("true_vs_rival_log_bf")
    bf_rand = al_rand.get("true_vs_rival_log_bf")
    cycle5_pass = bool(
        (bf_prop is not None and bf_rand is not None and bf_prop > bf_rand)
        or al_prop["confirm_interventional_nll_nats"] < al_rand["confirm_interventional_nll_nats"]
        or (al_prop["hypothesis_entropy_bits"] < al_rand["hypothesis_entropy_bits"] and al_prop["winner_recovers_true_causal_driver"])
    )
    # Check Cycle 6: Incorporating new observations improved mechanism recovery & calibrated prediction
    cycle6_pass = bool(
        eval_final_int["confirm_nll_nats"] < eval_pre_int["confirm_nll_nats"]
        and eval_final_int["confirm_r2"] > eval_pre_int["confirm_r2"]
        and mech_final["recovered_true_causal_driver_x0_without_x1"]
    )

    report = {
        "benchmark_config": {
            "n_train": n_train,
            "n_dev": n_dev,
            "n_confirm": n_confirm,
            "exp_budget": exp_budget,
            "seed": seed,
            "ground_truth_isolated_from_discovery_system": True,
        },
        "cycle_verification_summary": {
            "cycle1_discriminator_exposes_omitted_mechanism": cycle1_pass,
            "cycle2_existing_discriminator_fails_and_invented_succeeds": cycle2_pass,
            "cycle3_oof_residual_analysis_reveals_predictive_structure": cycle3_pass,
            "cycle4_identifies_unresolvable_question_requiring_new_data": cycle4_pass,
            "cycle5_proposed_experiments_beat_random_sampling": cycle5_pass,
            "cycle6_new_observations_improve_recovery_and_calibrated_prediction": cycle6_pass,
            "all_6_cycles_demonstrated": bool(cycle1_pass and cycle2_pass and cycle3_pass and cycle4_pass and cycle5_pass and cycle6_pass),
        },
        "confirmation_evaluation_untouched": {
            "baseline_linear_obs": eval_baseline_obs,
            "baseline_linear_interventional": eval_baseline_int,
            "pre_experiment_obs": eval_pre_obs,
            "pre_experiment_interventional": eval_pre_int,
            "post_experiment_obs": eval_final_obs,
            "post_experiment_interventional": eval_final_int,
        },
        "mechanism_recovery_audit": {
            "pre_experiment": mech_pre,
            "post_experiment": mech_final,
        },
        "prospective_active_learning_baselines": al_comparison,
        "validation_controls": {
            "negative_control_real_vs_real_discriminators": {
                "passed": neg_control_disc_passed,
                "details": neg_disc_results,
            },
            "negative_control_shuffled_oof_residuals": {
                "passed": neg_control_resid_passed,
                "oof_r2": round(null_res.best_oof_r2, 4),
                "perm_p": float(f"{null_res.oof_perm_p_value:.3e}"),
            },
            "deliberately_introduced_deficiency": deliberate_deficiency,
            "anti_copying_final_model": final_model.anti_copying_audit(
                full_res["final_X_train"], full_res["final_y_train"],
                full_res["final_X_dev"], full_res["final_y_dev"], seed=seed,
            ),
        },
        "epistemic_caveats": [
            "Failure to discriminate does not establish model correctness.",
            "Accurate prediction does not establish mechanistic uniqueness.",
            "Agreement between models does not establish low uncertainty when they share assumptions or training data.",
        ],
        "discovery_run_details": {
            "final_equation": full_res["final_equation"],
            "final_parameters": full_res["final_parameters"],
            "final_pool": full_res["final_pool"],
            "final_discriminator_audit": full_res["final_discriminator_audit"],
            "final_residual_report": full_res["final_residual_report"],
            "discriminator_invention_history": full_res["discriminator_invention_history"],
            "regression_bank_names": full_res["regression_bank_names"],
            "experiment_dossiers_issued": full_res["experiment_dossiers_issued"],
            "final_experiment_dossiers": full_res["final_experiment_dossiers"],
            "intermediate_models": full_res["intermediate_models"],
            "negative_findings": full_res["negative_findings"],
            "cost_ledger": full_res["cost_ledger"],
            "action_trajectory": [
                {
                    "iter": h["iter"],
                    "action": h["chosen_action"],
                    "best_disc": h["discriminator_audit"]["best_name"],
                    "best_auc": h["discriminator_audit"]["best_auroc"],
                    "pool_entropy_bits": h["pool_entropy_bits"],
                    "n_train": h["n_train"],
                }
                for h in full_res["history"]
            ],
        },
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "synthetic_discovery_benchmark_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    out_p = Path(__file__).resolve().parent.parent / "runs" / "recursive_discovery_synthetic_v1"
    rep = run_synthetic_discovery_benchmark(out_dir=out_p, seed=2026)
    print(json.dumps({
        "cycles": rep["cycle_verification_summary"],
        "final_equation": rep["discovery_run_details"]["final_equation"],
        "mechanism_recovery": rep["mechanism_recovery_audit"],
        "confirmation_interventional": {
            "baseline_linear": rep["confirmation_evaluation_untouched"]["baseline_linear_interventional"],
            "pre_exp": rep["confirmation_evaluation_untouched"]["pre_experiment_interventional"],
            "post_exp": rep["confirmation_evaluation_untouched"]["post_experiment_interventional"],
        },
        "active_learning_baselines": rep["prospective_active_learning_baselines"],
        "validation_controls": rep["validation_controls"],
        "cost_ledger": rep["discovery_run_details"]["cost_ledger"],
    }, indent=2))
