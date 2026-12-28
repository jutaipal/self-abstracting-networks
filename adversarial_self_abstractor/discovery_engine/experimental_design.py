"""Uncertainty-Aware Experimental Design, Generative Input Optimization & Active-Learning Baselines (Sections 4 & 6).

Implements Section 4 & Section 6 of `RECURSIVE_DISCOVERY_DESIGN.md`:
  - Maintains competing plausible hypotheses (`HypothesisPool`) and actively optimizes
    candidate experimental inputs generated from `P_M(X)` (and counterfactual interventions)
    via Cross-Entropy / Evolutionary optimization for:
      * Competing-hypothesis divergence (strong inference / structural EIG),
      * Parameter Expected Information Gain (submodular Laplace log-det via Sherman-Morrison),
      * Rare consequential tail-risk / high-residual regions,
      * Extrapolation / OOD exploration & batch diversity.
  - Emits structured `ExperimentDossier` recommendations reporting all 6 required fields:
      1. What remains unknown & why existing data cannot resolve it
      2. Which competing hypotheses would be distinguished
      3. What each hypothesis predicts
      4. Required measurements & approximate sample sizes (power calculation)
      5. Expected information gain, uncertainty / decision-loss reduction, experimental cost
      6. Outcomes that would falsify the preferred explanation
  - Evaluates experimental recommendations prospectively against matched-budget baselines:
      * `random`
      * `uncertainty_sampling`
      * `qbc_disagreement`
      * `coreset_diversity`
      * `discovery_eig_optimized`
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor

from .generative_model import HypothesisPool, InterpretableGenerativeModel


@dataclass
class ExperimentDossier:
    """Structured scientific recommendation for an additional experiment (Section 4)."""

    experiment_id: str
    experiment_type: str  # INTERVENTION_DISCRIMINATING | RARE_INTERACTION_PROBE | EXTRAPOLATION_EXPLORATION | REPLICATE_NOISE_CALIBRATION | IMPROVED_MEASUREMENT_COVARIATE
    what_remains_unknown: str
    why_existing_data_cannot_resolve: str
    competing_hypotheses_distinguished: List[str]
    predictions_by_hypothesis: Dict[str, Dict[str, float]]
    required_measurements: str
    approximate_sample_size: int
    expected_information_gain_bits: float
    expected_uncertainty_reduction: float
    expected_decision_loss_reduction: float
    experimental_cost: float
    progress_per_unit_cost: float
    falsification_criteria: str
    proposed_inputs: Optional[np.ndarray] = None

    def to_dict(self, include_inputs: bool = False) -> Dict[str, Any]:
        d = {
            "experiment_id": self.experiment_id,
            "experiment_type": self.experiment_type,
            "what_remains_unknown": self.what_remains_unknown,
            "why_existing_data_cannot_resolve": self.why_existing_data_cannot_resolve,
            "competing_hypotheses_distinguished": self.competing_hypotheses_distinguished,
            "predictions_by_hypothesis": self.predictions_by_hypothesis,
            "required_measurements": self.required_measurements,
            "approximate_sample_size": int(self.approximate_sample_size),
            "expected_information_gain_bits": round(float(self.expected_information_gain_bits), 4),
            "expected_uncertainty_reduction": round(float(self.expected_uncertainty_reduction), 4),
            "expected_decision_loss_reduction": round(float(self.expected_decision_loss_reduction), 4),
            "experimental_cost": round(float(self.experimental_cost), 3),
            "progress_per_unit_cost": round(float(self.progress_per_unit_cost), 4),
            "falsification_criteria": self.falsification_criteria,
        }
        if include_inputs and self.proposed_inputs is not None:
            d["proposed_inputs_preview"] = np.round(self.proposed_inputs[:5], 3).tolist()
        return d


def _submodular_batch_eig_select(
    pool: HypothesisPool,
    X_candidates: np.ndarray,
    batch_size: int,
    rare_bonus: Optional[np.ndarray] = None,
    diversity_weight: float = 0.25,
) -> Tuple[np.ndarray, float, float]:
    """Select a diverse batch maximizing Laplace Parameter EIG + Structural Hypothesis MI + Rare Risk.

    Returns (selected_indices, total_param_eig_bits, total_struct_mi_bits).
    """
    pref = pool.preferred
    Phi_c = pref.design_matrix(X_candidates)
    v_ale_c = np.maximum(pref.predict_aleatoric_var(X_candidates), 1e-4)
    Sigma = pref.beta_cov_.copy()

    # Exact structural mutual information across competing hypotheses (BALD-style Gaussian MI in bits)
    unc = pool.decompose_uncertainty(X_candidates)
    struct_mi = 0.5 * np.log2(1.0 + np.maximum(unc.structural_var, 0.0) / v_ale_c)
    ood_bonus = 0.15 * np.tanh(unc.ood_score)
    rb = rare_bonus if rare_bonus is not None else np.zeros(len(X_candidates), dtype=np.float64)

    # Initial quadratic forms q_i = phi_i^T Sigma phi_i
    SPhi = Phi_c @ Sigma
    q = np.maximum(np.sum(SPhi * Phi_c, axis=1), 0.0)

    N_c = len(X_candidates)
    k_sel = min(int(batch_size), N_c)
    selected: List[int] = []
    used = np.zeros(N_c, dtype=bool)
    min_dist = np.full(N_c, np.inf, dtype=np.float64)
    total_param_eig = 0.0
    total_struct_mi = 0.0

    for step in range(k_sel):
        param_gain = 0.5 * np.log2(1.0 + q / v_ale_c)
        div_term = np.zeros(N_c, dtype=np.float64)
        if step > 0:
            # Smooth diversity bonus encouraging spread across informative regions
            scale = max(float(np.median(min_dist[~used])), 1e-3)
            div_term = diversity_weight * np.tanh(min_dist / scale)
        # Allocate ~25% of batch slots to rare consequential high-residual corners when present (Section 4)
        if rare_bonus is not None and float(np.max(rb)) > 0.35 and (step % 4 == 3):
            score = 3.0 * rb + 0.8 * param_gain + 0.5 * struct_mi + div_term
        else:
            score = param_gain + 2.8 * struct_mi + 0.8 * rb + ood_bonus + div_term
        score[used] = -1e18
        best = int(np.argmax(score))
        used[best] = True
        selected.append(best)
        total_param_eig += float(param_gain[best])
        total_struct_mi += float(struct_mi[best])

        # Rank-1 Sherman-Morrison update of Sigma
        phi_b = Phi_c[best]
        u = Sigma @ phi_b
        denom = float(v_ale_c[best] + phi_b @ u)
        if denom > 1e-12:
            Sigma -= np.outer(u, u) / denom
            proj = Phi_c @ u
            q = np.maximum(q - (proj ** 2) / denom, 0.0)

        # Update minimum distance for diversity
        d_new = np.linalg.norm(X_candidates - X_candidates[best][None, :], axis=1)
        min_dist = np.minimum(min_dist, d_new)

    return np.array(selected, dtype=np.int64), total_param_eig, total_struct_mi


class ExperimentalDesigner:
    """Generative input optimizer & structured experimental dossier builder (Section 4)."""

    def __init__(
        self,
        domain_bounds: Tuple[float, float] = (-2.5, 2.5),
        cost_per_observation: float = 1.0,
        cost_per_replicate: float = 0.6,
        cost_new_measurement_setup: float = 25.0,
    ):
        self.domain_bounds = (float(domain_bounds[0]), float(domain_bounds[1]))
        self.cost_per_observation = float(cost_per_observation)
        self.cost_per_replicate = float(cost_per_replicate)
        self.cost_new_measurement_setup = float(cost_new_measurement_setup)

    def optimize_generative_candidates(
        self,
        pool: HypothesisPool,
        X_train: np.ndarray,
        r_oof_train: Optional[np.ndarray] = None,
        n_pool: int = 800,
        cem_iters: int = 4,
        seed: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate candidate inputs from P_M(X) + counterfactual interventions and optimize
        them via Cross-Entropy Method (CEM) for discriminatory power, EIG, rare-event risk & diversity."""
        rng = np.random.default_rng(seed)
        pref = pool.preferred
        D = X_train.shape[1]
        lo, hi = self.domain_bounds

        # 1. Seed candidate pool from:
        #    (a) generative P_M(X) observational draws
        #    (b) decorrelated interventional draws breaking collinearity
        #    (c) uniform boundary/exploration draws covering full domain
        n_obs = n_pool // 4
        n_int = n_pool // 2
        n_uni = n_pool - n_obs - n_int
        X_obs = np.clip(pref.sample_inputs(n_obs, seed=seed + 1), lo, hi)
        X_int = np.clip(pref.sample_inputs(n_int, seed=seed + 2, decorrelate_strength=0.95, bounds_pad=0.3), lo, hi)
        X_uni = rng.uniform(lo, hi, size=(n_uni, D))
        candidates = np.vstack([X_obs, X_int, X_uni])

        # Identify high-tail-residual anchor points on training data (rare consequential events)
        rare_anchors = None
        if r_oof_train is not None and len(r_oof_train) == len(X_train):
            thr = float(np.quantile(np.abs(r_oof_train), 0.94))
            rmask = np.abs(r_oof_train) >= max(thr, 1e-3)
            if np.sum(rmask) >= 3:
                rare_anchors = X_train[rmask]

        def _utility(Xc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            unc = pool.decompose_uncertainty(Xc)
            v_ale = np.maximum(unc.aleatoric_var, 1e-4)
            struct_mi = 0.5 * np.log2(1.0 + unc.structural_var / v_ale)
            param_mi = 0.5 * np.log2(1.0 + unc.param_var / v_ale)
            rare_score = np.zeros(len(Xc), dtype=np.float64)
            if rare_anchors is not None:
                d_rare = np.min(cdist(Xc, rare_anchors), axis=1)
                rare_score = np.exp(-0.5 * (d_rare / 0.85) ** 2)
            # Balance structural discrimination + parameter EIG + rare-event focus + exploration
            total_u = 3.0 * struct_mi + 1.0 * param_mi + 1.1 * rare_score + 0.15 * np.tanh(unc.ood_score)
            return total_u, rare_score

        # 2. CEM optimization: evolve elite high-utility interventions & rare-event probes
        elite_archive = [candidates]
        cur_X = candidates.copy()
        for it in range(cem_iters):
            u_vals, _ = _utility(cur_X)
            n_elite = max(25, len(cur_X) // 8)
            elite_idx = np.argsort(-u_vals)[:n_elite]
            elites = cur_X[elite_idx]
            # Fit multi-modal local perturbations around elites so multiple competing regions stay diverse!
            parents = elites[rng.integers(0, len(elites), size=n_pool // 2)]
            step_sd = 0.45 * (0.72 ** it)
            children = np.clip(parents + rng.normal(0.0, step_sd, size=parents.shape), lo, hi)
            elite_archive.append(children)
            cur_X = np.vstack([elites, children])

        all_cands = np.vstack(elite_archive)
        _, rare_all = _utility(all_cands)
        return all_cands, rare_all

    def propose_experiments(
        self,
        pool: HypothesisPool,
        X_train: np.ndarray,
        r_oof_train: Optional[np.ndarray] = None,
        noise_floor_diagnosis: Optional[Dict[str, Any]] = None,
        batch_size: int = 40,
        seed: int = 0,
    ) -> List[ExperimentDossier]:
        """Generate ranked, concrete ExperimentDossiers covering interventions, rare events,
        extrapolation, replicates, and improved measurements."""
        dossiers: List[ExperimentDossier] = []
        all_cands, rare_bonus = self.optimize_generative_candidates(
            pool, X_train, r_oof_train=r_oof_train, n_pool=600, cem_iters=4, seed=seed
        )
        unc_all = pool.decompose_uncertainty(all_cands)
        pref = pool.preferred
        hyp_names = [h.name for h in pool.hypotheses]

        # 1. Primary Discriminating / Batch-EIG Intervention Experiment
        sel_idx, p_eig, s_mi = _submodular_batch_eig_select(
            pool, all_cands, batch_size=batch_size, rare_bonus=rare_bonus, diversity_weight=0.25
        )
        X_batch = all_cands[sel_idx]
        unc_b = pool.decompose_uncertainty(X_batch)

        preds_by_h: Dict[str, Dict[str, float]] = {}
        h_means = []
        for h in pool.hypotheses[:4]:
            pm = h.predict_mean(X_batch)
            h_means.append(pm)
            preds_by_h[h.name] = {
                "mean_pred_on_batch": round(float(np.mean(pm)), 4),
                "std_pred_on_batch": round(float(np.std(pm)), 4),
                "min_pred": round(float(np.min(pm)), 4),
                "max_pred": round(float(np.max(pm)), 4),
            }

        # Power-based approximate sample size to distinguish top 2 hypotheses at 95% power
        if len(h_means) >= 2:
            rms_div = float(np.sqrt(np.mean((h_means[0] - h_means[1]) ** 2)))
            sigma_eff = float(np.sqrt(np.mean(unc_b.aleatoric_var)))
            # Required n for delta-log-likelihood > 6 nats (~99% Bayes factor separation): n ~ 12 * sigma^2 / rms_div^2
            n_req = int(np.clip(math.ceil(12.0 * (sigma_eff ** 2) / max(rms_div ** 2, 1e-4)), 8, max(batch_size, 80)))
            corr = np.corrcoef(X_train.T)
            high_corr_pairs = [
                f"(x{i}, x{j}: r={corr[i,j]:.2f})"
                for i in range(X_train.shape[1])
                for j in range(i + 1, X_train.shape[1])
                if abs(corr[i, j]) > 0.85
            ]
            unknown_txt = (
                f"Mechanistic identity among {len(pool.hypotheses)} competing hypotheses "
                f"(entropy={pool.hypothesis_entropy_bits():.2f} bits; top rivals: {hyp_names[:3]})."
            )
            why_txt = (
                f"Existing data exhibits strong input collinearity {high_corr_pairs or 'and limited support'}, "
                f"making rival hypotheses nearly indistinguishable on dev (delta MDL within plausibility window)."
            )
            falsify_txt = (
                f"Preferred hypothesis '{hyp_names[0]}' is falsified if observed batch outcomes deviate from its "
                f"predictions by RMS > {max(0.6 * rms_div, 1.5 * sigma_eff / math.sqrt(max(n_req, 1))):.3f} "
                f"while matching rival '{hyp_names[1]}' (log Bayes factor < -3.0)."
            )
        else:
            rms_div = 0.0
            n_req = batch_size
            unknown_txt = "Parameter precision and localized/rare-region behavior across input domain."
            why_txt = "Training observations under-sample high-leverage and boundary regions (high parameter & OOD uncertainty)."
            falsify_txt = (
                f"Preferred hypothesis '{hyp_names[0]}' is falsified if mean standardized squared error "
                f"E[(y - mu)^2 / sigma^2] > 1.6 on the proposed batch (p < 0.01)."
            )

        total_eig = p_eig + s_mi
        cost_int = batch_size * self.cost_per_observation
        unc_red = float(np.mean(unc_b.structural_var + unc_b.param_var))
        dec_loss_red = float(np.sqrt(max(unc_red, 0.0)))

        dossiers.append(
            ExperimentDossier(
                experiment_id="EXP_INTERVENTION_EIG",
                experiment_type="INTERVENTION_DISCRIMINATING" if len(pool.hypotheses) >= 2 and rms_div > 0.15 else "EXTRAPOLATION_EXPLORATION",
                what_remains_unknown=unknown_txt,
                why_existing_data_cannot_resolve=why_txt,
                competing_hypotheses_distinguished=hyp_names[:4],
                predictions_by_hypothesis=preds_by_h,
                required_measurements=f"Measure target response Y at {batch_size} optimized decorrelated/high-EIG input settings X_batch.",
                approximate_sample_size=n_req,
                expected_information_gain_bits=total_eig,
                expected_uncertainty_reduction=unc_red,
                expected_decision_loss_reduction=dec_loss_red,
                experimental_cost=cost_int,
                progress_per_unit_cost=total_eig / max(cost_int, 1e-6),
                falsification_criteria=falsify_txt,
                proposed_inputs=X_batch,
            )
        )

        # 2. Rare Consequential Event Probe (if tail residuals exist)
        if np.max(rare_bonus) > 0.3:
            rare_top = np.argsort(-(rare_bonus + 0.3 * unc_all.param_var))[: max(12, batch_size // 2)]
            X_rare = all_cands[rare_top]
            unc_r = pool.decompose_uncertainty(X_rare)
            eig_r = float(np.sum(0.5 * np.log2(1.0 + (unc_r.param_var + unc_r.structural_var) / np.maximum(unc_r.aleatoric_var, 1e-4)))) + 0.5 * len(X_rare)
            cost_r = len(X_rare) * self.cost_per_observation
            dossiers.append(
                ExperimentDossier(
                    experiment_id="EXP_RARE_INTERACTION",
                    experiment_type="RARE_INTERACTION_PROBE",
                    what_remains_unknown="Localized rare-event / corner interaction regime exhibiting large tail residuals despite low marginal frequency.",
                    why_existing_data_cannot_resolve="Too few observations (<5%) fall inside the suspected tail corner to accurately identify threshold boundaries and effect size.",
                    competing_hypotheses_distinguished=[f"{pref.name} (no/weak rare corner)", "Localized thresholded interaction hypothesis"],
                    predictions_by_hypothesis={
                        pref.name: {"mean_pred": round(float(np.mean(unc_r.mean)), 4), "mean_sd": round(float(np.mean(np.sqrt(unc_r.total_var))), 4)},
                        "rare_corner_alt": {"expected_tail_shift_abs": round(float(np.quantile(np.abs(r_oof_train), 0.96)) if r_oof_train is not None else 1.0, 4)},
                    },
                    required_measurements=f"Targeted enrichment sampling of Y at {len(X_rare)} inputs concentrated in suspected rare high-residual corners.",
                    approximate_sample_size=len(X_rare),
                    expected_information_gain_bits=eig_r,
                    expected_uncertainty_reduction=float(np.mean(unc_r.total_var)),
                    expected_decision_loss_reduction=float(np.sqrt(max(float(np.mean(unc_r.total_var)), 0.0))),
                    experimental_cost=cost_r,
                    progress_per_unit_cost=eig_r / max(cost_r, 1e-6),
                    falsification_criteria="Preferred model is falsified in this corner if observed mean residual exceeds +2.5 SE (or |z| > 2.5 in >25% of targeted probes).",
                    proposed_inputs=X_rare,
                )
            )

        # 3. Replicate Measurement Calibration / Missing-Variable Investigation
        if noise_floor_diagnosis is not None:
            status = noise_floor_diagnosis.get("status", "")
            if status == "NOISE_FLOOR_UNKNOWN_REPLICATES_RECOMMENDED":
                n_rep_pts = 10
                reps_per_pt = 3
                rep_idx = np.linspace(0, len(X_train) - 1, n_rep_pts, dtype=int)
                X_rep = X_train[rep_idx]
                cost_rep = n_rep_pts * reps_per_pt * self.cost_per_replicate
                eig_rep = 6.0  # high value for establishing irreducible noise floor
                dossiers.append(
                    ExperimentDossier(
                        experiment_id="EXP_REPLICATE_CALIBRATION",
                        experiment_type="REPLICATE_NOISE_CALIBRATION",
                        what_remains_unknown="True measurement noise variance sigma^2_meas vs unmodeled mechanisms or unobserved latent variables.",
                        why_existing_data_cannot_resolve="Without repeat measurements at identical inputs/units, measurement noise is confounded with missing variables and subtle mechanisms.",
                        competing_hypotheses_distinguished=["Irreducible measurement noise", "Unexplained systematic mechanism or missing covariate"],
                        predictions_by_hypothesis={
                            "pure_measurement_noise": {"expected_within_replicate_var": round(float(noise_floor_diagnosis["residual_var"]), 4)},
                            "missing_variable_or_mechanism": {"expected_within_replicate_var_lt": round(0.5 * float(noise_floor_diagnosis["residual_var"]), 4)},
                        },
                        required_measurements=f"{reps_per_pt} technical replicates at {n_rep_pts} stratified input conditions.",
                        approximate_sample_size=n_rep_pts * reps_per_pt,
                        expected_information_gain_bits=eig_rep,
                        expected_uncertainty_reduction=float(noise_floor_diagnosis["residual_var"]) * 0.5,
                        expected_decision_loss_reduction=float(math.sqrt(max(float(noise_floor_diagnosis["residual_var"]), 0.0))) * 0.3,
                        experimental_cost=cost_rep,
                        progress_per_unit_cost=eig_rep / max(cost_rep, 1e-6),
                        falsification_criteria="Pure-noise hypothesis is falsified if within-replicate variance is < 0.65 * model residual variance (F-test p < 0.01).",
                        proposed_inputs=X_rep,
                    )
                )
            elif "MISSING_VARIABLE" in status:
                ex_v = float(noise_floor_diagnosis.get("excess_var_above_measurement_noise", 0.0))
                eig_cov = 0.5 * len(X_train) * math.log2(1.0 + ex_v / max(float(noise_floor_diagnosis.get("measurement_noise_var", 0.05)), 1e-4))
                eig_cov = min(eig_cov, 40.0)
                cost_cov = self.cost_new_measurement_setup + 20 * self.cost_per_observation
                dossiers.append(
                    ExperimentDossier(
                        experiment_id="EXP_IMPROVED_MEASUREMENT_COVARIATE",
                        experiment_type="IMPROVED_MEASUREMENT_COVARIATE",
                        what_remains_unknown=f"Unexplained excess variance ({ex_v:.4f}) exceeding replicate measurement noise ({noise_floor_diagnosis.get('measurement_noise_var'):.4f}) despite zero predictable OOF residual from current X.",
                        why_existing_data_cannot_resolve="All measured inputs X have been exhausted by nonlinear OOF learners and discriminators; remaining variance likely originates from an unmeasured latent variable or experimental condition.",
                        competing_hypotheses_distinguished=["Intrinsic unobservable stochasticity", "Missing measurable state variable / confounder U"],
                        predictions_by_hypothesis={
                            "intrinsic_stochasticity": {"expected_r2_of_new_covariate_on_resid": 0.0},
                            "missing_covariate_U": {"expected_r2_of_new_covariate_on_resid": round(ex_v / max(float(noise_floor_diagnosis.get("residual_var", 1.0)), 1e-5), 3)},
                        },
                        required_measurements="Instrument / record candidate unmeasured environmental or internal state variable(s) alongside X and Y on ~30 new observations.",
                        approximate_sample_size=30,
                        expected_information_gain_bits=eig_cov,
                        expected_uncertainty_reduction=ex_v,
                        expected_decision_loss_reduction=math.sqrt(max(ex_v, 0.0)),
                        experimental_cost=cost_cov,
                        progress_per_unit_cost=eig_cov / max(cost_cov, 1e-6),
                        falsification_criteria="Intrinsic-stochasticity hypothesis is falsified if newly measured covariate explains >15% of OOF residual variance (p < 0.01).",
                        proposed_inputs=X_batch[:20],
                    )
                )

        dossiers.sort(key=lambda d: -d.progress_per_unit_cost)
        return dossiers


# ---------------------------------------------------------------------------
# Matched-Budget Prospective Active-Learning Baselines (Section 6)
# ---------------------------------------------------------------------------

def compare_active_learning_baselines(
    pool_initial: HypothesisPool,
    X_train_init: np.ndarray,
    y_train_init: np.ndarray,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_confirm_interventional: np.ndarray,
    y_confirm_interventional: np.ndarray,
    oracle_query_fn: Callable[[np.ndarray], np.ndarray],
    true_driver_var_fn: Optional[Callable[[InterpretableGenerativeModel], bool]] = None,
    budget: int = 36,
    domain_bounds: Tuple[float, float] = (-2.5, 2.5),
    r_oof_init: Optional[np.ndarray] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Prospective matched-budget comparison of 5 acquisition strategies (Section 6):
      1. `random`                  : uniform random sampling in experimental domain
      2. `uncertainty_sampling`    : standard predictive-variance active learning on preferred model
      3. `qbc_disagreement`        : Query-by-Committee (RandomForest bootstrap tree variance)
      4. `coreset_diversity`       : greedy farthest-point k-center space filling
      5. `discovery_eig_optimized` : our competing-hypothesis + generative CEM Batch EIG + rare-event design
    """
    rng = np.random.default_rng(seed)
    D = X_train_init.shape[1]
    lo, hi = domain_bounds

    # Shared candidate pool for standard pool-based AL baselines
    X_pool_std = rng.uniform(lo, hi, size=(1200, D))
    pref = pool_initial.preferred

    # Strategy 1: Random sampling (uniform over experimental bounds)
    X_rand = X_pool_std[rng.choice(len(X_pool_std), size=budget, replace=False)]

    # Strategy 2: Standard uncertainty sampling (top predictive variance of preferred model)
    _, v_ale, v_par, _ = pref.predict_with_uncertainty(X_pool_std)
    idx_unc = np.argsort(-(v_ale + v_par))[:budget]
    X_unc = X_pool_std[idx_unc]

    # Strategy 3: Query-by-Committee (bootstrap RF ensemble variance on X_train_init)
    rf_qbc = RandomForestRegressor(n_estimators=60, max_depth=8, random_state=seed, n_jobs=1)
    rf_qbc.fit(X_train_init, y_train_init)
    tree_preds = np.stack([est.predict(X_pool_std) for est in rf_qbc.estimators_], axis=0)
    qbc_var = np.var(tree_preds, axis=0)
    idx_qbc = np.argsort(-qbc_var)[:budget]
    X_qbc = X_pool_std[idx_qbc]

    # Strategy 4: Core-Set / greedy farthest-point diversity from existing training data
    min_d = np.min(cdist(X_pool_std, X_train_init), axis=1)
    cs_idx = []
    used = np.zeros(len(X_pool_std), dtype=bool)
    for _ in range(budget):
        sc = min_d.copy()
        sc[used] = -1e18
        b = int(np.argmax(sc))
        used[b] = True
        cs_idx.append(b)
        min_d = np.minimum(min_d, np.linalg.norm(X_pool_std - X_pool_std[b][None, :], axis=1))
    X_coreset = X_pool_std[np.array(cs_idx)]

    # Strategy 5: Proposed generative-optimized competing-hypothesis Batch EIG
    designer = ExperimentalDesigner(domain_bounds=domain_bounds)
    dossiers = designer.propose_experiments(
        pool_initial, X_train_init, r_oof_train=r_oof_init, batch_size=budget, seed=seed
    )
    X_proposed = dossiers[0].proposed_inputs

    strategies = {
        "random": X_rand,
        "uncertainty_sampling": X_unc,
        "qbc_disagreement": X_qbc,
        "coreset_diversity": X_coreset,
        "discovery_eig_optimized": X_proposed,
    }

    results: Dict[str, Any] = {}
    for s_name, X_new in strategies.items():
        y_new = oracle_query_fn(X_new)
        X_tr_aug = np.vstack([X_train_init, X_new])
        y_tr_aug = np.concatenate([y_train_init, y_new])

        # Exact Bayesian prequential posterior update using ALL B untouched new observations:
        # log P(M_k | D0, D_new) = log P(M_k | D0) + sum_{i=1}^B log P(y_new_i | X_new_i, M_k, D0)
        log_prior = np.log(np.clip(pool_initial.weights, 1e-12, 1.0))
        new_log_liks = np.array(
            [-len(y_new) * h.nll_nats(X_new, y_new, include_param_var=True) for h in pool_initial.hypotheses],
            dtype=np.float64,
        )
        log_post = log_prior + new_log_liks
        w_post = np.exp(log_post - np.max(log_post))
        w_post = w_post / np.sum(w_post)
        post_entropy_bits = float(-np.sum(np.clip(w_post, 1e-12, 1.0) * np.log2(np.clip(w_post, 1e-12, 1.0))))

        # Refit surviving hypotheses on D0 U D_new for parameter precision & confirmation prediction
        refit_hyps = [h.clone().fit(X_tr_aug, y_tr_aug, seed=seed) for h in pool_initial.hypotheses]
        pool_after = HypothesisPool(max_hypotheses=pool_initial.max_hypotheses)
        pool_after.hypotheses = refit_hyps
        pool_after.dev_scores = [h.mdl_score(X_dev, y_dev, n_train_ref=len(X_tr_aug)) for h in refit_hyps]
        pool_after.weights = w_post

        winner = pool_after.preferred
        # Evaluate Bayesian model-averaged predictive distribution on untouched interventional confirmation set!
        unc_conf = pool_after.decompose_uncertainty(X_confirm_interventional)
        mu_conf = unc_conf.mean
        v_conf = np.maximum(unc_conf.total_var, 1e-6)
        nll_conf = float(np.mean(0.5 * (np.log(2.0 * np.pi * v_conf) + (y_confirm_interventional - mu_conf) ** 2 / v_conf)))
        mse_conf = float(np.mean((y_confirm_interventional - mu_conf) ** 2))
        r2_conf = 1.0 - mse_conf / max(float(np.var(y_confirm_interventional)), 1e-12)

        # Evaluator-only metrics: posterior weight & log-Bayes-factor favoring true causal driver over swapped rival
        true_post_w = None
        winner_is_true = None
        true_vs_rival_log_bf = None
        if true_driver_var_fn is not None:
            winner_is_true = bool(true_driver_var_fn(winner))
            true_post_w = round(
                float(sum(w for h, w in zip(pool_after.hypotheses, w_post) if true_driver_var_fn(h))),
                4,
            )
            true_lls = [ll for h, ll in zip(pool_initial.hypotheses, new_log_liks) if true_driver_var_fn(h)]
            false_lls = [ll for h, ll in zip(pool_initial.hypotheses, new_log_liks) if not true_driver_var_fn(h)]
            if true_lls and false_lls:
                true_vs_rival_log_bf = round(float(max(true_lls) - max(false_lls)), 3)

        results[s_name] = {
            "budget": int(budget),
            "winner_name": winner.name,
            "hypothesis_entropy_bits": round(post_entropy_bits, 4),
            "true_vs_rival_log_bf": true_vs_rival_log_bf,
            "confirm_interventional_mse": round(mse_conf, 5),
            "confirm_interventional_r2": round(r2_conf, 4),
            "confirm_interventional_nll_nats": round(nll_conf, 4),
            "confirm_mean_structural_var": round(float(np.mean(unc_conf.structural_var)), 5),
            "winner_recovers_true_causal_driver": winner_is_true,
            "posterior_weight_on_true_causal_driver": true_post_w,
        }

    return {"budget": int(budget), "strategies": results}
