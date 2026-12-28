"""Recursive Progress-per-Unit-Cost Decision Controller (Section 5).

Implements Section 5 of `RECURSIVE_DISCOVERY_DESIGN.md`:
At each iteration, dynamically estimates expected scientific progress per unit cost across
all 5 actions and selects the highest-leverage action:
  1. IMPROVE_MODEL             : Invent, revise, combine, or specialize operators / variance terms.
  2. INVENT_DISCRIMINATOR      : Invent & evaluate a substantially different discriminator when current ones fail.
  3. EXTRACT_RESIDUAL_STRUCTURE: Run full OOF multi-model residual analysis & translate structure to mechanisms.
  4. ACQUIRE_EXPERIMENTAL_DATA : Recognize when existing data cannot resolve uncertainty; emit structured
                                 ExperimentDossiers and (if an oracle is attached) acquire new observations/replicates.
  5. SIMPLIFY_MODEL            : Prune / compress terms without losing predictive, calibrated, or discriminator power.

Preserves complete provenance: intermediate models, raw diagnostics, negative findings,
hypothesis pool trajectories, discriminator regression scores, and computational/experimental costs.
"""
from __future__ import annotations

import math
import time
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from sklearn.model_selection import KFold

from .discriminator_arena import DiscriminatorArena
from .experimental_design import ExperimentDossier, ExperimentalDesigner
from .generative_model import (
    HypothesisPool,
    InterpretableGenerativeModel,
    OperatorTerm,
    VarianceTerm,
)
from .residual_analyzer import ResidualAnalyzer, ResidualDiagnosticReport


class ActionType(str, Enum):
    IMPROVE_MODEL = "improve_model"
    INVENT_DISCRIMINATOR = "invent_discriminator"
    EXTRACT_RESIDUAL_STRUCTURE = "extract_residual_structure"
    ACQUIRE_EXPERIMENTAL_DATA = "acquire_experimental_data"
    SIMPLIFY_MODEL = "simplify_model"
    STOP = "stop"


class ReusableHoldoutGate:
    """Tracks adaptive dev-split access count and guards against reusable-holdout overfitting.

    Combines an adaptive log-multiplicity selection surcharge (growing with total evaluated
    proposals on dev) with a 3-fold train-CV corroboration check whenever a proposal clears the
    base margin by less than 2x, preventing selection drift over long recursive runs.
    """

    def __init__(self, base_margin_nats: float = 1.0, multiplicity_coef: float = 0.35):
        self.base_margin_nats = float(base_margin_nats)
        self.multiplicity_coef = float(multiplicity_coef)
        self.total_dev_queries: int = 0
        self.cv_checks_triggered: int = 0
        self.cv_rejections: int = 0

    def record_queries(self, k: int) -> None:
        self.total_dev_queries += int(max(k, 0))

    def current_margin_nats(self, iter_idx: int) -> float:
        return self.base_margin_nats + self.multiplicity_coef * math.log(2.0 + iter_idx + 0.15 * self.total_dev_queries)

    def verify_marginal_candidate(
        self,
        cur_model: InterpretableGenerativeModel,
        cand_model: InterpretableGenerativeModel,
        dev_gain_nats: float,
        margin_nats: float,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        seed: int = 0,
    ) -> Tuple[bool, Dict[str, Any]]:
        """If dev_gain is marginal (< 2.5 * margin), require 3-fold train-CV NLL improvement too."""
        if dev_gain_nats <= margin_nats:
            return False, {"cv_checked": False, "passed": False}
        if dev_gain_nats >= 2.5 * margin_nats:
            return True, {"cv_checked": False, "passed": True}

        self.cv_checks_triggered += 1
        kf = KFold(n_splits=3, shuffle=True, random_state=seed)
        cur_cv, cand_cv = [], []
        for tr_i, va_i in kf.split(X_tr):
            m_cur = InterpretableGenerativeModel(
                terms=list(cur_model.terms),
                variance_terms=list(cur_model.variance_terms),
                ridge_lambda=cur_model.ridge_lambda,
                var_ridge=cur_model.var_ridge,
                var_names=cur_model.var_names,
            ).fit(X_tr[tr_i], y_tr[tr_i], seed=seed, n_irls=2)
            m_cnd = InterpretableGenerativeModel(
                terms=list(cand_model.terms),
                variance_terms=list(cand_model.variance_terms),
                ridge_lambda=cand_model.ridge_lambda,
                var_ridge=cand_model.var_ridge,
                var_names=cand_model.var_names,
            ).fit(X_tr[tr_i], y_tr[tr_i], seed=seed, n_irls=2)
            cur_cv.append(m_cur.nll_nats(X_tr[va_i], y_tr[va_i]))
            cand_cv.append(m_cnd.nll_nats(X_tr[va_i], y_tr[va_i]))
        cv_gain = float(np.mean(cur_cv) - np.mean(cand_cv))
        passed = cv_gain > 0.002
        if not passed:
            self.cv_rejections += 1
        return passed, {"cv_checked": True, "cv_nll_gain_nats": round(cv_gain, 5), "passed": passed}

    def summary(self) -> Dict[str, int]:
        return {
            "total_dev_queries": self.total_dev_queries,
            "cv_checks_triggered": self.cv_checks_triggered,
            "cv_rejections": self.cv_rejections,
        }


class RecursiveDiscoveryController:
    """Autonomous recursive discovery loop operating with ZERO access to ground truth."""

    def __init__(
        self,
        var_names: Optional[List[str]] = None,
        domain_bounds: Tuple[float, float] = (-2.5, 2.5),
        max_iterations: int = 16,
        experimental_budget: int = 80,
        batch_size: int = 36,
        compute_action_cost: float = 1.0,
        discriminator_invention_cost: float = 1.5,
        residual_analysis_cost: float = 1.2,
        simplify_cost: float = 0.8,
        seed: int = 0,
    ):
        self.var_names = var_names
        self.domain_bounds = domain_bounds
        self.max_iterations = int(max_iterations)
        self.experimental_budget = int(experimental_budget)
        self.batch_size = int(batch_size)
        self.costs = {
            ActionType.IMPROVE_MODEL: float(compute_action_cost),
            ActionType.INVENT_DISCRIMINATOR: float(discriminator_invention_cost),
            ActionType.EXTRACT_RESIDUAL_STRUCTURE: float(residual_analysis_cost),
            ActionType.SIMPLIFY_MODEL: float(simplify_cost),
        }
        self.seed = int(seed)

        self.arena = DiscriminatorArena(auroc_threshold=0.57, alpha=0.005)
        self.residual_analyzer = ResidualAnalyzer(n_folds=5)
        self.designer = ExperimentalDesigner(domain_bounds=domain_bounds)
        self.pool = HypothesisPool(max_hypotheses=6, plausibility_delta_nats_per_sample=0.04)
        self.holdout_gate = ReusableHoldoutGate(base_margin_nats=1.0, multiplicity_coef=0.35)

        # Persistent logs & ledgers
        self.history: List[Dict[str, Any]] = []
        self.intermediate_models: List[Dict[str, Any]] = []
        self.negative_findings: List[Dict[str, Any]] = []
        self.experiment_dossiers_issued: List[Dict[str, Any]] = []
        self.cost_ledger: Dict[str, Any] = {
            "wall_clock_s": 0.0,
            "model_fits": 0,
            "discriminator_evals": 0,
            "residual_audits": 0,
            "experimental_observations_acquired": 0,
            "replicate_measurements_acquired": 0,
            "total_experimental_cost": 0.0,
            "total_compute_cost_units": 0.0,
        }

    def _fit_model(self, model: InterpretableGenerativeModel, X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> InterpretableGenerativeModel:
        self.cost_ledger["model_fits"] += 1
        return model.fit(X_tr, y_tr, seed=seed)

    def _init_minimal_model(self, X_tr: np.ndarray, y_tr: np.ndarray, X_dev: np.ndarray, y_dev: np.ndarray) -> InterpretableGenerativeModel:
        """Start from a deliberately compact linear model over correlated marginal variables (no oracle hints!)."""
        D = X_tr.shape[1]
        corrs = [(abs(float(np.corrcoef(X_tr[:, j], y_tr)[0, 1])), j) for j in range(D)]
        corrs.sort(reverse=True)
        # Pick top 1-2 linearly correlated variables that aren't redundant copies of each other
        chosen_terms: List[OperatorTerm] = []
        chosen_vars: List[int] = []
        for c, j in corrs:
            if c < 0.15 and len(chosen_terms) >= 1:
                break
            if any(abs(float(np.corrcoef(X_tr[:, j], X_tr[:, k])[0, 1])) > 0.85 for k in chosen_vars):
                continue
            chosen_terms.append(OperatorTerm("linear", (j,), (), provenance="init_linear"))
            chosen_vars.append(j)
            if len(chosen_terms) >= 2:
                break
        if not chosen_terms:
            chosen_terms.append(OperatorTerm("linear", (corrs[0][1],), (), provenance="init_linear"))

        m0 = self._fit_model(
            InterpretableGenerativeModel(terms=chosen_terms, var_names=self.var_names, name="M0_linear"),
            X_tr,
            y_tr,
            seed=self.seed,
        )
        self.pool.discover_collinear_rivals(m0, X_tr, y_tr, X_dev, y_dev, seed=self.seed)
        return self.pool.preferred

    def _attempt_model_improvement(
        self,
        cur_model: InterpretableGenerativeModel,
        last_res_report: Optional[ResidualDiagnosticReport],
        last_disc_eval: Dict[str, Any],
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
        baseline_reg_scores: Dict[str, float],
        iter_idx: int,
    ) -> Tuple[InterpretableGenerativeModel, Dict[str, Any]]:
        """Generate candidate model revisions (add, specialize, compose, heteroscedastic variance)
        and accept strictly via multiplicity-adjusted dev MDL + historical discriminator regression test."""
        if last_res_report is None:
            last_res_report = self.residual_analyzer.analyze(
                cur_model, X_tr, y_tr, X_dev, y_dev,
                measurement_noise_var=self.pool.measurement_noise_var, seed=self.seed + iter_idx,
            )
            self.cost_ledger["residual_audits"] += 1

        cur_score = cur_model.mdl_score(X_dev, y_dev, n_train_ref=len(X_tr))
        cur_mdl = cur_score["mdl_nats"]
        # Multiplicity-adjusted reusable-holdout selection margin
        sel_margin_nats = self.holdout_gate.current_margin_nats(iter_idx)

        candidates: List[Tuple[str, InterpretableGenerativeModel]] = []

        # Mean operator candidates (add OR specialize existing linear term into tanh!)
        for term, est_sc, reason in last_res_report.candidate_mean_terms[:8]:
            # Option A: Additive expansion
            m_add = InterpretableGenerativeModel(
                terms=list(cur_model.terms) + [term],
                variance_terms=list(cur_model.variance_terms),
                ridge_lambda=cur_model.ridge_lambda,
                var_ridge=cur_model.var_ridge,
                var_names=cur_model.var_names,
                name=f"M{iter_idx}_add_{term.kind}_x{'_'.join(map(str, term.vars))}",
            )
            candidates.append((f"add:{term.format_expr(self.var_names)} ({reason})", m_add))

            # Option B: Specialize linear(j) -> tanh(j) or linear(a) -> repression(a,b) or prod(i,j) -> and_not_triple(i,j,k) in place
            if term.kind == "tanh" and len(term.vars) == 1:
                j = term.vars[0]
                if any(t.kind == "linear" and t.vars == (j,) for t in cur_model.terms):
                    new_terms = [term if (t.kind == "linear" and t.vars == (j,)) else t for t in cur_model.terms]
                    m_spec = InterpretableGenerativeModel(
                        terms=new_terms,
                        variance_terms=list(cur_model.variance_terms),
                        ridge_lambda=cur_model.ridge_lambda,
                        var_ridge=cur_model.var_ridge,
                        var_names=cur_model.var_names,
                        name=f"M{iter_idx}_spec_tanh_x{j}",
                    )
                    candidates.append((f"specialize:linear(x{j})->{term.format_expr(self.var_names)}", m_spec))
            elif term.kind == "repression" and len(term.vars) == 2:
                a = term.vars[0]
                if any(t.kind == "linear" and t.vars == (a,) for t in cur_model.terms):
                    new_terms = [term if (t.kind == "linear" and t.vars == (a,)) else t for t in cur_model.terms]
                    m_spec = InterpretableGenerativeModel(
                        terms=new_terms,
                        variance_terms=list(cur_model.variance_terms),
                        ridge_lambda=cur_model.ridge_lambda,
                        var_ridge=cur_model.var_ridge,
                        var_names=cur_model.var_names,
                        name=f"M{iter_idx}_spec_rep_x{a}_{term.vars[1]}",
                    )
                    candidates.append((f"specialize:linear(x{a})->{term.format_expr(self.var_names)}", m_spec))
            elif term.kind == "and_not_triple" and len(term.vars) == 3:
                pair_sig = f"prod({min(term.vars[0], term.vars[1])},{max(term.vars[0], term.vars[1])})"
                if any(t.signature() == pair_sig for t in cur_model.terms):
                    new_terms = [term if t.signature() == pair_sig else t for t in cur_model.terms]
                    m_spec = InterpretableGenerativeModel(
                        terms=new_terms,
                        variance_terms=list(cur_model.variance_terms),
                        ridge_lambda=cur_model.ridge_lambda,
                        var_ridge=cur_model.var_ridge,
                        var_names=cur_model.var_names,
                        name=f"M{iter_idx}_spec_andnot_{term.vars[0]}_{term.vars[1]}_{term.vars[2]}",
                    )
                    candidates.append((f"specialize:{pair_sig}->{term.format_expr(self.var_names)}", m_spec))

        # Heteroscedastic variance candidates: evaluate ONLY after mean-mechanism candidates so
        # the variance head does not absorb explainable conditional-mean / rare-corner structure as noise!
        var_candidates: List[Tuple[str, InterpretableGenerativeModel]] = []
        for vt, sc, reason in last_res_report.candidate_variance_terms[:4]:
            m_var = InterpretableGenerativeModel(
                terms=list(cur_model.terms),
                variance_terms=list(cur_model.variance_terms) + [vt],
                ridge_lambda=cur_model.ridge_lambda,
                var_ridge=cur_model.var_ridge,
                var_names=cur_model.var_names,
                name=f"M{iter_idx}_var_{vt.kind}_x{vt.var}",
            )
            var_candidates.append((f"add_variance:{vt.format_expr(self.var_names)} ({reason})", m_var))

        best_cand = None
        best_desc = ""
        best_gain = -1e9
        best_sc = None
        evaluated_log = []

        # Pass 1: Mean-mechanism candidates first
        self.holdout_gate.record_queries(len(candidates))
        for desc, cand_m in candidates:
            fitted = self._fit_model(cand_m, X_tr, y_tr, seed=self.seed + iter_idx)
            sc = fitted.mdl_score(X_dev, y_dev, n_train_ref=len(X_tr))
            gain = cur_mdl - sc["mdl_nats"]
            evaluated_log.append({"proposal": desc, "mdl_gain_nats": round(gain, 3), "dev_nll": sc["nll_nats"], "dev_r2": sc["r2"]})
            if gain > best_gain:
                best_gain = gain
                best_cand = fitted
                best_desc = desc
                best_sc = sc

        # Pass 2: If no mean mechanism clears the MDL gate, evaluate heteroscedastic variance candidates
        if best_gain <= sel_margin_nats and var_candidates:
            self.holdout_gate.record_queries(len(var_candidates))
            for desc, cand_m in var_candidates:
                fitted = self._fit_model(cand_m, X_tr, y_tr, seed=self.seed + iter_idx)
                sc = fitted.mdl_score(X_dev, y_dev, n_train_ref=len(X_tr))
                gain = cur_mdl - sc["mdl_nats"]
                evaluated_log.append({"proposal": desc, "mdl_gain_nats": round(gain, 3), "dev_nll": sc["nll_nats"], "dev_r2": sc["r2"]})
                if gain > best_gain:
                    best_gain = gain
                    best_cand = fitted
                    best_desc = desc
                    best_sc = sc

        if best_cand is not None and best_gain > sel_margin_nats:
            cv_ok, cv_info = self.holdout_gate.verify_marginal_candidate(
                cur_model, best_cand, best_gain, sel_margin_nats, X_tr, y_tr, seed=self.seed + iter_idx
            )
            # Verify against historical discriminator regression suite AND anti-copying audit!
            reg_check = self.arena.run_regression_suite(
                best_cand, baseline_reg_scores, X_tr, y_tr, X_dev, y_dev, seed=self.seed + 77 * iter_idx
            )
            self.cost_ledger["discriminator_evals"] += reg_check["n_tests"]
            ac_audit = best_cand.anti_copying_audit(X_tr, y_tr, X_dev, y_dev, seed=self.seed + iter_idx)
            if cv_ok and reg_check["passed"] and ac_audit["passed_anti_copying"]:
                self.pool.discover_collinear_rivals(best_cand, X_tr, y_tr, X_dev, y_dev, seed=self.seed + iter_idx)
                return self.pool.preferred, {
                    "accepted": True,
                    "selected_proposal": best_desc,
                    "mdl_gain_nats": round(best_gain, 3),
                    "sel_margin_nats": round(sel_margin_nats, 3),
                    "reusable_holdout_cv": cv_info,
                    "new_score": best_sc,
                    "regression_suite": reg_check,
                    "anti_copying": ac_audit,
                    "candidates_evaluated": evaluated_log[:6],
                }
            else:
                self.negative_findings.append({
                    "iter": iter_idx,
                    "type": "rejected_by_cv_regression_or_anticopy",
                    "proposal": best_desc,
                    "mdl_gain_nats": round(best_gain, 3),
                    "reusable_holdout_cv": cv_info,
                    "regression_suite": reg_check,
                    "anti_copying": ac_audit,
                })

        self.negative_findings.append({
            "iter": iter_idx,
            "type": "no_mdl_improving_revision",
            "best_proposal": best_desc,
            "best_mdl_gain_nats": round(best_gain, 3),
            "sel_margin_nats": round(sel_margin_nats, 3),
        })
        return cur_model, {
            "accepted": False,
            "best_proposal": best_desc,
            "best_mdl_gain_nats": round(best_gain, 3),
            "sel_margin_nats": round(sel_margin_nats, 3),
            "candidates_evaluated": evaluated_log[:6],
        }

    def _attempt_simplification(
        self,
        cur_model: InterpretableGenerativeModel,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
        baseline_reg_scores: Dict[str, float],
        iter_idx: int,
    ) -> Tuple[InterpretableGenerativeModel, Dict[str, Any]]:
        """Action 5: Try pruning each mean term or variance term; accept if dev MDL improves
        (or stays within 0.5 nats with fewer parameters) and historical discriminators do not regress."""
        cur_sc = cur_model.mdl_score(X_dev, y_dev, n_train_ref=len(X_tr))
        best_simp = None
        best_removed = ""
        best_mdl = cur_sc["mdl_nats"]

        if len(cur_model.terms) > 1:
            for idx, t in enumerate(cur_model.terms):
                trial_terms = [x for k, x in enumerate(cur_model.terms) if k != idx]
                cand = self._fit_model(
                    InterpretableGenerativeModel(
                        terms=trial_terms,
                        variance_terms=list(cur_model.variance_terms),
                        ridge_lambda=cur_model.ridge_lambda,
                        var_ridge=cur_model.var_ridge,
                        var_names=cur_model.var_names,
                        name=f"M{iter_idx}_prune_{t.kind}",
                    ),
                    X_tr,
                    y_tr,
                    seed=self.seed + iter_idx,
                )
                sc = cand.mdl_score(X_dev, y_dev, n_train_ref=len(X_tr))
                if sc["mdl_nats"] <= best_mdl + 0.25 and sc["nll_nats"] <= cur_sc["nll_nats"] + 0.008:
                    best_mdl = sc["mdl_nats"]
                    best_simp = cand
                    best_removed = f"prune_mean_term:{t.format_expr(self.var_names)}"

        for idx, vt in enumerate(cur_model.variance_terms):
            trial_v = [x for k, x in enumerate(cur_model.variance_terms) if k != idx]
            cand = self._fit_model(
                InterpretableGenerativeModel(
                    terms=list(cur_model.terms),
                    variance_terms=trial_v,
                    ridge_lambda=cur_model.ridge_lambda,
                    var_ridge=cur_model.var_ridge,
                    var_names=cur_model.var_names,
                    name=f"M{iter_idx}_prune_var_{vt.kind}",
                ),
                X_tr,
                y_tr,
                seed=self.seed + iter_idx,
            )
            sc = cand.mdl_score(X_dev, y_dev, n_train_ref=len(X_tr))
            if sc["mdl_nats"] <= best_mdl + 0.25 and sc["nll_nats"] <= cur_sc["nll_nats"] + 0.008:
                best_mdl = sc["mdl_nats"]
                best_simp = cand
                best_removed = f"prune_var_term:{vt.format_expr(self.var_names)}"

        if best_simp is not None:
            reg = self.arena.run_regression_suite(
                best_simp, baseline_reg_scores, X_tr, y_tr, X_dev, y_dev, seed=self.seed + 91 * iter_idx
            )
            self.cost_ledger["discriminator_evals"] += reg["n_tests"]
            if reg["passed"]:
                self.pool.discover_collinear_rivals(best_simp, X_tr, y_tr, X_dev, y_dev, seed=self.seed + iter_idx)
                return self.pool.preferred, {
                    "accepted": True,
                    "simplification": best_removed,
                    "mdl_before": cur_sc["mdl_nats"],
                    "mdl_after": round(best_mdl, 3),
                    "regression_suite": reg,
                }
        return cur_model, {"accepted": False, "reason": "all_terms_necessary_for_mdl_and_discriminators"}

    def run(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
        oracle_obs_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        oracle_replicate_fn: Optional[Callable[[np.ndarray, int], Dict[str, Any]]] = None,
        oracle_new_covariate_fn: Optional[Callable[[np.ndarray, np.ndarray], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run the full recursive discovery loop without ever touching ground truth or confirmation data.

        Optional opaque experimental hooks:
          - `oracle_obs_fn(X_query) -> y_query`: acquire new interventional / rare-event observations.
          - `oracle_replicate_fn(X_query, n_rep) -> dict`: acquire technical replicates for noise floor.
          - `oracle_new_covariate_fn(X_tr, X_dev) -> {"name": str, "col_train": ..., "col_dev": ...}`:
            instrument/measure a newly proposed unmeasured covariate when replicates prove unexplained
            excess variance above measurement noise.
        """
        t_start = time.perf_counter()
        X_tr = np.asarray(X_train, dtype=np.float64).copy()
        y_tr = np.asarray(y_train, dtype=np.float64).ravel().copy()
        X_dv = np.asarray(X_dev, dtype=np.float64).copy()
        y_dv = np.asarray(y_dev, dtype=np.float64).ravel().copy()

        cur_model = self._init_minimal_model(X_tr, y_tr, X_dv, y_dv)
        self.intermediate_models.append({
            "iter": 0,
            "stage": "init",
            "equation": cur_model.describe_equation(),
            "dev_score": cur_model.mdl_score(X_dv, y_dv, n_train_ref=len(X_tr)),
            "pool_summary": self.pool.summary(),
        })

        last_res_report: Optional[ResidualDiagnosticReport] = None
        last_res_model_sig: str = ""
        failed_improve_streak = 0
        simplified_sig = ""
        replicates_acquired = False
        rare_probe_acquired = False
        covariate_acquired = False
        remaining_exp_budget = int(self.experimental_budget)

        for it in range(1, self.max_iterations + 1):
            cur_sig = cur_model.describe_equation() + f"|N={len(X_tr)}"

            # Always audit current active discriminators on experimental data vs generated data
            disc_eval = self.arena.evaluate_active(cur_model, X_tr, y_tr, X_dv, y_dv, seed=self.seed + 37 * it)
            self.cost_ledger["discriminator_evals"] += len(self.arena.active_discriminators)
            baseline_reg_scores = {r["name"]: r["dev_auroc"] for r in disc_eval["all_results"]}

            # Estimate expected scientific progress per unit cost for all 5 actions
            disc_succeeded = bool(disc_eval["any_succeeded"])
            best_auc = float(disc_eval["best_discriminator"]["dev_auroc"])
            res_fresh = (last_res_report is not None and last_res_model_sig == cur_sig)
            pred_res_r2 = float(last_res_report.best_oof_r2) if res_fresh else 0.0
            het_detected = bool(last_res_report.heteroscedasticity["detected"]) if res_fresh else False
            has_candidates = bool(
                res_fresh and (last_res_report.candidate_mean_terms or last_res_report.candidate_variance_terms)
            )
            hyp_entropy = self.pool.hypothesis_entropy_bits()
            has_competing = len(self.pool.hypotheses) >= 2 and hyp_entropy > 0.35

            action_scores: Dict[str, float] = {}

            # Action 1: Improve interpretable model
            if failed_improve_streak >= 2:
                u_improve = 0.0
            else:
                u_improve = 0.0
                if disc_succeeded:
                    u_improve += 8.0 * max(0.0, best_auc - 0.52)
                if res_fresh and (pred_res_r2 > 0.025 or het_detected) and has_candidates:
                    u_improve += 10.0 * pred_res_r2 + (3.0 if het_detected else 0.0)
                if not res_fresh and disc_succeeded:
                    # Prefer running fresh OOF residual analysis first so proposals are well-informed
                    u_improve *= 0.45
            action_scores[ActionType.IMPROVE_MODEL.value] = round(u_improve / self.costs[ActionType.IMPROVE_MODEL], 4)

            # Action 2: Invent a new discriminator when active discriminators fail!
            if (not disc_succeeded) and self.arena.has_unexplored_inventions():
                # Higher urgency if residual variance is still nontrivial or noise floor unverified
                u_inv = 4.2
            else:
                u_inv = 0.0
            action_scores[ActionType.INVENT_DISCRIMINATOR.value] = round(u_inv / self.costs[ActionType.INVENT_DISCRIMINATOR], 4)

            # Action 3: Extract structure from unexplained residuals (OOF analysis)
            if not res_fresh:
                u_res = 4.8 if (disc_succeeded or it <= 2) else 2.6
            else:
                u_res = 0.0
            action_scores[ActionType.EXTRACT_RESIDUAL_STRUCTURE.value] = round(u_res / self.costs[ActionType.EXTRACT_RESIDUAL_STRUCTURE], 4)

            # Action 5: Simplify existing model (check whenever model has >=3 terms and hasn't been simplified yet)
            if simplified_sig != cur_sig and (len(cur_model.terms) >= 3 or len(cur_model.variance_terms) >= 1) and (not disc_succeeded):
                u_simp = 1.6
            else:
                u_simp = 0.0
            action_scores[ActionType.SIMPLIFY_MODEL.value] = round(u_simp / self.costs[ActionType.SIMPLIFY_MODEL], 4)

            # Action 4: Acquire additional experimental data
            # Explicit identifiability saturation gate: when compute actions cannot resolve structural
            # uncertainty (competing hypotheses) or noise floor is uncalibrated, value of data rises!
            compute_saturated = max(
                action_scores[ActionType.IMPROVE_MODEL.value],
                action_scores[ActionType.INVENT_DISCRIMINATOR.value],
                action_scores[ActionType.EXTRACT_RESIDUAL_STRUCTURE.value],
                action_scores[ActionType.SIMPLIFY_MODEL.value],
            ) < 0.8
            u_data = 0.0
            if remaining_exp_budget >= 10:
                if has_competing and compute_saturated:
                    u_data = 5.0 * hyp_entropy
                elif (not replicates_acquired) and oracle_replicate_fn is not None and compute_saturated:
                    u_data = 3.2
                elif compute_saturated and res_fresh and last_res_report.noise_floor_diagnosis.get("do_not_assume_irreducible_noise", False):
                    u_data = 2.5
            action_scores[ActionType.ACQUIRE_EXPERIMENTAL_DATA.value] = round(u_data, 4)

            chosen_str = max(action_scores, key=lambda k: action_scores[k])
            if action_scores[chosen_str] <= 0.05:
                chosen = ActionType.STOP
            else:
                chosen = ActionType(chosen_str)

            step_rec: Dict[str, Any] = {
                "iter": it,
                "chosen_action": chosen.value,
                "action_progress_per_cost": action_scores,
                "discriminator_audit": {
                    "any_succeeded": disc_eval["any_succeeded"],
                    "best_name": disc_eval["best_discriminator"]["name"],
                    "best_auroc": disc_eval["best_discriminator"]["dev_auroc"],
                    "best_p": disc_eval["best_discriminator"]["p_value"],
                    "regression_bank_size": disc_eval["regression_bank_size"],
                },
                "pool_entropy_bits": round(hyp_entropy, 4),
                "n_train": len(X_tr),
            }

            if chosen == ActionType.STOP:
                step_rec["outcome"] = {"status": "converged_or_budget_exhausted"}
                self.history.append(step_rec)
                break

            elif chosen == ActionType.EXTRACT_RESIDUAL_STRUCTURE:
                self.cost_ledger["total_compute_cost_units"] += self.costs[ActionType.EXTRACT_RESIDUAL_STRUCTURE]
                self.cost_ledger["residual_audits"] += 1
                last_res_report = self.residual_analyzer.analyze(
                    cur_model, X_tr, y_tr, X_dv, y_dv,
                    measurement_noise_var=self.pool.measurement_noise_var, seed=self.seed + 11 * it,
                )
                last_res_model_sig = cur_sig
                failed_improve_streak = 0
                step_rec["outcome"] = last_res_report.to_dict()

            elif chosen == ActionType.INVENT_DISCRIMINATOR:
                self.cost_ledger["total_compute_cost_units"] += self.costs[ActionType.INVENT_DISCRIMINATOR]
                self.cost_ledger["discriminator_evals"] += 1
                inv_res = self.arena.invent_next_discriminator(cur_model, X_tr, y_tr, X_dv, y_dv, seed=self.seed + 23 * it)
                step_rec["outcome"] = inv_res
                if inv_res.get("succeeded"):
                    failed_improve_streak = 0
                    # Force fresh residual extraction aligned with newly discovered discrepancy
                    last_res_model_sig = ""
                else:
                    self.negative_findings.append({"iter": it, "type": "invented_discriminator_failed", **inv_res})

            elif chosen == ActionType.IMPROVE_MODEL:
                self.cost_ledger["total_compute_cost_units"] += self.costs[ActionType.IMPROVE_MODEL]
                new_model, imp_out = self._attempt_model_improvement(
                    cur_model, last_res_report, disc_eval, X_tr, y_tr, X_dv, y_dv, baseline_reg_scores, it
                )
                step_rec["outcome"] = imp_out
                if imp_out["accepted"]:
                    cur_model = new_model
                    failed_improve_streak = 0
                    last_res_model_sig = ""
                    self.intermediate_models.append({
                        "iter": it,
                        "stage": "improve_model",
                        "proposal": imp_out["selected_proposal"],
                        "equation": cur_model.describe_equation(),
                        "dev_score": cur_model.mdl_score(X_dv, y_dv, n_train_ref=len(X_tr)),
                        "pool_summary": self.pool.summary(),
                    })
                else:
                    failed_improve_streak += 1

            elif chosen == ActionType.SIMPLIFY_MODEL:
                self.cost_ledger["total_compute_cost_units"] += self.costs[ActionType.SIMPLIFY_MODEL]
                new_model, simp_out = self._attempt_simplification(
                    cur_model, X_tr, y_tr, X_dv, y_dv, baseline_reg_scores, it
                )
                simplified_sig = cur_sig
                step_rec["outcome"] = simp_out
                if simp_out["accepted"]:
                    cur_model = new_model
                    last_res_model_sig = ""
                    self.intermediate_models.append({
                        "iter": it,
                        "stage": "simplify_model",
                        "simplification": simp_out["simplification"],
                        "equation": cur_model.describe_equation(),
                        "dev_score": cur_model.mdl_score(X_dv, y_dv, n_train_ref=len(X_tr)),
                        "pool_summary": self.pool.summary(),
                    })

            elif chosen == ActionType.ACQUIRE_EXPERIMENTAL_DATA:
                r_oof_cur = None
                if last_res_report is None or last_res_model_sig != cur_sig:
                    last_res_report = self.residual_analyzer.analyze(
                        cur_model, X_tr, y_tr, X_dv, y_dv,
                        measurement_noise_var=self.pool.measurement_noise_var, seed=self.seed + 13 * it,
                    )
                    self.cost_ledger["residual_audits"] += 1
                    last_res_model_sig = cur_sig
                r_oof_cur, _, _ = self.residual_analyzer._compute_oof_model_residuals(cur_model, X_tr, y_tr, seed=self.seed + it)

                eff_batch = min(self.batch_size, remaining_exp_budget)
                dossiers = self.designer.propose_experiments(
                    self.pool,
                    X_tr,
                    r_oof_train=r_oof_cur,
                    noise_floor_diagnosis=last_res_report.noise_floor_diagnosis,
                    batch_size=eff_batch,
                    seed=self.seed + 41 * it,
                )
                self.experiment_dossiers_issued.append({
                    "iter": it,
                    "existing_data_insufficient_report": (
                        f"Compute actions on existing data (N={len(X_tr)}) saturated while uncertainty remains: "
                        f"competing_hypotheses={len(self.pool.hypotheses)} (entropy={hyp_entropy:.3f} bits), "
                        f"noise_floor_status={last_res_report.noise_floor_diagnosis.get('status')}."
                    ),
                    "dossiers": [d.to_dict(include_inputs=True) for d in dossiers],
                })

                # Decide which concrete experiment dossier to execute:
                #   1. Interventional disambiguation when competing hypotheses have high entropy
                #   2. Targeted rare-event probe when tail-risk corner is flagged and not yet probed
                #   3. Replicate calibration to separate measurement noise from missing covariates
                #   4. New covariate instrumentation when replicates confirm excess unexplained variance!
                acquired_summary: Dict[str, Any] = {
                    "existing_data_insufficient": True,
                    "dossiers_count": len(dossiers),
                    "top_dossier": dossiers[0].to_dict(),
                }
                rare_dossier = next((d for d in dossiers if d.experiment_type == "RARE_INTERACTION_PROBE"), None)
                cov_dossier = next((d for d in dossiers if d.experiment_type == "IMPROVED_MEASUREMENT_COVARIATE"), None)
                has_unmodeled_tail = bool(
                    last_res_report is not None
                    and (
                        last_res_report.distributional_tail_gap.get("rare_event_rate_gt2p5sd_obs", 0.0) > 0.025
                        or any(t.kind == "threshold_pair" for t, _, _ in last_res_report.candidate_mean_terms)
                    )
                )
                need_replicates_now = (
                    (not replicates_acquired)
                    and oracle_replicate_fn is not None
                    and (not has_competing or self.cost_ledger["experimental_observations_acquired"] > 0)
                )
                need_covariate_now = (
                    replicates_acquired
                    and (not covariate_acquired)
                    and oracle_new_covariate_fn is not None
                    and cov_dossier is not None
                )
                need_rare_probe_now = (
                    (not rare_probe_acquired)
                    and rare_dossier is not None
                    and rare_dossier.proposed_inputs is not None
                    and has_unmodeled_tail
                    and oracle_obs_fn is not None
                    and eff_batch >= 10
                    and (not has_competing or self.cost_ledger["experimental_observations_acquired"] > 0)
                )

                if need_covariate_now:
                    cov_out = oracle_new_covariate_fn(X_tr, X_dv)
                    col_tr = np.asarray(cov_out["col_train"], dtype=np.float64).reshape(-1, 1)
                    col_dv = np.asarray(cov_out["col_dev"], dtype=np.float64).reshape(-1, 1)
                    cov_name = str(cov_out.get("name", f"x{X_tr.shape[1]}"))
                    X_tr = np.hstack([X_tr, col_tr])
                    X_dv = np.hstack([X_dv, col_dv])
                    if self.var_names is not None:
                        self.var_names = list(self.var_names) + [cov_name]
                    covariate_acquired = True
                    self.cost_ledger["total_experimental_cost"] += float(self.designer.cost_new_measurement_setup)
                    remaining_exp_budget = max(0, remaining_exp_budget - 10)
                    # Refit pool on expanded covariate space so residual analyzer can discover the new mechanism!
                    refit = []
                    for h in self.pool.hypotheses:
                        h2 = h.clone()
                        h2.var_names = list(self.var_names) if self.var_names is not None else None
                        refit.append(self._fit_model(h2, X_tr, y_tr, seed=self.seed + it))
                    self.pool.update(refit, X_dv, y_dv, n_train=len(X_tr))
                    cur_model = self.pool.preferred
                    failed_improve_streak = 0
                    last_res_model_sig = ""
                    acquired_summary["acquired_type"] = "new_covariate_measurement"
                    acquired_summary["new_covariate_name"] = cov_name
                    acquired_summary["new_n_features"] = int(X_tr.shape[1])
                elif need_rare_probe_now:
                    n_r = min(len(rare_dossier.proposed_inputs), max(12, min(20, remaining_exp_budget)))
                    X_new = rare_dossier.proposed_inputs[:n_r]
                    y_new = oracle_obs_fn(X_new)
                    dev_mask = (np.arange(len(X_new)) % 4) == 3
                    tr_mask = ~dev_mask
                    X_tr = np.vstack([X_tr, X_new[tr_mask]])
                    y_tr = np.concatenate([y_tr, y_new[tr_mask]])
                    X_dv = np.vstack([X_dv, X_new[dev_mask]])
                    y_dv = np.concatenate([y_dv, y_new[dev_mask]])
                    remaining_exp_budget -= len(X_new)
                    rare_probe_acquired = True
                    self.cost_ledger["experimental_observations_acquired"] += len(X_new)
                    self.cost_ledger["total_experimental_cost"] += float(len(X_new) * self.designer.cost_per_observation)
                    refit = [self._fit_model(h.clone(), X_tr, y_tr, seed=self.seed + it) for h in self.pool.hypotheses]
                    self.pool.update(refit, X_dv, y_dv, n_train=len(X_tr))
                    cur_model = self.pool.preferred
                    failed_improve_streak = 0
                    last_res_model_sig = ""
                    acquired_summary["acquired_type"] = "rare_interaction_probe"
                    acquired_summary["n_acquired"] = len(X_new)
                elif (not need_replicates_now) and has_competing and oracle_obs_fn is not None and eff_batch >= 10:
                    # Prioritize discriminating competing hypotheses with optimized interventional batch!
                    X_new = dossiers[0].proposed_inputs[:eff_batch]
                    y_new = oracle_obs_fn(X_new)
                    # Exact Bayesian posterior update using untouched new observations before refitting
                    log_prior = np.log(np.clip(self.pool.weights, 1e-12, 1.0))
                    new_lls = np.array(
                        [-len(y_new) * h.nll_nats(X_new, y_new, include_param_var=True) for h in self.pool.hypotheses],
                        dtype=np.float64,
                    )
                    lp = log_prior + new_lls
                    w_post = np.exp(lp - np.max(lp))
                    w_post = w_post / np.sum(w_post)

                    # Stratified interleaved 75/25 split into train/dev so both splits receive informative interventions
                    dev_mask = (np.arange(len(X_new)) % 4) == 3
                    tr_mask = ~dev_mask
                    X_tr = np.vstack([X_tr, X_new[tr_mask]])
                    y_tr = np.concatenate([y_tr, y_new[tr_mask]])
                    X_dv = np.vstack([X_dv, X_new[dev_mask]])
                    y_dv = np.concatenate([y_dv, y_new[dev_mask]])
                    remaining_exp_budget -= len(X_new)
                    self.cost_ledger["experimental_observations_acquired"] += len(X_new)
                    self.cost_ledger["total_experimental_cost"] += float(len(X_new) * self.designer.cost_per_observation)

                    # Keep only hypotheses that survived the interventional Bayes update (w_post > 0.01) & refit!
                    surviving = [
                        self._fit_model(h.clone(), X_tr, y_tr, seed=self.seed + it)
                        for h, w in zip(self.pool.hypotheses, w_post)
                        if w >= 0.01
                    ]
                    if not surviving:
                        surviving = [self._fit_model(self.pool.preferred.clone(), X_tr, y_tr, seed=self.seed + it)]
                    self.pool.update(surviving, X_dv, y_dv, n_train=len(X_tr))
                    cur_model = self.pool.preferred
                    failed_improve_streak = 0
                    last_res_model_sig = ""
                    acquired_summary["acquired_type"] = "interventional_observations"
                    acquired_summary["n_acquired"] = len(X_new)
                    acquired_summary["post_acquisition_pool"] = self.pool.summary()
                    self.intermediate_models.append({
                        "iter": it,
                        "stage": "post_experiment_update",
                        "equation": cur_model.describe_equation(),
                        "dev_score": cur_model.mdl_score(X_dv, y_dv, n_train_ref=len(X_tr)),
                        "pool_summary": self.pool.summary(),
                    })
                elif (not replicates_acquired) and oracle_replicate_fn is not None:
                    rep_d = next((d for d in dossiers if d.experiment_type == "REPLICATE_NOISE_CALIBRATION"), None)
                    X_rep = rep_d.proposed_inputs if (rep_d is not None and rep_d.proposed_inputs is not None) else X_tr[:10]
                    rep_out = oracle_replicate_fn(X_rep, 3)
                    self.pool.measurement_noise_var = float(rep_out["estimated_measurement_noise_var"])
                    replicates_acquired = True
                    n_rep_meas = int(rep_out["n_measurements"])
                    remaining_exp_budget = max(0, remaining_exp_budget - int(0.5 * n_rep_meas))
                    self.cost_ledger["replicate_measurements_acquired"] += n_rep_meas
                    self.cost_ledger["total_experimental_cost"] += float(n_rep_meas * self.designer.cost_per_replicate)
                    last_res_model_sig = ""
                    acquired_summary["acquired_type"] = "replicate_calibration"
                    acquired_summary["replicate_result"] = rep_out
                else:
                    # Emit final dossier report and stop (e.g. missing covariate cannot be queried automatically)
                    acquired_summary["acquired_type"] = "report_only_new_measurement_required"
                    step_rec["outcome"] = acquired_summary
                    self.history.append(step_rec)
                    break

                step_rec["outcome"] = acquired_summary

            self.history.append(step_rec)

        # Final comprehensive OOF residual & discriminator audit
        final_res = self.residual_analyzer.analyze(
            cur_model, X_tr, y_tr, X_dv, y_dv,
            measurement_noise_var=self.pool.measurement_noise_var, seed=self.seed + 999,
        )
        final_disc = self.arena.evaluate_active(cur_model, X_tr, y_tr, X_dv, y_dv, seed=self.seed + 1001)
        final_dossiers = self.designer.propose_experiments(
            self.pool,
            X_tr,
            r_oof_train=self.residual_analyzer._compute_oof_model_residuals(cur_model, X_tr, y_tr, seed=self.seed + 1002)[0],
            noise_floor_diagnosis=final_res.noise_floor_diagnosis,
            batch_size=min(self.batch_size, 36),
            seed=self.seed + 1003,
        )
        self.cost_ledger["wall_clock_s"] = round(time.perf_counter() - t_start, 3)

        return {
            "final_model": cur_model,
            "final_equation": cur_model.describe_equation(),
            "final_parameters": cur_model.parameter_summary(),
            "final_dev_score": cur_model.mdl_score(X_dv, y_dv, n_train_ref=len(X_tr)),
            "final_pool": self.pool.summary(),
            "final_discriminator_audit": final_disc,
            "final_residual_report": final_res.to_dict(),
            "final_experiment_dossiers": [d.to_dict(include_inputs=True) for d in final_dossiers],
            "discriminator_invention_history": self.arena.invention_history,
            "regression_bank_names": sorted(self.arena.regression_bank.keys()),
            "intermediate_models": self.intermediate_models,
            "history": self.history,
            "experiment_dossiers_issued": self.experiment_dossiers_issued,
            "negative_findings": self.negative_findings,
            "reusable_holdout_audit": self.holdout_gate.summary(),
            "cost_ledger": self.cost_ledger,
            "final_X_train": X_tr,
            "final_y_train": y_tr,
            "final_X_dev": X_dv,
            "final_y_dev": y_dv,
        }
