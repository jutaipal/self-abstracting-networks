"""Systematic Out-of-Fold (OOF) Residual Analysis & Mechanism Translation (Section 3).

Implements Section 3 of `RECURSIVE_DISCOVERY_DESIGN.md`:
  - Computes unbiased cross-fitted OOF residuals r_oof = y - f_M^{(-k)}(X) on train.
  - Trains diverse independent black-box models (Ridge, RandomForest, HistGBDT, MLP) via
    out-of-fold predictions to quantify reproducibly predictable residual variance (OOF R^2)
    with permutation significance check.
  - Systematically diagnoses:
      * Signed residual summary, conditional bias across quantiles, skew/kurtosis.
      * Heteroscedasticity (OOF predictor of log(r^2) + Spearman |r| vs |x_j|).
      * Uncertainty calibration (PIT uniformity KS test + 50/68/90/95% empirical coverage).
      * Observed vs generated distributional gaps: tail quantiles, rare-event rate (|z|>2.5),
        higher-order pairwise product/variance correlations.
      * AI_wins vs G_wins quadrant audit (comparing full independent black-box f_BB(X)->Y
        against f_M(X), preserving structural priors where G outperforms black-box models!).
      * Irreducible-noise caution: explicitly separates measured replicate noise floor from
        unexplained excess variance (flagging missing variables / unmeasured conditions /
        insufficient data rather than assuming randomness is irreducible noise).
  - Translates predictable residual structure into concrete candidate OperatorTerms & VarianceTerms.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import ks_2samp, kstest, kurtosis, norm, skew, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .generative_model import (
    InterpretableGenerativeModel,
    OperatorTerm,
    VarianceTerm,
    fit_rare_threshold_pair_operator,
    fit_sin_operator,
    fit_tanh_operator,
)


@dataclass
class ResidualDiagnosticReport:
    """Comprehensive structured residual report for Section 3."""

    oof_resid_r2_by_model: Dict[str, float]
    best_oof_model: str
    best_oof_r2: float
    best_dev_resid_r2: float
    reproducible_predictable_fraction: float
    oof_perm_p_value: float
    signed_summary: Dict[str, float]
    conditional_bias_max_abs: float
    heteroscedasticity: Dict[str, Any]
    calibration: Dict[str, Any]
    distributional_tail_gap: Dict[str, Any]
    quadrant_audit: Dict[str, Any]
    noise_floor_diagnosis: Dict[str, Any]
    candidate_mean_terms: List[Tuple[OperatorTerm, float, str]] = field(default_factory=list)
    candidate_variance_terms: List[Tuple[VarianceTerm, float, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "oof_resid_r2_by_model": self.oof_resid_r2_by_model,
            "best_oof_model": self.best_oof_model,
            "best_oof_r2": round(self.best_oof_r2, 4),
            "best_dev_resid_r2": round(self.best_dev_resid_r2, 4),
            "reproducible_predictable_fraction": round(self.reproducible_predictable_fraction, 4),
            "oof_perm_p_value": float(f"{self.oof_perm_p_value:.3e}"),
            "signed_summary": self.signed_summary,
            "conditional_bias_max_abs": round(self.conditional_bias_max_abs, 4),
            "heteroscedasticity": self.heteroscedasticity,
            "calibration": self.calibration,
            "distributional_tail_gap": self.distributional_tail_gap,
            "quadrant_audit": self.quadrant_audit,
            "noise_floor_diagnosis": self.noise_floor_diagnosis,
            "n_candidate_mean_terms": len(self.candidate_mean_terms),
            "candidate_mean_preview": [
                {"expr": t.format_expr(), "est_r2": round(sc, 4), "reason": rsn}
                for t, sc, rsn in self.candidate_mean_terms[:6]
            ],
            "candidate_variance_preview": [
                {"expr": vt.format_expr(), "score": round(sc, 4), "reason": rsn}
                for vt, sc, rsn in self.candidate_variance_terms[:4]
            ],
        }


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.var(y_true))
    if denom < 1e-12:
        return 0.0
    return float(1.0 - np.mean((y_true - y_pred) ** 2) / denom)


class ResidualAnalyzer:
    """Out-of-fold residual modeling, calibration audit, and mechanism translator."""

    def __init__(self, n_folds: int = 5):
        self.n_folds = int(n_folds)

    def _compute_oof_model_residuals(
        self,
        model: InterpretableGenerativeModel,
        X_train: np.ndarray,
        y_train: np.ndarray,
        seed: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cross-fit current interpretable structure on K folds to get unbiased OOF residuals."""
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=seed)
        mu_oof = np.zeros(len(y_train), dtype=np.float64)
        var_oof = np.zeros(len(y_train), dtype=np.float64)
        for tr_idx, va_idx in kf.split(X_train):
            fold_m = InterpretableGenerativeModel(
                terms=list(model.terms),
                variance_terms=list(model.variance_terms),
                ridge_lambda=model.ridge_lambda,
                var_ridge=model.var_ridge,
                var_names=model.var_names,
            ).fit(X_train[tr_idx], y_train[tr_idx], seed=seed, n_irls=2)
            mu_oof[va_idx] = fold_m.predict_mean(X_train[va_idx])
            var_oof[va_idx] = fold_m.predict_aleatoric_var(X_train[va_idx])
        r_oof = y_train - mu_oof
        z_oof = r_oof / np.sqrt(np.maximum(var_oof, 1e-6))
        return r_oof, z_oof, var_oof

    def _build_independent_learners(self, seed: int) -> Dict[str, Any]:
        return {
            "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "RandomForest": RandomForestRegressor(
                n_estimators=100, max_depth=8, min_samples_leaf=5, random_state=seed, n_jobs=1
            ),
            "HistGBDT": HistGradientBoostingRegressor(
                max_depth=4, max_iter=100, learning_rate=0.06, min_samples_leaf=12, l2_regularization=1.0, random_state=seed
            ),
            "MLP": make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(48, 24),
                    alpha=1e-2,
                    max_iter=500,
                    early_stopping=True,
                    n_iter_no_change=12,
                    random_state=seed,
                ),
            ),
        }

    def analyze(
        self,
        model: InterpretableGenerativeModel,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
        measurement_noise_var: Optional[float] = None,
        seed: int = 0,
    ) -> ResidualDiagnosticReport:
        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64).ravel()
        X_dev = np.asarray(X_dev, dtype=np.float64)
        y_dev = np.asarray(y_dev, dtype=np.float64).ravel()
        N_tr, D = X_train.shape

        # 1. Cross-fitted OOF residuals on train + held-out dev residuals
        r_oof, z_oof, var_oof = self._compute_oof_model_residuals(model, X_train, y_train, seed=seed)
        mu_dev = model.predict_mean(X_dev)
        var_dev = model.predict_aleatoric_var(X_dev) + model.predict_param_var(X_dev)
        sd_dev = np.sqrt(np.maximum(var_dev, 1e-6))
        r_dev = y_dev - mu_dev
        z_dev = r_dev / sd_dev

        # 2. Train independent black-box predictors on OOF residuals using K-fold OOF evaluation
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=seed + 7)
        learners = self._build_independent_learners(seed)
        oof_r2_map: Dict[str, float] = {}
        oof_preds_map: Dict[str, np.ndarray] = {}
        dev_r2_map: Dict[str, float] = {}

        for lname, est_proto in learners.items():
            oof_p = np.zeros(N_tr, dtype=np.float64)
            for tr_idx, va_idx in kf.split(X_train):
                est = self._build_independent_learners(seed)[lname]
                est.fit(X_train[tr_idx], r_oof[tr_idx])
                oof_p[va_idx] = est.predict(X_train[va_idx])
            oof_r2_map[lname] = round(_safe_r2(r_oof, oof_p), 4)
            oof_preds_map[lname] = oof_p

            est_full = self._build_independent_learners(seed)[lname]
            est_full.fit(X_train, r_oof)
            dev_p = est_full.predict(X_dev)
            dev_r2_map[lname] = round(_safe_r2(r_dev, dev_p), 4)

        best_lname = max(oof_r2_map, key=lambda k: oof_r2_map[k])
        best_oof_r2 = float(oof_r2_map[best_lname])
        best_dev_r2 = float(dev_r2_map[best_lname])
        best_oof_pred = oof_preds_map[best_lname]
        reproducible_frac = max(0.0, min(best_oof_r2, max(best_dev_r2, 0.0)))

        # Permutation significance check on best OOF residual prediction correlation
        obs_corr = float(np.corrcoef(r_oof, best_oof_pred)[0, 1]) if np.std(best_oof_pred) > 1e-10 else 0.0
        rng = np.random.default_rng(seed + 19)
        ge = 0
        n_perm = 200
        for _ in range(n_perm):
            if float(np.corrcoef(rng.permutation(r_oof), best_oof_pred)[0, 1]) >= obs_corr:
                ge += 1
        perm_p = (ge + 1.0) / (n_perm + 1.0)

        # 3. Signed residual summary & conditional bias across quantiles
        signed_summary = {
            "dev_mean_resid": round(float(np.mean(r_dev)), 4),
            "dev_std_resid": round(float(np.std(r_dev)), 4),
            "dev_mse": round(float(np.mean(r_dev ** 2)), 5),
            "dev_skew": round(float(skew(r_dev)), 4),
            "dev_excess_kurtosis": round(float(kurtosis(r_dev)), 4),
        }
        q_edges = np.quantile(mu_dev, np.linspace(0, 1, 6))
        cond_biases = []
        for q_i in range(5):
            m = (mu_dev >= q_edges[q_i]) & (mu_dev <= q_edges[q_i + 1] + 1e-9)
            if np.sum(m) >= 8:
                cond_biases.append(abs(float(np.mean(r_dev[m]))))
        for j in range(D):
            ej = np.quantile(X_dev[:, j], np.linspace(0, 1, 5))
            for q_i in range(4):
                m = (X_dev[:, j] >= ej[q_i]) & (X_dev[:, j] <= ej[q_i + 1] + 1e-9)
                if np.sum(m) >= 8:
                    cond_biases.append(abs(float(np.mean(r_dev[m]))))
        max_cond_bias = max(cond_biases) if cond_biases else 0.0

        # 4. Heteroscedasticity analysis: predict log(z_oof^2 + eps) from X and |X|
        log_z2_oof = np.log(z_oof ** 2 + 1e-3)
        X_abs_tr = np.hstack([X_train, np.abs(X_train)])
        var_oof_pred = np.zeros(N_tr, dtype=np.float64)
        for tr_idx, va_idx in kf.split(X_abs_tr):
            ve = HistGradientBoostingRegressor(max_depth=3, max_iter=60, min_samples_leaf=15, random_state=seed)
            ve.fit(X_abs_tr[tr_idx], log_z2_oof[tr_idx])
            var_oof_pred[va_idx] = ve.predict(X_abs_tr[va_idx])
        het_oof_r2 = _safe_r2(log_z2_oof, var_oof_pred)

        het_var_scores = []
        for j in range(D):
            if float(np.std(X_train[:, j])) < 1e-12 or float(np.std(np.abs(z_oof))) < 1e-12:
                rho_abs, p_abs, rho_lin = 0.0, 1.0, 0.0
            else:
                rho_abs, p_abs = spearmanr(np.abs(X_train[:, j]), np.abs(z_oof))
                rho_lin, p_lin = spearmanr(X_train[:, j], np.abs(z_oof))
            rho_abs = 0.0 if np.isnan(rho_abs) else float(rho_abs)
            rho_lin = 0.0 if np.isnan(rho_lin) else float(rho_lin)
            het_var_scores.append({
                "var": j,
                "spearman_abs_x_vs_abs_z": round(rho_abs, 4),
                "p_abs": float(f"{(1.0 if np.isnan(p_abs) else p_abs):.3e}"),
                "spearman_x_vs_abs_z": round(rho_lin, 4),
            })
        het_var_scores.sort(key=lambda d: -abs(d["spearman_abs_x_vs_abs_z"]))
        heteroscedasticity = {
            "log_z2_oof_r2": round(het_oof_r2, 4),
            "detected": bool(
                het_oof_r2 > 0.025
                or (
                    het_var_scores
                    and (
                        abs(het_var_scores[0]["spearman_abs_x_vs_abs_z"]) > 0.14
                        or (
                            abs(het_var_scores[0]["spearman_abs_x_vs_abs_z"]) > 0.09
                            and float(het_var_scores[0]["p_abs"]) < 0.005
                        )
                    )
                )
            ),
            "top_variance_drivers": het_var_scores[:3],
        }

        # 5. Uncertainty calibration (PIT uniformity + empirical interval coverage)
        pit_vals = norm.cdf(z_dev)
        pit_ks, pit_p = kstest(pit_vals, "uniform")
        cov_50 = float(np.mean(np.abs(z_dev) <= 0.6745))
        cov_68 = float(np.mean(np.abs(z_dev) <= 1.0))
        cov_90 = float(np.mean(np.abs(z_dev) <= 1.6449))
        cov_95 = float(np.mean(np.abs(z_dev) <= 1.96))
        cal_err = float(
            0.25 * (abs(cov_50 - 0.50) + abs(cov_68 - 0.6827) + abs(cov_90 - 0.90) + abs(cov_95 - 0.95))
        )
        calibration = {
            "pit_ks_stat": round(float(pit_ks), 4),
            "pit_ks_p": float(f"{float(pit_p):.3e}"),
            "cov_50": round(cov_50, 4),
            "cov_68": round(cov_68, 4),
            "cov_90": round(cov_90, 4),
            "cov_95": round(cov_95, 4),
            "mean_abs_coverage_error": round(cal_err, 4),
        }

        # 6. Observed vs Generated distributional discrepancies (tails, rare events, higher-order deps)
        y_gen_dev = model.sample_conditional(X_dev, seed=seed + 555)
        r_gen_dev = y_gen_dev - mu_dev
        z_gen_dev = r_gen_dev / sd_dev
        q_obs = np.quantile(z_dev, [0.01, 0.05, 0.95, 0.99])
        q_gen = np.quantile(z_gen_dev, [0.01, 0.05, 0.95, 0.99])
        rare_obs = float(np.mean(np.abs(z_dev) > 2.5))
        rare_gen = float(np.mean(np.abs(z_gen_dev) > 2.5))
        # Highest pairwise product correlation with standardized residual (higher-order dependency gap)
        max_pair_corr = 0.0
        max_pair = (-1, -1)
        for i in range(D):
            for j in range(i + 1, D):
                prod = X_dev[:, i] * X_dev[:, j]
                if float(np.std(prod)) < 1e-12 or float(np.std(z_dev)) < 1e-12:
                    continue
                c = abs(float(np.corrcoef(prod, z_dev)[0, 1]))
                if c > max_pair_corr:
                    max_pair_corr = c
                    max_pair = (i, j)
        ks_dist_stat, ks_dist_p = ks_2samp(z_dev, z_gen_dev)
        distributional_tail_gap = {
            "z_tail_quantiles_obs_1_5_95_99": [round(float(v), 3) for v in q_obs],
            "z_tail_quantiles_gen_1_5_95_99": [round(float(v), 3) for v in q_gen],
            "max_tail_quantile_gap": round(float(np.max(np.abs(q_obs - q_gen))), 4),
            "rare_event_rate_gt2p5sd_obs": round(rare_obs, 4),
            "rare_event_rate_gt2p5sd_gen": round(rare_gen, 4),
            "max_pairwise_xixj_z_corr": round(max_pair_corr, 4),
            "max_pairwise_vars": list(max_pair),
            "ks_obs_vs_gen_stat": round(float(ks_dist_stat), 4),
            "ks_obs_vs_gen_p": float(f"{float(ks_dist_p):.3e}"),
        }

        # 7. Quadrant Audit: Independent full black-box f_BB(X)->Y vs interpretable model f_M(X) on dev
        bb_full = HistGradientBoostingRegressor(max_depth=5, max_iter=150, learning_rate=0.06, random_state=seed)
        bb_full.fit(X_train, y_train)
        p_bb_dev = bb_full.predict(X_dev)
        err_g = np.abs(y_dev - mu_dev)
        err_bb = np.abs(y_dev - p_bb_dev)
        margin = 0.08 * max(float(np.std(y_dev)), 1e-4)
        ai_wins_mask = (err_g - err_bb) > margin
        g_wins_mask = (err_bb - err_g) > margin
        quadrant_audit = {
            "model_dev_r2": round(_safe_r2(y_dev, mu_dev), 4),
            "blackbox_dev_r2": round(_safe_r2(y_dev, p_bb_dev), 4),
            "ai_wins_frac": round(float(np.mean(ai_wins_mask)), 4),
            "g_wins_frac": round(float(np.mean(g_wins_mask)), 4),
            "model_beats_blackbox_overall": bool(np.mean((y_dev - mu_dev) ** 2) < np.mean((y_dev - p_bb_dev) ** 2)),
            "g_wins_mean_ood_score": round(float(np.mean(model.compute_ood_score(X_dev[g_wins_mask]))), 4) if np.any(g_wins_mask) else 0.0,
            "ai_wins_mean_ood_score": round(float(np.mean(model.compute_ood_score(X_dev[ai_wins_mask]))), 4) if np.any(ai_wins_mask) else 0.0,
        }

        # 8. Irreducible-noise caution / missing-variable diagnosis
        dev_mse = float(np.mean(r_dev ** 2))
        if measurement_noise_var is not None:
            ratio = dev_mse / max(measurement_noise_var, 1e-6)
            excess_var = max(0.0, dev_mse - measurement_noise_var)
            if ratio > 1.8 and best_oof_r2 < 0.03:
                nf_status = "UNEXPLAINED_VARIANCE_ABOVE_MEASUREMENT_NOISE_POSSIBLE_MISSING_VARIABLE"
            elif ratio > 1.8:
                nf_status = "PREDICTABLE_STRUCTURE_REMAINING_ABOVE_NOISE"
            else:
                nf_status = "NEAR_MEASUREMENT_NOISE_FLOOR"
            noise_floor_diagnosis = {
                "measurement_noise_var": round(float(measurement_noise_var), 5),
                "residual_var": round(dev_mse, 5),
                "excess_var_above_measurement_noise": round(excess_var, 5),
                "residual_to_noise_ratio": round(ratio, 3),
                "status": nf_status,
                "do_not_assume_irreducible_noise": bool(ratio > 1.5),
            }
        else:
            noise_floor_diagnosis = {
                "measurement_noise_var": None,
                "residual_var": round(dev_mse, 5),
                "status": "NOISE_FLOOR_UNKNOWN_REPLICATES_RECOMMENDED",
                "do_not_assume_irreducible_noise": True,
            }

        # 9. Translate predictable residual structure & heteroscedasticity into explicit candidate operators!
        cand_mean = self._propose_mean_candidates(model, X_train, r_oof, best_oof_pred)
        cand_var = self._propose_variance_candidates(model, X_train, z_oof, het_var_scores)

        return ResidualDiagnosticReport(
            oof_resid_r2_by_model=oof_r2_map,
            best_oof_model=best_lname,
            best_oof_r2=best_oof_r2,
            best_dev_resid_r2=best_dev_r2,
            reproducible_predictable_fraction=reproducible_frac,
            oof_perm_p_value=perm_p,
            signed_summary=signed_summary,
            conditional_bias_max_abs=max_cond_bias,
            heteroscedasticity=heteroscedasticity,
            calibration=calibration,
            distributional_tail_gap=distributional_tail_gap,
            quadrant_audit=quadrant_audit,
            noise_floor_diagnosis=noise_floor_diagnosis,
            candidate_mean_terms=cand_mean,
            candidate_variance_terms=cand_var,
        )

    def _propose_mean_candidates(
        self,
        model: InterpretableGenerativeModel,
        X_train: np.ndarray,
        r_oof: np.ndarray,
        bb_oof_pred: np.ndarray,
    ) -> List[Tuple[OperatorTerm, float, str]]:
        """Translate OOF residual structure into explicit mathematical operators:
          - 1D linear, nonlinear (square/abs/sin/tanh) including weak rare power-law tail drivers
          - Pairwise bilinear epistasis (x_i * x_j) & competitive repression (x_i / (1 + k*relu(x_j)))
          - 3-way combinatorial epistasis (triple_prod & and_not_triple)
          - Catastrophic-tail enriched rare localized interactions (scored by both R^2 and tail t-stat!)
        """
        N_tr, D = X_train.shape
        existing_sigs = {t.signature() for t in model.terms}
        proposals: List[Tuple[OperatorTerm, float, str]] = []
        r_var = max(float(np.var(r_oof)), 1e-12)
        r_sd = math.sqrt(r_var)

        def _corr_r2_and_t(feat: np.ndarray) -> Tuple[float, float]:
            f_sd = float(np.std(feat))
            if f_sd < 1e-9:
                return 0.0, 0.0
            c = float(np.corrcoef(feat, r_oof)[0, 1])
            if np.isnan(c):
                return 0.0, 0.0
            r2 = c * c
            t_stat = abs(c) * math.sqrt(max(N_tr - 2, 1) / max(1.0 - r2, 1e-9))
            return r2, t_stat

        # Identify catastrophic-error tail points (|r_oof| > 2.2 * sd) to surface rare/weak mechanisms!
        cat_mask = np.abs(r_oof) > 2.2 * r_sd
        n_cat = int(np.sum(cat_mask))

        # 1. Single-variable proposals (including weak/rare linear drivers via t-stat!)
        #    Skip expensive Nelder-Mead sin/tanh fits on variables with near-zero marginal/nonlinear signal when D > 10.
        for j in range(D):
            xj = X_train[:, j]
            r2_lin, t_lin = _corr_r2_and_t(xj)
            t_lin_op = OperatorTerm("linear", (j,), (), provenance="residual_linear")
            if t_lin_op.signature() not in existing_sigs and (r2_lin > 0.008 or t_lin > 3.2):
                proposals.append((t_lin_op, r2_lin + 0.003 * max(0.0, t_lin - 3.0), f"linear/weak-tail residual on x{j} (t={t_lin:.1f})"))

            for kind, vals in (("square", xj ** 2), ("abs", np.abs(xj))):
                t_q = OperatorTerm(kind, (j,), (), provenance=f"residual_{kind}")
                if t_q.signature() not in existing_sigs:
                    r2_q, t_q_st = _corr_r2_and_t(vals)
                    if r2_q > 0.025 and t_q_st > 4.0:
                        proposals.append((t_q, r2_q, f"{kind} residual signal on x{j}"))

            # Run nonlinear oscillatory/saturating fits when variable is active, low-D, or has nontrivial binned variance
            run_1d_nl = (D <= 8) or (r2_lin > 0.015) or any(j in t.vars for t in model.terms)
            if not run_1d_nl:
                # Quick 4-bin variance check for zero-mean symmetric nonlinearities like sin(w*x)
                qs = np.quantile(xj, [0.25, 0.5, 0.75])
                if qs[2] > qs[0] + 1e-6:
                    b_means = [
                        float(np.mean(r_oof[m])) ** 2 * float(np.mean(m))
                        for m in (xj <= qs[0], (xj > qs[0]) & (xj <= qs[1]), (xj > qs[1]) & (xj <= qs[2]), xj > qs[2])
                        if np.sum(m) >= 5
                    ]
                    run_1d_nl = (sum(b_means) / r_var) > 0.025

            if run_1d_nl:
                t_sin_sig = f"sin({j})"
                if t_sin_sig not in existing_sigs:
                    t_sin, r2_sin = fit_sin_operator(xj, r_oof, j, provenance="residual_invented_sin")
                    if r2_sin > 0.04:
                        proposals.append((t_sin, r2_sin, f"oscillatory residual pattern on x{j}"))

                t_tanh_sig = f"tanh({j})"
                if t_tanh_sig not in existing_sigs:
                    lin_idx = next((idx for idx, t in enumerate(model.terms) if t.kind == "linear" and t.vars == (j,)), None)
                    if lin_idx is not None and model.beta_ is not None:
                        partial_y = r_oof + model.beta_[lin_idx + 1] * xj
                        t_tanh, r2_t = fit_tanh_operator(xj, partial_y, j, provenance="residual_specialized_tanh")
                        lin_r2 = float(np.corrcoef(xj, partial_y)[0, 1]) ** 2 if np.std(xj) > 1e-9 else 0.0
                        if r2_t > lin_r2 + 0.015:
                            proposals.append((t_tanh, r2_t - lin_r2, f"saturating tanh improves over linear x{j}"))
                    else:
                        t_tanh, r2_t = fit_tanh_operator(xj, r_oof, j, provenance="residual_invented_tanh")
                        if r2_t > 0.03:
                            proposals.append((t_tanh, r2_t, f"saturating residual signal on x{j}"))

        # 2. Pairwise bilinear epistasis x_i * x_j (uses t-stat so RARE catastrophic epistatic pairs surface!)
        pair_candidates_scored = []
        for i in range(D):
            xi = X_train[:, i]
            for j in range(i + 1, D):
                prod = xi * X_train[:, j]
                r2_p, t_p = _corr_r2_and_t(prod)
                pair_candidates_scored.append((t_p, r2_p, i, j))
                t_prod = OperatorTerm("prod", (i, j), (), provenance="residual_interaction_prod")
                if t_prod.signature() not in existing_sigs and (r2_p > 0.008 or t_p > 3.5):
                    # Catastrophic-tail boost when pair explains extreme errors!
                    cat_boost = 0.0
                    if n_cat >= 4:
                        active_pair = np.abs(prod) > 0.25 * max(float(np.max(np.abs(prod))), 1e-6)
                        if np.sum(active_pair) >= 4:
                            cat_rate = float(np.mean(cat_mask[active_pair]))
                            base_rate = max(float(np.mean(cat_mask)), 1e-3)
                            if cat_rate > 2.5 * base_rate:
                                cat_boost = 0.02 * min(cat_rate / base_rate, 6.0)
                    proposals.append((t_prod, r2_p + 0.004 * max(0.0, t_p - 3.0) + cat_boost, f"epistatic interaction x{i}*x{j} (t={t_p:.1f})"))

        # 3. Competitive mutual-exclusion repression x_i / (1 + k * ReLU(x_j))
        #    Test pairs where x_i has active/marginal signal OR top pairwise residual coupling!
        pair_candidates_scored.sort(reverse=True)
        rep_pairs_to_test = set((i, j) for _, _, i, j in pair_candidates_scored[:12])
        for t in model.terms:
            if t.kind == "linear" and len(t.vars) == 1:
                vi = t.vars[0]
                for vj in range(D):
                    if vj != vi:
                        rep_pairs_to_test.add((min(vi, vj), max(vi, vj)))
        for i, j in list(rep_pairs_to_test)[:28]:
            for a, b in ((i, j), (j, i)):
                t_rep = OperatorTerm("repression", (a, b), (4.0,), provenance="residual_repression")
                if t_rep.signature() in existing_sigs:
                    continue
                val_rep = t_rep.evaluate(X_train)
                r2_rep, t_rep_st = _corr_r2_and_t(val_rep)
                # Ensure repression genuinely improves over plain linear x_a
                r2_a, _ = _corr_r2_and_t(X_train[:, a])
                if (r2_rep > max(r2_a + 0.015, 0.025)) and t_rep_st > 4.0:
                    proposals.append((t_rep, r2_rep + 0.004 * max(0.0, t_rep_st - 3.5), f"competitive repression x{a}/(1+4*relu(x{b})) (t={t_rep_st:.1f})"))

        # 4. 3-way combinatorial epistasis (triple_prod and and_not_triple) anchored on top residual pairs!
        for _, _, i, j in pair_candidates_scored[:10]:
            ai = np.maximum(X_train[:, i], 0.0)
            aj = np.maximum(X_train[:, j], 0.0)
            pij = X_train[:, i] * X_train[:, j]
            r2_ij, _ = _corr_r2_and_t(pij)
            for k in range(D):
                if k == i or k == j:
                    continue
                # 4a. Pure 3-way product x_i * x_j * x_k
                tp = OperatorTerm("triple_prod", (i, j, k), (), provenance="residual_3way_prod")
                if tp.signature() not in existing_sigs:
                    r2_3, t_3 = _corr_r2_and_t(pij * X_train[:, k])
                    if r2_3 > max(r2_ij + 0.02, 0.025) and t_3 > 4.5:
                        proposals.append((tp, r2_3 + 0.004 * max(0.0, t_3 - 4.0), f"3-way epistasis x{i}*x{j}*x{k} (t={t_3:.1f})"))
                # 4b. 3-way activator-activator-repressor gate: relu(x_i)*relu(x_j)*(1-clip(x_k))
                an = OperatorTerm("and_not_triple", (i, j, k), (), provenance="residual_3way_and_not")
                if an.signature() not in existing_sigs:
                    val_an = ai * aj * (1.0 - np.clip(X_train[:, k], 0.0, 1.0))
                    r2_an, t_an = _corr_r2_and_t(val_an)
                    if r2_an > max(r2_ij + 0.015, 0.02) and t_an > 4.5:
                        proposals.append((an, r2_an + 0.004 * max(0.0, t_an - 4.0), f"3-way AND-NOT gate ({i},{j},~{k}) (t={t_an:.1f})"))

        # 5. Localized RARE corner interactions (continuous thresholded pairs for non-binary domains)
        tail_mask = np.abs(r_oof) > 1.8 * r_sd
        pair_tail_scores = []
        for i in range(D):
            for j in range(i + 1, D):
                if np.sum(tail_mask) >= 4:
                    mi = abs(float(np.mean(X_train[tail_mask, i])))
                    mj = abs(float(np.mean(X_train[tail_mask, j])))
                    pair_tail_scores.append((mi * mj, i, j))
                else:
                    pair_tail_scores.append((0.0, i, j))
        pair_tail_scores.sort(reverse=True)
        for _, i, j in pair_tail_scores[:5]:
            t_rare, r2_rare = fit_rare_threshold_pair_operator(X_train, r_oof, i, j, provenance="residual_rare_corner")
            if t_rare is not None and t_rare.signature() not in existing_sigs and r2_rare > 0.02:
                proposals.append((t_rare, r2_rare, f"rare localized corner interaction on (x{i}, x{j})"))

        # Deduplicate proposals by signature keeping highest score
        best_by_sig: Dict[str, Tuple[OperatorTerm, float, str]] = {}
        for op, sc, rsn in proposals:
            sg = op.signature()
            if sg not in best_by_sig or sc > best_by_sig[sg][1]:
                best_by_sig[sg] = (op, sc, rsn)
        out_props = sorted(best_by_sig.values(), key=lambda tup: -tup[1])
        return out_props[:14]

    def _propose_variance_candidates(
        self,
        model: InterpretableGenerativeModel,
        X_train: np.ndarray,
        z_oof: np.ndarray,
        het_var_scores: List[Dict[str, Any]],
    ) -> List[Tuple[VarianceTerm, float, str]]:
        existing_vsigs = {vt.signature() for vt in model.variance_terms}
        out: List[Tuple[VarianceTerm, float, str]] = []
        for item in het_var_scores[:3]:
            j = int(item["var"])
            rho = abs(float(item["spearman_abs_x_vs_abs_z"]))
            if rho < 0.08:
                continue
            for kind, params in (("hinge_abs", (0.8,)), ("abs", ()), ("square", ())):
                vt = VarianceTerm(kind, j, params, provenance="residual_heteroscedasticity")
                if vt.signature() not in existing_vsigs:
                    out.append((vt, rho, f"conditional variance grows with |x{j}| (rho={rho:.3f})"))
        out.sort(key=lambda tup: -tup[1])
        return out[:6]
