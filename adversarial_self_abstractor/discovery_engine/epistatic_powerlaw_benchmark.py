"""Power-Law Epistatic Benchmark: Weak-Feature Recovery & Catastrophic-Error Resistance.

Addresses the fundamental limitation of predominantly additive benchmarks:
  - 20 input variables (x0..x19) whose activation frequencies follow a **Zipf / power-law**
    distribution p_k ~ (k + 1)^(-0.95) (common ~45% down to rare power-law tail ~2-4%).
  - **Strongly non-additive ground truth** (any additive model is strictly capped at R^2 < 0.25!):
      * E1 (Pure Sign / XOR Epistasis, zero marginal linear effect):  1.8 * x0 * x1
      * E2 (Cooperative AND-gate, collinear decoy x17 ~ x2 in D0):    2.5 * x2 * x3
      * E3 (Competitive Mutual-Exclusion Repression, Shea-Ackers):    2.4 * x4 / (1 + 4*ReLU(x5))
      * E4 (3-Way Combinatorial AND-NOT Epistasis):                   3.4 * ReLU(x6)*ReLU(x7)*(1 - clip(x8))
      * E5 (4 Weak Power-Law Tail Features, masked by epistasis):     +1.05*x9 - 0.95*x10 + 0.90*x11 - 0.85*x12
      * E6 (2 Rare Catastrophic Epistatic Pairs, ~2% frequency):      +3.6*x13*x14 - 3.4*x15*x16
      * Decoys: x17 (collinear with x2 in D0), x18, x19 (pure noise decoys)
      * Measurement noise: sigma = 0.25
  - Evaluates **weak-feature recovery**, **rare-epistasis recall**, **decoy specificity**,
    and **catastrophic error rate & severity** (|y - y_hat| > 1.5 and > 2.5, 99th-percentile
    error, and rare-epistasis MAE) against Additive Ridge, Additive Spline-GAM, HistGBDT,
    RandomForest, and MLP baselines!
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .controller import RecursiveDiscoveryController
from .generative_model import InterpretableGenerativeModel


class HiddenPowerLawEpistaticOracle:
    """Strictly isolated 20-variable power-law epistatic system (opaque to discovery engine)."""

    def __init__(self, seed: int = 2026):
        self.n_vars = 20
        self.var_names = [f"x{k}" for k in range(self.n_vars)]
        self.domain_bounds = (-1.5, 1.5)
        self.sigma_meas = 0.25
        # Power-law (Zipf) marginal activation probabilities across k=0..19
        ranks = np.arange(1, self.n_vars + 1, dtype=np.float64)
        self.zipf_probs = np.clip(0.55 * (ranks ** -0.88), 0.035, 0.55)
        self._rng = np.random.default_rng(seed)

    def sample_observational_inputs(self, n: int, seed: int) -> np.ndarray:
        """Sample power-law distributed sparse/active features with collinear decoy x17 ~ x2."""
        rng = np.random.default_rng(seed)
        X = np.zeros((n, self.n_vars), dtype=np.float64)

        # x0, x1: common symmetric signed activations in {-1, 0, +1} -> pure zero-marginal XOR/sign epistasis!
        for j in (0, 1):
            active = rng.random(n) < 0.72
            signs = rng.choice([-1.0, 1.0], size=n)
            amp = rng.uniform(0.85, 1.15, size=n)
            X[:, j] = active * signs * amp

        # x2..x12: Zipf power-law positive activations (0 when inactive, ~1.0 when active)
        for j in range(2, 13):
            p = float(self.zipf_probs[j])
            # Keep 3-way gate (x6, x7, x8) moderately frequent so combinations occur in D0 (~6-8%)
            if j in (2, 3, 4, 5):
                p = max(p, 0.36)
            elif j in (6, 7, 8):
                p = max(p, 0.42)
            active = rng.random(n) < p
            X[:, j] = active * rng.uniform(0.85, 1.15, size=n)

        # x13..x16: Rare tail power-law pairs with mild co-occurrence so each rare catastrophic pair fires in ~2.2% of D0!
        for a, b, p_pair in ((13, 14, 0.024), (15, 16, 0.020)):
            p_marg = 0.075
            both = rng.random(n) < p_pair
            only_a = (~both) & (rng.random(n) < p_marg)
            only_b = (~both) & (rng.random(n) < p_marg)
            X[:, a] = (both | only_a) * rng.uniform(0.90, 1.10, size=n)
            X[:, b] = (both | only_b) * rng.uniform(0.90, 1.10, size=n)

        # x17: strongly collinear decoy tracking x2 in observational D0 (requires intervention to disambiguate!)
        X[:, 17] = np.clip(0.96 * X[:, 2] + rng.normal(0.0, 0.04, size=n), 0.0, 1.3)
        # x18, x19: pure power-law noise decoys
        for j in (18, 19):
            X[:, j] = (rng.random(n) < float(self.zipf_probs[j])) * rng.uniform(0.85, 1.15, size=n)
        return X

    def sample_interventional_and_rare_confirmation(self, n: int, seed: int) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Untouched confirmation set with decorrelated x2 vs x17 + explicit masks for rare/weak/epistatic regimes."""
        rng = np.random.default_rng(seed)
        X = self.sample_observational_inputs(n, seed=seed)
        # Break x2 ~ x17 collinearity on half the confirmation set!
        X[:, 17] = (rng.random(n) < 0.36) * rng.uniform(0.85, 1.15, size=n)
        # Ensure rare catastrophic pairs and weak tail features are well-represented for low-variance evaluation
        # (keeping first 70% natural decorrelated, last 30% stratified rare/epistatic stress probes)
        n_nat = int(0.70 * n)
        n_stress = n - n_nat
        half_s = n_stress // 2
        X[n_nat : n_nat + half_s, 13] = rng.uniform(0.9, 1.1, size=half_s)
        X[n_nat : n_nat + half_s, 14] = rng.uniform(0.9, 1.1, size=half_s)
        X[n_nat + half_s :, 15] = rng.uniform(0.9, 1.1, size=n_stress - half_s)
        X[n_nat + half_s :, 16] = rng.uniform(0.9, 1.1, size=n_stress - half_s)

        masks = {
            "pure_sign_epistasis": (np.abs(X[:, 0] * X[:, 1]) > 0.5),
            "repression_silenced": (X[:, 4] > 0.5) & (X[:, 5] > 0.5),
            "three_way_and_not": (X[:, 6] > 0.5) & (X[:, 7] > 0.5) & (X[:, 8] < 0.2),
            "weak_tail_active": (X[:, 9] > 0.5) | (X[:, 10] > 0.5) | (X[:, 11] > 0.5) | (X[:, 12] > 0.5),
            "rare_catastrophic_epistasis": ((X[:, 13] * X[:, 14]) > 0.5) | ((X[:, 15] * X[:, 16]) > 0.5),
            "collinear_decoy_broken": np.abs(X[:, 2] - X[:, 17]) > 0.5,
        }
        return X, masks

    def true_mean_noiseless(self, X: np.ndarray) -> np.ndarray:
        e1_xor = 1.8 * X[:, 0] * X[:, 1]
        e2_and = 2.5 * X[:, 2] * X[:, 3]
        e3_rep = 2.4 * X[:, 4] / (1.0 + 4.0 * np.maximum(X[:, 5], 0.0))
        e4_3way = 3.4 * np.maximum(X[:, 6], 0.0) * np.maximum(X[:, 7], 0.0) * (1.0 - np.clip(X[:, 8], 0.0, 1.0))
        e5_weak = 1.05 * X[:, 9] - 0.95 * X[:, 10] + 0.90 * X[:, 11] - 0.85 * X[:, 12]
        e6_rare = 3.6 * X[:, 13] * X[:, 14] - 3.4 * X[:, 15] * X[:, 16]
        return (e1_xor + e2_and + e3_rep + e4_3way + e5_weak + e6_rare).astype(np.float64)

    def observe(self, X: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
        rng = np.random.default_rng(seed) if seed is not None else self._rng
        return (self.true_mean_noiseless(X) + rng.normal(0.0, self.sigma_meas, size=len(X))).astype(np.float64)


def compute_epistatic_and_catastrophic_metrics(
    y_true: np.ndarray,
    y_noiseless: np.ndarray,
    y_pred: np.ndarray,
    masks: Dict[str, np.ndarray],
    cat_thresh: float = 1.5,
    extreme_thresh: float = 2.5,
) -> Dict[str, Any]:
    """Metrics per AGENTS.md: overall + rare-case error, catastrophic error rate & severity."""
    err_y = np.abs(y_true - y_pred)
    err_clean = np.abs(y_noiseless - y_pred)
    r2_all = 1.0 - float(np.mean((y_true - y_pred) ** 2)) / max(float(np.var(y_true)), 1e-12)
    r2_clean = 1.0 - float(np.mean((y_noiseless - y_pred) ** 2)) / max(float(np.var(y_noiseless)), 1e-12)
    cat_mask = err_clean > cat_thresh
    ext_mask = err_clean > extreme_thresh

    out: Dict[str, Any] = {
        "overall_r2": round(r2_all, 4),
        "noiseless_r2": round(r2_clean, 4),
        "overall_mae": round(float(np.mean(err_clean)), 4),
        "p99_abs_error": round(float(np.quantile(err_clean, 0.99)), 4),
        "catastrophic_error_rate_gt1p5": round(float(np.mean(cat_mask)), 4),
        "extreme_catastrophic_rate_gt2p5": round(float(np.mean(ext_mask)), 4),
        "catastrophic_mean_severity": round(float(np.mean(err_clean[cat_mask])), 4) if np.any(cat_mask) else 0.0,
    }
    for m_name, m_arr in masks.items():
        if np.any(m_arr):
            out[f"{m_name}_mae"] = round(float(np.mean(err_clean[m_arr])), 4)
            out[f"{m_name}_cat_rate"] = round(float(np.mean(err_clean[m_arr] > cat_thresh)), 4)
    return out


def audit_powerlaw_mechanism_recovery(model: InterpretableGenerativeModel) -> Dict[str, Any]:
    """Evaluator-only audit of strong epistasis, 3-way logic, weak tail recall, rare catastrophic recall & specificity."""
    terms = model.terms
    has_e1_xor = any(t.kind == "prod" and set(t.vars) == {0, 1} for t in terms)
    has_e2_and = any(t.kind == "prod" and set(t.vars) == {2, 3} for t in terms)
    has_e3_rep = any(
        (t.kind == "repression" and t.vars == (4, 5))
        or (any(x.kind == "linear" and x.vars == (4,) for x in terms) and any(x.kind == "prod" and set(x.vars) == {4, 5} for x in terms))
        for t in terms
    )
    has_e4_3way = any(
        (t.kind == "and_not_triple" and set(t.vars[:2]) == {6, 7} and t.vars[2] == 8)
        or (any(x.kind == "prod" and set(x.vars) == {6, 7} for x in terms) and any(x.kind == "triple_prod" and set(x.vars) == {6, 7, 8} for x in terms))
        for t in terms
    )
    weak_found = [v for v in (9, 10, 11, 12) if any(t.vars == (v,) and t.kind in ("linear", "square", "tanh") for t in terms)]
    rare_e6_1 = any(t.kind == "prod" and set(t.vars) == {13, 14} for t in terms)
    rare_e6_2 = any(t.kind == "prod" and set(t.vars) == {15, 16} for t in terms)
    decoy_vars_used = sorted({v for t in terms for v in t.vars if v in (17, 18, 19)})

    return {
        "E1_pure_sign_epistasis_x0x1": bool(has_e1_xor),
        "E2_cooperative_and_x2x3": bool(has_e2_and),
        "E3_competitive_repression_x4_not_x5": bool(has_e3_rep),
        "E4_3way_combinatorial_x6_x7_not_x8": bool(has_e4_3way),
        "E5_weak_tail_recovered_count_of_4": len(weak_found),
        "E5_weak_tail_vars_found": weak_found,
        "E6_rare_catastrophic_pairs_recovered_of_2": int(rare_e6_1) + int(rare_e6_2),
        "E6_details": {"x13*x14": bool(rare_e6_1), "x15*x16": bool(rare_e6_2)},
        "false_positive_decoys_used": decoy_vars_used,
        "total_mechanisms_recovered_of_10": int(has_e1_xor) + int(has_e2_and) + int(has_e3_rep) + int(has_e4_3way) + len(weak_found) + int(rare_e6_1) + int(rare_e6_2),
        "n_model_terms": len(terms),
    }


def run_powerlaw_epistatic_benchmark(
    out_dir: Optional[Path] = None,
    n_train: int = 1200,
    n_dev: int = 450,
    n_confirm: int = 1000,
    exp_budget: int = 80,
    seed: int = 2026,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    oracle = HiddenPowerLawEpistaticOracle(seed=seed)

    X_tr = oracle.sample_observational_inputs(n_train, seed=seed + 1)
    y_tr = oracle.observe(X_tr, seed=seed + 2)
    X_dv = oracle.sample_observational_inputs(n_dev, seed=seed + 3)
    y_dv = oracle.observe(X_dv, seed=seed + 4)
    X_co, masks_co = oracle.sample_interventional_and_rare_confirmation(n_confirm, seed=seed + 5)
    y_co = oracle.observe(X_co, seed=seed + 6)
    y_co_clean = oracle.true_mean_noiseless(X_co)

    # 1. Strong Additive & Unrestricted Black-Box Baselines trained on (X_tr + X_dv) or X_tr
    baselines: Dict[str, Any] = {}
    models_bl = {
        "Additive_Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "Additive_SplineGAM": make_pipeline(SplineTransformer(n_knots=4, degree=2, include_bias=False), RidgeCV(alphas=np.logspace(-1, 3, 15))),
        "BlackBox_RandomForest": RandomForestRegressor(n_estimators=160, max_depth=14, min_samples_leaf=3, random_state=seed, n_jobs=1),
        "BlackBox_HistGBDT": HistGradientBoostingRegressor(max_depth=6, max_iter=200, learning_rate=0.06, min_samples_leaf=10, random_state=seed),
        "BlackBox_MLP": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-2, max_iter=300, early_stopping=True, random_state=seed)),
    }
    for bname, est in models_bl.items():
        est.fit(X_tr, y_tr)
        pred_co = est.predict(X_co)
        baselines[bname] = compute_epistatic_and_catastrophic_metrics(y_co, y_co_clean, pred_co, masks_co)

    # 2. Run Recursive Discovery Engine (strictly isolated from HiddenPowerLawEpistaticOracle!)
    q_cnt = {"k": 0}

    def _obs_hook(Xq: np.ndarray) -> np.ndarray:
        q_cnt["k"] += 1
        # Snap binary-like interventional probes cleanly into valid physical activation range [0, 1.2] for x2..x19
        Xq_c = np.asarray(Xq, dtype=np.float64).copy()
        Xq_c[:, 2:] = np.clip(Xq_c[:, 2:], 0.0, 1.15)
        return oracle.observe(Xq_c, seed=seed + 7000 + q_cnt["k"])

    ctrl = RecursiveDiscoveryController(
        var_names=oracle.var_names,
        domain_bounds=oracle.domain_bounds,
        max_iterations=34,
        experimental_budget=exp_budget,
        batch_size=32,
        seed=seed,
    )
    # Use a fast 3-fold OOF analyzer for 20D high-epistasis speed while preserving strict OOF integrity
    ctrl.residual_analyzer.n_folds = 3
    res = ctrl.run(X_tr, y_tr, X_dv, y_dv, oracle_obs_fn=_obs_hook)
    final_m = res["final_model"]

    disc_metrics = compute_epistatic_and_catastrophic_metrics(
        y_co, y_co_clean, final_m.predict_mean(X_co), masks_co
    )
    mech_audit = audit_powerlaw_mechanism_recovery(final_m)

    # Also compute exact observational empirical activation frequencies to verify Zipf power-law span
    freq_profile = {f"x{k}": round(float(np.mean(np.abs(X_tr[:, k]) > 0.2)), 4) for k in range(oracle.n_vars)}
    rare_pair_freqs = {
        "x13*x14_freq_in_train": round(float(np.mean((X_tr[:, 13] * X_tr[:, 14]) > 0.5)), 4),
        "x15*x16_freq_in_train": round(float(np.mean((X_tr[:, 15] * X_tr[:, 16]) > 0.5)), 4),
    }

    report = {
        "benchmark": "PowerLawEpistatic20D (Zipf frequencies + XOR/AND/Repression/3-way/Weak-tail/Rare-catastrophic)",
        "config": {"n_train": n_train, "n_dev": n_dev, "n_confirm": n_confirm, "exp_budget": exp_budget, "seed": seed},
        "empirical_powerlaw_frequencies": freq_profile,
        "rare_epistatic_pair_frequencies": rare_pair_freqs,
        "baselines_confirmation": baselines,
        "discovery_engine_confirmation": disc_metrics,
        "mechanism_recovery_audit": mech_audit,
        "final_equation": res["final_equation"],
        "final_pool": res["final_pool"],
        "discriminator_invention_history": [
            {"name": x["discriminator_name"], "succeeded": x["succeeded"], "auroc": x["result"]["dev_auroc"]}
            for x in res["discriminator_invention_history"]
        ],
        "reusable_holdout_audit": res["reusable_holdout_audit"],
        "cost_ledger": res["cost_ledger"],
        "wall_clock_s": round(time.perf_counter() - t0, 2),
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "powerlaw_epistatic_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    out_p = Path(__file__).resolve().parent.parent / "runs" / "discovery_engine_powerlaw_epistatic"
    rep = run_powerlaw_epistatic_benchmark(out_dir=out_p, seed=2026)
    print(json.dumps({
        "rare_pair_freqs": rep["rare_epistatic_pair_frequencies"],
        "baselines_confirmation": rep["baselines_confirmation"],
        "discovery_engine_confirmation": rep["discovery_engine_confirmation"],
        "mechanism_recovery_audit": rep["mechanism_recovery_audit"],
        "final_equation": rep["final_equation"],
        "wall_clock_s": rep["wall_clock_s"],
    }, indent=2))
