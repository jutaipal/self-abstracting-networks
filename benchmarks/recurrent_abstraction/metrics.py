"""Evaluation metrics for Track 1: overall, rare-missing, imperfect-prior, private-exception,
decoy specificity, catastrophic errors, and net skill."""

from __future__ import annotations

import numpy as np
from data import Track1Problem
from model import FittedModel


def evaluate_model(prob: Track1Problem, model: FittedModel) -> dict[str, float]:
    pred_test = model.predict(prob.X_test)
    err_clean = pred_test - prob.Y_test_clean
    clean_mse = float(np.mean(err_clean * err_clean))
    y_var = float(np.var(prob.Y_test_clean))
    clean_r2 = 1.0 - clean_mse / max(y_var, 1e-12)

    abs_err = np.abs(err_clean)
    p99_err = float(np.percentile(abs_err, 99))
    wild_rate = float(np.mean(abs_err > 3.0 * prob.noise_sd))

    # Paired counterfactual interventions across all 36 probes (20 true + 16 decoy)
    n_probes = prob.X_probe_pre.shape[0]
    pred_delta = np.empty((n_probes, prob.n_contexts), dtype=np.float64)
    for m in range(n_probes):
        y_pre = model.predict(prob.X_probe_pre[m])
        y_post = model.predict(prob.X_probe_post[m])
        pred_delta[m] = (y_post - y_pre).mean(axis=0)

    true_delta = prob.true_probe_delta[:20]
    pred_true = pred_delta[:20]
    pred_decoy = pred_delta[20:]

    # Functional recovery per true mechanism: squared error < 0.5 * true^2 AND cosine > 0.7
    true_sq = np.sum(true_delta * true_delta, axis=1)
    err_sq = np.sum((pred_true - true_delta) ** 2, axis=1)
    dot = np.sum(pred_true * true_delta, axis=1)
    denom = np.sqrt(np.maximum(true_sq, 1e-12) * np.maximum(np.sum(pred_true * pred_true, axis=1), 1e-12))
    cos_eff = dot / denom
    recovered = (err_sq < 0.5 * true_sq) & (cos_eff > 0.7)

    # Detector directional alignment (best signed cosine among active columns of model.W)
    active_cols = np.linalg.norm(model.B, axis=1) > 1e-4
    if np.any(active_cols) and model.W.shape[1] > 0:
        W_act = model.W[:, active_cols]
        W_cos = np.max(prob.W_true.T @ W_act, axis=1)  # signed best cosine per true feature
    else:
        W_cos = np.zeros(20, dtype=np.float64)

    groups = np.array(prob.group_names)

    def grp_rec(name: str) -> float:
        mask = groups == name
        return float(np.mean(recovered[mask])) if np.any(mask) else 0.0

    def grp_cos(name: str) -> float:
        mask = groups == name
        return float(np.mean(W_cos[mask])) if np.any(mask) else 0.0

    rare_mask = groups == "rare_missing"
    rare_eff_mse = float(np.mean(err_sq[rare_mask]) / prob.n_contexts)
    rare_true_sq = float(np.mean(true_sq[rare_mask]))

    # Private tissue-specific exception recovery (strictly in orthogonal complement of shared rank-2 truth)
    _, _, Vt_sh = np.linalg.svd(prob.B_true_shared, full_matrices=False)
    V_sh = Vt_sh[:2].T
    P_perp = np.eye(prob.n_contexts) - V_sh @ V_sh.T
    priv_idx = np.where(prob.has_private)[0]
    true_priv_delta = true_delta[priv_idx] @ P_perp
    pred_priv_delta = pred_true[priv_idx] @ P_perp
    priv_true_sq = np.sum(true_priv_delta ** 2, axis=1)
    priv_err_sq = np.sum((pred_priv_delta - true_priv_delta) ** 2, axis=1)
    priv_dot = np.sum(pred_priv_delta * true_priv_delta, axis=1)
    priv_cos = priv_dot / np.sqrt(
        np.maximum(priv_true_sq, 1e-12) * np.maximum(np.sum(pred_priv_delta ** 2, axis=1), 1e-12)
    )
    priv_rec = float(np.mean((priv_err_sq < 0.5 * priv_true_sq) & (priv_cos > 0.7)))

    # Decoy specificity & false power
    decoy_norm = np.linalg.norm(pred_decoy, axis=1)
    decoy_sq = decoy_norm ** 2
    decoy_mse = float(np.mean(decoy_sq) / prob.n_contexts)
    decoy_rms = float(np.sqrt(np.mean(decoy_sq)))
    decoy_spec = float(np.mean(decoy_norm < 0.35))
    # Matched-specificity rare-missing sensitivity: must exceed 95th percentile decoy amplitude AND be recovered
    decoy_thr95 = float(np.percentile(decoy_norm, 95))
    rare_norm = np.linalg.norm(pred_true[rare_mask], axis=1)
    rare_sens_spec95 = float(np.mean(recovered[rare_mask] & (rare_norm > decoy_thr95)))

    # Net skill balancing rare recovery against decoy leakage (positive only if signal beats decoy clutter)
    rare_net_skill = float(1.0 - (np.mean(err_sq[rare_mask]) + 4.0 * np.mean(decoy_sq)) / max(rare_true_sq, 1e-12))

    # For whole-label permutation, total prediction energy on test inputs measures spurious fitting
    pred_energy = float(np.mean((pred_test - pred_test.mean(axis=0, keepdims=True)) ** 2))

    return {
        "clean_mse": clean_mse,
        "clean_r2": clean_r2,
        "p99_err": p99_err,
        "wild_rate": wild_rate,
        "total_rec": float(np.mean(recovered)),
        "anchor_rec": grp_rec("anchor"),
        "imp_prior_rec": grp_rec("imp_prior"),
        "rare_missing_rec": grp_rec("rare_missing"),
        "rare_sens_spec95": rare_sens_spec95,
        "mod_missing_rec": grp_rec("mod_missing"),
        "priv_rec": priv_rec,
        "imp_prior_cos": grp_cos("imp_prior"),
        "rare_missing_cos": grp_cos("rare_missing"),
        "rare_eff_mse": rare_eff_mse,
        "decoy_rms": decoy_rms,
        "decoy_mse": decoy_mse,
        "decoy_spec": decoy_spec,
        "rare_net_skill": rare_net_skill,
        "pred_energy": pred_energy,
        "n_active": float(np.sum(active_cols)),
        "shared_rank": float(model.shared_rank),
        "fit_s": float(model.fit_seconds),
    }
