"""Multi-metric F45 Predictive & Generative Evaluation (`san.eval.metrics`).

Pure NumPy/stdlib (optional scipy for PIT calibration). Works on **ANY** `san.core.Predictor`,
`san.core.Generator`, or plain callable — even if every current SAN algorithm is replaced.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, Optional, Sequence
import numpy as np

from san.core.protocols import Generator, Predictor
from san.core.types import coerce_prediction


def _auroc_binary(y: np.ndarray, scores: np.ndarray) -> float:
    y_b = (y > 0.5).astype(np.int64)
    n_pos = int(np.sum(y_b == 1))
    n_neg = int(np.sum(y_b == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    s_sorted = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos = float(np.sum(ranks[y_b == 1]))
    return float((sum_pos - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def evaluate_predictor_f45(
    predictor: Any,
    X: Any,
    y: Any,
    *,
    rare_mask: Optional[Any] = None,
    cat_threshold: float = 1.5,
    sign_threshold: float = 0.5,
    tail_threshold: Optional[float] = None,
    groups: Optional[Any] = None,
    familiar_mask: Optional[Any] = None,
    baseline_mean: Optional[Any] = None,
    uncollided_mask: Optional[Any] = None,
    task: str = "auto",  # "auto" | "regression" | "binary"
) -> Dict[str, Any]:
    """Compute the full AGENTS.md F45 multi-metric evaluation vector for ANY `Predictor` or callable.

    Never collapses performance to a single scalar: reports accuracy, proper NLL in bits,
    calibration (when uncertainty is available), catastrophic tail error, rare-stratum metrics,
    optional anchor drift, and actual wall-clock inference cost.
    """
    t0 = time.perf_counter()
    if isinstance(predictor, Predictor):
        pred = coerce_prediction(predictor.predict(X))
    elif callable(predictor):
        pred = coerce_prediction(predictor(X))
    else:
        raise TypeError(f"Expected Predictor or callable, got {type(predictor).__name__}")
    elapsed = time.perf_counter() - t0

    y_arr = np.asarray(y, dtype=np.float64).ravel()
    mu = np.asarray(pred.mean, dtype=np.float64).ravel()
    if len(mu) != len(y_arr):
        raise ValueError(f"Prediction length {len(mu)} != target length {len(y_arr)}")

    if task == "auto":
        uniq = np.unique(y_arr)
        eff_task = "binary" if (len(uniq) <= 2 and all(float(u) in (0.0, 1.0) for u in uniq)) else "regression"
    else:
        eff_task = str(task)

    out: Dict[str, Any] = {
        "task": eff_task,
        "n_samples": int(len(y_arr)),
        "eval_wall_seconds": round(elapsed, 6),
    }

    if eff_task == "binary":
        p = np.asarray(pred.probs if pred.probs is not None else mu, dtype=np.float64).ravel()
        if float(np.min(p)) < -1e-6 or float(np.max(p)) > 1.0 + 1e-6:
            raise ValueError(
                "Binary predictions passed to evaluate_predictor_f45 must be probabilities in [0, 1] "
                f"(got range [{float(np.min(p)):.4g}, {float(np.max(p)):.4g}]). "
                "Populate `Prediction.probs` or convert logits via sigmoid before evaluation."
            )
        p_clip = np.clip(p, 1e-7, 1.0 - 1e-7)
        bce_bits = float(-np.mean(y_arr * np.log2(p_clip) + (1.0 - y_arr) * np.log2(1.0 - p_clip)))
        brier = float(np.mean((y_arr - p_clip) ** 2))
        acc = float(np.mean((p_clip >= 0.5) == (y_arr >= 0.5)))
        out.update({
            "auroc": _auroc_binary(y_arr, p_clip),
            "bce_bits": bce_bits,
            "brier": brier,
            "accuracy": acc,
            "q99_err": float(np.quantile(np.abs(y_arr - p_clip), 0.99)),
        })
        if rare_mask is not None and np.any(rare_mask):
            rm = np.asarray(rare_mask, dtype=bool).ravel()
            out["rare_bce_bits"] = float(
                -np.mean(y_arr[rm] * np.log2(p_clip[rm]) + (1.0 - y_arr[rm]) * np.log2(1.0 - p_clip[rm]))
            )
            out["rare_brier"] = float(np.mean((y_arr[rm] - p_clip[rm]) ** 2))
        return out

    err = np.abs(y_arr - mu)
    mse = float(np.mean((y_arr - mu) ** 2))
    rmse = math.sqrt(mse)
    var_y = float(np.var(y_arr))
    r2 = float(1.0 - mse / max(var_y, 1e-12))

    sigma = None
    if pred.uncertainty is not None:
        sigma = pred.uncertainty.resolved_std()
    if sigma is None:
        sigma_eff = np.full_like(mu, max(rmse, 1e-4))
        has_native_unc = False
    else:
        sigma_eff = np.maximum(np.asarray(sigma, dtype=np.float64).ravel(), 1e-4)
        has_native_unc = True

    nll_bits = float(
        np.mean(0.5 * np.log(2.0 * math.pi * sigma_eff ** 2) + 0.5 * ((y_arr - mu) / sigma_eff) ** 2)
        / math.log(2.0)
    )
    cat_mask = err > float(cat_threshold)
    cat_rate = float(np.mean(cat_mask))
    out.update({
        "rmse": rmse,
        "r2": r2,
        "nll_bits": nll_bits,
        "has_native_uncertainty": has_native_unc,
        "cat_rate": cat_rate,
        "cat_resistance": float(1.0 - cat_rate),
        "cat_severity": float(np.mean(err[cat_mask])) if np.any(cat_mask) else 0.0,
        "q99_err": float(np.quantile(err, 0.99)),
    })
    if has_native_unc:
        z = (y_arr - mu) / sigma_eff
        out["cov90"] = float(np.mean(np.abs(z) <= 1.6448536269514722))
        if np.any(cat_mask) and not np.all(cat_mask):
            out["cat_detection_auroc"] = _auroc_binary(cat_mask.astype(np.float64), sigma_eff)

    if rare_mask is not None and np.any(rare_mask):
        rm = np.asarray(rare_mask, dtype=bool).ravel()
        rare_cat_mask = err[rm] > float(cat_threshold)
        rare_cat_rate = float(np.mean(rare_cat_mask))
        out["rare_rmse"] = float(math.sqrt(np.mean((y_arr[rm] - mu[rm]) ** 2)))
        out["rare_cat_rate"] = rare_cat_rate
        out["rare_cat_resistance"] = float(1.0 - rare_cat_rate)
        out["rare_cat_severity"] = float(np.mean(err[rm][rare_cat_mask])) if np.any(rare_cat_mask) else 0.0
        out["rare_q99_err"] = float(np.quantile(err[rm], 0.99))

    if baseline_mean is not None and uncollided_mask is not None and np.any(uncollided_mask):
        um = np.asarray(uncollided_mask, dtype=bool).ravel()
        bm = np.asarray(baseline_mean, dtype=np.float64).ravel()
        out["anchor_drift_rmse"] = float(math.sqrt(np.mean((mu[um] - bm[um]) ** 2)))

    # Overfitting, Memorization & Effect-Fidelity Diagnostics (model-agnostic!)
    std_y = float(np.std(y_arr))
    std_mu = float(np.std(mu))
    cov_my = float(np.mean((mu - np.mean(mu)) * (y_arr - np.mean(y_arr))))
    out["effect_std_ratio"] = float(std_mu / max(std_y, 1e-12))
    out["response_slope"] = float(cov_my / max(var_y, 1e-12))

    t_thr = float(cat_threshold if tail_threshold is None else tail_threshold)
    tail_m = np.abs(y_arr) >= t_thr
    if np.any(tail_m):
        out["tail_suppression_ratio"] = float(np.mean(np.abs(mu[tail_m])) / max(float(np.mean(np.abs(y_arr[tail_m]))), 1e-12))

    s_thr = float(sign_threshold)
    sig_m = np.abs(y_arr) >= s_thr
    if np.any(sig_m):
        out["sign_inversion_rate"] = float(np.mean((mu[sig_m] * y_arr[sig_m]) < 0.0))
    pos_m = y_arr >= s_thr
    if np.any(pos_m):
        out["pos_sign_inversion_rate"] = float(np.mean(mu[pos_m] <= 0.0))
    neg_m = y_arr <= -max(s_thr, 1.0)
    if np.any(neg_m):
        out["neg_sign_inversion_rate"] = float(np.mean(mu[neg_m] >= 0.0))

    if groups is not None:
        g_arr = np.asarray(list(groups))
        g_bias2, g_std_rats, g_slopes = [], [], []
        for g_val in np.unique(g_arr):
            gm = g_arr == g_val
            if int(np.sum(gm)) < 5:
                continue
            yg, mg = y_arr[gm], mu[gm]
            g_bias2.append((float(np.mean(yg)) - float(np.mean(mg))) ** 2)
            vg = float(np.var(yg))
            if vg > 1e-12:
                g_std_rats.append(float(np.std(mg)) / math.sqrt(vg))
                g_slopes.append(float(np.mean((mg - np.mean(mg)) * (yg - np.mean(yg)))) / vg)
        if g_bias2:
            out["group_bias_rmse"] = float(math.sqrt(float(np.mean(g_bias2))))
        if g_std_rats:
            out["per_group_effect_std_ratio"] = float(np.mean(g_std_rats))
            out["per_group_response_slope"] = float(np.mean(g_slopes))

    if familiar_mask is not None:
        fm = np.asarray(familiar_mask, dtype=bool).ravel()
        if np.any(fm) and np.any(~fm):
            out["familiar_mae"] = float(np.mean(err[fm]))
            out["unfamiliar_mae"] = float(np.mean(err[~fm]))
            out["familiarity_mae_gap"] = float(out["unfamiliar_mae"] - out["familiar_mae"])

    return out


def evaluate_generator(
    generator: Generator,
    real_samples: Sequence[Any],
    *,
    train_samples: Optional[Sequence[Any]] = None,
    n_gen: Optional[int] = None,
    hash_fn: Optional[Callable[[Any], str]] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Evaluate ANY `san.core.Generator` on held-out NLL, exact memorization rate, and diversity."""
    t0 = time.perf_counter()
    nll = np.asarray(generator.log_prob_bits(real_samples), dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_s = int(n_gen) if n_gen is not None else min(len(real_samples), 128)
    gen = list(generator.sample(n_s, rng))
    h_fn = hash_fn if hash_fn is not None else (lambda x: repr(x.tolist()) if hasattr(x, "tolist") else repr(x))
    gen_hashes = [h_fn(g) for g in gen]
    unique_frac = float(len(set(gen_hashes)) / max(1, len(gen_hashes)))

    out: Dict[str, Any] = {
        "mean_nll_bits": float(np.mean(nll)),
        "total_nll_bits": float(np.sum(nll)),
        "n_eval": int(len(real_samples)),
        "n_generated": int(len(gen)),
        "unique_generated_frac": unique_frac,
        "eval_wall_seconds": round(time.perf_counter() - t0, 6),
    }
    if train_samples is not None:
        tr_set = {h_fn(x) for x in train_samples}
        out["exact_train_copy_rate"] = float(np.mean([h in tr_set for h in gen_hashes]))
    if hasattr(generator, "description_length"):
        dl = generator.description_length(real_samples)
        out["model_bits"] = dl.model_bits
        out["total_mdl_bits"] = dl.total_mdl_bits
    return out


__all__ = ["evaluate_generator", "evaluate_predictor_f45"]
