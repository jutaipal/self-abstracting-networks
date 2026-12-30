"""Multi-metric F45 Predictive & Generative Evaluation (`san.eval.metrics`).

Pure NumPy/stdlib (optional scipy for PIT calibration). Works on **ANY** `san.core.Predictor`,
`san.core.Generator`, or plain callable — even if every current SAN algorithm is replaced.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence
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


def detect_overfitting_and_memorization(
    y_true: Any,
    y_pred: Any,
    *,
    y_std: Optional[Any] = None,
    groups: Optional[Any] = None,
    familiar_mask: Optional[Any] = None,
    cat_threshold: float = 2.0,
    sign_threshold: float = 0.5,
    tail_threshold: Optional[float] = None,
    train_mae: Optional[float] = None,
    val_screen_mae: Optional[float] = None,
    val_confirm_mae: Optional[float] = None,
    wt_self_preds: Optional[Any] = None,
    antisym_sum_preds: Optional[Any] = None,
    shuffled_context_mae: Optional[float] = None,
) -> Dict[str, Any]:
    """Model-agnostic overfitting, memorization, and physics-fidelity detector (`san.eval`).

    Operates strictly black-box on predictions and labels (zero weight access required) to flag:
      - variant-effect suppression (`effect_std_ratio`, `response_slope`, `tail_suppression_ratio`),
      - directional & asymmetric sign inversions (`pos_sign_inversion_rate`, `neg_sign_inversion_rate`),
      - group-level baseline offset error (`group_bias_rmse`),
      - familiar-vs-unfamiliar scaffold/homology gap (`familiarity_mae_gap`),
      - OOD uncertainty inversion (`cat_detection_auroc < 0.50`, negative `unc_error_spearman`),
      - optional train/val-screen/val-confirm generalization gaps, WT self-mutation bias,
        thermodynamic antisymmetry violation, and context-shuffling blindness.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    err = np.abs(yt - yp)
    test_mae = float(np.mean(err))
    cat_mask = err > float(cat_threshold)
    cat_res = float(1.0 - np.mean(cat_mask))

    # Per-group or pooled effect-suppression & offset bias
    if groups is not None:
        g_arr = np.asarray(list(groups))
        g_sr, g_sl, g_b2 = [], [], []
        for gv in np.unique(g_arr):
            gm = g_arr == gv
            if int(np.sum(gm)) < 5:
                continue
            yg, pg = yt[gm], yp[gm]
            vg = float(np.var(yg))
            g_b2.append((float(np.mean(yg)) - float(np.mean(pg))) ** 2)
            if vg > 1e-12:
                g_sr.append(float(np.std(pg)) / math.sqrt(vg))
                g_sl.append(float(np.mean((pg - np.mean(pg)) * (yg - np.mean(yg)))) / vg)
        std_rat = float(np.mean(g_sr)) if g_sr else float(np.std(yp) / max(float(np.std(yt)), 1e-12))
        resp_slope = float(np.mean(g_sl)) if g_sl else 0.0
        group_bias_rmse = float(math.sqrt(float(np.mean(g_b2)))) if g_b2 else 0.0
    else:
        vy = float(np.var(yt))
        std_rat = float(np.std(yp) / max(math.sqrt(vy), 1e-12))
        resp_slope = float(np.mean((yp - np.mean(yp)) * (yt - np.mean(yt))) / max(vy, 1e-12))
        group_bias_rmse = float(abs(np.mean(yt) - np.mean(yp)))

    t_thr = float(cat_threshold if tail_threshold is None else tail_threshold)
    tm = np.abs(yt) >= t_thr
    tail_sup = float(np.mean(np.abs(yp[tm])) / max(float(np.mean(np.abs(yt[tm]))), 1e-12)) if np.any(tm) else 1.0

    s_thr = float(sign_threshold)
    sm = np.abs(yt) >= s_thr
    sign_inv = float(np.mean((yp[sm] * yt[sm]) < 0.0)) if np.any(sm) else 0.0
    pm = yt >= s_thr
    pos_inv = float(np.mean(yp[pm] <= 0.0)) if np.any(pm) else 0.0
    nm = yt <= -max(s_thr, 1.0)
    neg_inv = float(np.mean(yp[nm] >= 0.0)) if np.any(nm) else 0.0

    report: Dict[str, Any] = {
        "n_samples": int(len(yt)),
        "mae": round(test_mae, 4),
        "cat_resistance": round(cat_res, 4),
        "effect_std_ratio": round(std_rat, 4),
        "response_slope": round(resp_slope, 4),
        "tail_suppression_ratio": round(tail_sup, 4),
        "sign_inversion_rate": round(sign_inv, 4),
        "pos_sign_inversion_rate": round(pos_inv, 4),
        "neg_sign_inversion_rate": round(neg_inv, 4),
        "group_bias_rmse": round(group_bias_rmse, 4),
    }

    flags: List[str] = []
    if std_rat < 0.65 or tail_sup < 0.50:
        flags.append("variant_effect_suppression")
    if int(np.sum(pm)) >= 10 and pos_inv > 0.60:
        flags.append("positive_effect_blindness")
    if int(np.sum(nm)) >= 10 and neg_inv > 0.025:
        flags.append("negative_effect_overoptimism")

    if y_std is not None:
        sd = np.maximum(np.asarray(y_std, dtype=np.float64).ravel(), 1e-4)
        det_auc = float(_auroc_binary(cat_mask.astype(np.float64), sd)) if (np.any(cat_mask) and not np.all(cat_mask) and np.std(sd) > 1e-8) else 0.5
        # Pure-NumPy rank correlation for error-uncertainty
        r_sd = np.argsort(np.argsort(sd)).astype(np.float64)
        r_er = np.argsort(np.argsort(err)).astype(np.float64)
        unc_rho = float(np.corrcoef(r_sd, r_er)[0, 1]) if (np.std(r_sd) > 1e-8 and np.std(r_er) > 1e-8) else 0.0
        report["cat_detection_auroc"] = round(det_auc, 4)
        report["unc_error_spearman"] = round(unc_rho, 4)
        if det_auc < 0.50 or unc_rho < -0.05:
            flags.append("ood_uncertainty_inversion")

    if familiar_mask is not None:
        fm = np.asarray(familiar_mask, dtype=bool).ravel()
        if np.any(fm) and np.any(~fm):
            if groups is not None:
                g_arr = np.asarray(list(groups))
                f_mae = float(np.mean([np.mean(err[g_arr == g]) for g in np.unique(g_arr[fm])]))
                u_mae = float(np.mean([np.mean(err[g_arr == g]) for g in np.unique(g_arr[~fm])]))
            else:
                f_mae = float(np.mean(err[fm]))
                u_mae = float(np.mean(err[~fm]))
            gap = u_mae - f_mae
            report["familiar_mae"] = round(f_mae, 4)
            report["unfamiliar_mae"] = round(u_mae, 4)
            report["familiarity_mae_gap"] = round(gap, 4)
            if gap > 0.08:
                flags.append("scaffold_familiarity_bias")

    if train_mae is not None:
        t_gap = test_mae - float(train_mae)
        report["train_test_mae_gap"] = round(t_gap, 4)
        if t_gap > 0.12:
            flags.append("train_test_overfit_gap")
    if val_screen_mae is not None and val_confirm_mae is not None:
        sc_gap = float(val_confirm_mae) - float(val_screen_mae)
        report["screen_confirm_mae_gap"] = round(sc_gap, 4)
        if sc_gap > 0.05:
            flags.append("adaptive_val_overfit")
    if wt_self_preds is not None:
        ws = np.asarray(wt_self_preds, dtype=np.float64).ravel()
        wb = float(np.mean(np.abs(ws)))
        report["wt_self_bias_abs"] = round(wb, 4)
        if wb > 0.15:
            flags.append("wt_self_mutation_bias")
    if antisym_sum_preds is not None:
        asum = np.asarray(antisym_sum_preds, dtype=np.float64).ravel()
        abias = float(np.mean(asum))
        amae = float(np.mean(np.abs(asum)))
        report["antisymmetry_bias"] = round(abias, 4)
        report["antisymmetry_abs_err"] = round(amae, 4)
        if abs(abias) > 0.25:
            flags.append("antisymmetry_violation")
    if shuffled_context_mae is not None:
        cdeg = (float(shuffled_context_mae) - test_mae) / max(test_mae, 1e-8)
        report["context_shuffle_mae"] = round(float(shuffled_context_mae), 4)
        report["context_shuffle_rel_degradation"] = round(cdeg, 4)
        if cdeg < 0.03:
            flags.append("context_blindness")

    report["flags"] = flags
    report["n_flags"] = len(flags)
    report["verdict"] = "clean" if len(flags) == 0 else ("caution" if len(flags) <= 2 else "overfit_or_biased")
    return report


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
