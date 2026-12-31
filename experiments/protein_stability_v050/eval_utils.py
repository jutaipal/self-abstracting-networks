#!/usr/bin/env python3
"""Shared F45 + Overfit/Memorization + Homology-Cluster Bootstrap Evaluation Utilities."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

from san.core.types import Prediction, UncertaintyEstimate
from san.eval.metrics import detect_overfitting_and_memorization, evaluate_predictor_f45


def per_protein_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    wt_names: np.ndarray,
    superfamilies: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute per-protein MAE and Spearman rho with homology-cluster-level bootstrap 95% CIs."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    wts = np.asarray(wt_names)
    sfs = np.asarray(superfamilies)

    uniq_wts = np.unique(wts)
    prot_mae = {}
    prot_rho = {}
    prot_sf = {}
    for w in uniq_wts:
        m = wts == w
        if int(np.sum(m)) < 5:
            continue
        yw, pw = yt[m], yp[m]
        prot_mae[w] = float(np.mean(np.abs(yw - pw)))
        if float(np.std(pw)) > 1e-10 and float(np.std(yw)) > 1e-10:
            r = float(spearmanr(yw, pw).statistic)
            prot_rho[w] = 0.0 if not np.isfinite(r) else r
        else:
            prot_rho[w] = 0.0
        prot_sf[w] = str(sfs[m][0])

    wt_list = sorted(prot_mae.keys())
    mae_arr = np.array([prot_mae[w] for w in wt_list], dtype=np.float64)
    rho_arr = np.array([prot_rho[w] for w in wt_list], dtype=np.float64)

    # Group proteins by homology superfamily for cluster-level bootstrap
    sf_to_idxs: Dict[str, List[int]] = {}
    for idx, w in enumerate(wt_list):
        sf_to_idxs.setdefault(prot_sf[w], []).append(idx)
    sf_keys = sorted(sf_to_idxs.keys())
    n_sf = len(sf_keys)

    rng = np.random.default_rng(seed)
    boot_maes = np.zeros(n_boot, dtype=np.float64)
    boot_rhos = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen_sfs = rng.integers(0, n_sf, size=n_sf)
        idxs: List[int] = []
        for s_i in chosen_sfs:
            idxs.extend(sf_to_idxs[sf_keys[int(s_i)]])
        arr_i = np.asarray(idxs, dtype=np.int64)
        boot_maes[b] = float(np.mean(mae_arr[arr_i]))
        boot_rhos[b] = float(np.mean(rho_arr[arr_i]))

    return {
        "n_proteins": len(wt_list),
        "n_superfamilies": n_sf,
        "per_protein_mae_mean": round(float(np.mean(mae_arr)), 4),
        "per_protein_mae_ci95": [round(float(np.quantile(boot_maes, 0.025)), 4), round(float(np.quantile(boot_maes, 0.975)), 4)],
        "per_protein_spearman_mean": round(float(np.mean(rho_arr)), 4),
        "per_protein_spearman_ci95": [round(float(np.quantile(boot_rhos, 0.025)), 4), round(float(np.quantile(boot_rhos, 0.975)), 4)],
        "per_protein_spearman_median": round(float(np.median(rho_arr)), 4),
        "per_protein_mae_median": round(float(np.median(mae_arr)), 4),
    }


def full_ddg_evaluation(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    wt_names: np.ndarray,
    superfamilies: np.ndarray,
    *,
    y_std: Optional[np.ndarray] = None,
    wt_self_preds: Optional[np.ndarray] = None,
    pred_forward: Optional[np.ndarray] = None,
    pred_reverse: Optional[np.ndarray] = None,
    buried_mask: Optional[np.ndarray] = None,
    train_seconds: float = 0.0,
    infer_seconds: float = 0.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute complete F45 + Overfit/Memorization + Symmetry + Stabilizing Recall + Cluster Bootstrap CI."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    sd = None if y_std is None else np.maximum(np.asarray(y_std, dtype=np.float64).ravel(), 1e-4)

    pred_obj = Prediction(mean=yp, uncertainty=UncertaintyEstimate(total_std=sd)) if sd is not None else yp
    f45 = evaluate_predictor_f45(
        lambda _x: pred_obj,
        np.empty((len(yt), 1), dtype=np.float64),
        yt,
        cat_threshold=2.0,
        sign_threshold=0.5,
        groups=wt_names,
        task="regression",
    )
    antisym_sum = None
    if pred_forward is not None and pred_reverse is not None:
        antisym_sum = np.asarray(pred_forward, dtype=np.float64).ravel() + np.asarray(pred_reverse, dtype=np.float64).ravel()

    overfit = detect_overfitting_and_memorization(
        yt,
        yp,
        y_std=sd,
        groups=wt_names,
        cat_threshold=2.0,
        sign_threshold=0.5,
        wt_self_preds=wt_self_preds,
        antisym_sum_preds=antisym_sum,
    )

    pp = per_protein_metrics(yt, yp, wt_names, superfamilies, n_boot=n_boot, seed=seed)
    err = np.abs(yt - yp)
    pooled_mae = float(np.mean(err))
    pooled_rho = float(spearmanr(yt, yp).statistic) if float(np.std(yp)) > 1e-10 else 0.0

    # Stabilizing-mutation recall (true ddG > +0.5 predicted > 0.0, and strict > +0.25)
    stab_m = yt > 0.5
    stab_recall_gt0 = float(np.mean(yp[stab_m] > 0.0)) if np.any(stab_m) else 0.0
    stab_recall_gt025 = float(np.mean(yp[stab_m] > 0.25)) if np.any(stab_m) else 0.0
    # Precision among predicted > +0.5
    pred_stab = yp > 0.5
    stab_prec = float(np.mean(yt[pred_stab] > 0.0)) if np.any(pred_stab) else 0.0

    # Burial stratification (buried core vs solvent exposed)
    burial_stats = {}
    if buried_mask is not None:
        bm = np.asarray(buried_mask, dtype=bool).ravel()
        for lbl, mask in [("buried_core", bm), ("solvent_exposed", ~bm)]:
            if np.any(mask):
                e_sub = err[mask]
                burial_stats[lbl] = {
                    "n": int(np.sum(mask)),
                    "mae": round(float(np.mean(e_sub)), 4),
                    "cat_rate": round(float(np.mean(e_sub > 2.0)), 4),
                    "spearman": round(float(spearmanr(yt[mask], yp[mask]).statistic) if float(np.std(yp[mask])) > 1e-10 else 0.0, 4),
                }

    sym_stats = {
        "wt_self_bias_abs": round(float(np.mean(np.abs(wt_self_preds))), 6) if wt_self_preds is not None else None,
        "wt_self_max_abs": round(float(np.max(np.abs(wt_self_preds))), 6) if wt_self_preds is not None else None,
        "antisym_mae": round(float(np.mean(np.abs(antisym_sum))), 6) if antisym_sum is not None else None,
        "antisym_max_abs": round(float(np.max(np.abs(antisym_sum))), 6) if antisym_sum is not None else None,
    }

    return {
        "name": name,
        "n_samples": int(len(yt)),
        "pooled_mae": round(pooled_mae, 4),
        "pooled_rmse": round(float(f45["rmse"]), 4),
        "pooled_r2": round(float(f45["r2"]), 4),
        "pooled_spearman": round(0.0 if not np.isfinite(pooled_rho) else pooled_rho, 4),
        **pp,
        "nll_bits": round(float(f45["nll_bits"]), 4),
        "has_native_uncertainty": bool(f45["has_native_uncertainty"]),
        "cov90": round(float(f45["cov90"]), 4) if "cov90" in f45 else None,
        "cat_rate_gt2": round(float(f45["cat_rate"]), 4),
        "cat_resistance": round(float(f45["cat_resistance"]), 4),
        "cat_severity": round(float(f45["cat_severity"]), 4),
        "q99_err": round(float(f45["q99_err"]), 4),
        "cat_detection_auroc": round(float(f45.get("cat_detection_auroc", 0.5)), 4),
        "stabilizing_recall_pred_gt0": round(stab_recall_gt0, 4),
        "stabilizing_recall_pred_gt025": round(stab_recall_gt025, 4),
        "stabilizing_precision_pred_gt05": round(stab_prec, 4),
        "effect_std_ratio": round(float(f45["effect_std_ratio"]), 4),
        "response_slope": round(float(f45["response_slope"]), 4),
        "tail_suppression_ratio": round(float(f45.get("tail_suppression_ratio", 1.0)), 4),
        "pos_sign_inversion_rate": round(float(f45.get("pos_sign_inversion_rate", 0.0)), 4),
        "neg_sign_inversion_rate": round(float(f45.get("neg_sign_inversion_rate", 0.0)), 4),
        "group_bias_rmse": round(float(f45.get("group_bias_rmse", 0.0)), 4),
        "symmetry": sym_stats,
        "burial_strata": burial_stats,
        "overfit_verdict": overfit["verdict"],
        "overfit_flags": overfit["flags"],
        "train_seconds": round(float(train_seconds), 3),
        "infer_seconds": round(float(infer_seconds), 3),
    }
