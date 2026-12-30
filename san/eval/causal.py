"""Strict Causal Online Evaluation Harness (`san.eval.causal`).

Structurally prevents future-information leakage: for every observation `(x_t, y_t)` in
every episode, `learner.predict_one(x_t)` is strictly evaluated and recorded BEFORE
`learner.observe(x_t, y_t)` and `learner.revise()` are ever invoked!
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.core.protocols import OnlineLearner, Predictor
from san.core.types import coerce_prediction


def evaluate_online_causal(
    learner: OnlineLearner,
    episodes: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    rare_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
    cat_threshold: float = 1.5,
    base_predictor: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run strict prequential causal evaluation across one or more episodes.

    Parameters
    ----------
    learner : OnlineLearner
        Any object implementing `predict_one(x)`, `observe(x, y)`, `revise()`, `start_episode()`.
    episodes : sequence of `(X_ep, y_ep)` pairs
        Each `X_ep` has shape `(T, d)` and `y_ep` has shape `(T,)`.
    """
    t0 = time.perf_counter()
    ep_reports: List[Dict[str, Any]] = []
    all_y: List[np.ndarray] = []
    all_mu: List[np.ndarray] = []
    all_sig: List[np.ndarray] = []
    total_revisions = 0

    for ep_idx, (X_ep, y_ep) in enumerate(episodes):
        X2 = np.atleast_2d(np.asarray(X_ep, dtype=np.float64))
        y1 = np.asarray(y_ep, dtype=np.float64).ravel()
        T = len(y1)
        learner.start_episode()

        preds = np.zeros(T, dtype=np.float64)
        stds = np.zeros(T, dtype=np.float64)
        ep_revs = 0
        t_ep0 = time.perf_counter()

        for t in range(T):
            # 1. STRICTLY CAUSAL PREDICTION BEFORE OBSERVING y_t
            p_t = coerce_prediction(learner.predict_one(X2[t]))
            preds[t] = float(np.asarray(p_t.mean).ravel()[0])
            if p_t.uncertainty is not None and p_t.uncertainty.resolved_std() is not None:
                stds[t] = float(np.asarray(p_t.uncertainty.resolved_std()).ravel()[0])
            else:
                stds[t] = 1.0

            # 2. OBSERVE REALIZED OUTCOME
            obs_ret = learner.observe(X2[t], float(y1[t]))
            if isinstance(obs_ret, dict):
                ep_revs += int(obs_ret.get("n_new_revisions", 0))

            # 3. EXPLICIT OPTIONAL REVISION STEP
            rev_ret = learner.revise()
            if isinstance(rev_ret, list):
                ep_revs += len(rev_ret)
            elif rev_ret is not None:
                ep_revs += 1

        ep_wall = time.perf_counter() - t_ep0
        err = np.abs(y1 - preds)
        mse = float(np.mean((y1 - preds) ** 2))
        rmse = math.sqrt(mse)
        var_y = float(np.var(y1))
        r2 = float(1.0 - mse / max(var_y, 1e-12))
        s_eff = np.maximum(stds, 1e-4)
        nll_bits = float(
            np.mean(0.5 * np.log(2.0 * math.pi * s_eff ** 2) + 0.5 * ((y1 - preds) / s_eff) ** 2)
            / math.log(2.0)
        )
        ep_info: Dict[str, Any] = {
            "episode": ep_idx,
            "n_steps": T,
            "rmse": rmse,
            "r2": r2,
            "nll_bits": nll_bits,
            "cat_rate": float(np.mean(err > float(cat_threshold))),
            "q99_err": float(np.quantile(err, 0.99)),
            "n_revisions": ep_revs,
            "ms_per_step": round(1000.0 * ep_wall / max(T, 1), 4),
        }
        if rare_masks is not None and ep_idx < len(rare_masks) and rare_masks[ep_idx] is not None:
            rm = np.asarray(rare_masks[ep_idx], dtype=bool).ravel()
            if np.any(rm):
                ep_info["rare_rmse"] = float(math.sqrt(np.mean((y1[rm] - preds[rm]) ** 2)))
                ep_info["rare_cat_rate"] = float(np.mean(err[rm] > float(cat_threshold)))
        if base_predictor is not None:
            if isinstance(base_predictor, Predictor):
                base_mu = coerce_prediction(base_predictor.predict(X2)).mean.ravel()
            else:
                base_mu = coerce_prediction(base_predictor(X2)).mean.ravel()
            ep_info["base_rmse"] = float(math.sqrt(np.mean((y1 - base_mu) ** 2)))
            ep_info["rmse_gain_over_base"] = float(ep_info["base_rmse"] - rmse)

        ep_reports.append(ep_info)
        all_y.append(y1)
        all_mu.append(preds)
        all_sig.append(s_eff)
        total_revisions += ep_revs

    Y_cat = np.concatenate(all_y) if all_y else np.zeros(0)
    M_cat = np.concatenate(all_mu) if all_mu else np.zeros(0)
    S_cat = np.concatenate(all_sig) if all_sig else np.ones(0)
    agg_mse = float(np.mean((Y_cat - M_cat) ** 2)) if len(Y_cat) else 0.0
    agg_err = np.abs(Y_cat - M_cat) if len(Y_cat) else np.zeros(0)
    return {
        "n_episodes": len(episodes),
        "total_steps": int(len(Y_cat)),
        "aggregate_rmse": math.sqrt(agg_mse),
        "aggregate_r2": float(1.0 - agg_mse / max(float(np.var(Y_cat)), 1e-12)) if len(Y_cat) else 0.0,
        "aggregate_nll_bits": float(
            np.mean(0.5 * np.log(2.0 * math.pi * S_cat ** 2) + 0.5 * ((Y_cat - M_cat) / S_cat) ** 2)
            / math.log(2.0)
        ) if len(Y_cat) else 0.0,
        "aggregate_cat_rate": float(np.mean(agg_err > float(cat_threshold))) if len(Y_cat) else 0.0,
        "total_revisions": total_revisions,
        "total_wall_seconds": round(time.perf_counter() - t0, 4),
        "episodes": ep_reports,
    }


__all__ = ["evaluate_online_causal"]
