"""Blinded Retrospective & Synthetic Non-Biological Acquisition Benchmarks (`run_blinded_acquisition_benchmark.py`).

Tests whether `ExperimentalDirectionHead` + `AdaptiveExplorationController` genuinely predict
and improve downstream scientific loss on **untouched held-out groups** across four non-biological
regimes (plus exact finite-menu verification and high-dimensional null controls):

  1. **Scenario 1 — Contrast-Target Sensor Network (15 seeds):**
     Baseline holds oblique `x1 + x2`; target is `1.8(x1 - x2) + 0.9 x3`. Menu includes collinear
     repeat, complementary anchors, expensive direct contrast sensor, cheap oblique axis-3 proxy,
     high-dim `p=60` null decoy, group-shift misleading decoy, and pure noise.
  2. **Scenario 2 — Complementary Enabling Discovery (`c * z`, 15 seeds):**
     Neither calibration flag `c` nor sensor `z` has any marginal correlation with `y = 2.2(c*z) + 0.6 x0`.
     Tests cheap exploration + pair reconsideration + independent confirmation vs. marginal strategies.
  3. **Scenario 3 — Real Non-Biological Wine Chemistry (`sklearn.datasets.load_wine`, 10 splits):**
     Blinded retrospective acquisition of real physicochemical assay groups predicting `flavanoids`
     from baseline (`alcohol`, `malic_acid`), mixed with collinear, `p=40` null, and shift decoys.
  4. **Scenario 4 — Narrow-Wins High-Precision Sensor Regime (15 seeds):**
     One expensive clean sensor genuinely beats four cheap noisy sensors — verifies fair strategy
     competition allows narrow to win without hard-coding wide dominance.

Every strategy operates strictly on fitting + independent confirmation splits under identical
budgets and caps; all reported accuracy, catastrophic-error, and recovery metrics are measured
on **strictly untouched held-out test groups**.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from sklearn.datasets import load_wine

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from san.hasa.adaptive_acquisition import (
    AdaptiveExplorationController,
    _fit_ridge_predictor,
)
from san.hasa.experimental_direction import (
    DataTypeSpec,
    ExperimentalDirectionHead,
    LATENT_FAILURE_AXES,
    ModelDiagnosticsForExperiment,
    estimate_empirical_projection_detailed,
)

RESULTS_OUT = REPO_ROOT / "results" / "direction_head_blinded_benchmark.json"


def _eval_subset_on_split(
    X_base_fit: np.ndarray,
    y_fit: np.ndarray,
    X_base_ev: np.ndarray,
    y_ev: np.ndarray,
    src_fit: Dict[str, np.ndarray],
    src_ev: Dict[str, np.ndarray],
    chosen: Sequence[str],
    cat_thresh: float,
    allow_interactions: bool = False,
) -> Tuple[float, float]:
    """Fit regularized predictor on fit split with `chosen` sources, evaluate MSE & catastrophic rate on `ev`."""
    fit_blocks = [src_fit[nm] for nm in chosen]
    ev_blocks = [src_ev[nm] for nm in chosen]
    X_tr = AdaptiveExplorationController._augment_features(
        X_base_fit, fit_blocks, [], add_interactions_with_last=False
    )
    X_te = AdaptiveExplorationController._augment_features(
        X_base_ev, ev_blocks, [], add_interactions_with_last=False
    )
    if allow_interactions:
        low_tr = [b for b in ([X_base_fit] + fit_blocks) if 0 < b.shape[1] <= 4]
        low_te = [b for b in ([X_base_ev] + ev_blocks) if 0 < b.shape[1] <= 4]
        inter_tr, inter_te = [], []
        for i in range(len(low_tr)):
            for j in range(i + 1, len(low_tr)):
                for a in range(low_tr[i].shape[1]):
                    for b in range(low_tr[j].shape[1]):
                        inter_tr.append((low_tr[i][:, a] * low_tr[j][:, b])[:, None])
                        inter_te.append((low_te[i][:, a] * low_te[j][:, b])[:, None])
        if inter_tr:
            X_tr = np.hstack([X_tr] + inter_tr)
            X_te = np.hstack([X_te] + inter_te)
    pred = _fit_ridge_predictor(X_tr, y_fit, X_te)
    mse = float(np.mean((y_ev - pred) ** 2))
    cat = float(np.mean(np.abs(y_ev - pred) > cat_thresh))
    return mse, cat


def _in_sample_r2(X: np.ndarray, resid: np.ndarray) -> float:
    """Deliberately uncalibrated in-sample R² (shows what happens WITHOUT cross-fitting!)."""
    Xc = X - np.mean(X, axis=0, keepdims=True)
    rc = resid - float(np.mean(resid))
    ss_tot = float(np.sum(rc ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    b, _, _, _ = np.linalg.lstsq(Xc, rc, rcond=1e-10)
    pred = Xc @ b
    return float(np.clip(1.0 - float(np.sum((rc - pred) ** 2)) / ss_tot, 0.0, 1.0))


def _run_all_strategies_on_instance(
    *,
    X_base_fit: np.ndarray,
    y_fit: np.ndarray,
    groups_fit: np.ndarray,
    X_base_conf: np.ndarray,
    y_conf: np.ndarray,
    X_base_test: np.ndarray,
    y_test: np.ndarray,
    src_fit: Dict[str, np.ndarray],
    src_conf: Dict[str, np.ndarray],
    src_test: Dict[str, np.ndarray],
    specs: Sequence[Dict[str, Any]],
    budget: float,
    true_useful_names: Sequence[str],
    decoy_names: Sequence[str],
    allow_interactions: bool,
    seed: int,
) -> Dict[str, Dict[str, Any]]:
    """Run all 6 strategies strictly blinded to `test`, then score realized metrics on untouched `test`."""
    cat_thresh = max(1e-6, 2.5 * float(np.std(y_fit)))
    base_test_mse, base_test_cat = _eval_subset_on_split(
        X_base_fit, y_fit, X_base_test, y_test, src_fit, src_test, [], cat_thresh, allow_interactions=False
    )
    base_conf_mse, _ = _eval_subset_on_split(
        X_base_fit, y_fit, X_base_conf, y_conf, src_fit, src_conf, [], cat_thresh, allow_interactions=False
    )
    base_fit_pred = _fit_ridge_predictor(X_base_fit, y_fit, X_base_fit)
    base_resid_fit = y_fit - base_fit_pred

    spec_by_name = {s["name"]: s for s in specs}
    names = [s["name"] for s in specs]
    true_set = set(true_useful_names)
    decoy_set = set(decoy_names)

    def _package(
        chosen: Sequence[str],
        spent: float,
        predicted_gain: float = 0.0,
        recovered_after_rej: Sequence[str] = (),
    ) -> Dict[str, Any]:
        mse_te, cat_te = _eval_subset_on_split(
            X_base_fit, y_fit, X_base_test, y_test, src_fit, src_test, chosen, cat_thresh, allow_interactions=allow_interactions
        )
        chosen_set = set(chosen)
        n_decoy_acc = len(chosen_set & decoy_set)
        n_true_acc = len(chosen_set & true_set)
        return {
            "chosen": list(chosen),
            "spent": float(spent),
            "base_test_mse": float(base_test_mse),
            "final_test_mse": float(mse_te),
            "realized_test_mse_drop": float(base_test_mse - mse_te),
            "realized_rel_mse_drop": float((base_test_mse - mse_te) / max(base_test_mse, 1e-12)),
            "base_test_cat_rate": float(base_test_cat),
            "final_test_cat_rate": float(cat_te),
            "cat_rate_delta": float(cat_te - base_test_cat),
            "predicted_gain": float(predicted_gain),
            "false_accept_count": int(n_decoy_acc),
            "false_accept_rate": float(n_decoy_acc / max(len(decoy_set), 1)),
            "true_discovery_recall": float(n_true_acc / max(len(true_set), 1)),
            "missed_true_count": int(len(true_set) - n_true_acc),
            "recovered_after_rejection": int(len(recovered_after_rej)),
        }

    out: Dict[str, Dict[str, Any]] = {}

    # 1. Exact finite hindsight oracle (best budget-feasible subset on confirm split — upper bound!)
    best_oracle = (base_conf_mse, [], 0.0)
    for mask in itertools.product((0, 1), repeat=len(names)):
        sub = [names[i] for i, bit in enumerate(mask) if bit]
        cost = sum(float(spec_by_name[nm]["full_cost"]) for nm in sub)
        if cost > budget + 1e-9:
            continue
        mse_c, _ = _eval_subset_on_split(
            X_base_fit, y_fit, X_base_conf, y_conf, src_fit, src_conf, sub, cat_thresh, allow_interactions=allow_interactions
        )
        if mse_c < best_oracle[0] - 1e-12 or (abs(mse_c - best_oracle[0]) <= 1e-12 and cost < best_oracle[2]):
            best_oracle = (mse_c, sub, cost)
    out["oracle_exact_confirm"] = _package(best_oracle[1], best_oracle[2], predicted_gain=base_conf_mse - best_oracle[0])

    # 2. Adaptive Probe-Confirm-Reconsider (H-ASA upgraded controller!)
    ctrl = AdaptiveExplorationController(seed=seed)
    trace = ctrl.run_episode(
        X_base_fit=X_base_fit,
        y_fit=y_fit,
        groups_fit=groups_fit,
        X_base_confirm=X_base_conf,
        y_confirm=y_conf,
        source_specs=specs,
        budget=budget,
        probe_reveal_fn=lambda nm: src_fit[nm],
        full_reveal_fn=lambda nm: (src_fit[nm], src_conf[nm]),
        allow_interactions=allow_interactions,
    )
    pred_g_adapt = sum(trace.records[nm].predicted_gain for nm in trace.accepted_sources)
    out["adaptive_probe_confirm_reconsider"] = _package(
        trace.accepted_sources,
        trace.total_spent,
        predicted_gain=pred_g_adapt,
        recovered_after_rej=trace.recovered_after_rejection,
    )

    # 3. Naive in-sample greedy (NO cross-fitting, NO independent confirmation — reveals null/shift danger!)
    naive_scores = []
    spent_naive = 0.0
    for s in specs:
        nm = s["name"]
        if spent_naive + float(s["probe_cost"]) <= budget + 1e-9:
            spent_naive += float(s["probe_cost"])
            r2_in = _in_sample_r2(src_fit[nm], base_resid_fit)
            rem_c = max(0.0, float(s["full_cost"]) - float(s["probe_cost"]))
            naive_scores.append((r2_in / max(rem_c, 1e-6), r2_in * float(np.var(base_resid_fit)), nm, rem_c))
    naive_scores.sort(reverse=True)
    chosen_naive: List[str] = []
    pred_naive = 0.0
    for _, pg, nm, rem_c in naive_scores:
        if spent_naive + rem_c <= budget + 1e-9 and pg > 0.05:
            spent_naive += rem_c
            chosen_naive.append(nm)
            pred_naive += pg
    out["naive_insample_greedy"] = _package(chosen_naive, spent_naive, predicted_gain=pred_naive)

    # 4. Wide cheap-first (packs as many cheap sources as budget allows without confirmation gate)
    by_cheap = sorted(specs, key=lambda s: float(s["full_cost"]))
    chosen_wide: List[str] = []
    spent_wide = 0.0
    for s in by_cheap:
        fc = float(s["full_cost"])
        if spent_wide + fc <= budget + 1e-9:
            spent_wide += fc
            chosen_wide.append(s["name"])
    out["wide_cheap_first"] = _package(chosen_wide, spent_wide)

    # 5. Narrow single-best (cross-fitted probe on affordable sources, commits strictly to single best source!)
    narrow_best = (-1.0, None, 0.0, 0.0)
    spent_nar = 0.0
    for s in sorted(specs, key=lambda z: float(z["probe_cost"])):
        nm = s["name"]
        pc = float(s["probe_cost"])
        fc = float(s["full_cost"])
        if spent_nar + pc <= budget * 0.45 + 1e-9 and fc <= budget + 1e-9:
            spent_nar += pc
            rep = estimate_empirical_projection_detailed(
                src_fit[nm], base_resid_fit[:, None], axes=("target",), groups=groups_fit, n_splits=5, n_null_permutations=32, seed=seed
            )
            r2 = float(rep.oof_r2_per_axis["target"])
            rem_c = max(0.0, fc - pc)
            if r2 > 0.015 and rep.null_p_value <= 0.12 and spent_nar + rem_c <= budget + 1e-9:
                if r2 > narrow_best[0]:
                    narrow_best = (r2, nm, rem_c, r2 * float(np.var(base_resid_fit)))
    chosen_nar: List[str] = []
    pred_nar = 0.0
    if narrow_best[1] is not None and spent_nar + narrow_best[2] <= budget + 1e-9:
        spent_nar += narrow_best[2]
        chosen_nar = [narrow_best[1]]
        pred_nar = narrow_best[3]
    out["narrow_single_best_probed"] = _package(chosen_nar, spent_nar, predicted_gain=pred_nar)

    # 6. Random matched-budget baseline
    rng = np.random.default_rng(seed + 777)
    perm = list(rng.permutation(len(specs)))
    chosen_rand: List[str] = []
    spent_rand = 0.0
    for idx in perm:
        fc = float(specs[idx]["full_cost"])
        if spent_rand + fc <= budget + 1e-9:
            spent_rand += fc
            chosen_rand.append(specs[idx]["name"])
    out["random_matched_budget"] = _package(chosen_rand, spent_rand)

    return out


def _aggregate_runs(runs: List[Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    strats = list(runs[0].keys())
    agg: Dict[str, Dict[str, Any]] = {}
    for st in strats:
        items = [r[st] for r in runs]
        pred_g = np.array([it["predicted_gain"] for it in items], dtype=np.float64)
        real_g = np.array([it["realized_test_mse_drop"] for it in items], dtype=np.float64)
        agg[st] = {
            "n_runs": len(items),
            "mean_realized_test_mse_drop": round(float(np.mean(real_g)), 5),
            "mean_realized_rel_mse_drop_pct": round(100.0 * float(np.mean([it["realized_rel_mse_drop"] for it in items])), 2),
            "mean_final_test_cat_rate_pct": round(100.0 * float(np.mean([it["final_test_cat_rate"] for it in items])), 2),
            "mean_cat_rate_delta_pct": round(100.0 * float(np.mean([it["cat_rate_delta"] for it in items])), 2),
            "mean_spent_cost": round(float(np.mean([it["spent"] for it in items])), 3),
            "mean_false_accept_rate_pct": round(100.0 * float(np.mean([it["false_accept_rate"] for it in items])), 2),
            "mean_true_discovery_recall_pct": round(100.0 * float(np.mean([it["true_discovery_recall"] for it in items])), 2),
            "total_recovered_after_rejection": int(sum(it["recovered_after_rejection"] for it in items)),
            "mean_predicted_vs_realized_abs_err": round(float(np.mean(np.abs(pred_g - real_g))), 5),
        }
    return agg


def run_scenario_1_contrast_sensor_network(n_seeds: int = 15) -> Dict[str, Any]:
    runs = []
    for s in range(n_seeds):
        rng = np.random.default_rng(1000 + s)
        n_groups, per_g = 30, 12
        n = n_groups * per_g
        groups = np.repeat(np.arange(n_groups), per_g)
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        x3 = rng.normal(size=n)
        x4 = rng.normal(size=n)
        y = 1.8 * (x1 - x2) + 0.9 * x3 + 0.35 * rng.normal(size=n)

        # Group-disjoint splits: 12 fit, 8 confirm, 10 untouched test
        g_fit = groups < 12
        g_conf = (groups >= 12) & (groups < 20)
        g_test = groups >= 20

        # Baseline: oblique sum x1 + x2
        X_base = (x1 + x2 + 0.25 * rng.normal(size=n))[:, None]

        # Shift misleading decoy: correlates with y inside fit groups, INVERTS sign on confirm + test!
        shift = np.zeros(n)
        shift[g_fit] = 0.80 * y[g_fit] + 0.5 * rng.normal(size=int(np.sum(g_fit)))
        shift[~g_fit] = -0.80 * y[~g_fit] + 0.5 * rng.normal(size=int(np.sum(~g_fit)))

        all_src = {
            "SRC_collinear_sum_repeat": (x1 + x2 + 0.25 * rng.normal(size=n))[:, None],
            "SRC_enabler_x1_anchor": (x1 + 0.25 * rng.normal(size=n))[:, None],
            "SRC_complement_x2_anchor": (x2 + 0.25 * rng.normal(size=n))[:, None],
            "SRC_direct_contrast_expensive": (x1 - x2 + 0.20 * rng.normal(size=n))[:, None],
            "SRC_axis3_cheap_oblique": (0.85 * x3 + 0.40 * x4 + 0.25 * rng.normal(size=n))[:, None],
            "SRC_misleading_highdim_p60": rng.normal(size=(n, 60)),
            "SRC_misleading_train_shift": shift[:, None],
            "SRC_pure_null_cheap": rng.normal(size=(n, 4)),
        }
        specs = [
            {"name": "SRC_collinear_sum_repeat", "probe_cost": 0.15, "full_cost": 1.0},
            {"name": "SRC_enabler_x1_anchor", "probe_cost": 0.25, "full_cost": 2.2},
            {"name": "SRC_complement_x2_anchor", "probe_cost": 0.25, "full_cost": 2.2},
            {"name": "SRC_direct_contrast_expensive", "probe_cost": 0.35, "full_cost": 5.5},
            {"name": "SRC_axis3_cheap_oblique", "probe_cost": 0.20, "full_cost": 1.8},
            {"name": "SRC_misleading_highdim_p60", "probe_cost": 0.20, "full_cost": 1.4},
            {"name": "SRC_misleading_train_shift", "probe_cost": 0.20, "full_cost": 1.6},
            {"name": "SRC_pure_null_cheap", "probe_cost": 0.15, "full_cost": 1.0},
        ]
        runs.append(
            _run_all_strategies_on_instance(
                X_base_fit=X_base[g_fit], y_fit=y[g_fit], groups_fit=groups[g_fit],
                X_base_conf=X_base[g_conf], y_conf=y[g_conf],
                X_base_test=X_base[g_test], y_test=y[g_test],
                src_fit={k: v[g_fit] for k, v in all_src.items()},
                src_conf={k: v[g_conf] for k, v in all_src.items()},
                src_test={k: v[g_test] for k, v in all_src.items()},
                specs=specs,
                budget=7.0,
                true_useful_names=("SRC_enabler_x1_anchor", "SRC_complement_x2_anchor", "SRC_direct_contrast_expensive", "SRC_axis3_cheap_oblique"),
                decoy_names=("SRC_collinear_sum_repeat", "SRC_misleading_highdim_p60", "SRC_misleading_train_shift", "SRC_pure_null_cheap"),
                allow_interactions=False,
                seed=2000 + s,
            )
        )
    return _aggregate_runs(runs)


def run_scenario_2_complementary_enabling(n_seeds: int = 15) -> Dict[str, Any]:
    runs = []
    for s in range(n_seeds):
        rng = np.random.default_rng(3000 + s)
        n_groups, per_g = 30, 12
        n = n_groups * per_g
        groups = np.repeat(np.arange(n_groups), per_g)
        x0 = rng.normal(size=n)
        c = rng.choice([-1.0, 1.0], size=n)
        z = rng.normal(size=n)
        w_lin = rng.normal(size=n)
        y = 2.2 * (c * z) + 0.6 * x0 + 0.7 * w_lin + 0.30 * rng.normal(size=n)

        g_fit = groups < 12
        g_conf = (groups >= 12) & (groups < 20)
        g_test = groups >= 20
        X_base = x0[:, None]

        shift = np.zeros(n)
        shift[g_fit] = 0.75 * y[g_fit] + 0.5 * rng.normal(size=int(np.sum(g_fit)))
        shift[~g_fit] = -0.75 * y[~g_fit] + 0.5 * rng.normal(size=int(np.sum(~g_fit)))

        all_src = {
            "SRC_calibration_flag_c": c[:, None],
            "SRC_uncalibrated_sensor_z": z[:, None],
            "SRC_weak_linear_proxy": (w_lin + 0.3 * rng.normal(size=n))[:, None],
            "SRC_redundant_base_copy": (x0 + 0.2 * rng.normal(size=n))[:, None],
            "SRC_misleading_highdim_p50": rng.normal(size=(n, 50)),
            "SRC_misleading_train_shift": shift[:, None],
            "SRC_pure_null": rng.normal(size=(n, 3)),
        }
        specs = [
            {"name": "SRC_calibration_flag_c", "probe_cost": 0.25, "full_cost": 2.2},
            {"name": "SRC_uncalibrated_sensor_z", "probe_cost": 0.25, "full_cost": 2.2},
            {"name": "SRC_weak_linear_proxy", "probe_cost": 0.20, "full_cost": 1.8},
            {"name": "SRC_redundant_base_copy", "probe_cost": 0.15, "full_cost": 1.0},
            {"name": "SRC_misleading_highdim_p50", "probe_cost": 0.20, "full_cost": 1.4},
            {"name": "SRC_misleading_train_shift", "probe_cost": 0.20, "full_cost": 1.6},
            {"name": "SRC_pure_null", "probe_cost": 0.15, "full_cost": 1.0},
        ]
        runs.append(
            _run_all_strategies_on_instance(
                X_base_fit=X_base[g_fit], y_fit=y[g_fit], groups_fit=groups[g_fit],
                X_base_conf=X_base[g_conf], y_conf=y[g_conf],
                X_base_test=X_base[g_test], y_test=y[g_test],
                src_fit={k: v[g_fit] for k, v in all_src.items()},
                src_conf={k: v[g_conf] for k, v in all_src.items()},
                src_test={k: v[g_test] for k, v in all_src.items()},
                specs=specs,
                budget=7.5,
                true_useful_names=("SRC_calibration_flag_c", "SRC_uncalibrated_sensor_z", "SRC_weak_linear_proxy"),
                decoy_names=("SRC_redundant_base_copy", "SRC_misleading_highdim_p50", "SRC_misleading_train_shift", "SRC_pure_null"),
                allow_interactions=True,
                seed=4000 + s,
            )
        )
    return _aggregate_runs(runs)


def run_scenario_3_real_wine_chemistry(n_splits: int = 10) -> Dict[str, Any]:
    """Real non-biological dataset (`load_wine`, 178 real chemical samples): predict `flavanoids`."""
    wine = load_wine()
    X_all = np.asarray(wine.data, dtype=np.float64)
    # Column 6 is flavanoids (real physicochemical target); baseline is cols 0,1 (alcohol, malic_acid)
    y_all = X_all[:, 6].copy()
    n = X_all.shape[0]
    runs = []
    for s in range(n_splits):
        rng = np.random.default_rng(5000 + s)
        perm = rng.permutation(n)
        # Partition into 18 blocks of ~10 samples for clean group-disjoint splits
        g_ids = np.zeros(n, dtype=int)
        for i, idx in enumerate(perm):
            g_ids[idx] = i % 18
        g_fit = g_ids < 8
        g_conf = (g_ids >= 8) & (g_ids < 13)
        g_test = g_ids >= 13

        X_base = X_all[:, [0, 1]]
        shift = np.zeros(n)
        shift[g_fit] = 0.85 * y_all[g_fit] + 0.35 * rng.normal(size=int(np.sum(g_fit)))
        shift[~g_fit] = -0.85 * y_all[~g_fit] + 0.35 * rng.normal(size=int(np.sum(~g_fit)))

        all_src = {
            "REAL_phenols_group": X_all[:, [5, 7, 8]],          # total_phenols, nonflavanoid, proanthocyanins
            "REAL_optical_group": X_all[:, [9, 10, 11]],        # color_intensity, hue, od280/od315
            "REAL_mineral_ash_group": X_all[:, [2, 3, 4]],      # ash, alcalinity, magnesium
            "REAL_proline_assay": X_all[:, [12]],               # proline
            "DECOY_collinear_baseline": X_all[:, [0, 1]] + 0.15 * rng.normal(size=(n, 2)),
            "DECOY_highdim_null_p40": rng.normal(size=(n, 40)),
            "DECOY_shift_misleading": shift[:, None],
        }
        specs = [
            {"name": "REAL_phenols_group", "probe_cost": 0.30, "full_cost": 2.8},
            {"name": "REAL_optical_group", "probe_cost": 0.25, "full_cost": 2.0},
            {"name": "REAL_mineral_ash_group", "probe_cost": 0.20, "full_cost": 1.6},
            {"name": "REAL_proline_assay", "probe_cost": 0.20, "full_cost": 1.5},
            {"name": "DECOY_collinear_baseline", "probe_cost": 0.15, "full_cost": 1.0},
            {"name": "DECOY_highdim_null_p40", "probe_cost": 0.20, "full_cost": 1.2},
            {"name": "DECOY_shift_misleading", "probe_cost": 0.20, "full_cost": 1.5},
        ]
        runs.append(
            _run_all_strategies_on_instance(
                X_base_fit=X_base[g_fit], y_fit=y_all[g_fit], groups_fit=g_ids[g_fit],
                X_base_conf=X_base[g_conf], y_conf=y_all[g_conf],
                X_base_test=X_base[g_test], y_test=y_all[g_test],
                src_fit={k: v[g_fit] for k, v in all_src.items()},
                src_conf={k: v[g_conf] for k, v in all_src.items()},
                src_test={k: v[g_test] for k, v in all_src.items()},
                specs=specs,
                budget=6.0,
                true_useful_names=("REAL_phenols_group", "REAL_optical_group"),
                decoy_names=("DECOY_collinear_baseline", "DECOY_highdim_null_p40", "DECOY_shift_misleading"),
                allow_interactions=False,
                seed=6000 + s,
            )
        )
    return _aggregate_runs(runs)


def run_scenario_4_narrow_wins_regime(n_seeds: int = 15) -> Dict[str, Any]:
    """Regime where ONE expensive high-SNR sensor genuinely beats 4 cheap noisy sensors!"""
    runs = []
    for s in range(n_seeds):
        rng = np.random.default_rng(7000 + s)
        n_groups, per_g = 30, 12
        n = n_groups * per_g
        groups = np.repeat(np.arange(n_groups), per_g)
        z_true = rng.normal(size=n)
        x0 = rng.normal(size=n)
        y = 2.5 * z_true + 0.5 * x0 + 0.25 * rng.normal(size=n)

        g_fit = groups < 12
        g_conf = (groups >= 12) & (groups < 20)
        g_test = groups >= 20
        X_base = x0[:, None]

        all_src = {
            "SRC_narrow_clean_expensive": (z_true + 0.15 * rng.normal(size=n))[:, None],
            "SRC_cheap_noisy_1": (0.35 * z_true + 1.2 * rng.normal(size=n))[:, None],
            "SRC_cheap_noisy_2": (0.35 * z_true + 1.2 * rng.normal(size=n))[:, None],
            "SRC_cheap_noisy_3": (0.35 * z_true + 1.2 * rng.normal(size=n))[:, None],
            "SRC_cheap_noisy_4": (0.35 * z_true + 1.2 * rng.normal(size=n))[:, None],
            "SRC_null_decoy_1": rng.normal(size=(n, 50)),
            "SRC_null_decoy_2": rng.normal(size=(n, 4)),
        }
        specs = [
            {"name": "SRC_narrow_clean_expensive", "probe_cost": 0.30, "full_cost": 5.0},
            {"name": "SRC_cheap_noisy_1", "probe_cost": 0.15, "full_cost": 1.4},
            {"name": "SRC_cheap_noisy_2", "probe_cost": 0.15, "full_cost": 1.4},
            {"name": "SRC_cheap_noisy_3", "probe_cost": 0.15, "full_cost": 1.4},
            {"name": "SRC_cheap_noisy_4", "probe_cost": 0.15, "full_cost": 1.4},
            {"name": "SRC_null_decoy_1", "probe_cost": 0.15, "full_cost": 1.2},
            {"name": "SRC_null_decoy_2", "probe_cost": 0.15, "full_cost": 1.0},
        ]
        runs.append(
            _run_all_strategies_on_instance(
                X_base_fit=X_base[g_fit], y_fit=y[g_fit], groups_fit=groups[g_fit],
                X_base_conf=X_base[g_conf], y_conf=y[g_conf],
                X_base_test=X_base[g_test], y_test=y[g_test],
                src_fit={k: v[g_fit] for k, v in all_src.items()},
                src_conf={k: v[g_conf] for k, v in all_src.items()},
                src_test={k: v[g_test] for k, v in all_src.items()},
                specs=specs,
                budget=6.5,
                true_useful_names=("SRC_narrow_clean_expensive",),
                decoy_names=("SRC_null_decoy_1", "SRC_null_decoy_2"),
                allow_interactions=False,
                seed=8000 + s,
            )
        )
    return _aggregate_runs(runs)


def main() -> None:
    print("Running blinded non-biological acquisition benchmarks (4 scenarios)...", flush=True)
    s1 = run_scenario_1_contrast_sensor_network(n_seeds=15)
    s2 = run_scenario_2_complementary_enabling(n_seeds=15)
    s3 = run_scenario_3_real_wine_chemistry(n_splits=10)
    s4 = run_scenario_4_narrow_wins_regime(n_seeds=15)

    payload = {
        "scenario_1_contrast_sensor_network": s1,
        "scenario_2_complementary_enabling_cz": s2,
        "scenario_3_real_wine_chemistry": s3,
        "scenario_4_narrow_wins_regime": s4,
    }
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for title, res in payload.items():
        print(f"\n=== {title} ===", flush=True)
        for st, m in res.items():
            print(
                f"  {st:34s} | Test MSE drop={m['mean_realized_rel_mse_drop_pct']:6.1f}% "
                f"| Cat Δ={m['mean_cat_rate_delta_pct']:+5.2f}% "
                f"| FalseAcc={m['mean_false_accept_rate_pct']:5.1f}% "
                f"| Recall={m['mean_true_discovery_recall_pct']:5.1f}% "
                f"| Recov={m['total_recovered_after_rejection']:2d} "
                f"| Cost={m['mean_spent_cost']:.2f}",
                flush=True,
            )
    print(f"\nSaved -> {RESULTS_OUT}", flush=True)


if __name__ == "__main__":
    main()
