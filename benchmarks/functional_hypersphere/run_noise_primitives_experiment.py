"""Adaptive Noise Primitives Experiment for Functional Hypersphere Subtraction.

Tests whether FHS can autonomously diagnose and solve diverse zero-mean RANDOM noise
characters (distinct from systematic bias, which is signal):
  1. N1_Gaussian_Homoscedastic  — i.i.d. N(0, 0.8^2)
  2. N2_HeavyTail_Outliers      — Student-t (nu=2.3) + 6% symmetric +/-16-sigma spikes
  3. N3_Heteroscedastic_10x     — N(0, sigma(x)^2) with 10x variance swing on (x5, x6)
  4. N4_Skewed_ZeroMean         — Asymmetric burst noise (90% -0.45, 10% +4.05, exact mean 0)
  5. N5_Correlated_RandomField  — Per-split smooth GP/RBF random fields (exact mean 0 across splits)
PLUS 5 matched pure-noise null controls (f* = 0 under all 5 exact noise characters)!

Compares 4 arms at matched compute across 3 seeds:
  - Ens_Naive_L2                (6-replica L2 MLP ensemble)
  - FHS_Euclidean_Fixed         (IterativeFHSLoop forced to gaussian_l2)
  - FHS_Always_Huber            (IterativeFHSLoop forced to student_t_robust)
  - FHS_Adaptive_NoisePrimitives (IterativeFHSLoop with noise_primitive="auto")
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Set, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from san.fhs.loop import IterativeFHSLoop, _InjectedReplicaMLP, _train_replica
from san.fhs.operators import _eval_predictor


TRUE_VARS: Set[int] = {0, 1, 2, 3, 4}
EXPECTED_PRIMITIVE = {
    "N1_Gaussian_Homoscedastic": "gaussian_l2",
    "N2_HeavyTail_Outliers": "student_t_robust",
    "N3_Heteroscedastic_10x": "heteroscedastic_precision",
    "N4_Skewed_ZeroMean": "skewed_mean_preserving",
    "N5_Correlated_RandomField": "correlated_field",
}


def f_truth(X: np.ndarray) -> np.ndarray:
    """Identical multi-mechanism clean ground truth shared across all 5 signal regimes."""
    return (
        2.4 * X[:, 0]
        - 1.9 * X[:, 1]
        + 2.0 * X[:, 2] * X[:, 3]
        + 1.8 * np.cos(1.3 * X[:, 4])
    )


def _sample_gp_field(X: np.ndarray, rng: np.random.Generator, amp_scale: float = 1.4) -> np.ndarray:
    """Sample an independent zero-mean smooth random Fourier GP field over X[:, :6]."""
    n_feat = 24
    W = rng.normal(scale=0.55, size=(n_feat, 6))
    ph = rng.uniform(0.0, 2.0 * np.pi, size=n_feat)
    amp = rng.normal(scale=amp_scale / np.sqrt(0.5 * n_feat), size=n_feat)
    f = np.cos(X[:, :6] @ W.T + ph[None, :]) @ amp
    return f + rng.normal(scale=0.18, size=len(X))


def sample_noise(
    regime: str,
    X: np.ndarray,
    rng: np.random.Generator,
    n_splits: int = 4,
) -> np.ndarray:
    """Generate zero-mean random noise of the requested character (E[xi | X] = 0 everywhere!)."""
    n = len(X)
    if regime == "N1_Gaussian_Homoscedastic":
        return rng.normal(scale=0.8, size=n)
    if regime == "N2_HeavyTail_Outliers":
        eps = rng.standard_t(df=2.3, size=n) * 0.50
        n_sp = max(1, int(round(0.06 * n)))
        idx = rng.choice(n, size=n_sp, replace=False)
        eps[idx] += rng.choice((-1.0, 1.0), size=n_sp) * 12.8
        return eps
    if regime == "N3_Heteroscedastic_10x":
        sig_x = 0.20 + 2.4 * (0.5 * (X[:, 5] ** 2) + np.abs(X[:, 6]))
        return rng.normal(size=n) * sig_x
    if regime == "N4_Skewed_ZeroMean":
        burst = rng.random(n) < 0.10
        return np.where(burst, 4.05, -0.45) + rng.normal(scale=0.25, size=n)
    if regime == "N5_Correlated_RandomField":
        if n_splits <= 1:
            return _sample_gp_field(X, rng, amp_scale=1.4)
        out = np.zeros(n, dtype=np.float64)
        for sp in np.array_split(np.arange(n), n_splits):
            out[sp] = _sample_gp_field(X[sp], rng, amp_scale=1.4)
        return out
    raise ValueError(f"Unknown noise regime: {regime}")


def _var_f1(pred_vars: Set[int], true_vars: Set[int]) -> float:
    if not true_vars:
        return 1.0 if not pred_vars else 0.0
    if not pred_vars:
        return 0.0
    tp = len(pred_vars & true_vars)
    if tp == 0:
        return 0.0
    prec = tp / len(pred_vars)
    rec = tp / len(true_vars)
    return 2.0 * prec * rec / (prec + rec)


def _eval_metrics(pred_id: np.ndarray, y_id: np.ndarray, pred_ood: np.ndarray, y_ood: np.ndarray, tau: float = 1.0) -> Dict[str, float]:
    e_id = np.abs(pred_id - y_id)
    e_ood = np.abs(pred_ood - y_ood)
    return {
        "id_rmse": round(float(np.sqrt(np.mean(e_id ** 2))), 4),
        "ood_rmse": round(float(np.sqrt(np.mean(e_ood ** 2))), 4),
        "id_bias": round(float(np.mean(pred_id - y_id)), 4),
        "id_cat_pct": round(100.0 * float(np.mean(e_id > tau)), 2),
        "ood_cat_pct": round(100.0 * float(np.mean(e_ood > tau)), 2),
    }


def _run_one_task(args: Tuple[str, bool, int]) -> Dict[str, Any]:
    regime, is_null, seed = args
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    rng = np.random.default_rng(10000 + 37 * seed + (500 if is_null else 0) + abs(hash(regime)) % 997)

    d = 12
    n_disc, n_cf, n_probe, n_test = 1200, 360, 360, 600
    X_disc = rng.normal(size=(n_disc, d))
    X_cf = rng.normal(size=(n_cf, d))
    X_probe = rng.normal(size=(n_probe, d))
    X_id = rng.normal(size=(n_test, d))
    X_ood = rng.normal(scale=1.5, size=(n_test, d))

    f_disc = np.zeros(n_disc) if is_null else f_truth(X_disc)
    f_cf = np.zeros(n_cf) if is_null else f_truth(X_cf)
    f_id = np.zeros(n_test) if is_null else f_truth(X_id)
    f_ood = np.zeros(n_test) if is_null else f_truth(X_ood)

    y_disc = f_disc + sample_noise(regime, X_disc, rng, n_splits=4)
    y_cf = f_cf + sample_noise(regime, X_cf, rng, n_splits=1)

    arms_out: Dict[str, Any] = {}

    # Arm 1: Matched-compute 6-replica L2 MLP ensemble (only needed on signal + null for completeness)
    splits6 = [arr for arr in np.array_split(np.arange(n_disc), 4)]
    ens_models = []
    for k in range(6):
        sp = splits6[k % 4]
        mod = _InjectedReplicaMLP(d_in=d, hidden=64)
        _train_replica(mod, X_disc[sp], y_disc[sp], epochs=150, lr=6e-3, weight_decay=2e-3, seed=500 * seed + k)
        ens_models.append(mod)
    p_id_ens = np.mean([_eval_predictor(m, X_id) for m in ens_models], axis=0)
    p_ood_ens = np.mean([_eval_predictor(m, X_ood) for m in ens_models], axis=0)
    ens_flops = 6 * (2 * d * 64 + 2 * 64 * 64 + 2 * 64)
    arms_out["Ens_Naive_L2"] = {
        **_eval_metrics(p_id_ens, f_id, p_ood_ens, f_ood),
        "n_nodes": 0,
        "var_f1": 0.0,
        "diagnosed_primitive": "gaussian_l2",
        "flops": ens_flops,
    }

    # Arms 2, 3, 4: IterativeFHSLoop with Fixed Euclidean, Fixed Huber/Student-t, and Adaptive Auto!
    arm_configs = [
        ("FHS_Euclidean_Fixed", "gaussian_l2"),
        ("FHS_Always_Huber", "student_t_robust"),
        ("FHS_Adaptive_NoisePrimitives", "auto"),
    ]
    for arm_name, prim_mode in arm_configs:
        loop = IterativeFHSLoop(
            n_outer_rounds=2,
            n_replicas=4,
            replica_hidden=64,
            replica_epochs=150,
            inner_max_rounds=5,
            inject_crystal_features=True,
            cross_fit_peeling=True,
            noise_primitive=prim_mode,
            alpha=0.05,
            seed=seed,
        )
        g, tel, _ = loop.fit(X_disc, y_disc, X_cf, y_cf, X_probe)
        diag = loop.last_noise_diagnosis
        p_id = g.predict(X_id)
        p_ood = g.predict(X_ood)
        active_v = set(g.active_input_vars())
        true_v = set() if is_null else TRUE_VARS
        arms_out[arm_name] = {
            **_eval_metrics(p_id, f_id, p_ood, f_ood),
            "n_nodes": len(g.nodes),
            "var_f1": round(_var_f1(active_v, true_v), 4),
            "active_vars": sorted(active_v),
            "diagnosed_primitive": diag.chosen_primitive if diag is not None else prim_mode,
            "diag_correct": bool(diag is not None and diag.chosen_primitive == EXPECTED_PRIMITIVE[regime]),
            "diag_stats": {
                "kurt": diag.excess_kurtosis,
                "skew": diag.skewness,
                "het_r2": diag.hetero_r2_logvar,
                "sp_corr": diag.spatial_autocorr,
                "out_4mad": diag.outlier_frac_4mad,
            } if diag is not None else {},
            "flops": g.flops_per_sample(),
            "nodes": [n.describe() for n in g.nodes],
        }

    return {
        "regime": f"{regime}{'_NULL' if is_null else ''}",
        "base_regime": regime,
        "is_null": is_null,
        "seed": seed,
        "wall_s": round(time.perf_counter() - t0, 2),
        "arms": arms_out,
    }


def main() -> None:
    regimes = list(EXPECTED_PRIMITIVE.keys())
    seeds = [0, 1, 2]
    tasks: List[Tuple[str, bool, int]] = []
    for reg in regimes:
        for is_null in (False, True):
            for s in seeds:
                tasks.append((reg, is_null, s))

    print(f"Running {len(tasks)} noise-primitive jobs across 4 CPU workers...", flush=True)
    t_all = time.perf_counter()
    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_run_one_task, tasks):
            results.append(res)
            ad = res["arms"]["FHS_Adaptive_NoisePrimitives"]
            eu = res["arms"]["FHS_Euclidean_Fixed"]
            hb = res["arms"]["FHS_Always_Huber"]
            print(
                f"[{res['regime']} s={res['seed']}] diag={ad['diagnosed_primitive']} "
                f"| ID RMSE: EU={eu['id_rmse']:.3f} HB={hb['id_rmse']:.3f} AUTO={ad['id_rmse']:.3f} "
                f"| nodes(AUTO)={ad['n_nodes']} F1={ad['var_f1']:.2f} ({res['wall_s']:.1f}s)",
                flush=True,
            )

    # Aggregate summary
    summary: Dict[str, Any] = {}
    all_reg_keys = [f"{r}{'_NULL' if n else ''}" for r in regimes for n in (False, True)]
    arm_names = ["Ens_Naive_L2", "FHS_Euclidean_Fixed", "FHS_Always_Huber", "FHS_Adaptive_NoisePrimitives"]
    for rk in all_reg_keys:
        rows = [r for r in results if r["regime"] == rk]
        summary[rk] = {}
        for an in arm_names:
            ar = [r["arms"][an] for r in rows]
            summary[rk][an] = {
                "id_rmse_mean": round(float(np.mean([x["id_rmse"] for x in ar])), 4),
                "ood_rmse_mean": round(float(np.mean([x["ood_rmse"] for x in ar])), 4),
                "id_abs_bias_mean": round(float(np.mean([abs(x["id_bias"]) for x in ar])), 4),
                "ood_cat_pct_mean": round(float(np.mean([x["ood_cat_pct"] for x in ar])), 2),
                "var_f1_mean": round(float(np.mean([x["var_f1"] for x in ar])), 3),
                "n_nodes_mean": round(float(np.mean([x["n_nodes"] for x in ar])), 2),
                "flops_mean": round(float(np.mean([x["flops"] for x in ar])), 1),
                "diag_acc": round(float(np.mean([1.0 if x.get("diag_correct") else 0.0 for x in ar])), 3) if an == "FHS_Adaptive_NoisePrimitives" else None,
            }

    out_path = ROOT / "benchmarks" / "functional_hypersphere" / "results" / "noise_primitives_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"wall_total_s": round(time.perf_counter() - t_all, 1), "summary": summary, "runs": results},
            f,
            indent=2,
        )

    print(f"\n=== SUMMARY (total {time.perf_counter() - t_all:.1f}s) ===", flush=True)
    print(f"{'Regime':<32} | {'Ens_L2':>7} | {'FHS_EU':>7} | {'FHS_HB':>7} | {'FHS_AUTO':>8} | {'OOD_AUTO':>8} | {'F1':>5} | {'DiagAcc':>7} | {'Nodes':>5}", flush=True)
    print("-" * 114, flush=True)
    for rk in all_reg_keys:
        s = summary[rk]
        e = s["Ens_Naive_L2"]["id_rmse_mean"]
        eu = s["FHS_Euclidean_Fixed"]["id_rmse_mean"]
        hb = s["FHS_Always_Huber"]["id_rmse_mean"]
        au = s["FHS_Adaptive_NoisePrimitives"]["id_rmse_mean"]
        au_ood = s["FHS_Adaptive_NoisePrimitives"]["ood_rmse_mean"]
        f1 = s["FHS_Adaptive_NoisePrimitives"]["var_f1_mean"]
        da = s["FHS_Adaptive_NoisePrimitives"]["diag_acc"]
        nd = s["FHS_Adaptive_NoisePrimitives"]["n_nodes_mean"]
        print(f"{rk:<32} | {e:7.3f} | {eu:7.3f} | {hb:7.3f} | {au:8.3f} | {au_ood:8.3f} | {f1:5.2f} | {da:7.2f} | {nd:5.2f}", flush=True)


if __name__ == "__main__":
    main()
