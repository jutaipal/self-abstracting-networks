"""Track 1 Stress Test: Compound & Biological Sequencing-Count Random Noise Primitives.

Tests two realistic multi-character random noise regimes (+ matched pure-noise null controls)
where EVERY single-character noise primitive (Euclidean L2, Huber/Student-t alone, or
Heteroscedastic WLS alone) misses part of the noise geometry:

  1. N6_Compound_Hetero_Outliers (+ N6_NULL):
     Simultaneous 12x input-dependent variance sigma(x)^2 on (x5, x6) PLUS 5.5% symmetric
     +/-16*sigma(x) impulsive spikes (exact zero mean everywhere!).
  2. N7_NegBin_SeqCount_MPRA (+ N7_NULL):
     Realistic Negative-Binomial sequencing count noise C ~ NegBin(mu(x), disp=0.08) on
     log(C + 1) scale (natural mean-variance heteroscedasticity: low counts have ~10x higher
     log-variance than high counts!) PLUS 4% PCR/barcode impulsive spikes.

Compares 5 arms across 3 seeds:
  - Ens_Naive_L2
  - FHS_Euclidean_Fixed        (gaussian_l2)
  - FHS_Always_Huber           (student_t_robust)
  - FHS_Always_Hetero          (heteroscedastic_precision)
  - FHS_Adaptive_Composable    (noise_primitive="auto")
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from san.fhs.loop import IterativeFHSLoop, _InjectedReplicaMLP, _train_replica
from san.fhs.operators import _eval_predictor

TRUE_VARS: Set[int] = {0, 1, 2, 3, 4}


def f_base(X: np.ndarray) -> np.ndarray:
    return (
        2.4 * X[:, 0]
        - 1.9 * X[:, 1]
        + 2.0 * X[:, 2] * X[:, 3]
        + 1.8 * np.cos(1.3 * X[:, 4])
    )


def _sample_negbin_logcount(
    eta: np.ndarray,
    rng: np.random.Generator,
    disp: float = 0.08,
    spike_frac: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate log(C + 1) from C ~ NegBin(mu = exp(eta), disp) + symmetric PCR spikes.

    Returns `(y_obs, f_clean)` where `f_clean = log(mu + 1) - 2.2` is the clean latent log-count
    expectation and `y_obs - f_clean` has exact mean-variance heteroscedasticity + PCR spikes.
    """
    mu = np.exp(np.clip(eta, -1.2, 5.5))
    # Gamma-Poisson representation of NegBin(mean=mu, var=mu + disp * mu^2)
    shape = 1.0 / max(disp, 1e-4)
    rate_scale = mu / shape
    lam = rng.gamma(shape=shape, scale=rate_scale)
    counts = rng.poisson(np.clip(lam, 0.0, 1e6))
    y_raw = np.log1p(counts) - 2.2
    f_clean = np.log1p(mu) - 2.2
    # Center the tiny Jensen log(C+1) vs log(mu+1) offset by Monte Carlo check on zero-mean random noise
    # so we strictly measure RANDOM noise (not systematic Jensen shift, which is deterministic signal!).
    # Exact Monte Carlo expectation of log1p(NegBin(mu, disp)) via 16-draw antithetic average:
    lam_mc = rng.gamma(shape=shape, scale=rate_scale[:, None], size=(len(mu), 32))
    f_exact = np.mean(np.log1p(rng.poisson(np.clip(lam_mc, 0.0, 1e6))), axis=1) - 2.2
    if spike_frac > 0.0:
        n_sp = max(1, int(round(spike_frac * len(mu))))
        idx = rng.choice(len(mu), size=n_sp, replace=False)
        y_raw[idx] += rng.choice((-1.0, 1.0), size=n_sp) * 5.0
    return y_raw, f_exact


def sample_regime_data(
    regime: str,
    is_null: bool,
    X: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(X)
    if regime == "N6_Compound_Hetero_Outliers":
        f_clean = np.zeros(n) if is_null else f_base(X)
        sig_x = 0.15 + 2.6 * (0.5 * (X[:, 5] ** 2) + np.abs(X[:, 6]))
        eps = rng.normal(size=n) * sig_x
        n_sp = max(1, int(round(0.055 * n)))
        idx = rng.choice(n, size=n_sp, replace=False)
        eps[idx] += rng.choice((-1.0, 1.0), size=n_sp) * 16.0 * np.maximum(sig_x[idx], 0.8)
        return f_clean + eps, f_clean

    if regime == "N7_NegBin_SeqCount_MPRA":
        # Latent log-rate eta(x); on NULL, mu(x) depends on sequencing depth covariate x5 (zero signal!)
        # wait: on NULL, constant latent expression eta = 1.8 + depth-driven noise or constant eta = 1.8
        if is_null:
            # Sequencing depth varies with technical covariate x5 (no biological mean effect -> f_clean = 0!)
            depth = np.exp(np.clip(1.6 + 1.1 * X[:, 5], -0.8, 5.0))
            shape = 1.0 / 0.08
            lam = rng.gamma(shape=shape, scale=depth / shape)
            counts = rng.poisson(np.clip(lam, 0.0, 1e6))
            # Normalize by known library depth: log((C+1)/(depth+1)) has mean ~0, variance ~ 1/depth + disp!
            lam_mc = rng.gamma(shape=shape, scale=(depth / shape)[:, None], size=(n, 32))
            ex = np.mean(np.log1p(rng.poisson(np.clip(lam_mc, 0.0, 1e6))), axis=1)
            eps = np.log1p(counts) - ex
            n_sp = max(1, int(round(0.04 * n)))
            idx = rng.choice(n, size=n_sp, replace=False)
            eps[idx] += rng.choice((-1.0, 1.0), size=n_sp) * 4.5
            return eps, np.zeros(n)
        else:
            # Signal in biological expression + library-depth heteroscedasticity (x5) + NegBin + 4% PCR spikes!
            f_clean = 0.55 * f_base(X)
            depth = np.exp(np.clip(1.6 + 1.1 * X[:, 5], -0.8, 5.0))
            # Observed log-expression = f_clean + sequencing log-count noise at local depth(x5)
            shape = 1.0 / 0.08
            mu_eff = np.exp(np.clip(np.log(depth) + 0.35 * f_clean, -0.8, 5.5))
            lam = rng.gamma(shape=shape, scale=mu_eff / shape)
            counts = rng.poisson(np.clip(lam, 0.0, 1e6))
            lam_mc = rng.gamma(shape=shape, scale=(mu_eff / shape)[:, None], size=(n, 32))
            ex = np.mean(np.log1p(rng.poisson(np.clip(lam_mc, 0.0, 1e6))), axis=1)
            eps = (np.log1p(counts) - ex) * 1.6  # amplified realistic low-read-depth MPRA noise
            n_sp = max(1, int(round(0.04 * n)))
            idx = rng.choice(n, size=n_sp, replace=False)
            eps[idx] += rng.choice((-1.0, 1.0), size=n_sp) * 5.0
            return f_clean + eps, f_clean

    raise ValueError(f"Unknown regime: {regime}")


def _var_f1(pred_vars: Set[int], true_vars: Set[int]) -> float:
    if not true_vars:
        return 1.0 if not pred_vars else 0.0
    if not pred_vars:
        return 0.0
    tp = len(pred_vars & true_vars)
    return 0.0 if tp == 0 else 2.0 * tp / (len(pred_vars) + len(true_vars))


def _eval_metrics(pred_id: np.ndarray, y_id: np.ndarray, pred_ood: np.ndarray, y_ood: np.ndarray, tau: float = 1.0) -> Dict[str, float]:
    e_id = np.abs(pred_id - y_id)
    e_ood = np.abs(pred_ood - y_ood)
    return {
        "id_rmse": round(float(np.sqrt(np.mean(e_id ** 2))), 4),
        "ood_rmse": round(float(np.sqrt(np.mean(e_ood ** 2))), 4),
        "id_cat_pct": round(100.0 * float(np.mean(e_id > tau)), 2),
        "ood_cat_pct": round(100.0 * float(np.mean(e_ood > tau)), 2),
    }


def _run_one(args: Tuple[str, bool, int]) -> Dict[str, Any]:
    regime, is_null, seed = args
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    rng = np.random.default_rng(20000 + 41 * seed + (700 if is_null else 0) + abs(hash(regime)) % 997)

    d = 12
    n_disc, n_cf, n_probe, n_test = 1200, 360, 360, 600
    X_disc = rng.normal(size=(n_disc, d))
    X_cf = rng.normal(size=(n_cf, d))
    X_probe = rng.normal(size=(n_probe, d))
    X_id = rng.normal(size=(n_test, d))
    X_ood = rng.normal(scale=1.5, size=(n_test, d))

    y_disc, _ = sample_regime_data(regime, is_null, X_disc, rng)
    y_cf, _ = sample_regime_data(regime, is_null, X_cf, rng)
    _, f_id = sample_regime_data(regime, is_null, X_id, rng)
    _, f_ood = sample_regime_data(regime, is_null, X_ood, rng)

    arms_out: Dict[str, Any] = {}

    # Arm 1: Matched-compute 6-replica L2 MLP ensemble
    splits4 = [arr for arr in np.array_split(np.arange(n_disc), 4)]
    ens_models = []
    for k in range(6):
        sp = splits4[k % 4]
        mod = _InjectedReplicaMLP(d_in=d, hidden=64)
        _train_replica(mod, X_disc[sp], y_disc[sp], epochs=150, lr=6e-3, weight_decay=2e-3, seed=600 * seed + k)
        ens_models.append(mod)
    p_id_ens = np.mean([_eval_predictor(m, X_id) for m in ens_models], axis=0)
    p_ood_ens = np.mean([_eval_predictor(m, X_ood) for m in ens_models], axis=0)
    arms_out["Ens_Naive_L2"] = {
        **_eval_metrics(p_id_ens, f_id, p_ood_ens, f_ood),
        "n_nodes": 0,
        "var_f1": 0.0,
        "diagnosed_primitive": "gaussian_l2",
        "flops": 6 * (2 * d * 64 + 2 * 64 * 64 + 2 * 64),
    }

    arm_configs = [
        ("FHS_Euclidean_Fixed", "gaussian_l2"),
        ("FHS_Always_Huber", "student_t_robust"),
        ("FHS_Always_Hetero", "heteroscedastic_precision"),
        ("FHS_Adaptive_Composable", "auto"),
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
        g, _, _ = loop.fit(X_disc, y_disc, X_cf, y_cf, X_probe)
        diag = loop.last_noise_diagnosis
        p_id = g.predict(X_id)
        p_ood = g.predict(X_ood)
        active_v = set(g.active_input_vars())
        true_v = set() if is_null else TRUE_VARS
        arms_out[arm_name] = {
            **_eval_metrics(p_id, f_id, p_ood, f_ood),
            "n_nodes": len(g.nodes),
            "var_f1": round(_var_f1(active_v, true_v), 4),
            "diagnosed_primitive": diag.chosen_primitive if diag is not None else prim_mode,
            "flops": g.flops_per_sample(),
            "nodes": [n.describe() for n in g.nodes],
        }

    return {
        "regime": f"{regime}{'_NULL' if is_null else ''}",
        "is_null": is_null,
        "seed": seed,
        "wall_s": round(time.perf_counter() - t0, 2),
        "arms": arms_out,
    }


def main() -> None:
    regimes = ["N6_Compound_Hetero_Outliers", "N7_NegBin_SeqCount_MPRA"]
    seeds = [0, 1, 2]
    tasks = [(r, n, s) for r in regimes for n in (False, True) for s in seeds]
    print(f"Running {len(tasks)} compound & sequencing-count noise jobs across 4 CPU workers...", flush=True)
    t_all = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_run_one, tasks):
            results.append(res)
            a = res["arms"]
            print(
                f"[{res['regime']} s={res['seed']}] diag={a['FHS_Adaptive_Composable']['diagnosed_primitive']} "
                f"| ID RMSE: Ens={a['Ens_Naive_L2']['id_rmse']:.3f} EU={a['FHS_Euclidean_Fixed']['id_rmse']:.3f} "
                f"HB={a['FHS_Always_Huber']['id_rmse']:.3f} HET={a['FHS_Always_Hetero']['id_rmse']:.3f} "
                f"COMP={a['FHS_Adaptive_Composable']['id_rmse']:.3f} "
                f"| nodes={a['FHS_Adaptive_Composable']['n_nodes']} F1={a['FHS_Adaptive_Composable']['var_f1']:.2f} ({res['wall_s']:.1f}s)",
                flush=True,
            )

    arm_names = [
        "Ens_Naive_L2",
        "FHS_Euclidean_Fixed",
        "FHS_Always_Huber",
        "FHS_Always_Hetero",
        "FHS_Adaptive_Composable",
    ]
    all_keys = [f"{r}{'_NULL' if n else ''}" for r in regimes for n in (False, True)]
    summary: Dict[str, Any] = {}
    for rk in all_keys:
        rows = [r for r in results if r["regime"] == rk]
        summary[rk] = {}
        for an in arm_names:
            ar = [r["arms"][an] for r in rows]
            summary[rk][an] = {
                "id_rmse_mean": round(float(np.mean([x["id_rmse"] for x in ar])), 4),
                "ood_rmse_mean": round(float(np.mean([x["ood_rmse"] for x in ar])), 4),
                "ood_cat_pct_mean": round(float(np.mean([x["ood_cat_pct"] for x in ar])), 2),
                "var_f1_mean": round(float(np.mean([x["var_f1"] for x in ar])), 3),
                "n_nodes_mean": round(float(np.mean([x["n_nodes"] for x in ar])), 2),
                "flops_mean": round(float(np.mean([x["flops"] for x in ar])), 1),
                "diags": [x["diagnosed_primitive"] for x in ar] if an == "FHS_Adaptive_Composable" else None,
            }

    out_path = ROOT / "benchmarks" / "functional_hypersphere" / "results" / "compound_noise_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"wall_total_s": round(time.perf_counter() - t_all, 1), "summary": summary, "runs": results}, f, indent=2)

    print(f"\n=== COMPOUND & COUNT NOISE SUMMARY ({time.perf_counter() - t_all:.1f}s) ===", flush=True)
    print(f"{'Regime':<34} | {'Ens_L2':>6} | {'FHS_EU':>6} | {'FHS_HB':>6} | {'FHS_HET':>7} | {'COMP_ID':>7} | {'COMP_OOD':>8} | {'F1':>4} | {'Nodes':>5}", flush=True)
    print("-" * 114, flush=True)
    for rk in all_keys:
        s = summary[rk]
        print(
            f"{rk:<34} | {s['Ens_Naive_L2']['id_rmse_mean']:6.3f} | {s['FHS_Euclidean_Fixed']['id_rmse_mean']:6.3f} | "
            f"{s['FHS_Always_Huber']['id_rmse_mean']:6.3f} | {s['FHS_Always_Hetero']['id_rmse_mean']:7.3f} | "
            f"{s['FHS_Adaptive_Composable']['id_rmse_mean']:7.3f} | {s['FHS_Adaptive_Composable']['ood_rmse_mean']:8.3f} | "
            f"{s['FHS_Adaptive_Composable']['var_f1_mean']:4.2f} | {s['FHS_Adaptive_Composable']['n_nodes_mean']:5.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
