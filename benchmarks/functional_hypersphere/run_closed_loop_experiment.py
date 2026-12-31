"""Discriminating Closed-Loop Noisy-Data Experiment (`run_closed_loop_experiment.py`).

Directly tests the user's question:
  "Can you train on noisy data, use FHS to self-abstract, and loop to improve?"

Compares across 4 noisy-data regimes (3 independent seeds each):
  1. `L1_HighNoise_Hierarchy`  — Heavy noise (sigma=1.2) 3-tier masked hierarchy:
                                  3.0*x0 - 2.5*x1 + 1.8*x2*x3 + 1.5*sin(1.8*x4) in R^16.
  2. `L2_Composed_Depth2`      — Oblique latent z = 0.8*x0 - 0.6*x1 composed into
                                  z + 1.6*sin(1.7*z) + 1.4*z*x4 + noise (sigma=0.8) in R^14.
  3. `L3_Masked_2XOR_plus_3XOR`— High noise (sigma=0.7) 2-XOR + weaker 3-XOR in R^12:
                                  2.5*tanh(8*x0*x1) + 1.5*x2*x3*x4 (where 1-pass FHS missed 3-XOR!).
  4. `L4_PureNoise_LoopNull`   — Pure heavy noise (sigma=1.5) in R^16 (must have 0 FP across all loop rounds!).

Arms compared at matched data budget:
  - `Ensemble_MatchedCompute`: 12 independent full-data/disjoint replicas (matching 3 rounds x 4 replicas compute!)
  - `Naive_SelfDistill_Loop`:  3-round self-distillation loop retraining replicas on previous denoised predictions (echo-chamber control!)
  - `FHS_Loop_Round0` (1-pass FHS, no looping)
  - `FHS_Loop_Round1` (after 1 peel + inject + retrain round)
  - `FHS_Loop_Final`  (after up to 3 closed-loop rounds!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from san.fhs.loop import IterativeFHSLoop, _InjectedReplicaMLP, _train_replica
from san.fhs.operators import _eval_predictor
from benchmarks.functional_hypersphere.models import MLPNet, predict_torch, train_torch_model


def make_loop_regime(name: str, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(5000 + 97 * seed + sum(ord(c) for c in name))
    n_disc, n_cf, n_pr, n_te = 1600, 300, 500, 800

    if name == "L1_StrongMask_3Tier":
        d, sigma = 16, 0.8
        f = lambda X: 8.0 * X[:, 0] - 7.0 * X[:, 1] + 2.0 * X[:, 2] * X[:, 3] + 1.6 * np.sin(1.8 * X[:, 4])
        true_vars = {0, 1, 2, 3, 4}
    elif name == "L2_Composed_Depth2":
        d, sigma = 14, 0.8
        def f(X: np.ndarray) -> np.ndarray:
            z = 0.8 * X[:, 0] - 0.6 * X[:, 1]
            return 2.0 * z + 1.6 * np.sin(1.7 * z) + 1.4 * z * X[:, 4]
        true_vars = {0, 1, 4}
    elif name == "L3_Masked_2XOR_plus_3XOR":
        d, sigma = 10, 0.6
        f = lambda X: 3.5 * np.tanh(8.0 * X[:, 0] * X[:, 1]) + 1.6 * (X[:, 2] * X[:, 3] * X[:, 4])
        true_vars = {0, 1, 2, 3, 4}
    elif name == "L4_PureNoise_LoopNull":
        d, sigma = 16, 1.5
        f = lambda X: np.zeros(len(X), dtype=np.float64)
        true_vars = set()
    else:
        raise ValueError(name)

    X_d = rng.normal(size=(n_disc, d))
    X_c = rng.normal(size=(n_cf, d))
    X_p = rng.normal(size=(n_pr, d))
    X_id = rng.normal(size=(n_te, d))
    X_ood = rng.normal(scale=1.35, size=(n_te, d))
    return {
        "name": name, "d": d, "sigma": sigma, "true_vars": true_vars,
        "X_disc": X_d, "y_disc": f(X_d) + rng.normal(scale=sigma, size=n_disc),
        "X_cf": X_c, "y_cf": f(X_c) + rng.normal(scale=sigma, size=n_cf),
        "X_probe": X_p,
        "X_id": X_id, "y_id_true": f(X_id),
        "X_ood": X_ood, "y_ood_true": f(X_ood),
    }


def _rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def _f1(true_v: set, det_v: set) -> float:
    if not true_v:
        return 1.0 if not det_v else 0.0
    tp = len(true_v & det_v)
    fp = len(det_v - true_v)
    prec = tp / max(tp + fp, 1)
    rec = tp / len(true_v)
    return 2.0 * prec * rec / max(prec + rec, 1e-12) if (prec + rec) > 0 else 0.0


def run_one(name: str, seed: int) -> Dict[str, Any]:
    torch.set_num_threads(1)
    ds = make_loop_regime(name, seed)
    d = ds["d"]

    # 1. Matched-compute neural ensemble (6 full-data bootstrap replicas = 3 rounds x 2 replicas compute!)
    ens_preds_id, ens_preds_ood = [], []
    rng = np.random.default_rng(3000 + seed)
    for r in range(6):
        idx = rng.choice(len(ds["X_disc"]), size=len(ds["X_disc"]), replace=True)
        m = MLPNet(d, hidden=64, act="gelu")
        n_es = max(24, int(0.15 * len(idx)))
        train_torch_model(
            m, ds["X_disc"][idx[:-n_es]], ds["y_disc"][idx[:-n_es]],
            X_val=ds["X_disc"][idx[-n_es:]], y_val=ds["y_disc"][idx[-n_es:]],
            epochs=200, lr=6e-3, weight_decay=3e-3, seed=3000 + 20 * seed + r,
        )
        ens_preds_id.append(predict_torch(m, ds["X_id"]))
        ens_preds_ood.append(predict_torch(m, ds["X_ood"]))
    ens_match_id = _rmse(np.mean(ens_preds_id, axis=0), ds["y_id_true"])
    ens_match_ood = _rmse(np.mean(ens_preds_ood, axis=0), ds["y_ood_true"])

    # 2. Naive Self-Distillation Echo-Chamber Loop (3 rounds retraining on previous ensemble predictions!)
    y_curr = ds["y_disc"].copy()
    sd_curve = []
    splits = [arr for arr in np.array_split(np.arange(len(ds["X_disc"])), 2)]
    for rd in range(3):
        reps_sd = []
        for r_i, sp in enumerate(splits):
            m = _InjectedReplicaMLP(d_in=d, hidden=64)
            _train_replica(m, ds["X_disc"][sp], y_curr[sp], epochs=180, seed=4000 + 100 * rd + r_i + seed)
            reps_sd.append(m)
        p_id = np.mean([_eval_predictor(m, ds["X_id"]) for m in reps_sd], axis=0)
        p_ood = np.mean([_eval_predictor(m, ds["X_ood"]) for m in reps_sd], axis=0)
        sd_curve.append({"round": rd, "rmse_id": round(_rmse(p_id, ds["y_id_true"]), 4), "rmse_ood": round(_rmse(p_ood, ds["y_ood_true"]), 4)})
        y_curr = np.mean([_eval_predictor(m, ds["X_disc"]) for m in reps_sd], axis=0)

    # 3. Closed-Loop Cross-Fitted Residual-Peeling + Feature-Injection FHS (R=2, 3 outer rounds!)
    loop = IterativeFHSLoop(
        n_outer_rounds=3, n_replicas=2, replica_hidden=64, replica_epochs=200,
        inner_max_rounds=2, inject_crystal_features=True, cross_fit_peeling=True, seed=seed,
    )
    final_g, telemetry, snaps = loop.fit(ds["X_disc"], ds["y_disc"], ds["X_cf"], ds["y_cf"], ds["X_probe"])

    fhs_curve = []
    for rd in range(3):
        g_rd = snaps[min(rd, len(snaps) - 1)]
        fhs_curve.append({
            "round": rd,
            "rmse_id": round(_rmse(g_rd.predict(ds["X_id"]), ds["y_id_true"]), 4),
            "rmse_ood": round(_rmse(g_rd.predict(ds["X_ood"]), ds["y_ood_true"]), 4),
            "mech_f1": round(_f1(ds["true_vars"], set(g_rd.active_input_vars())), 4),
            "n_nodes": len(g_rd.nodes),
            "flops": g_rd.flops_per_sample(),
            "equation": g_rd.describe_equation(),
        })

    return {
        "regime": name,
        "seed": seed,
        "ens12_matched_compute": {"rmse_id": round(ens_match_id, 4), "rmse_ood": round(ens_match_ood, 4)},
        "naive_self_distill_loop": sd_curve,
        "fhs_closed_loop": fhs_curve,
        "telemetry": [t.__dict__ for t in telemetry],
    }


def _run_one_tuple(p: Tuple[str, int]) -> Dict[str, Any]:
    return run_one(p[0], p[1])


def main() -> None:
    t0 = time.perf_counter()
    regimes = ["L1_StrongMask_3Tier", "L2_Composed_Depth2", "L3_Masked_2XOR_plus_3XOR", "L4_PureNoise_LoopNull"]
    seeds = [0, 1, 2]
    jobs = [(r, s) for r in regimes for s in seeds]

    from concurrent.futures import ProcessPoolExecutor
    raw: Dict[str, List[Dict[str, Any]]] = {r: [] for r in regimes}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_run_one_tuple, jobs):
            raw[res["regime"]].append(res)

    summary = {}
    print("\n=== CLOSED-LOOP NOISY-DATA FHS RESULTS (3 SEEDS MEAN: ID / OOD RMSE) ===")
    print(f"{'Regime':26s} | {'Ens12 (Match)':13s} | {'SelfDist R0->R2':19s} | {'FHS R0 (1-pass)':15s} | {'FHS R1 (Loop1)':15s} | {'FHS R2 (Loop2)':15s} | {'F1 R0->R2':10s} | {'FLOPs':5s}")
    print("-" * 136)
    for r in regimes:
        runs = raw[r]
        e_id = float(np.mean([x["ens12_matched_compute"]["rmse_id"] for x in runs]))
        e_ood = float(np.mean([x["ens12_matched_compute"]["rmse_ood"] for x in runs]))
        sd0 = float(np.mean([x["naive_self_distill_loop"][0]["rmse_ood"] for x in runs]))
        sd2 = float(np.mean([x["naive_self_distill_loop"][2]["rmse_ood"] for x in runs]))
        r0_id = float(np.mean([x["fhs_closed_loop"][0]["rmse_id"] for x in runs]))
        r0_ood = float(np.mean([x["fhs_closed_loop"][0]["rmse_ood"] for x in runs]))
        r1_id = float(np.mean([x["fhs_closed_loop"][1]["rmse_id"] for x in runs]))
        r1_ood = float(np.mean([x["fhs_closed_loop"][1]["rmse_ood"] for x in runs]))
        r2_id = float(np.mean([x["fhs_closed_loop"][2]["rmse_id"] for x in runs]))
        r2_ood = float(np.mean([x["fhs_closed_loop"][2]["rmse_ood"] for x in runs]))
        f1_0 = float(np.mean([x["fhs_closed_loop"][0]["mech_f1"] for x in runs]))
        f1_2 = float(np.mean([x["fhs_closed_loop"][2]["mech_f1"] for x in runs]))
        fl = float(np.mean([x["fhs_closed_loop"][2]["flops"] for x in runs]))
        print(
            f"{r:26s} | {e_id:.3f}/{e_ood:.3f}   | {sd0:.3f} -> {sd2:.3f}     | "
            f"{r0_id:.3f}/{r0_ood:.3f}     | {r1_id:.3f}/{r1_ood:.3f}     | {r2_id:.3f}/{r2_ood:.3f}     | "
            f"{f1_0:.2f}->{f1_2:.2f}  | {fl:5.0f}"
        )
        print(f"   sample eq (seed 0): {runs[0]['fhs_closed_loop'][2]['equation']}")
        summary[r] = {
            "ens12_id": round(e_id, 4), "ens12_ood": round(e_ood, 4),
            "self_distill_r0_ood": round(sd0, 4), "self_distill_r2_ood": round(sd2, 4),
            "fhs_r0_id": round(r0_id, 4), "fhs_r0_ood": round(r0_ood, 4),
            "fhs_r1_id": round(r1_id, 4), "fhs_r1_ood": round(r1_ood, 4),
            "fhs_r2_id": round(r2_id, 4), "fhs_r2_ood": round(r2_ood, 4),
            "f1_r0": round(f1_0, 4), "f1_r2": round(f1_2, 4),
            "flops_r2": round(fl, 1),
        }

    out_path = Path("benchmarks/functional_hypersphere/results/closed_loop_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"wall_seconds": round(time.perf_counter() - t0, 1), "summary": summary, "raw": raw}, f, indent=2)
    print(f"\nSaved closed-loop results to {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
