"""Wall 4 Targeted A/B Falsification Experiment (`S6_NestedIntrinsicDim` & `S1_PureNoise`).

Tests whether Cross-Replica 3rd-Order Tensor FHS + Orthogonal Stiefel CP Alignment
(`fhs_tensor3_cp_subspace`) breaks O(3)+ rotational non-identifiability inside degenerate
`M_grad` eigenspaces on `S6_NestedIntrinsicDim`:
    f*(X) = 2.0 sin(1.5 Z_0) + 2.4 exp(-0.5 (Z_1^2 + Z_2^2)) + 1.2 Z_3 Z_4 Z_5,
    Z = X @ Q (unknown orthonormal rotation Q in R^{20 x 6}),
while preserving 0 false discoveries on `S1_PureNoise`!

Compares on the locked `regimes.py` terrain (3 seeds):
  1. `Ensemble_Disjoint` (4 parent MLPs on disjoint partitions)
  2. `FHS_Crystal_NoTensor3` (`FHSDirector(enable_tensor3_cp=False)` — prior Wall 4 baseline)
  3. `FHS_Crystal_Tensor3CP` (`FHSDirector(enable_tensor3_cp=True)`)
  4. `FHS_BiDir_Tensor3CP` (`FHSDirector(enable_tensor3_cp=True, enable_neural_residual=True)`)
  5. `IterativeFHSLoop_Tensor3CP` (closed-loop 3-round FHS with `fhs_tensor3_cp_subspace`)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.functional_hypersphere.models import MLPNet, train_torch_model
from benchmarks.functional_hypersphere.regimes import generate_regime
from san.fhs.discovery import FHSDirector
from san.fhs.loop import IterativeFHSLoop
from san.fhs.operators import _eval_predictor


def _score(pred_id: np.ndarray, pred_ood: np.ndarray, ds: Any, n_nodes: int = 0, flops: int = 0, nodes: List[str] = []) -> Dict[str, Any]:
    e_id = np.abs(pred_id - ds.y_test_id_true)
    e_ood = np.abs(pred_ood - ds.y_test_ood_true)
    return {
        "id_rmse": round(float(np.sqrt(np.mean(e_id ** 2))), 4),
        "ood_rmse": round(float(np.sqrt(np.mean(e_ood ** 2))), 4),
        "id_cat_pct": round(100.0 * float(np.mean(e_id > ds.cat_threshold)), 2),
        "ood_cat_pct": round(100.0 * float(np.mean(e_ood > ds.cat_threshold)), 2),
        "n_nodes": int(n_nodes),
        "flops": int(flops),
        "nodes": list(nodes),
    }


def run_wall4_ab(seeds: List[int] = [0, 1, 2]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    regimes = ["S6_NestedIntrinsicDim", "S1_PureNoise"]
    out: Dict[str, Any] = {}

    for rname in regimes:
        per_seed: List[Dict[str, Any]] = []
        for seed in seeds:
            ds = generate_regime(rname, seed=seed, n_disc=1600, n_cf=400, n_probe=500, n_test=600, n_replicas=4)
            # Train 4 independent parent replicas on disjoint splits (exact locked protocol!)
            reps = []
            for r_i, sp in enumerate(ds.replica_splits):
                n_s = len(sp)
                n_es = max(20, int(round(0.15 * n_s)))
                m = MLPNet(ds.d, hidden=64, act="gelu")
                train_torch_model(
                    m, ds.X_disc[sp[:-n_es]], ds.y_disc[sp[:-n_es]],
                    X_val=ds.X_disc[sp[-n_es:]], y_val=ds.y_disc[sp[-n_es:]],
                    epochs=220, lr=6e-3, weight_decay=2e-3, seed=100 * seed + r_i,
                )
                reps.append(m)

            p_id_ens = np.mean([_eval_predictor(m, ds.X_test_id) for m in reps], axis=0)
            p_ood_ens = np.mean([_eval_predictor(m, ds.X_test_ood) for m in reps], axis=0)
            ens_flops = sum(m.flops_per_sample() for m in reps)

            # Arm 2: Prior Wall-4 Baseline (No Tensor3 CP)
            d_no = FHSDirector(max_rounds=8, alpha=0.05, enable_neural_residual=False, enable_tensor3_cp=False, seed=seed)
            g_no, _ = d_no.reconstruct(reps, ds.X_probe, ds.X_disc, ds.y_disc, ds.X_cf, ds.y_cf, target_mode="data")

            # Arm 3: Crystal WITH Tensor3 CP-FHS
            d_t3 = FHSDirector(max_rounds=8, alpha=0.05, enable_neural_residual=False, enable_tensor3_cp=True, seed=seed)
            g_t3, _ = d_t3.reconstruct(reps, ds.X_probe, ds.X_disc, ds.y_disc, ds.X_cf, ds.y_cf, target_mode="data")

            # Arm 4: BiDir WITH Tensor3 CP-FHS
            d_bi = FHSDirector(max_rounds=8, alpha=0.05, enable_neural_residual=True, enable_tensor3_cp=True, seed=seed)
            g_bi, _ = d_bi.reconstruct(reps, ds.X_probe, ds.X_disc, ds.y_disc, ds.X_cf, ds.y_cf, target_mode="data")

            # Arm 5: Closed-Loop IterativeFHSLoop WITH Tensor3 CP-FHS (peels 1D & 2D cleanly, then isolates 3D!)
            loop_t3 = IterativeFHSLoop(
                n_outer_rounds=3, n_replicas=4, replica_hidden=64, replica_epochs=180,
                inner_max_rounds=5, noise_primitive="gaussian_l2", alpha=0.05, seed=seed,
            )
            g_lp, _, _ = loop_t3.fit(ds.X_disc, ds.y_disc, ds.X_cf, ds.y_cf, ds.X_probe)

            row = {
                "seed": seed,
                "Ensemble_Disjoint": _score(p_id_ens, p_ood_ens, ds, n_nodes=0, flops=ens_flops),
                "FHS_Crystal_NoTensor3": _score(g_no.predict(ds.X_test_id), g_no.predict(ds.X_test_ood), ds, len(g_no.nodes), g_no.flops_per_sample(), [n.describe() for n in g_no.nodes]),
                "FHS_Crystal_Tensor3CP": _score(g_t3.predict(ds.X_test_id), g_t3.predict(ds.X_test_ood), ds, len(g_t3.nodes), g_t3.flops_per_sample(), [n.describe() for n in g_t3.nodes]),
                "FHS_BiDir_Tensor3CP": _score(g_bi.predict(ds.X_test_id), g_bi.predict(ds.X_test_ood), ds, len(g_bi.nodes), g_bi.flops_per_sample(), [n.describe() for n in g_bi.nodes]),
                "IterativeFHSLoop_Tensor3CP": _score(g_lp.predict(ds.X_test_id), g_lp.predict(ds.X_test_ood), ds, len(g_lp.nodes), g_lp.flops_per_sample(), [n.describe() for n in g_lp.nodes]),
            }
            per_seed.append(row)
            print(
                f"[{rname} s={seed}] ID RMSE: Ens={row['Ensemble_Disjoint']['id_rmse']:.3f} "
                f"NoT3={row['FHS_Crystal_NoTensor3']['id_rmse']:.3f} -> "
                f"T3_C={row['FHS_Crystal_Tensor3CP']['id_rmse']:.3f} "
                f"T3_Bi={row['FHS_BiDir_Tensor3CP']['id_rmse']:.3f} "
                f"T3_Loop={row['IterativeFHSLoop_Tensor3CP']['id_rmse']:.3f} | "
                f"OOD: NoT3={row['FHS_Crystal_NoTensor3']['ood_rmse']:.3f} -> T3_Loop={row['IterativeFHSLoop_Tensor3CP']['ood_rmse']:.3f} | "
                f"nodes(T3_Loop)={row['IterativeFHSLoop_Tensor3CP']['n_nodes']}",
                flush=True,
            )
            if rname != "S1_PureNoise":
                print(f"    T3_C nodes:    {row['FHS_Crystal_Tensor3CP']['nodes']}", flush=True)
                print(f"    T3_Loop nodes: {row['IterativeFHSLoop_Tensor3CP']['nodes']}", flush=True)

        summary: Dict[str, Any] = {}
        for an in ["Ensemble_Disjoint", "FHS_Crystal_NoTensor3", "FHS_Crystal_Tensor3CP", "FHS_BiDir_Tensor3CP", "IterativeFHSLoop_Tensor3CP"]:
            rs = [r[an] for r in per_seed]
            summary[an] = {
                "id_rmse_mean": round(float(np.mean([x["id_rmse"] for x in rs])), 4),
                "ood_rmse_mean": round(float(np.mean([x["ood_rmse"] for x in rs])), 4),
                "id_cat_pct_mean": round(float(np.mean([x["id_cat_pct"] for x in rs])), 2),
                "ood_cat_pct_mean": round(float(np.mean([x["ood_cat_pct"] for x in rs])), 2),
                "n_nodes_mean": round(float(np.mean([x["n_nodes"] for x in rs])), 2),
                "flops_mean": round(float(np.mean([x["flops"] for x in rs])), 1),
            }
        out[rname] = {"summary": summary, "runs": per_seed}

    res_path = ROOT / "benchmarks" / "functional_hypersphere" / "results" / "wall4_tensor3_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps({"wall_seconds": round(time.perf_counter() - t0, 2), **out}, indent=2))
    print(f"\n=== WALL 4 TENSOR3 CP-FHS SUMMARY ({time.perf_counter() - t0:.1f}s) ===")
    for rname in regimes:
        print(f"\n{rname}:")
        for an, sm in out[rname]["summary"].items():
            print(
                f"  {an:28s} | ID={sm['id_rmse_mean']:.4f} OOD={sm['ood_rmse_mean']:.4f} "
                f"OOD_Cat={sm['ood_cat_pct_mean']:5.2f}% Nodes={sm['n_nodes_mean']:.2f} FLOPs={sm['flops_mean']:.0f}"
            )
    return out


if __name__ == "__main__":
    run_wall4_ab()
