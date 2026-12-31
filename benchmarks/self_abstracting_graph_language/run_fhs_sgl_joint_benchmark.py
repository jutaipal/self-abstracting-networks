"""Joint Cross-Thread Benchmark: FHS x Self-Abstracting Graph Language (SGL).

Integrates our `san.fhs` engine (`functional-hypersphere-subtraction`) with the sibling
`self-abstracting-graph-language` (`b9e65e5`) to attack THREE walls in escalating order:

  Stage 1 (Easy — SGL Wall 2): Reversible Language Fallback for Alien Domains (`U6`).
  Stage 2 (Medium — SGL Wall 1): Cross-Replica FHS Hessian Pioneer (`fhs_hessian_cross_covariance`)
                                 breaking the zero-marginal multiplicative dark valley (`U3`)
                                 with 0% false discoveries on `U5` pure-noise null.
  Stage 3 (Medium-Hard — Shared): Adaptive Random-Noise Primitives (`san.fhs.noise_primitives`)
                                  inside SGL on non-Gaussian noisy graph tasks:
                                    - `U1_Impulsive_Outliers` (4-hop Go reach + 5% +/-12-sigma spikes)
                                    - `U2_Heteroscedastic_10x` (biharmonic PDE + 10x sigma(x)^2)
                                    - `U5_Outlier_Null` (pure-noise null + 5% +/-12-sigma spikes)

Compares 3 strictly matched arms across 3 independent seeds (using the exact curriculum from `b9e65e5`):
  1. `SGL_Baseline_b9e65e5`        (exact original solver)
  2. `SGL_Fallback_Hessian`        (+ Stage 1 Fallback + Stage 2 FHS Hessian Pioneer)
  3. `SGL_FHS_Full_Adaptive`       (+ Stage 1 + Stage 2 + Stage 3 Adaptive Noise Primitives)
"""
from __future__ import annotations

import copy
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

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from gpu_executor import resolve_device
from hasa_lang_learner import HASAGraphProgramSolver
from run_language_benchmark import train_curriculum_for_seed
from tasks import GraphTaskBundle, UNSEEN_TRANSFER_TASKS, build_graph_task


def _make_noisy_variant(base: GraphTaskBundle, variant_name: str, seed: int) -> GraphTaskBundle:
    """Inject realistic non-Gaussian ZERO-MEAN random noise strictly on train/screen/confirm splits,
    while keeping `y_te` clean (with original base noise) so test RMSE measures true signal recovery!"""
    tb = copy.deepcopy(base)
    tb.name = variant_name
    rng = np.random.default_rng(7700 + seed + abs(hash(variant_name)) % 997)

    if variant_name in ("U1_Impulsive_Outliers", "U5_Outlier_Null"):
        for attr in ("y_tr", "y_sc", "y_cf"):
            y = getattr(tb, attr).copy()
            flat = y.reshape(-1)
            n_sp = max(1, int(round(0.05 * len(flat))))
            idx = rng.choice(len(flat), size=n_sp, replace=False)
            spike_amp = 12.0 * max(tb.noise_sd, 0.5)
            flat[idx] += rng.choice((-1.0, 1.0), size=n_sp) * spike_amp
            setattr(tb, attr, flat.reshape(y.shape).astype(np.float32))
        return tb

    if variant_name == "U2_Heteroscedastic_10x":
        for x_attr, y_attr in (("X_tr", "y_tr"), ("X_sc", "y_sc"), ("X_cf", "y_cf")):
            X = getattr(tb, x_attr)  # (N_g, C, V)
            y = getattr(tb, y_attr).copy()  # (N_g, V)
            # 10x input-dependent heteroscedastic zero-mean noise driven by channel 2 (x2^2)
            sig = 0.15 + 2.2 * (X[:, 2, :] ** 2)
            y_noisy = y + rng.normal(size=y.shape) * sig
            setattr(tb, y_attr, y_noisy.astype(np.float32))
        return tb

    raise ValueError(f"Unknown variant: {variant_name}")


def main() -> None:
    torch.set_num_threads(1)
    device = resolve_device()
    seeds = [0, 1, 2]
    t_all = time.perf_counter()

    all_task_names = list(UNSEEN_TRANSFER_TASKS) + [
        "U1_Impulsive_Outliers",
        "U2_Heteroscedastic_10x",
        "U5_Outlier_Null",
    ]
    arm_specs = [
        ("SGL_Baseline_b9e65e5", dict(enable_reversible_fallback=False, enable_fhs_hessian_pioneer=False, enable_adaptive_noise=False)),
        ("SGL_Fallback_Hessian", dict(enable_reversible_fallback=True, enable_fhs_hessian_pioneer=True, enable_adaptive_noise=False)),
        ("SGL_FHS_Full_Adaptive", dict(enable_reversible_fallback=True, enable_fhs_hessian_pioneer=True, enable_adaptive_noise=True)),
    ]

    records: List[Dict[str, Any]] = []
    for seed in seeds:
        print(f"=== Seed {seed}: training 2-stage SGL curriculum (T1-T6) ===", flush=True)
        lib_learned, policy_full, _, _ = train_curriculum_for_seed(seed, device, enable_hypersphere=True)
        print(f"  Promoted primitives ({len(lib_learned.primitives)}): {sorted(lib_learned.primitives.keys())}", flush=True)

        # Build the 6 original unseen tasks + 3 noisy-character variants
        bundles: Dict[str, GraphTaskBundle] = {}
        for idx, tname in enumerate(UNSEEN_TRANSFER_TASKS):
            bundles[tname] = build_graph_task(tname, seed=100 * seed + 50 + idx)
        bundles["U1_Impulsive_Outliers"] = _make_noisy_variant(bundles["U1_unseen_4hop_go_reach"], "U1_Impulsive_Outliers", seed)
        bundles["U2_Heteroscedastic_10x"] = _make_noisy_variant(bundles["U2_unseen_damped_biharmonic"], "U2_Heteroscedastic_10x", seed)
        bundles["U5_Outlier_Null"] = _make_noisy_variant(bundles["U5_pure_noise_null"], "U5_Outlier_Null", seed)

        for tname in all_task_names:
            tb = bundles[tname]
            row: Dict[str, Any] = {"seed": seed, "task": tname, "arms": {}}
            for arm_name, flags in arm_specs:
                solver = HASAGraphProgramSolver(
                    device=device,
                    candidates_per_round=256,
                    max_rounds=4,
                    enable_hypersphere=True,
                    seed=seed,
                    **flags,
                )
                sr = solver.solve(tb, lib_learned, policy_full, seed_offset=200 + abs(hash(tname)) % 500)
                row["arms"][arm_name] = {
                    "test_rmse": round(sr.test_rmse, 4),
                    "test_r2": round(sr.test_r2, 4),
                    "test_cat_pct": round(100.0 * sr.test_cat_rate, 2),
                    "n_terms": len(sr.best_model.terms),
                    "max_level": sr.max_primitive_level_used,
                    "evals": sr.n_gpu_candidates_evaluated,
                    "wall_s": round(sr.wall_seconds, 2),
                    "meta": dict(solver.last_solve_meta),
                    "terms": [t.to_expr() for t in sr.best_model.terms],
                }
            records.append(row)
            b0 = row["arms"]["SGL_Baseline_b9e65e5"]
            b1 = row["arms"]["SGL_Fallback_Hessian"]
            b2 = row["arms"]["SGL_FHS_Full_Adaptive"]
            print(
                f"  [{tname:<28}] RMSE: Base={b0['test_rmse']:.3f} FH={b1['test_rmse']:.3f} Full={b2['test_rmse']:.3f} "
                f"| terms(Full)={b2['n_terms']} diag={b2['meta']['diagnosed_noise_primitive']} "
                f"fb={b2['meta']['fallback_triggered']} hess={b2['meta']['hessian_pairs_proposed']}",
                flush=True,
            )

    # Aggregate summary
    summary: Dict[str, Any] = {}
    for tname in all_task_names:
        rows = [r for r in records if r["task"] == tname]
        summary[tname] = {}
        for arm_name, _ in arm_specs:
            ar = [r["arms"][arm_name] for r in rows]
            summary[tname][arm_name] = {
                "rmse_mean": round(float(np.mean([x["test_rmse"] for x in ar])), 4),
                "r2_mean": round(float(np.mean([x["test_r2"] for x in ar])), 4),
                "cat_pct_mean": round(float(np.mean([x["test_cat_pct"] for x in ar])), 2),
                "n_terms_mean": round(float(np.mean([x["n_terms"] for x in ar])), 2),
                "evals_mean": round(float(np.mean([x["evals"] for x in ar])), 1),
            }

    out_path = THIS_DIR / "results" / "fhs_sgl_joint_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"wall_total_s": round(time.perf_counter() - t_all, 1), "summary": summary, "runs": records},
            f,
            indent=2,
        )

    print(f"\n=== FHS x SGL JOINT BENCHMARK SUMMARY ({time.perf_counter() - t_all:.1f}s) ===", flush=True)
    print(f"{'Task':<30} | {'Base RMSE':>9} | {'FH RMSE':>8} | {'Full RMSE':>9} | {'Full R2':>7} | {'Cat% (B->F)':>12} | {'Terms(F)':>8}", flush=True)
    print("-" * 102, flush=True)
    for tname in all_task_names:
        s0 = summary[tname]["SGL_Baseline_b9e65e5"]
        s1 = summary[tname]["SGL_Fallback_Hessian"]
        s2 = summary[tname]["SGL_FHS_Full_Adaptive"]
        print(
            f"{tname:<30} | {s0['rmse_mean']:9.4f} | {s1['rmse_mean']:8.4f} | {s2['rmse_mean']:9.4f} | "
            f"{s2['r2_mean']:7.3f} | {s0['cat_pct_mean']:4.1f}%->{s2['cat_pct_mean']:4.1f}% | {s2['n_terms_mean']:8.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
