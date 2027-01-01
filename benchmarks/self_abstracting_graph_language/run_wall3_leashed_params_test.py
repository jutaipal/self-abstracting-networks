"""SGL Wall 3 Targeted A/B Falsification Experiment (`U7_unseen_bootstrap_percolation` & Nulls).

Tests whether GPU-parallel inner-leash continuous threshold optimization (`enable_leashed_params=True`,
with explicit continuous-parameter MDL tax and FWER-adjusted Graph Hypersphere Subtraction) solves
shifted-threshold 2-hop bootstrap percolation (`U7`: `P2_REACH2[1.50](x0, x2)`) while preserving
zero regression on `U1/U3/U6` and 0% false discoveries on `U5_pure_noise_null` and `U5_Outlier_Null`.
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

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from gpu_executor import resolve_device
from hasa_lang_learner import HASAGraphProgramSolver
from run_fhs_sgl_joint_benchmark import _make_noisy_variant
from run_language_benchmark import train_curriculum_for_seed
from tasks import build_graph_task


def main() -> None:
    torch.set_num_threads(1)
    dev = resolve_device()
    seeds = [0, 1, 2]
    t0 = time.perf_counter()

    task_names = [
        "U7_unseen_bootstrap_percolation",
        "U1_unseen_4hop_go_reach",
        "U3_unseen_masked_wave_cross",
        "U6_unseen_alien_max_spread",
        "U5_pure_noise_null",
        "U5_Outlier_Null",
    ]
    arm_specs = [
        ("SGL_FixedThreshold", dict(enable_reversible_fallback=True, enable_fhs_hessian_pioneer=True, enable_adaptive_noise=True, enable_leashed_params=False)),
        ("SGL_LeashedParams", dict(enable_reversible_fallback=True, enable_fhs_hessian_pioneer=True, enable_adaptive_noise=True, enable_leashed_params=True)),
    ]

    records: List[Dict[str, Any]] = []
    for seed in seeds:
        lib, pol, _, _ = train_curriculum_for_seed(seed, dev, enable_hypersphere=True)
        bundles = {
            "U7_unseen_bootstrap_percolation": build_graph_task("U7_unseen_bootstrap_percolation", seed=100 * seed + 70),
            "U1_unseen_4hop_go_reach": build_graph_task("U1_unseen_4hop_go_reach", seed=100 * seed + 50),
            "U3_unseen_masked_wave_cross": build_graph_task("U3_unseen_masked_wave_cross", seed=100 * seed + 52),
            "U6_unseen_alien_max_spread": build_graph_task("U6_unseen_alien_max_spread", seed=100 * seed + 55),
            "U5_pure_noise_null": build_graph_task("U5_pure_noise_null", seed=100 * seed + 54),
        }
        bundles["U5_Outlier_Null"] = _make_noisy_variant(bundles["U5_pure_noise_null"], "U5_Outlier_Null", seed)

        seed_out: Dict[str, Any] = {"seed": seed, "tasks": {}}
        for idx_t, tname in enumerate(task_names):
            tb = bundles[tname]
            t_res: Dict[str, Any] = {}
            for aname, flags in arm_specs:
                solver = HASAGraphProgramSolver(
                    device=dev, candidates_per_round=256, max_rounds=4,
                    enable_hypersphere=True, seed=seed + 1000, **flags,
                )
                sr = solver.solve(tb, lib, pol, seed_offset=idx_t * 13)
                t_res[aname] = {
                    **sr.to_summary_dict(),
                    **solver.last_solve_meta,
                }
            seed_out["tasks"][tname] = t_res
            rf, rl = t_res["SGL_FixedThreshold"], t_res["SGL_LeashedParams"]
            print(
                f"[s={seed} {tname:32s}] RMSE: Fixed={rf['test_rmse']:.3f} -> Leashed={rl['test_rmse']:.3f} "
                f"| R2(L)={rl['test_r2']:.3f} Cat%: {rf['test_cat_pct']:.1f}%->{rl['test_cat_pct']:.1f}% "
                f"| terms(L)={rl['n_terms']} leashed_prop={rl['leashed_params_proposed']} expr={rl['terms_expr']}",
                flush=True,
            )
        records.append(seed_out)

    summary: Dict[str, Any] = {}
    print(f"\n=== SGL WALL 3 (LEASHED PARAMS) SUMMARY ({time.perf_counter() - t0:.1f}s) ===")
    print(f"{'Task':32s} | {'Fixed RMSE':>10s} | {'Leash RMSE':>10s} | {'Leash R2':>8s} | {'Cat% (F->L)':>12s} | {'Terms(L)':>8s}")
    print("-" * 96)
    for tname in task_names:
        summary[tname] = {}
        for aname, _ in arm_specs:
            rows = [r["tasks"][tname][aname] for r in records]
            summary[tname][aname] = {
                "test_rmse_mean": round(float(np.mean([x["test_rmse"] for x in rows])), 4),
                "test_r2_mean": round(float(np.mean([x["test_r2"] for x in rows])), 4),
                "test_cat_pct_mean": round(float(np.mean([x["test_cat_pct"] for x in rows])), 2),
                "n_terms_mean": round(float(np.mean([x["n_terms"] for x in rows])), 2),
                "leashed_proposed_mean": round(float(np.mean([x["leashed_params_proposed"] for x in rows])), 2),
            }
        sf, sl = summary[tname]["SGL_FixedThreshold"], summary[tname]["SGL_LeashedParams"]
        print(
            f"{tname:32s} | {sf['test_rmse_mean']:10.4f} | {sl['test_rmse_mean']:10.4f} | "
            f"{sl['test_r2_mean']:8.3f} | {sf['test_cat_pct_mean']:4.1f}%->{sl['test_cat_pct_mean']:4.1f}% | {sl['n_terms_mean']:8.2f}"
        )

    out_path = THIS_DIR / "results" / "wall3_leashed_params_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"wall_seconds": round(time.perf_counter() - t0, 2), "summary": summary, "runs": records}, indent=2))


if __name__ == "__main__":
    main()
