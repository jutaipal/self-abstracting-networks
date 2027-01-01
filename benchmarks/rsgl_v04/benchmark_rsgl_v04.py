"""
benchmark_rsgl_v04.py
Master 5-Seed Reproducible Benchmark Runner for RSGL v0.4 (`rsgl-v04-egraph-ift-unified`).

Runs all four experiments across 5 fresh seeds `[7070, 18071, 22072, 31415, 27182]`:
  - Exp 1: General AST Reverse-Mode Autodiff + Implicit Function Theorem (IFT) Loop Adjoint
           (`F1_PreEquilibriumCycle_IFT`, `F2_DiamondBranchMultiPath`, `F3_EquilibriumPureNoiseNull`)
  - Exp 2: Union-Find E-Graph Bidirectional AC Saturation & Min-Cost Extraction
  - Exp 3: Ultra-Weak `0.6x` SNR (`M=8`) Empirical-Bayes Shrinkage vs. Independent OLS
           (`SharedSign_Correlated`, `RandomSign_ZeroMean_CEx`, `R5_PureNull`)
  - Exp 4: Unified End-to-End `RSGLv04Engine` across 6 opaque composite families (`U1..U6`, 30 held-out tasks)

Outputs:
  - `results/rsgl_v04_results.json`
  - `LEADERBOARD_RSGL_V04.tsv`
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from rsgl_v04_autodiff_dag import run_ift_and_diamond_benchmark, verify_general_autodiff_and_ift
from rsgl_v04_egraph import run_egraph_ac_benchmark
from eb_shrinkage_ultra_weak import run_eb_vs_indep_ols_trial
from rsgl_v04_integrated import UNIFIED_FAMILIES, build_unified_task, run_unified_rsgl_v04_engine

SEEDS = [7070, 18071, 22072, 31415, 27182]
RES_DIR = THIS_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_exp1_autodiff_ift() -> Dict[str, Any]:
    fd_chk = verify_general_autodiff_and_ift(7070)
    runs = [run_ift_and_diamond_benchmark(s) for s in SEEDS]
    reg_out: Dict[str, Any] = {}
    for k in ("F1_PreEquilibriumCycle_IFT", "F2_DiamondBranchMultiPath", "F3_EquilibriumPureNoiseNull"):
        reg_out[k] = {
            "r2_mean": float(np.mean([r[k]["test_r2"] for r in runs])),
            "rmse_mean": float(np.mean([r[k]["test_rmse"] for r in runs])),
            "injected_rate": float(np.mean([1.0 if r[k]["injected"] else 0.0 for r in runs])),
            "solve_rate": float(np.mean([
                (1.0 if not r[k]["injected"] else 0.0) if k == "F3_EquilibriumPureNoiseNull"
                else (1.0 if r[k]["test_r2"] >= 0.88 else 0.0)
                for r in runs
            ])),
            "work_mean": float(np.mean([r[k]["work"] for r in runs])),
        }
    return {"finite_diff_verification": fd_chk, "regimes": reg_out}


def run_exp2_egraph_ac() -> Dict[str, Any]:
    return run_egraph_ac_benchmark(7070)


def run_exp3_eb_ultra_weak() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for mode in ("SharedSign_Correlated", "RandomSign_ZeroMean_CEx", "R5_PureNull"):
        out[mode] = {}
        for arm in ("IndepOLS_v03", "EmpiricalBayesShrink_v04"):
            rs = [run_eb_vs_indep_ols_trial(mode, arm, s, M_tasks=8) for s in SEEDS]
            out[mode][arm] = {
                "both_rate": float(np.mean([1.0 if x["both_recovered"] else 0.0 for x in rs])),
                "any_rate": float(np.mean([1.0 if x["any_recovered"] else 0.0 for x in rs])),
                "fwer": float(np.mean([1.0 if x["fwer"] else 0.0 for x in rs])),
                "r2_mean": float(np.mean([x["test_r2"] for x in rs])),
            }
    return out


def run_exp4_unified_engine() -> Dict[str, Any]:
    by_fam: Dict[str, Any] = {}
    tot_solved = 0
    tot_fds = 0
    for f in UNIFIED_FAMILIES:
        rs = [run_unified_rsgl_v04_engine(build_unified_task(f, s)) for s in SEEDS]
        tot_solved += sum(1 for r in rs if r["solved"])
        tot_fds += sum(1 for r in rs if r["false_discovery"])
        by_fam[f] = {
            "solve_rate": float(np.mean([1.0 if r["solved"] else 0.0 for r in rs])),
            "false_discoveries": int(sum(1 for r in rs if r["false_discovery"])),
            "r2_mean": float(np.mean([r["test_r2"] for r in rs])),
            "work_mean": float(np.mean([r["total_work"] for r in rs])),
            "modules_chosen": [r["chosen_module"] for r in rs],
        }
    return {
        "total_tasks": len(UNIFIED_FAMILIES) * len(SEEDS),
        "total_solved": tot_solved,
        "overall_solve_pct": round(100.0 * tot_solved / (len(UNIFIED_FAMILIES) * len(SEEDS)), 2),
        "total_false_discoveries": tot_fds,
        "by_family": by_fam,
    }


def write_leaderboard(data: Dict[str, Any]) -> Path:
    lines = ["# RSGL v0.4 Benchmark Leaderboard (5 Fresh Seeds: 7070, 18071, 22072, 31415, 27182)"]

    e1 = data["exp1_autodiff_ift"]
    lines.append(f"\n## Exp 1: General AST Autodiff + IFT Loop Adjoint (IFT err={e1['finite_diff_verification']['ift_vjp_max_err']:.2e}, Diamond err={e1['finite_diff_verification']['diamond_vjp_max_err']:.2e})")
    lines.append("Regime\tR2_Mean\tRMSE_Mean\tInjected\tSolve_Rate\tWork_Mean")
    for k, d in e1["regimes"].items():
        lines.append(f"{k}\t{d['r2_mean']:+.4f}\t{d['rmse_mean']:.4f}\t{100*d['injected_rate']:.0f}%\t{100*d['solve_rate']:.0f}%\t{d['work_mean']:.0f}")

    e2 = data["exp2_egraph_ac"]
    lines.append("\n## Exp 2: Union-Find E-Graph Bidirectional AC Saturation")
    lines.append(
        f"OrigCost={e2['bloated_orig_cost']}\tOptCost={e2['extracted_opt_cost']}\t"
        f"Speedup={e2['cost_reduction_ratio']}x\tSemErr={e2['semantic_err']:.2e}\t"
        f"AC_Comm={e2['ac_commutativity_and_algebra_merged']}\tAC_Assoc={e2['ac_associativity_and_comm_merged']}\t"
        f"Pool_Dedup={e2['ac_pool_dedup_pct']}% ({e2['ac_pool_raw']}->{e2['ac_pool_unique_eclasses']})"
    )

    lines.append("\n## Exp 3: Ultra-Weak 0.6x SNR (M=8) — Empirical-Bayes Shrinkage vs. Independent OLS")
    lines.append("Mode\tArm\tBoth_Rec\tAny_Rec\tFWER\tR2_Mean")
    for mode, md in data["exp3_eb_ultra_weak"].items():
        for arm, d in md.items():
            lines.append(f"{mode}\t{arm}\t{100*d['both_rate']:.0f}%\t{100*d['any_rate']:.0f}%\t{100*d['fwer']:.0f}%\t{d['r2_mean']:+.4f}")

    e4 = data["exp4_unified_engine"]
    lines.append(f"\n## Exp 4: Unified End-to-End RSGLv04Engine ({e4['total_solved']}/{e4['total_tasks']} = {e4['overall_solve_pct']}%, FDs={e4['total_false_discoveries']})")
    lines.append("Family\tSolve_Rate\tFDs\tR2_Mean\tWork_Mean\tModule_Seed0")
    for f, d in e4["by_family"].items():
        lines.append(f"{f}\t{100*d['solve_rate']:.0f}%\t{d['false_discoveries']}\t{d['r2_mean']:+.4f}\t{d['work_mean']:.0f}\t{d['modules_chosen'][0]}")

    p = THIS_DIR / "LEADERBOARD_RSGL_V04.tsv"
    p.write_text("\n".join(lines) + "\n")
    return p


def main() -> None:
    t0 = time.perf_counter()
    data = {
        "seeds": SEEDS,
        "exp1_autodiff_ift": run_exp1_autodiff_ift(),
        "exp2_egraph_ac": run_exp2_egraph_ac(),
        "exp3_eb_ultra_weak": run_exp3_eb_ultra_weak(),
        "exp4_unified_engine": run_exp4_unified_engine(),
    }
    data["wall_seconds"] = round(time.perf_counter() - t0, 2)
    jp = RES_DIR / "rsgl_v04_results.json"
    jp.write_text(json.dumps(data, indent=2))
    tp = write_leaderboard(data)
    print(f"RSGL v0.4 benchmark finished in {data['wall_seconds']:.2f}s -> {jp} & {tp}")


if __name__ == "__main__":
    main()
