"""
benchmark_rsgl_v03.py
Master 5-Seed Reproducible Benchmark Runner for RSGL v0.3 (`rsgl-v03-adjoints-rewrites-discovery`).

Systematically evaluates all five frontier pillars (`M1..M5`) across 5 fresh seeds
`[7070, 18071, 22072, 31415, 27182]`:
  - Exp 1 (M2): Typed Rewrite Compiler — Newman critical-pair confluence certification,
                catching non-confluent rules, guarded regularity precondition verification,
                and depth-3 / depth-4 AST candidate deduplication savings.
  - Exp 2 (M5): Deep 5-Stage Interleaved Nonlinear Pipeline (`D1..D4` x 4 Arms x 5 Seeds = 80 trials) —
                exact reverse-mode AST VJP verification (< 1e-10 vs finite diff), early S1 cycle,
                mid S3 pocket, simultaneous dual-site S1+S3 via LM Gauss-Newton, and pure-noise null.
  - Exp 3 (M3): Active Counterfactual O(log V) Binary Group Testing (`4 Regimes x 3 Arms x 5 Seeds = 60 trials`) —
                unknown indexed XOR (`I5a`), randomly permuted shifted-V structural hub/leaf XOR (`I5b`),
                pure-noise null (`I4`), and honest read-only regular-graph counterexample (`I5c`).
  - Exp 4 (M1): Primitive Distillation (hidden `curl_cycle` + hidden `deg_scale` + null + zero-shot transfer)
                AND Autonomous 2-Register Boolean Parity Automaton Synthesis (unbiased shuffled MDL tiers).
  - Exp 5 (M4): Weak Complementary Pair (`R4`) & Heavy Null (`R5`) Stability Selection vs.
                Multi-Task Hierarchical Pooling (`M in {1, 2, 4, 8}`) + ultra-weak `0.6x` SNR phase boundary.

Outputs:
  - `results/rsgl_v03_results.json`
  - `LEADERBOARD_RSGL_V03.tsv`
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from rsgl_v03_rewrite import (
    benchmark_rewrite_search_deduplication,
    check_local_confluence_critical_pairs,
    verify_semantic_soundness_and_regularity_guard,
)
from rsgl_v03_adjoint import (
    DEEP5_ARMS,
    DEEP5_REGIMES,
    run_deep5_trial,
    verify_vjp_against_finite_diff,
)
from delocalized_group_testing import (
    GROUP_TEST_ARMS,
    GROUP_TEST_REGIMES,
    run_group_test_trial,
)
from primitive_distillation import (
    run_primitive_distillation_experiment,
    synthesize_2reg_automaton_experiment,
)
from weak_pair_pooling import (
    run_multitask_hierarchical_pool,
    run_stability_single_task,
)

SEEDS = [7070, 18071, 22072, 31415, 27182]
RES_DIR = THIS_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_exp1_rewrite_compiler() -> Dict[str, Any]:
    return {
        "confluence_production": check_local_confluence_critical_pairs(include_unsafe_nonconfluent=False),
        "confluence_unsafe_control": check_local_confluence_critical_pairs(include_unsafe_nonconfluent=True),
        "semantic_and_regularity_guard": verify_semantic_soundness_and_regularity_guard(7070),
        "dedup_depth3": benchmark_rewrite_search_deduplication(3),
        "dedup_depth4": benchmark_rewrite_search_deduplication(4),
    }


def run_exp2_deep5_adjoints() -> Dict[str, Any]:
    vjp_err = verify_vjp_against_finite_diff(7070)
    reg_out: Dict[str, Any] = {}
    for reg in DEEP5_REGIMES:
        reg_out[reg] = {}
        for arm in DEEP5_ARMS:
            ts = [run_deep5_trial(reg, arm, s) for s in SEEDS]
            reg_out[reg][arm] = {
                "r2_mean": float(np.mean([t["test_r2"] for t in ts])),
                "r2_std": float(np.std([t["test_r2"] for t in ts])),
                "rmse_mean": float(np.mean([t["test_rmse"] for t in ts])),
                "solve_rate": float(np.mean([1.0 if t["solved"] else 0.0 for t in ts])),
                "false_injection_rate": float(np.mean([1.0 if t["false_injection"] else 0.0 for t in ts])),
                "work_mean": float(np.mean([t["total_work"] for t in ts])),
                "sites_per_seed": [t["sites"] for t in ts],
            }
    return {"vjp_finite_diff_max_err": vjp_err, "regimes": reg_out}


def run_exp3_delocalized_group_testing() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for reg in GROUP_TEST_REGIMES:
        out[reg] = {}
        for arm in GROUP_TEST_ARMS:
            ts = [run_group_test_trial(reg, arm, s) for s in SEEDS]
            out[reg][arm] = {
                "r2_mean": float(np.mean([t["test_r2"] for t in ts])),
                "rmse_mean": float(np.mean([t["test_rmse"] for t in ts])),
                "solve_rate": float(np.mean([1.0 if t["solved"] else 0.0 for t in ts])),
                "false_injection_rate": float(np.mean([1.0 if t["false_injection"] else 0.0 for t in ts])),
                "queries_mean": float(np.mean([t["n_queries"] for t in ts])),
                "work_mean": float(np.mean([t["total_work"] for t in ts])),
                "rules_per_seed": [t["rule"] for t in ts],
            }
    return out


def run_exp4_primitive_and_automaton_discovery() -> Dict[str, Any]:
    dist_runs = [run_primitive_distillation_experiment(s) for s in SEEDS]
    dist_summary: Dict[str, Any] = {}
    for k in ("hidden_curl", "hidden_deg_scale", "pure_noise_null"):
        dist_summary[k] = {
            "distilled_rate": float(np.mean([1.0 if r[k]["distilled"] else 0.0 for r in dist_runs])),
            "exact_law_rate": float(np.mean([1.0 if r[k]["exact_law_match"] else 0.0 for r in dist_runs])),
            "hodge_curl_free_rate": float(np.mean([1.0 if r[k]["hodge_curl_free"] else 0.0 for r in dist_runs])),
            "zero_shot_transfer_r2_mean": float(np.mean([r[k]["zero_shot_transfer_r2"] for r in dist_runs])),
            "setup_work_mean": float(np.mean([r[k]["setup_work"] for r in dist_runs])),
        }

    auto_runs = [synthesize_2reg_automaton_experiment(s) for s in SEEDS]
    auto_summary = {
        "discovered_rate": float(np.mean([1.0 if r["discovered"] else 0.0 for r in auto_runs])),
        "exact_bfs_frontier_rate": float(np.mean([1.0 if r.get("exact_bfs_frontier_rule") else 0.0 for r in auto_runs])),
        "cands_tested_mean": float(np.mean([r["cands_tested"] for r in auto_runs])),
        "search_work_mean": float(np.mean([r["search_work"] for r in auto_runs])),
        "test_acc_large_V_mean": float(np.mean([r["test_acc_large_V"] for r in auto_runs])),
        "all_test_converged_rate": float(np.mean([1.0 if r["all_test_converged"] else 0.0 for r in auto_runs])),
    }
    return {"primitive_distillation": dist_summary, "automaton_synthesis": auto_summary}


def run_exp5_weak_pair_pooling() -> Dict[str, Any]:
    out: Dict[str, Any] = {"snr_1_0": {}, "snr_0_6_ultra_weak": {}}
    for reg in ("R4_WeakComplementaryPair", "R5_HeavyNullCompute"):
        out["snr_1_0"][reg] = {}
        rs = [run_stability_single_task(reg, s) for s in SEEDS]
        out["snr_1_0"][reg]["Stability_M1"] = {
            "both_rate": float(np.mean([1.0 if x["both_recovered"] else 0.0 for x in rs])),
            "any_rate": float(np.mean([1.0 if x["any_recovered"] else 0.0 for x in rs])),
            "fwer": float(np.mean([1.0 if x["fwer"] else 0.0 for x in rs])),
            "r2_mean": float(np.mean([x["test_r2"] for x in rs])),
        }
        for M in (1, 2, 4, 8):
            rm = [run_multitask_hierarchical_pool(reg, s, M) for s in SEEDS]
            out["snr_1_0"][reg][f"MultiTask_M{M}"] = {
                "both_rate": float(np.mean([1.0 if x["both_recovered"] else 0.0 for x in rm])),
                "any_rate": float(np.mean([1.0 if x["any_recovered"] else 0.0 for x in rm])),
                "fwer": float(np.mean([1.0 if x["fwer"] else 0.0 for x in rm])),
                "r2_mean": float(np.mean([x["test_r2"] for x in rm])),
            }
    for M in (1, 2, 4, 8):
        rm = [run_multitask_hierarchical_pool("R4_WeakComplementaryPair", s, M, snr_scale=0.6) for s in SEEDS]
        out["snr_0_6_ultra_weak"][f"MultiTask_M{M}"] = {
            "both_rate": float(np.mean([1.0 if x["both_recovered"] else 0.0 for x in rm])),
            "any_rate": float(np.mean([1.0 if x["any_recovered"] else 0.0 for x in rm])),
            "r2_mean": float(np.mean([x["test_r2"] for x in rm])),
        }
    return out


def write_leaderboard(data: Dict[str, Any]) -> Path:
    lines = ["# RSGL v0.3 Benchmark Leaderboard (5 Fresh Seeds: 7070, 18071, 22072, 31415, 27182)"]

    e1 = data["exp1_rewrite_compiler"]
    lines.append("\n## Exp 1 (M2): Rewrite Compiler Confluence, Guard & Dedup")
    lines.append(
        f"Prod_Newman_Confluent={e1['confluence_production']['newman_confluent_certified']}\t"
        f"Unsafe_Caught={not e1['confluence_unsafe_control']['newman_confluent_certified']}\t"
        f"RegGuard_Necessary={e1['semantic_and_regularity_guard']['regularity_guard_necessary']}\t"
        f"Dedup_d3={e1['dedup_depth3']['dedup_savings_pct']}%\t"
        f"Dedup_d4={e1['dedup_depth4']['dedup_savings_pct']}%"
    )

    lines.append("\n## Exp 2 (M5): Deep 5-Stage Nonlinear Adjoint & Simultaneous Multi-Site Injection")
    lines.append("Regime\tArm\tR2_Mean\tRMSE_Mean\tSolve_Rate\tFalse_Inj\tWork_Mean")
    for reg in DEEP5_REGIMES:
        for arm in DEEP5_ARMS:
            d = data["exp2_deep5_adjoints"]["regimes"][reg][arm]
            lines.append(f"{reg}\t{arm}\t{d['r2_mean']:+.4f}\t{d['rmse_mean']:.4f}\t{100*d['solve_rate']:.0f}%\t{100*d['false_injection_rate']:.0f}%\t{d['work_mean']:.0f}")

    lines.append("\n## Exp 3 (M3): Active Counterfactual O(log V) Binary Group Testing")
    lines.append("Regime\tArm\tR2_Mean\tSolve_Rate\tQueries_Mean\tWork_Mean")
    for reg in GROUP_TEST_REGIMES:
        for arm in GROUP_TEST_ARMS:
            d = data["exp3_delocalized_group_testing"][reg][arm]
            lines.append(f"{reg}\t{arm}\t{d['r2_mean']:+.4f}\t{100*d['solve_rate']:.0f}%\t{d['queries_mean']:.1f}\t{d['work_mean']:.0f}")

    lines.append("\n## Exp 4 (M1): Primitive Distillation & 2-Register Automaton Synthesis")
    for k, d in data["exp4_primitive_and_automaton_discovery"]["primitive_distillation"].items():
        lines.append(f"Distill_{k}\tDistilled={100*d['distilled_rate']:.0f}%\tExactLaw={100*d['exact_law_rate']:.0f}%\tHodgeZero={100*d['hodge_curl_free_rate']:.0f}%\tTransferR2={d['zero_shot_transfer_r2_mean']:+.4f}\tWork={d['setup_work_mean']:.0f}")
    a = data["exp4_primitive_and_automaton_discovery"]["automaton_synthesis"]
    lines.append(f"Automaton_T2_Parity\tDisc={100*a['discovered_rate']:.0f}%\tExactBFS={100*a['exact_bfs_frontier_rate']:.0f}%\tCands={a['cands_tested_mean']:.1f}\tWork={a['search_work_mean']:.0f}\tLargeV_Acc={100*a['test_acc_large_V_mean']:.1f}%")

    lines.append("\n## Exp 5 (M4): Weak Complementary Pair (R4) & Pure Null (R5) Multi-Task Pooling")
    lines.append("Regime\tMethod\tBoth_Rec\tAny_Rec\tFWER\tR2_Mean")
    for reg in ("R4_WeakComplementaryPair", "R5_HeavyNullCompute"):
        for meth, d in data["exp5_weak_pair_pooling"]["snr_1_0"][reg].items():
            lines.append(f"{reg}\t{meth}\t{100*d['both_rate']:.0f}%\t{100*d['any_rate']:.0f}%\t{100*d['fwer']:.0f}%\t{d['r2_mean']:+.4f}")

    p = THIS_DIR / "LEADERBOARD_RSGL_V03.tsv"
    p.write_text("\n".join(lines) + "\n")
    return p


def main() -> None:
    t0 = time.perf_counter()
    e1 = run_exp1_rewrite_compiler()
    e2 = run_exp2_deep5_adjoints()
    e3 = run_exp3_delocalized_group_testing()
    e4 = run_exp4_primitive_and_automaton_discovery()
    e5 = run_exp5_weak_pair_pooling()
    wall_s = time.perf_counter() - t0

    data = {
        "seeds": SEEDS,
        "wall_seconds": round(wall_s, 2),
        "exp1_rewrite_compiler": e1,
        "exp2_deep5_adjoints": e2,
        "exp3_delocalized_group_testing": e3,
        "exp4_primitive_and_automaton_discovery": e4,
        "exp5_weak_pair_pooling": e5,
    }
    jp = RES_DIR / "rsgl_v03_results.json"
    jp.write_text(json.dumps(data, indent=2))
    tp = write_leaderboard(data)
    print(f"RSGL v0.3 benchmark finished in {wall_s:.2f}s -> {jp} & {tp}")


if __name__ == "__main__":
    main()
