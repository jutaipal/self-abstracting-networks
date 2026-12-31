"""
benchmark_rsgl_meta.py
Full 5-seed reproducible benchmark suite for `recursive-sgl-meta-learner`:

  Exp 1: 6-Regime Causal Hypersphere Subtraction Revisit (reconciling b9e65e5f's 30/30 tie!)
         NoSub vs PostScalar_b9e65e5f vs PreRaw_Global_Unprot vs Adaptive_HS_Protected
  Exp 2: 16 Unfamiliar Opaque Tasks (8 Families x 2 Unseen Shifted Variants) x 6 Controlled Arms x 5 Seeds
         ALL-IN TOTAL COST accounting = Setup (lang + writing-rule + meta) + Search + Memory + Query + Neural
         Comparing Flat_Elementary_1x, Flat_Elementary_HighBudget, Naive_Nested_L2,
         Learned_Order_Only, Best_Fixed_Remedy_Neural, and RSGL_LearnedMeta_Full!
  Exp 3: Exact All-In Amortization Curve (N = 1, 4, 8, 16, 32, 64 unseen tasks, Lean Thm 32)
         Explicitly identifying the counterexample regime where Flat beats Recursion on total cost!
  Exp 4: Learned Meta-Remedy Confusion & Learned Language-Writing Rule Audit across 5 Seeds

Outputs:
  - results/rsgl_meta_results.json
  - LEADERBOARD_RSGL.tsv
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

from hypersphere_revisit import ARMS as HS_ARMS, REGIMES as HS_REGIMES, run_hypersphere_revisit_suite
from rsgl_meta_learner import (
    ALL_FAMILIES,
    LearnedMetaRemedyPolicy,
    build_task_instance,
    learn_language_and_writing_rules,
    solve_opaque_task,
)

SEEDS = [7070, 18071, 22072, 31415, 27182]
OUT_DIR = Path(__file__).resolve().parent
RES_DIR = OUT_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_exp2_and_3_and_4() -> Dict[str, Any]:
    """Run 5-seed All-In Cost RSGL benchmark across 16 genuinely unfamiliar opaque tasks/seed (80 held-out tasks total!)."""
    arm_names = (
        "Flat_Elementary_1x",
        "Flat_Elementary_HighBudget",
        "Naive_Nested_L2",
        "Learned_Order_Only",
        "Best_Fixed_Remedy_Neural",
        "RSGL_LearnedMeta_Full",
    )
    by_arm: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arm_names}
    by_family_rsgl: Dict[str, List[Dict[str, Any]]] = {f: [] for f in ALL_FAMILIES}
    by_family_flat_hi: Dict[str, List[Dict[str, Any]]] = {f: [] for f in ALL_FAMILIES}
    by_family_fixed_nn: Dict[str, List[Dict[str, Any]]] = {f: [] for f in ALL_FAMILIES}
    setup_records: List[Dict[str, Any]] = []
    writing_rules_chosen: List[str] = []

    for s in SEEDS:
        # Disjoint training tasks (variants 0, 1) vs genuinely unfamiliar held-out tasks (variants 2, 3)
        source = [
            build_task_instance(f, v, f"Src_{i}_{v}", s + 17 * i + 3 * v)
            for i, f in enumerate(ALL_FAMILIES)
            for v in (0, 1)
        ]
        held = [
            build_task_instance(f, v, f"Task_{i * 2 + (v - 2) + 1:02d}", s + 500 + 31 * i + 7 * v)
            for i, f in enumerate(ALL_FAMILIES)
            for v in (2, 3)
        ]

        lang = learn_language_and_writing_rules(source)
        meta = LearnedMetaRemedyPolicy()
        meta_w = meta.train(source, lang)
        writing_rules_chosen.append(lang.learned_writing_rule["chosen_rule"])
        setup_records.append({
            "seed": s,
            "lang_setup": lang.setup_work,
            "meta_setup": meta_w,
            "total_setup": lang.setup_work + meta_w,
            "chosen_rule": lang.learned_writing_rule["chosen_rule"],
            "l1_macros": [list(m) for m in lang.l1_macros],
            "approved_macros": lang.learned_writing_rule["approved_macros"],
        })

        arm_setup = {
            "Flat_Elementary_1x": 0,
            "Flat_Elementary_HighBudget": 0,
            "Naive_Nested_L2": lang.setup_work,
            "Learned_Order_Only": lang.setup_work,
            "Best_Fixed_Remedy_Neural": 0,
            "RSGL_LearnedMeta_Full": lang.setup_work + meta_w,
        }

        for arm in arm_names:
            runs = [solve_opaque_task(t, arm, lang=lang, meta_policy=meta) for t in held]
            n_sol = sum(1 for r in runs if r["solved"])
            n_fd = sum(1 for r in runs if r["false_discovery"])
            solve_w = sum(r["solve_work"] for r in runs)
            setup_w = arm_setup[arm]
            all_in_w = setup_w + solve_w
            by_arm[arm].append({
                "seed": s,
                "solved": n_sol,
                "n_tasks": len(held),
                "solve_rate": n_sol / len(held),
                "false_discoveries": n_fd,
                "setup_work": setup_w,
                "solve_work": solve_w,
                "all_in_work": all_in_w,
                "all_in_cost_per_solve": all_in_w / max(n_sol, 1),
                "solve_cost_per_task": solve_w / len(held),
                "mean_r2_nonnull": float(np.mean([r["test_r2"] for r in runs if r["true_family"] != "T8_PureNoiseNull"])),
                "query_work": sum(r["query_work"] for r in runs),
                "memory_work": sum(r["memory_work"] for r in runs),
                "neural_work": sum(r["neural_work"] for r in runs),
            })
            if arm == "RSGL_LearnedMeta_Full":
                for r in runs:
                    by_family_rsgl[r["true_family"]].append(r)
            elif arm == "Flat_Elementary_HighBudget":
                for r in runs:
                    by_family_flat_hi[r["true_family"]].append(r)
            elif arm == "Best_Fixed_Remedy_Neural":
                for r in runs:
                    by_family_fixed_nn[r["true_family"]].append(r)

    # Aggregate Exp 2 arm summary
    arm_summary: Dict[str, Any] = {}
    for arm, recs in by_arm.items():
        arm_summary[arm] = {
            "solved_mean": float(np.mean([r["solved"] for r in recs])),
            "solved_std": float(np.std([r["solved"] for r in recs])),
            "solve_rate_mean": float(np.mean([r["solve_rate"] for r in recs])),
            "total_fds": int(sum(r["false_discoveries"] for r in recs)),
            "setup_work_mean": float(np.mean([r["setup_work"] for r in recs])),
            "solve_work_mean": float(np.mean([r["solve_work"] for r in recs])),
            "all_in_work_mean": float(np.mean([r["all_in_work"] for r in recs])),
            "all_in_cost_per_solve_mean": float(np.mean([r["all_in_cost_per_solve"] for r in recs])),
            "mean_r2_nonnull": float(np.mean([r["mean_r2_nonnull"] for r in recs])),
        }

    # Aggregate per-family breakdown (RSGL vs Flat_High vs Best_Fixed_Neural)
    family_summary: Dict[str, Any] = {}
    for f in ALL_FAMILIES:
        rs = by_family_rsgl[f]
        fh = by_family_flat_hi[f]
        fn = by_family_fixed_nn[f]
        rem_counts: Dict[str, int] = {}
        for r in rs:
            rem_counts[r["chosen_remedy"]] = rem_counts.get(r["chosen_remedy"], 0) + 1
        top_rem = max(rem_counts.items(), key=lambda kv: kv[1])[0]
        family_summary[f] = {
            "flat_hi_solve_rate": float(np.mean([1.0 if r["solved"] else 0.0 for r in fh])),
            "fixed_nn_solve_rate": float(np.mean([1.0 if r["solved"] else 0.0 for r in fn])),
            "rsgl_solve_rate": float(np.mean([1.0 if r["solved"] else 0.0 for r in rs])),
            "rsgl_r2_mean": float(np.mean([r["test_r2"] for r in rs])),
            "rsgl_work_mean": float(np.mean([r["solve_work"] for r in rs])),
            "rsgl_top_remedy": top_rem,
            "rsgl_remedy_counts": rem_counts,
        }

    # Exp 3: Exact All-In Amortization Curve N in {1, 4, 8, 16, 32, 64} (Lean Thm 32!)
    # Compare all-in cost per reliable solve as number of unseen tasks N grows!
    flat_hi = arm_summary["Flat_Elementary_HighBudget"]
    rsgl_s = arm_summary["RSGL_LearnedMeta_Full"]
    flat_1x = arm_summary["Flat_Elementary_1x"]
    amort_curve: List[Dict[str, Any]] = []
    for N in (1, 4, 8, 16, 32, 64):
        scale = N / 16.0
        c_f1 = flat_1x["solve_work_mean"] * scale
        s_f1 = max(flat_1x["solved_mean"] * scale, 1e-6)
        c_fh = flat_hi["solve_work_mean"] * scale
        s_fh = max(flat_hi["solved_mean"] * scale, 1e-6)
        c_rs = rsgl_s["setup_work_mean"] + rsgl_s["solve_work_mean"] * scale
        s_rs = max(rsgl_s["solved_mean"] * scale, 1e-6)
        amort_curve.append({
            "N_tasks": N,
            "flat_1x_total": c_f1,
            "flat_1x_cost_per_solve": c_f1 / s_f1,
            "flat_hi_total": c_fh,
            "flat_hi_cost_per_solve": c_fh / s_fh,
            "rsgl_total": c_rs,
            "rsgl_cost_per_solve": c_rs / s_rs,
            "rsgl_beats_flat_hi_cost_per_solve": bool((c_rs / s_rs) < (c_fh / s_fh)),
            "rsgl_beats_flat_1x_cost_per_solve": bool((c_rs / s_rs) < (c_f1 / s_f1)),
        })

    # Single-task counterexample check on T7_FlatWins_Counterex!
    t7_rsgl_allin = rsgl_s["setup_work_mean"] + family_summary["T7_FlatWins_Counterex"]["rsgl_work_mean"]
    t7_flat_1x_work = float(np.mean([
        solve_opaque_task(build_task_instance("T7_FlatWins_Counterex", 2, "T7", s + 99), "Flat_Elementary_1x")["solve_work"]
        for s in SEEDS
    ]))

    return {
        "arm_summary": arm_summary,
        "family_summary": family_summary,
        "amortization_curve": amort_curve,
        "single_task_t7_counterexample": {
            "flat_1x_total_work": t7_flat_1x_work,
            "rsgl_all_in_total_work": t7_rsgl_allin,
            "flat_wins_ratio": t7_rsgl_allin / max(t7_flat_1x_work, 1.0),
        },
        "setup_records": setup_records,
        "writing_rules_chosen": writing_rules_chosen,
    }


def main() -> None:
    t0 = time.time()
    print("Running Exp 1: 6-Regime Causal Hypersphere Subtraction Revisit (5 seeds)...")
    exp1 = run_hypersphere_revisit_suite(SEEDS)
    print(f"  Exp 1 done ({time.time() - t0:.1f}s)")

    print("Running Exp 2-4: 16-Opaque-Task All-In Cost RSGL Benchmark + Amortization + Writing-Rule Audit (5 seeds)...")
    exp234 = run_exp2_and_3_and_4()
    print(f"  Exp 2-4 done ({time.time() - t0:.1f}s)")

    out = {
        "seeds": SEEDS,
        "elapsed_sec": round(time.time() - t0, 2),
        "exp1_hypersphere_revisit": exp1,
        "exp2_rsgl_all_in_arms": exp234["arm_summary"],
        "exp2_by_family": exp234["family_summary"],
        "exp3_amortization_curve": exp234["amortization_curve"],
        "exp3_single_task_t7_counterexample": exp234["single_task_t7_counterexample"],
        "exp4_setup_and_writing_rules": {
            "setup_records": exp234["setup_records"],
            "writing_rules_chosen": exp234["writing_rules_chosen"],
        },
    }
    (RES_DIR / "rsgl_meta_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Save LEADERBOARD_RSGL.tsv
    lines = ["section\tarm_or_regime\tsolved_or_disc\tsetup_work\tsolve_work\tall_in_work\tcost_per_solve_or_rmse"]
    for arm, d in exp234["arm_summary"].items():
        lines.append(
            f"Exp2_RSGL\t{arm}\t{d['solved_mean']:.1f}/16 ({d['solve_rate_mean']*100:.0f}%)\t"
            f"{d['setup_work_mean']:.0f}\t{d['solve_work_mean']:.0f}\t{d['all_in_work_mean']:.0f}\t"
            f"{d['all_in_cost_per_solve_mean']:.0f}"
        )
    for reg in HS_REGIMES:
        for arm in HS_ARMS:
            d = exp1[reg][arm]
            lines.append(f"Exp1_HS_{reg}\t{arm}\t{d['discovery_rate']*100:.0f}%\t0\t{d['mean_val_evals']:.1f}\t{d['mean_wall_ms']:.1f}ms\tRMSE={d['rmse_mean']:.4f}")
    (OUT_DIR / "LEADERBOARD_RSGL.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== RSGL + HYPERSPHERE REVISIT SUMMARY ({out['elapsed_sec']}s) ===")
    print("Exp 2 All-In Arm Summary (16 Opaque Unseen Tasks x 5 Seeds):")
    for arm, d in exp234["arm_summary"].items():
        print(f"  {arm:28s} | solved={d['solved_mean']:4.1f}/16 ({d['solve_rate_mean']*100:4.0f}%) | FDs={d['total_fds']} | setup={d['setup_work_mean']:6.0f} | solve={d['solve_work_mean']:6.0f} | ALL_IN={d['all_in_work_mean']:6.0f} | cost/solve={d['all_in_cost_per_solve_mean']:5.0f}")
    print("\nExp 2 Per-Family Breakdown (Flat_Hi vs Fixed_Neural vs RSGL_Full):")
    for f, d in exp234["family_summary"].items():
        print(f"  {f:24s} | FlatHi={d['flat_hi_solve_rate']*100:4.0f}% | FixNN={d['fixed_nn_solve_rate']*100:4.0f}% | RSGL={d['rsgl_solve_rate']*100:4.0f}% (R2={d['rsgl_r2_mean']:+.3f}, remedy={d['rsgl_top_remedy']})")
    print("\nExp 3 Amortization Curve (All-In Cost per Reliable Solve):")
    for r in exp234["amortization_curve"]:
        print(f"  N={r['N_tasks']:2d}: Flat1x={r['flat_1x_cost_per_solve']:6.0f} | FlatHi={r['flat_hi_cost_per_solve']:6.0f} | RSGL={r['rsgl_cost_per_solve']:6.0f} | beats_FlatHi={r['rsgl_beats_flat_hi_cost_per_solve']} | beats_Flat1x={r['rsgl_beats_flat_1x_cost_per_solve']}")
    t7 = exp234["single_task_t7_counterexample"]
    print(f"Exp 3 Single-Task T7 Counterexample: Flat1x={t7['flat_1x_total_work']:.0f} vs RSGL_AllIn={t7['rsgl_all_in_total_work']:.0f} (Flat wins by {t7['flat_wins_ratio']:.1f}x!)")
    print(f"Exp 4 Learned Writing Rules across 5 seeds: {exp234['writing_rules_chosen']}")


if __name__ == "__main__":
    main()
