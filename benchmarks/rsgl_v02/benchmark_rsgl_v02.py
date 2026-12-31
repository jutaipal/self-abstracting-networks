"""
benchmark_rsgl_v02.py
Master 5-Seed Reproducible Benchmark Runner for RSGL v0.2 (`rsgl-v02-witness-injection`).

Runs all four controlled experiments across 5 fresh seeds `[7070, 18071, 22072, 31415, 27182]`:
  - Exp 1: RSGL v0.2 Typed IR Verification (static type-error rejection, exact discrete Hodge
           identity `curl_cycle(grad_edge(v)) == 0`, fixed-point & period-2 oscillation certs)
  - Exp 2: Interior Graph Feature Injection & Adaptation (`5 Regimes x 5 Arms x 5 Seeds = 125 trials`):
           proves pre-collapse AST-deconvolved witness-localized adaptable injection vs. post-collapse
           output residuals, destructive hard edits, blind all-site search, pure-noise rollback, AND
           the honest `I5_DelocalizedGlobalParity_CEx` counterexample (`STRONG_MODEL_MARKER [M3]`)!
  - Exp 3: RSGL v0.1 vs. RSGL v0.2 OOF Writing-Rule & Calibrated Meta-Evidence (`16 unseen tasks x 5 seeds`)
  - Exp 4: 2-Stage Reversible Pair Screen on `R4_WeakComplementaryPair` & `R5_HeavyNullCompute` (5 seeds)

Outputs:
  - `results/rsgl_v02_results.json`
  - `LEADERBOARD_RSGL_V02.tsv`
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from rsgl_v02_lang import (
    BoundedIterate,
    InputField,
    ShadowInject,
    TypeCheckError,
    TypedGraph,
    UnaryOp,
    execute_program,
    typecheck_expr,
)
from interior_injection import (
    INJECTION_ARMS,
    INTERIOR_REGIMES,
    _gen_triangulated_graph,
    run_interior_injection_trial,
)
from v02_upgrades import (
    ALL_FAMILIES,
    CalibratedMetaRemedyPolicyV02,
    LearnedMetaRemedyPolicy,
    build_task_instance,
    learn_language_and_writing_rules,
    learn_language_and_writing_rules_oof,
    run_r4_r5_twostage_pair_trial,
    solve_opaque_task,
    solve_opaque_task_v02,
)

SEEDS = [7070, 18071, 22072, 31415, 27182]
RES_DIR = THIS_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_exp1_typed_ir_checks() -> Dict[str, Any]:
    """Verify static typing, exact discrete Hodge cohomology `curl(grad(x)) == 0`,
    and explicit convergence vs. period-2 oscillation certification in `BoundedIterate`."""
    # 1. Static type rejection check: curl_cycle expects EdgeFlow, NOT NodeScalar!
    bad_expr = UnaryOp("curl_cycle", InputField("x"))
    caught_type_err = False
    try:
        typecheck_expr(bad_expr)
    except TypeCheckError:
        caught_type_err = True

    # 2. Exact discrete Hodge identity: curl_cycle(grad_edge(x)) == 0 identically!
    rng = np.random.default_rng(7070)
    A = _gen_triangulated_graph(20, rng)
    x = rng.normal(size=20)
    g = TypedGraph(A=A, x=x, y=np.zeros(20))
    hodge_zero_expr = UnaryOp("curl_cycle", UnaryOp("grad_edge", InputField("x")))
    max_curl_of_grad = float(np.max(np.abs(execute_program(hodge_zero_expr, g).value)))

    # 3. Fixed-point vs. Period-2 Oscillation certificate on bipartite path graph!
    # Bipartite 4-cycle: oscillating_flip `v_{t+1} = -D^-1 A v_t` with alternating +1/-1 hits exact period-2!
    A_bip = np.array([
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
    ], dtype=np.float64)
    g_osc = TypedGraph(A=A_bip, x=np.array([1.0, 1.0, 1.0, 1.0]), y=np.zeros(4))
    osc_res = execute_program(BoundedIterate("oscillating_flip", InputField("x"), max_steps=12), g_osc)
    conv_res = execute_program(BoundedIterate("monotone_reach", InputField("x"), max_steps=12), g_osc)

    # 4. Exact zero-init rollback bit-equality check on ShadowInject
    sh_zero = ShadowInject("s_test", InputField("x"), UnaryOp("sq", InputField("x")), mode="adaptable_residual", gate_alpha=0.0)
    max_rollback_diff = float(np.max(np.abs(execute_program(sh_zero, g).value - x)))

    return {
        "static_type_error_caught": caught_type_err,
        "max_abs_curl_of_grad": max_curl_of_grad,
        "oscillation_detected_period2": bool(osc_res.loop_certs[0].oscillated_period2),
        "monotone_converged": bool(conv_res.loop_certs[0].converged),
        "max_zero_init_rollback_diff": max_rollback_diff,
    }


def run_exp2_interior_injection() -> Dict[str, Any]:
    """5 Regimes x 5 Arms x 5 Seeds = 125 controlled interior graph injection trials."""
    out: Dict[str, Any] = {}
    for reg in INTERIOR_REGIMES:
        out[reg] = {}
        for arm in INJECTION_ARMS:
            trials = [run_interior_injection_trial(reg, arm, s) for s in SEEDS]
            out[reg][arm] = {
                "rmse_mean": float(np.mean([t["test_rmse"] for t in trials])),
                "rmse_std": float(np.std([t["test_rmse"] for t in trials])),
                "r2_mean": float(np.mean([t["test_r2"] for t in trials])),
                "r2_std": float(np.std([t["test_r2"] for t in trials])),
                "solve_rate": float(np.mean([1.0 if t["solved"] else 0.0 for t in trials])),
                "false_injection_rate": float(np.mean([1.0 if t["false_injection"] else 0.0 for t in trials])),
                "work_mean": float(np.mean([t["total_work"] for t in trials])),
                "sites_chosen": [t["chosen_site"] for t in trials],
                "cands_chosen": [t["chosen_cand"] for t in trials],
            }
    return out


def run_exp3_v01_vs_v02_meta() -> Dict[str, Any]:
    """Head-to-head 5-seed comparison of RSGL v0.1 vs. RSGL v0.2 (OOF writing rules + calibrated evidence)."""
    v1_rows, v2_rows = [], []
    v1_rules, v2_rules = [], []
    v1_setup, v2_setup = [], []

    for s in SEEDS:
        src = [build_task_instance(f, v, f"Src_{i}_{v}", s + 17 * i + 3 * v) for i, f in enumerate(ALL_FAMILIES) for v in (0, 1)]
        held = [build_task_instance(f, v, f"Task_{i * 2 + (v - 2) + 1:02d}", s + 500 + 31 * i + 7 * v) for i, f in enumerate(ALL_FAMILIES) for v in (2, 3)]

        l1 = learn_language_and_writing_rules(src)
        m1 = LearnedMetaRemedyPolicy()
        mw1 = m1.train(src, l1)
        r1 = [solve_opaque_task(t, "RSGL_LearnedMeta_Full", lang=l1, meta_policy=m1) for t in held]
        v1_rules.append(l1.learned_writing_rule["chosen_rule"])
        v1_setup.append(l1.setup_work + mw1)
        v1_rows.append(r1)

        l2 = learn_language_and_writing_rules_oof(src)
        m2 = CalibratedMetaRemedyPolicyV02()
        mw2 = m2.train(src, l2)
        r2 = [solve_opaque_task_v02(t, l2, m2) for t in held]
        v2_rules.append(l2.learned_writing_rule["chosen_rule"])
        v2_setup.append(l2.setup_work + mw2)
        v2_rows.append(r2)

    def _summarize(rows_per_seed: List[List[Dict[str, Any]]], setups: List[int], rules: List[str]) -> Dict[str, Any]:
        flat = [r for sr in rows_per_seed for r in sr]
        solves_per_seed = [sum(1 for r in sr if r["solved"]) for sr in rows_per_seed]
        solve_work_per_seed = [sum(r["solve_work"] for r in sr) for sr in rows_per_seed]
        allin_per_seed = [su + sw for su, sw in zip(setups, solve_work_per_seed)]
        by_fam: Dict[str, Any] = {}
        for f in ALL_FAMILIES:
            fr = [r for r in flat if r["true_family"] == f]
            by_fam[f] = {
                "solve_rate": float(np.mean([1.0 if r["solved"] else 0.0 for r in fr])),
                "r2_mean": float(np.mean([r["test_r2"] for r in fr])),
                "work_mean": float(np.mean([r["solve_work"] for r in fr])),
                "false_discoveries": int(sum(1 for r in fr if r["false_discovery"])),
            }
        tot_solves = max(sum(solves_per_seed), 1)
        return {
            "solved_mean_out_of_16": float(np.mean(solves_per_seed)),
            "solve_rate_pct": 100.0 * float(np.mean(solves_per_seed)) / 16.0,
            "false_discoveries_total": int(sum(1 for r in flat if r["false_discovery"])),
            "setup_work_mean": float(np.mean(setups)),
            "solve_work_mean": float(np.mean(solve_work_per_seed)),
            "all_in_work_mean": float(np.mean(allin_per_seed)),
            "all_in_per_solve": float(sum(allin_per_seed)) / float(tot_solves),
            "rules_chosen": rules,
            "ungated_l2_rate": float(np.mean([1.0 if r == "order_plus_L2_ungated" else 0.0 for r in rules])),
            "by_family": by_fam,
        }

    return {
        "RSGL_v01_InFamily": _summarize(v1_rows, v1_setup, v1_rules),
        "RSGL_v02_CalibratedOOF": _summarize(v2_rows, v2_setup, v2_rules),
    }


def run_exp4_r4_r5_twostage() -> Dict[str, Any]:
    """5-Seed comparison of 2-stage reversible pair screen on R4 weak pair & R5 pure null."""
    out: Dict[str, Any] = {}
    for reg in ("R4_WeakComplementaryPair", "R5_HeavyNullCompute"):
        out[reg] = {}
        for arm in ("v01_SingleForwardBIC", "v02_TwoStagePairReversible"):
            rs = [run_r4_r5_twostage_pair_trial(reg, arm, s) for s in SEEDS]
            out[reg][arm] = {
                "both_recovered_rate": float(np.mean([1.0 if x["both_recovered"] else 0.0 for x in rs])),
                "any_recovered_rate": float(np.mean([1.0 if x["any_recovered"] else 0.0 for x in rs])),
                "fwer": float(np.mean([1.0 if x["fwer"] else 0.0 for x in rs])),
                "r2_mean": float(np.mean([x["test_r2"] for x in rs])),
                "rmse_mean": float(np.mean([x["test_rmse"] for x in rs])),
                "val_evals_mean": float(np.mean([x["n_val_evals"] for x in rs])),
            }
    return out


def write_leaderboard_tsv(data: Dict[str, Any]) -> Path:
    lines = ["# RSGL v0.2 Benchmark Leaderboard (5 Fresh Seeds: 7070, 18071, 22072, 31415, 27182)"]
    lines.append("\n## Exp 2: Interior Graph Feature Injection (5 Regimes x 5 Arms)")
    lines.append("Regime\tArm\tR2_Mean\tRMSE_Mean\tSolve_Rate\tFalse_Inj\tWork_Mean")
    for reg in INTERIOR_REGIMES:
        for arm in INJECTION_ARMS:
            d = data["exp2_interior_injection"][reg][arm]
            lines.append(
                f"{reg}\t{arm}\t{d['r2_mean']:+.4f}\t{d['rmse_mean']:.4f}\t"
                f"{100*d['solve_rate']:.0f}%\t{100*d['false_injection_rate']:.0f}%\t{d['work_mean']:.0f}"
            )

    lines.append("\n## Exp 3: RSGL v0.1 vs RSGL v0.2 (16 Unseen Opaque Tasks x 5 Seeds)")
    lines.append("Version\tSolved_16\tFDs\tUngated_L2_Rate\tT6_Solve\tT8_Work\tSetup_Work\tAllIn_Per_Solve")
    for ver in ("RSGL_v01_InFamily", "RSGL_v02_CalibratedOOF"):
        d = data["exp3_v01_vs_v02_meta"][ver]
        lines.append(
            f"{ver}\t{d['solved_mean_out_of_16']:.2f}\t{d['false_discoveries_total']}\t"
            f"{100*d['ungated_l2_rate']:.0f}%\t{100*d['by_family']['T6_AlienNonSymbolic']['solve_rate']:.0f}%\t"
            f"{d['by_family']['T8_PureNoiseNull']['work_mean']:.0f}\t{d['setup_work_mean']:.0f}\t{d['all_in_per_solve']:.0f}"
        )

    lines.append("\n## Exp 4: Weak Complementary Pair (R4) vs Pure Null (R5)")
    lines.append("Regime\tArm\tBoth_Rec\tAny_Rec\tFWER\tR2_Mean\tVal_Evals")
    for reg in ("R4_WeakComplementaryPair", "R5_HeavyNullCompute"):
        for arm in ("v01_SingleForwardBIC", "v02_TwoStagePairReversible"):
            d = data["exp4_r4_r5_twostage"][reg][arm]
            lines.append(
                f"{reg}\t{arm}\t{100*d['both_recovered_rate']:.0f}%\t{100*d['any_recovered_rate']:.0f}%\t"
                f"{100*d['fwer']:.0f}%\t{d['r2_mean']:+.4f}\t{d['val_evals_mean']:.1f}"
            )

    p = THIS_DIR / "LEADERBOARD_RSGL_V02.tsv"
    p.write_text("\n".join(lines) + "\n")
    return p


def main() -> None:
    t0 = time.perf_counter()
    exp1 = run_exp1_typed_ir_checks()
    exp2 = run_exp2_interior_injection()
    exp3 = run_exp3_v01_vs_v02_meta()
    exp4 = run_exp4_r4_r5_twostage()
    wall_s = time.perf_counter() - t0

    data = {
        "seeds": SEEDS,
        "wall_seconds": round(wall_s, 2),
        "exp1_typed_ir_checks": exp1,
        "exp2_interior_injection": exp2,
        "exp3_v01_vs_v02_meta": exp3,
        "exp4_r4_r5_twostage": exp4,
    }
    json_path = RES_DIR / "rsgl_v02_results.json"
    json_path.write_text(json.dumps(data, indent=2))
    tsv_path = write_leaderboard_tsv(data)
    print(f"RSGL v0.2 benchmark finished in {wall_s:.2f}s -> {json_path} & {tsv_path}")


if __name__ == "__main__":
    main()
