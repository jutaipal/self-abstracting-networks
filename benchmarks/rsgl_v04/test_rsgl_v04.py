"""
test_rsgl_v04.py
Unit & regression test suite for RSGL v0.4 (`rsgl-v04-egraph-ift-unified`):
  1. General Reverse-Mode AST Autodiff + IFT Loop Adjoint (< 1e-9 vs finite diff on BOTH
     ImplicitFixedPoint and diamond branching DAGs; solves F1/F2 to R^2 > 0.98 with 0% FP on F3).
  2. Union-Find E-Graph AC Saturation (7x cost reduction, semantic err < 1e-12, bidirectional
     commutativity & associativity merged, >= 65% AC search-pool deduplication).
  3. Ultra-Weak 0.6x SNR Empirical-Bayes Shrinkage (solves SharedSign_Correlated with 0% R5 FWER,
     honestly confirms RandomSign_ZeroMean_CEx counterexample, Lean Thms 54-55).
  4. Unified End-to-End `RSGLv04Engine` (6/6 solved on U1..U6 with 0 false discoveries!).
"""

from __future__ import annotations

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from rsgl_v04_autodiff_dag import run_ift_and_diamond_benchmark, verify_general_autodiff_and_ift
from rsgl_v04_egraph import run_egraph_ac_benchmark
from eb_shrinkage_ultra_weak import run_eb_vs_indep_ols_trial
from rsgl_v04_integrated import UNIFIED_FAMILIES, build_unified_task, run_unified_rsgl_v04_engine


def test_general_autodiff_diamond_and_ift_loop_adjoint():
    chk = verify_general_autodiff_and_ift(7070)
    assert chk["ift_vjp_max_err"] < 1e-9
    assert chk["diamond_vjp_max_err"] < 1e-9

    res = run_ift_and_diamond_benchmark(7070)
    assert res["F1_PreEquilibriumCycle_IFT"]["test_r2"] > 0.98
    assert res["F2_DiamondBranchMultiPath"]["test_r2"] > 0.98
    assert res["F3_EquilibriumPureNoiseNull"]["injected"] is False


def test_union_find_egraph_ac_saturation_and_min_cost():
    eg = run_egraph_ac_benchmark(7070)
    assert eg["extracted_opt_cost"] == 2
    assert eg["cost_reduction_ratio"] >= 7.0
    assert eg["semantic_err"] < 1e-12
    assert eg["ac_commutativity_and_algebra_merged"] is True
    assert eg["ac_associativity_and_comm_merged"] is True
    assert eg["ac_pool_dedup_pct"] >= 65.0


def test_eb_shrinkage_ultra_weak_and_random_sign_counterexample():
    # SharedSign_Correlated: IndepOLS fails (0%), EB shrinkage succeeds (3/3)!
    ols_sh = [run_eb_vs_indep_ols_trial("SharedSign_Correlated", "IndepOLS_v03", s, M_tasks=8) for s in (7070, 18071, 22072)]
    eb_sh = [run_eb_vs_indep_ols_trial("SharedSign_Correlated", "EmpiricalBayesShrink_v04", s, M_tasks=8) for s in (7070, 18071, 22072)]
    assert sum(1 for r in ols_sh if r["both_recovered"]) == 0
    assert sum(1 for r in eb_sh if r["both_recovered"]) == 3

    # RandomSign_ZeroMean_CEx: honest counterexample (Lean Thm 55) -> 0/3!
    eb_rs = [run_eb_vs_indep_ols_trial("RandomSign_ZeroMean_CEx", "EmpiricalBayesShrink_v04", s, M_tasks=8) for s in (7070, 18071, 22072)]
    assert sum(1 for r in eb_rs if r["both_recovered"]) == 0

    # R5_PureNull: 0% FWER!
    eb_n = [run_eb_vs_indep_ols_trial("R5_PureNull", "EmpiricalBayesShrink_v04", s, M_tasks=8) for s in (7070, 18071, 22072)]
    assert all(not r["fwer"] for r in eb_n)


def test_unified_rsgl_v04_engine_all_six_composite_families():
    runs = [run_unified_rsgl_v04_engine(build_unified_task(f, 7070)) for f in UNIFIED_FAMILIES]
    assert sum(1 for r in runs if r["false_discovery"]) == 0
    assert sum(1 for r in runs if r["solved"]) == 6
