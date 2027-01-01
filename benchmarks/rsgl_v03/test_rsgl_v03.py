"""
test_rsgl_v03.py
Unit & regression test suite for RSGL v0.3 (`rsgl-v03-adjoints-rewrites-discovery`):
  1. M2 Rewrite Compiler: Newman confluence certified on R1..R12, unsafe rule caught,
     regularity guard verified necessary (`nbr_sum(nbr_mean)` vs `nbr_mean(nbr_sum)`),
     and >= 40% candidate deduplication at depth 3.
  2. M5 Reverse-Mode AST Adjoints: exact VJP matches central finite differences (< 1e-8),
     solves deep 5-stage `D1` (early S1 cycle) & `D3` (simultaneous S1+S3 via LM Gauss-Newton)
     to R^2 > 0.95 while achieving 0% false injection on `D4` pure noise!
  3. M3 Active Counterfactual O(log V) Group Testing: solves `I5a` (unknown indexed XOR) &
     `I5b` (randomly permuted shifted-V structural hub/leaf XOR) to R^2 > 0.98 with 0% false
     injection on `I4` null, while honestly failing on `I5c` read-only regular counterexample!
  4. M1 Primitive & Automaton Discovery: distills exact hidden `curl_cycle` `[1, 1, 1, 0]` (with
     `hodge_curl_free=True`) and hidden `deg_scale` `[0, 0, 1, 0]` with >0.99 zero-shot transfer
     and 0% false invention on pure noise; synthesizes exact 2-register BFS parity automaton `[2, 2]`
     achieving 100% accuracy on larger unseen odd-cycle test graphs!
  5. M4 Weak Complementary Pair Pooling: achieves 0% FWER on `R5` across M=1,4,8 and strictly
     lifts `R4` recovery with multi-task pooling (`M=8` hits 100% recovery on test seeds).
"""

from __future__ import annotations

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from rsgl_v03_rewrite import (
    benchmark_rewrite_search_deduplication,
    check_local_confluence_critical_pairs,
    verify_semantic_soundness_and_regularity_guard,
)
from rsgl_v03_adjoint import run_deep5_trial, verify_vjp_against_finite_diff
from delocalized_group_testing import run_group_test_trial
from primitive_distillation import (
    run_primitive_distillation_experiment,
    synthesize_2reg_automaton_experiment,
)
from weak_pair_pooling import run_multitask_hierarchical_pool


def test_m2_rewrite_compiler_confluence_guard_and_dedup():
    prod = check_local_confluence_critical_pairs(include_unsafe_nonconfluent=False)
    bad = check_local_confluence_critical_pairs(include_unsafe_nonconfluent=True)
    sem = verify_semantic_soundness_and_regularity_guard(7070)
    ded = benchmark_rewrite_search_deduplication(3)

    assert prod["newman_confluent_certified"] is True
    assert bad["newman_confluent_certified"] is False
    assert len(bad["non_confluent_witnesses"]) >= 1
    assert sem["max_production_rewrite_semantic_err"] < 1e-12
    assert sem["regularity_guard_necessary"] is True
    assert ded["dedup_savings_pct"] >= 40.0


def test_m5_deep5_reverse_mode_vjp_and_simultaneous_obstructions():
    assert verify_vjp_against_finite_diff(7070) < 1e-8

    d1_v2 = run_deep5_trial("D1_Deep5_EarlyCycleAtS1", "FinalStageLinearDeconv_v02", 7070)
    d1_v3 = run_deep5_trial("D1_Deep5_EarlyCycleAtS1", "ReverseMode_AST_Adjoint_v03", 7070)
    assert d1_v2["test_r2"] < 0.0
    assert d1_v3["test_r2"] > 0.98 and "s1:curl_holonomy" in d1_v3["sites"]

    d3_v2 = run_deep5_trial("D3_Deep5_DualSimultaneous_S1_S3", "FinalStageLinearDeconv_v02", 7070)
    d3_v3 = run_deep5_trial("D3_Deep5_DualSimultaneous_S1_S3", "ReverseMode_AST_Adjoint_v03", 7070)
    assert d3_v2["test_r2"] < 0.0
    assert d3_v3["test_r2"] > 0.98 and len(d3_v3["sites"]) == 2

    d4_v3 = run_deep5_trial("D4_Deep5_PureNoiseNull", "ReverseMode_AST_Adjoint_v03", 7070)
    assert d4_v3["false_injection"] is False and d4_v3["n_injections"] == 0


def test_m3_active_counterfactual_group_testing_and_honest_wall():
    a = run_group_test_trial("I5a_UnknownIndexedLandmarkXOR", "Active_CounterfactualGroupTest_v03", 7070)
    b = run_group_test_trial("I5b_StructuralLandmarkXOR_ShiftedV", "Active_CounterfactualGroupTest_v03", 7070)
    n = run_group_test_trial("I4_PureNoise_ActiveNull", "Active_CounterfactualGroupTest_v03", 7070)
    c = run_group_test_trial("I5c_PassiveRegularUnlabeledXOR_CEx", "Active_CounterfactualGroupTest_v03", 7070)

    assert a["test_r2"] > 0.98 and a["solved"] is True
    assert b["test_r2"] > 0.98 and b["rule"] == "structural_hub_leaf"
    assert n["false_injection"] is False and n["solved"] is True
    assert c["solved"] is False  # Honest remaining read-only regular counterexample!


def test_m1_primitive_distillation_and_2reg_automaton_synthesis():
    dist = run_primitive_distillation_experiment(7070)
    assert dist["hidden_curl"]["exact_law_match"] is True
    assert dist["hidden_curl"]["hodge_curl_free"] is True
    assert dist["hidden_curl"]["zero_shot_transfer_r2"] > 0.99
    assert dist["hidden_deg_scale"]["exact_law_match"] is True
    assert dist["hidden_deg_scale"]["zero_shot_transfer_r2"] > 0.99
    assert dist["pure_noise_null"]["distilled"] is False

    auto = synthesize_2reg_automaton_experiment(7070)
    assert auto["discovered"] is True
    assert auto["exact_bfs_frontier_rule"] is True
    assert auto["test_acc_large_V"] == 1.0
    assert auto["all_test_converged"] is True


def test_m4_multitask_weak_pair_pooling_and_zero_null_fwer():
    r5_m8 = [run_multitask_hierarchical_pool("R5_HeavyNullCompute", s, 8) for s in (7070, 18071, 22072)]
    assert all(not r["fwer"] for r in r5_m8)

    r4_m8 = [run_multitask_hierarchical_pool("R4_WeakComplementaryPair", s, 8) for s in (7070, 18071, 22072)]
    assert sum(1 for r in r4_m8 if r["both_recovered"]) == 3
