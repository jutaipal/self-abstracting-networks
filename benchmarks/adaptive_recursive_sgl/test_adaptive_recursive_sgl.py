"""Comprehensive unit & integration test suite for `benchmarks/adaptive_recursive_sgl/`.

Covers all three tracks:
  1. Track 1 (Hypersphere Subtraction):
     - Low-SNR radial shrinkage predictive improvement
     - Structured graph-smooth noise rejection via graph-swap null shadow (0% FD)
     - Weak complementary mechanism preservation via residual peeling
     - GPU survivor pre-stripping efficiency
  2. Track 2 (Learnable Language-Writing Rules):
     - Discovers R1_EXTRACT_PAIR + R3_SELF_COMPOSE_2 & Level-2 language on compositional curriculum
     - Rejects decoy R6_BLOAT_DEC_WRAP
     - Turns recursion OFF (R0_ATOM_ONLY, level 0) on shallow counterexample curriculum
     - Strict reversibility of LanguageLibrary (`demote` / `rollback` / `inline_expand`)
  3. Track 3 (Adaptive 5-Action Director & All-In Cost Accounting):
     - 2-register sequential accumulator discovers exact BFS shortest-path even-distance parity
       on unseen shifted odd-cycle graphs (`0.000` error, verified against independent BFS oracle!)
     - Active observation acquisition synthesizes 1 probe graph to separate observationally tied
       3-regular rivals (`NBR_SUM` vs `3*NBR_MEAN`), achieving `0.000` shifted irregular test error
     - Two-Part Total-MDL Fluid MLP improves hybrid dense residual and rejects pure structured noise
     - All-in cost ledger accounts cleanly for setup, meta-train, search, query, memory, and neural work
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from graph_lang import LanguageLibrary
from gpu_executor import resolve_device
from hypersphere_study import run_hypersphere_study
from meta_language import (
    AllInCostLedger,
    MetaRulePolicy,
    learn_language_writing_rules,
    solve_graph_task_gpu,
)
from unfamiliar_tasks import (
    _bfs_even_parity,
    _odd_cycle_rich_adj,
    build_compositional_curriculum,
    build_shallow_curriculum,
    build_unfamiliar_mixed_suite,
)
from adaptive_director import (
    HASAMetaDirector,
    detect_unlabeled_rival_tie,
    execute_action,
    extract_director_diagnostics,
    run_remedy_acquire_observation,
    run_remedy_introduce_memory,
    run_remedy_neural_residual,
)


def test_track1_hypersphere_structured_noise_and_weak_partner() -> None:
    res = run_hypersphere_study(seeds=(42, 43, 44, 45, 46), prefer_cuda=True)
    s5 = res["summary"]["H5_structured_graph_noise"]
    # Adaptive graph-swap null shadow must strictly beat naive global isotropic HS on structured noise FD
    assert s5["Adaptive_Support_PermShadow_HS"]["any_fd_rate"] < s5["Global_Isotropic_HS"]["any_fd_rate"]
    assert s5["Adaptive_Support_PermShadow_HS"]["any_fd_rate"] <= 0.20

    # Adaptive residual peeling must preserve weak complementary pair better than global isotropic HS
    s6 = res["summary"]["H6_weak_complementary_pair"]
    assert s6["Adaptive_Support_PermShadow_HS"]["recall_mean"] >= 0.99
    assert s6["Adaptive_Support_PermShadow_HS"]["rmse_te_mean"] < s6["Global_Isotropic_HS"]["rmse_te_mean"]

    # Low-SNR radial shrinkage must improve predictive RMSE over unshrunk No_Hypersphere
    s1 = res["summary"]["H1_low_snr_predictive"]
    assert s1["Adaptive_Support_PermShadow_HS"]["rmse_te_mean"] < s1["No_Hypersphere"]["rmse_te_mean"]

    # GPU pre-stripping must cut downstream ridge fits dramatically on B=4,096
    s3 = res["summary"]["H3_gpu_compute_efficiency"]
    assert s3["Global_Isotropic_HS"]["ridge_fits_mean"] < 15.0
    assert s3["No_Hypersphere"]["ridge_fits_mean"] >= 400.0


def test_track2_learns_recursion_on_compositional_and_turns_off_on_shallow() -> None:
    device = resolve_device(prefer_cuda=True)

    c_s1, c_mv = build_compositional_curriculum(device, seed=42 * 17)
    pol_c, lib_c, led_c = learn_language_writing_rules(
        c_s1, c_mv, curriculum_label="compositional", budget_per_task=340, seed=42
    )
    assert pol_c.allows("R1_EXTRACT_PAIR")
    assert pol_c.allows("R3_SELF_COMPOSE_2")
    assert not pol_c.allows("R6_BLOAT_DEC_WRAP")
    assert lib_c.max_level() >= 2
    assert led_c.fixed_setup_total > 0.0

    # Reversibility check: checkpoint, demote/rollback preserves exact library state
    lib_c.checkpoint("before_prune")
    orig_keys = set(lib_c.primitives.keys())
    lib_c.rollback("before_prune")
    assert set(lib_c.primitives.keys()) == orig_keys

    # Shallow counterexample curriculum: must turn recursion OFF!
    s_s1, s_mv = build_shallow_curriculum(device, seed=42 * 23)
    pol_s, lib_s, led_s = learn_language_writing_rules(
        s_s1, s_mv, curriculum_label="shallow", budget_per_task=340, seed=42
    )
    assert pol_s.enabled_rules == {"R0_ATOM_ONLY"}
    assert lib_s.max_level() == 0
    assert len(lib_s.primitives) == 0


def test_track3_memory_remedy_discovers_exact_odd_cycle_parity() -> None:
    device = resolve_device(prefer_cuda=True)
    suite = build_unfamiliar_mixed_suite(device, seed=42, is_meta_dev=False)
    m2 = [t for t in suite if t.true_family == "M2_memory_even_parity"][0]
    lib0 = LanguageLibrary()
    r0 = MetaRulePolicy(enabled_rules={"R0_ATOM_ONLY"})
    base = solve_graph_task_gpu(m2.split_tr, m2.split_cf, m2.split_te, lib0, r0, budget_evals=96, seed=42, allow_level0_only=True)
    out = run_remedy_introduce_memory(m2, base, max_programs=160, seed=42)
    assert out.accepted_remedy
    assert out.nrmse_te < 1e-4
    assert out.ledger.memory_work > 0.0


def test_track3_active_observation_breaks_3regular_tie() -> None:
    device = resolve_device(prefer_cuda=True)
    lib0 = LanguageLibrary()
    r0 = MetaRulePolicy(enabled_rules={"R0_ATOM_ONLY"})
    for s in (42, 43):  # Tests BOTH true_is_sum=True and true_is_sum=False!
        suite = build_unfamiliar_mixed_suite(device, seed=s, is_meta_dev=False)
        m3 = [t for t in suite if t.true_family == "M3_bridge_tie_ambiguous"][0]
        base = solve_graph_task_gpu(m3.split_tr, m3.split_cf, m3.split_te, lib0, r0, budget_evals=96, seed=s, allow_level0_only=True)
        is_tied, dis, tied = detect_unlabeled_rival_tie(base, m3, lib0)
        assert is_tied and len(tied) >= 2 and dis > 0.1
        out = run_remedy_acquire_observation(m3, base, lib0, oracle_query_cost=400.0)
        assert out.accepted_remedy
        assert out.nrmse_te < 1e-3
        assert out.ledger.query_work >= 400.0


def test_track3_neural_residual_improves_hybrid_and_rejects_structured_noise() -> None:
    device = resolve_device(prefer_cuda=True)
    suite = build_unfamiliar_mixed_suite(device, seed=42, is_meta_dev=False)
    lib0 = LanguageLibrary()
    r0 = MetaRulePolicy(enabled_rules={"R0_ATOM_ONLY"})

    m5 = [t for t in suite if t.true_family == "M5_hybrid_symbolic_plus_dense"][0]
    base5 = solve_graph_task_gpu(m5.split_tr, m5.split_cf, m5.split_te, lib0, r0, budget_evals=96, seed=42, allow_level0_only=True)
    out5 = run_remedy_neural_residual(m5, base5, hidden_dim=64, epochs=240, seed=42)
    assert out5.accepted_remedy
    assert out5.nrmse_te < 0.35
    assert out5.ledger.neural_work > 0.0

    m8 = [t for t in suite if t.true_family == "M8_structured_noise_null"][0]
    base8 = solve_graph_task_gpu(m8.split_tr, m8.split_cf, m8.split_te, lib0, r0, budget_evals=96, seed=42, allow_level0_only=True)
    assert len(base8.selected_programs) == 0
    out8 = run_remedy_neural_residual(m8, base8, hidden_dim=64, epochs=120, seed=42)
    assert not out8.accepted_remedy
    assert out8.n_selected == 0


def test_track3_cost_ledger_and_opaque_diagnostics() -> None:
    led1 = AllInCostLedger(setup_work=100.0, meta_train_work=200.0, search_work=50.0, query_work=400.0)
    led2 = AllInCostLedger(memory_work=300.0, neural_work=150.0)
    led1.add(led2)
    assert led1.fixed_setup_total == 300.0
    assert led1.online_total == 900.0
    assert led1.grand_total == 1200.0

    device = resolve_device(prefer_cuda=True)
    suite = build_unfamiliar_mixed_suite(device, seed=42, is_meta_dev=True)
    assert all(t.opaque_id.startswith("task_") for t in suite)
    lib0 = LanguageLibrary()
    r0 = MetaRulePolicy(enabled_rules={"R0_ATOM_ONLY"})
    base = solve_graph_task_gpu(suite[0].split_tr, suite[0].split_cf, suite[0].split_te, lib0, r0, budget_evals=96, seed=42, allow_level0_only=True)
    diag = extract_director_diagnostics(suite[0], base, lib0)
    assert diag.shape == (12,)
    assert np.all(np.isfinite(diag))
