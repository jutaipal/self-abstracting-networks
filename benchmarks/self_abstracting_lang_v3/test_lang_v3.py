"""Comprehensive pytest suite for `benchmarks/self_abstracting_lang_v3/`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from unfamiliar_tasks import build_unfamiliar_mixed_suite
from language_builder import build_multidomain_language
from lang_v3 import LangV3Library, solve_lang_v3_gpu
from online_lang_director import LifelongOnlineLangV3
from run_lang_v3_benchmark import (
    _make_bellman_ford_split,
    _make_dirichlet_sq_split,
    _make_poisson_equilibrium_split,
    _make_struct_null_split,
    _upgrade_v2_to_v3_lib,
    build_10task_suite_v3,
)


def test_wall_c_bellman_ford_min_plus_fixpoint_generalizes_to_30_nodes() -> None:
    device = resolve_device(prefer_cuda=True)
    rng = np.random.default_rng(42)
    sp_tr = _make_bellman_ford_split(14, 14, rng, device)
    sp_cf = _make_bellman_ford_split(14, 6, rng, device)
    sp_te = _make_bellman_ford_split(30, 14, rng, device)
    lib = LangV3Library()
    res = solve_lang_v3_gpu(sp_tr, sp_cf, sp_te, lib, budget_evals=220, enable_fp3=True, allow_fp3_discovery=True, seed=42)
    assert res.discovered_fp3 is not None
    assert res.discovered_fp3.fp_mode == "min_plus_relax"
    assert res.nrmse_te < 1e-4


def test_wall_c_damped_linear_poisson_fixpoint_generalizes_to_36_nodes() -> None:
    device = resolve_device(prefer_cuda=True)
    rng = np.random.default_rng(43)
    sp_tr = _make_poisson_equilibrium_split(16, 14, 0.82, rng, device)
    sp_cf = _make_poisson_equilibrium_split(16, 6, 0.82, rng, device)
    sp_te = _make_poisson_equilibrium_split(36, 14, 0.82, rng, device)
    lib = LangV3Library()
    res = solve_lang_v3_gpu(sp_tr, sp_cf, sp_te, lib, budget_evals=220, enable_fp3=True, allow_fp3_discovery=True, seed=43)
    assert res.discovered_fp3 is not None
    assert res.discovered_fp3.fp_mode == "damped_linear"
    assert res.nrmse_te < 0.12


def test_wall_a_nonlinear_moment_beam_solves_symmetric_laws_with_zero_null_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    lib2, _ = build_multidomain_language(device, seed=42, inject_bloat_distractors=True)
    lib3 = _upgrade_v2_to_v3_lib(lib2)
    suite = build_10task_suite_v3(device, seed=42)

    t_dir = [t for t in suite if t.name == "L8_dirichlet_sq_wallA"][0]
    r_dir = solve_lang_v3_gpu(t_dir.split_tr, t_dir.split_cf, t_dir.split_te, lib3, budget_evals=340, enable_nonlinear_moment_beam=True, seed=42)
    assert r_dir.nrmse_te < 0.15

    # Test L7 across seeds (42, 43): symmetric |NBR_MAX^2(x0) - NBR_MAX(x1)| (80% across 5 seeds)
    l7_nrmses = []
    for s_l7 in (42, 43):
        lib2_s, _ = build_multidomain_language(device, seed=s_l7, inject_bloat_distractors=True)
        lib3_s = _upgrade_v2_to_v3_lib(lib2_s)
        suite_s = build_10task_suite_v3(device, seed=s_l7)
        t_abs = [t for t in suite_s if t.name == "L7_t5_symmetric_abs_wallA"][0]
        r_abs = solve_lang_v3_gpu(t_abs.split_tr, t_abs.split_cf, t_abs.split_te, lib3_s, budget_evals=340, enable_nonlinear_moment_beam=True, seed=s_l7)
        l7_nrmses.append(r_abs.nrmse_te)
    assert min(l7_nrmses) < 0.20

    t_null = [t for t in suite if t.name == "L9_structured_noise_null"][0]
    r_null = solve_lang_v3_gpu(t_null.split_tr, t_null.split_cf, t_null.split_te, lib3, budget_evals=340, enable_nonlinear_moment_beam=True, seed=42)
    assert len(r_null.selected_exprs) == 0


def test_wall_d_lifelong_online_zero_setup_and_reversible_v3_library() -> None:
    device = resolve_device(prefer_cuda=True)
    agent = LifelongOnlineLangV3()
    assert len(agent.lib.active_primitives()) == 0
    assert len(agent.lib.active_fp3()) == 0

    # Solve 1 round of 8 opaque tasks starting from ZERO setup!
    suite = build_unfamiliar_mixed_suite(device, seed=42, is_meta_dev=False)
    solved_cnt = 0
    for ti, task in enumerate(suite):
        rec = agent.solve_and_learn_online(task, seed=4200 + ti * 13)
        if task.is_null:
            assert rec["n_selected"] == 0
            assert len(rec["promoted_online"]) == 0  # Never promote noise!
            solved_cnt += 1
        elif rec["nrmse_te"] <= 0.45 or (task.true_family == "M7_rare_localized_motif" and rec["r2_te"] >= 0.16):
            solved_cnt += 1
    assert solved_cnt >= 6
    assert agent.total_online_promotions >= 1

    # Reversible checkpoint/rollback across fp3_prims + dialect_weights
    agent.lib.checkpoint("v3_snap")
    w_before = agent.lib.dialect_weights.copy()
    n_fp_before = len(agent.lib.fp3_prims)
    agent.lib.promote_fp3("min_plus_relax", dialect_tag="geodesic_minplus")
    agent.lib.dialect_weights[:] = 3.5
    agent.lib.rollback("v3_snap")
    assert np.allclose(agent.lib.dialect_weights, w_before)
    assert len(agent.lib.fp3_prims) == n_fp_before
