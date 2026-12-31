"""Comprehensive pytest suite for `benchmarks/self_abstracting_lang_v2/`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
for _p in (str(_THIS_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from lang_v2 import DialectLibrary, compute_dialect_context, eval_fixpoint_primitive_gpu, solve_residual_beam_gpu
from language_builder import (
    _make_grid_reach_split,
    _make_parity_split,
    build_multidomain_language,
    build_unseen_transfer_suite_v2,
    discover_tworeg_parity_gpu,
)


def test_multidomain_language_discovers_fixpoint_pde_and_subsumption_prunes() -> None:
    device = resolve_device(prefer_cuda=True)
    lib, rep = build_multidomain_language(
        device, seed=42,
        enable_fixpoint=True,
        enable_subsumption_prune=True,
        enable_residual_beam=True,
        enable_primitive_transfer_to_memory=True,
        inject_bloat_distractors=False,
    )
    assert rep["max_level"] >= 2
    kinds = {p.kind for p in lib.active_primitives()}
    assert "dag" in kinds
    assert "fixpoint" in kinds
    assert "tworeg" in kinds
    # Verify continuous PDE dialect (Laplacian & Biharmonic) was discovered alongside discrete Go
    tags = {p.dialect_tag for p in lib.active_primitives()}
    assert "discrete_reach" in tags
    assert "continuous_pde" in tags

    # Verify reversible checkpoint/rollback preserves exact library state
    lib.checkpoint("snap")
    before = {k: v.active for k, v in lib.v2_prims.items()}
    first_active = lib.active_primitives()[0].name
    lib.demote(first_active)
    assert not lib.v2_prims[first_active].active
    lib.rollback("snap")
    after = {k: v.active for k, v in lib.v2_prims.items()}
    assert before == after


def test_fixpoint_generalizes_unbounded_to_unseen_11x11_grid() -> None:
    device = resolve_device(prefer_cuda=True)
    lib, _ = build_multidomain_language(device, seed=42, enable_fixpoint=True, enable_subsumption_prune=True)
    rng = np.random.default_rng(777)
    sp_tr = _make_grid_reach_split(7, 12, None, rng, device, mask_prob=0.65)
    sp_cf = _make_grid_reach_split(7, 6, None, rng, device, mask_prob=0.65)
    sp_te_11 = _make_grid_reach_split(11, 12, None, rng, device, mask_prob=0.64)
    res = solve_residual_beam_gpu(sp_tr, sp_cf, sp_te_11, lib, budget_evals=240, enable_fixpoint_eval=True, seed=42)
    assert res.used_v2_prim is not None
    assert res.nrmse_te < 1e-4


def test_cross_task_primitive_transfer_speeds_up_tworeg_parity() -> None:
    device = resolve_device(prefer_cuda=True)
    lib, _ = build_multidomain_language(device, seed=42, enable_fixpoint=True, enable_primitive_transfer_to_memory=True)
    assert lib.has_discrete_step_primitive() is not None
    rng = np.random.default_rng(123)
    sp_tr = _make_parity_split(15, 14, rng, device)
    sp_cf = _make_parity_split(15, 6, rng, device)
    spec_cold, w_cold, n_cold, _ = discover_tworeg_parity_gpu(sp_tr, sp_cf, lib, use_promoted_step_transfer=False, seed=42)
    spec_xfer, w_xfer, n_xfer, step_nm = discover_tworeg_parity_gpu(sp_tr, sp_cf, lib, use_promoted_step_transfer=True, seed=42)
    assert spec_cold is not None and spec_xfer is not None
    assert step_nm is not None
    assert n_xfer < n_cold
    assert w_xfer < 0.30 * w_cold  # > 3.3x work speedup from primitive transfer!


def test_dialect_scoping_blocks_legacy_bloat_and_preserves_zero_null_fd() -> None:
    device = resolve_device(prefer_cuda=True)
    lib, _ = build_multidomain_language(device, seed=42, inject_bloat_distractors=True)
    suite = build_unseen_transfer_suite_v2(device, seed=42)
    t_alien = [t for t in suite if t.name == "T6_alien_pointwise_bloat_test"][0]
    t_null = [t for t in suite if t.name == "T8_structured_noise_null"][0]

    _, scoped_alien = lib.select_active_dialect(compute_dialect_context(t_alien.split_tr), enable_scoping=True)
    _, unpruned_alien = lib.select_active_dialect(compute_dialect_context(t_alien.split_tr), enable_scoping=False)
    assert len(scoped_alien) < len(unpruned_alien)
    # Zero legacy_bloat primitives should enter alien dialect
    assert all(p.dialect_tag != "legacy_bloat" for p in scoped_alien)

    res_null = solve_residual_beam_gpu(
        t_null.split_tr, t_null.split_cf, t_null.split_te, lib,
        budget_evals=280, enable_dialect_scoping=True, seed=42,
    )
    assert len(res_null.selected_exprs) == 0
