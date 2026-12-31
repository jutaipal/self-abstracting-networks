"""Unit tests for reversible subspace reopening and GPU-batched graph program synthesis."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
GRAN_DIR = THIS_DIR.parents[1] / "benchmarks" / "granularity_abstraction"
for p in (str(THIS_DIR), str(GRAN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from subspace_reopening import (
    basis,
    fit_reopen_san,
    generate_astra_case,
    generate_equal_dim_overlap_case,
    rotate_hadamard,
)
from gpu_graph_synthesis import (
    _build_replay_candidates,
    _cpu_base_fields,
    eval_frontier_batched_cpu,
    eval_frontier_batched_gpu,
    eval_single_program_cpu,
    pack_graphs,
    run_batch_independence_audit,
)
from granularity_tasks import build_granularity_transfer_suite as build_transfer_suite


def test_hadamard_preserves_exact_gram_matrix():
    rng = np.random.default_rng(12345)
    for n in (16, 32, 48, 54):
        x = rng.normal(size=(n, 32))
        y = rotate_hadamard(x, rng)
        np.testing.assert_allclose(y.T @ y, x.T @ x, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(np.sum(y * y), np.sum(x * x), atol=1e-10, rtol=1e-10)


def test_reopen_san_reversibility_and_matched_control_safety():
    # Equal-dim disjoint must split cleanly into two 8D subspaces with exact reversibility
    tr, va, te, te_dims, _, _ = generate_equal_dim_overlap_case(85001, "equal_dim_disjoint")
    mdl = fit_reopen_san(tr, va, seed=85001, use_hadamard_gate=True)
    pred, _, _ = mdl.predict_and_verify_reversibility(te, verify=True)
    assert float(np.mean(pred == te_dims)) >= 0.95

    # Equal-dim matched 16D Gaussian control must NOT falsely split
    tr_c, va_c, te_c, te_dims_c, _, _ = generate_equal_dim_overlap_case(85001, "equal_dim_matched_ctrl")
    mdl_c = fit_reopen_san(tr_c, va_c, seed=85001, use_hadamard_gate=True)
    pred_c, comp_c, _ = mdl_c.predict_and_verify_reversibility(te_c, verify=True)
    assert len(np.unique(pred_c[pred_c > 0])) == 1
    assert len(np.unique(comp_c[comp_c >= 0])) == 1
    assert float(np.mean(pred_c == te_dims_c)) == 1.0


def test_reopen_san_rescues_cross_without_hurting_nested():
    for case in ("nested", "cross"):
        tr, va, te, truth = generate_astra_case(84001, case)
        mdl = fit_reopen_san(tr, va, seed=84001, use_hadamard_gate=True)
        pred, _, _ = mdl.predict_and_verify_reversibility(te, verify=True)
        assert float(np.mean(pred == truth)) >= 0.95


def test_gpu_batch_independence_exact():
    assert torch.cuda.is_available(), "RTX 3060 CUDA device required for GPU tests"
    res = run_batch_independence_audit(seed=7070)
    assert res["passed"], f"Batch independence failed: {res}"
    assert res["cpu_max_abs_diff"] == 0.0
    assert res["gpu_fp64_max_abs_diff"] <= 1e-12
    assert res["cpu_convergence_exact_match"] is True
    assert res["gpu_fp64_convergence_exact_match"] is True


def test_exact_replay_parity_scalar_vec_gpu():
    assert torch.cuda.is_available()
    transfer = build_transfer_suite(seed=7070)
    g12 = next(t for t in transfer if t.task_id == "G12_wall_3hop_double_dark")
    obs = tuple(int(s) for s in g12.train_batch.observed_states)
    batch = pack_graphs(g12.train_batch.instances[:32], obs)
    progs = _build_replay_candidates(obs, 24)

    base = _cpu_base_fields(batch)
    sc_v = np.column_stack([eval_single_program_cpu(p, batch, base)[0] for p in progs])
    vec_v, vec_c = eval_frontier_batched_cpu(progs, batch)
    g64_v, g64_c, _ = eval_frontier_batched_gpu(progs, batch, dtype=torch.float64)
    g32_v, g32_c, _ = eval_frontier_batched_gpu(progs, batch, dtype=torch.float32)

    np.testing.assert_allclose(vec_v, sc_v, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(g64_v, vec_v, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(g32_v, vec_v, atol=1e-4, rtol=1e-4)
    assert np.array_equal(g64_c, vec_c)
    assert np.array_equal(g32_c, vec_c)
