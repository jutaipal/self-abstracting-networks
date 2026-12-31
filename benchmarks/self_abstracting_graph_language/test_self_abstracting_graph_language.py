"""Unit & regression tests for Self-Abstracting Recursive Graph Programming Language."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from graph_lang import (
    LanguageLibrary,
    build_apply_op,
    extract_candidate_subgraphs,
    make_arg_program,
    rewrite_program_with_primitive,
)
from gpu_executor import (
    GraphDatasetSplit,
    eval_programs_batched_gpu,
    eval_single_program,
    hypersphere_score_batch_gpu,
    resolve_device,
)
from hasa_lang_learner import HASAGraphProgramSolver, LanguageLearner, SearchPolicyLearner
from tasks import build_graph_task


def test_recursive_promotion_inline_expand_and_reversible_demote():
    lib = LanguageLibrary()
    x0 = make_arg_program(0, arity=2)
    x1 = make_arg_program(1, arity=2)

    # Level-1 primitive: P1_LAP(u) = SUB(NBR_MEAN(u), u)
    lap_body = build_apply_op("SUB", [build_apply_op("NBR_MEAN", [x0], 2), x0], 2)
    p1 = lib.promote(lap_body, name="P1_LAP")
    assert p1.level == 1 and p1.arity == 1

    # Level-2 primitive calling Level-1: P2_BIH(u) = P1_LAP(P1_LAP(u))
    bih_body = build_apply_op("P1_LAP", [build_apply_op("P1_LAP", [x0], 2)], 2)
    p2 = lib.promote(bih_body, name="P2_BIH")
    assert p2.level == 2 and p2.arity == 1

    # Level-3 primitive calling Level-2 and Level-1: P3_COUPLED(u, v) = MUL(P2_BIH(u), P1_LAP(v))
    l3_body = build_apply_op("MUL", [build_apply_op("P2_BIH", [x0], 2), build_apply_op("P1_LAP", [x1], 2)], 2)
    p3 = lib.promote(l3_body, name="P3_COUPLED")
    assert p3.level == 3 and p3.arity == 2
    assert lib.max_level() == 3

    # Numerical bit-for-bit equivalence across Level-3, full Level-0 inline_expand, and reversible demote!
    tb = build_graph_task("T4_biharmonic_curvature", seed=7)
    dev = resolve_device(prefer_cuda=True)
    sp = GraphDatasetSplit.from_numpy(tb.A_te[:4], tb.X_te[:4], tb.y_te[:4], dev)

    out_l3 = eval_single_program(p3.body, sp, lib)
    out_l0 = eval_single_program(lib.inline_expand(p3.body), sp, LanguageLibrary())
    assert float(torch.max(torch.abs(out_l3 - out_l0)).item()) < 1e-6

    # Batched GPU execution matches single execution identically
    batched = eval_programs_batched_gpu([p1.body, p2.body, p3.body], sp, lib)
    assert batched.shape == (3, 4, 25)
    assert float(torch.max(torch.abs(batched[2] - out_l3)).item()) < 1e-6

    # Reversible demote() + checkpoint/rollback
    lib.checkpoint("full_l3")
    rewritten = lib.demote("P2_BIH", archived_programs=[p3.body])
    assert "P2_BIH" not in lib.primitives
    out_after_demote = eval_single_program(rewritten[0], sp, lib)
    assert float(torch.max(torch.abs(out_l3 - out_after_demote)).item()) < 1e-6
    lib.rollback("full_l3")
    assert "P2_BIH" in lib.primitives

    # Subgraph extraction + rewrite compresses code bits
    subs = extract_candidate_subgraphs(lib.inline_expand(p2.body), min_ops=2, max_ops=4, max_arity=1)
    assert any(s.canonical_key() == lap_body.canonical_key() for s in subs)
    rew_p = rewrite_program_with_primitive(lib.inline_expand(p2.body), p1)
    assert "P1_LAP" in rew_p.to_expr()


def test_graph_hypersphere_subtraction_zeroes_pure_noise_and_passes_signal():
    dev = resolve_device(prefer_cuda=True)
    torch.manual_seed(11)
    B, N = 256, 600
    # Pure noise: 256 independent Gaussian candidate subroutines vs independent Gaussian noise target
    cand = torch.randn((B, N), device=dev)
    resid = torch.randn((N,), device=dev)
    Q = torch.ones((N, 1), device=dev) / np.sqrt(N)

    clean_gain, _, shrink = hypersphere_score_batch_gpu(
        cand, resid, Q, enable_hypersphere=True, sphere_gamma=1.6, delta_fwer=0.05
    )
    assert float(torch.max(clean_gain).item()) == 0.0
    assert float(torch.max(shrink).item()) == 0.0

    # Inject genuine signal in candidate 0 -> pierces outside hypersphere cleanly!
    resid_sig = 2.0 * cand[0] + 0.3 * resid
    clean_sig, _, shrink_sig = hypersphere_score_batch_gpu(
        cand, resid_sig, Q, enable_hypersphere=True, sphere_gamma=1.6, delta_fwer=0.05
    )
    assert float(clean_sig[0].item()) > 0.0
    assert float(shrink_sig[0].item()) > 0.7
    # Pure noise distractors (1..B-1) remain zeroed!
    assert float(torch.mean((shrink_sig[1:] == 0.0).float()).item()) > 0.98


def test_null_zero_false_discoveries_and_pointwise_negative_control():
    dev = resolve_device(prefer_cuda=True)
    lib = LanguageLibrary()
    pol = SearchPolicyLearner(enabled=True)
    solver = HASAGraphProgramSolver(device=dev, candidates_per_round=128, max_rounds=3, enable_hypersphere=True, seed=42)

    # Pure null -> 0 terms accepted
    tb_null = build_graph_task("U5_pure_noise_null", seed=42)
    sr_null = solver.solve(tb_null, lib, pol)
    assert len(sr_null.best_model.terms) == 0
    assert sr_null.hypersphere_zeroed_frac > 0.95

    # Pointwise negative control -> exact local terms, 0 graph ops used!
    tb_pw = build_graph_task("U4_unseen_pointwise_nonrec", seed=42)
    sr_pw = solver.solve(tb_pw, lib, pol)
    assert sr_pw.test_rmse < 0.25
    assert all(not lib.program_uses_graph(t) for t in sr_pw.best_model.terms)
