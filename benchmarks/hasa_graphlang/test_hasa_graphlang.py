"""Comprehensive unit test suite for SAN-GraphLang and 4-Tier HASA Recursive Synthesis."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from graphlang_core import (
    Expr,
    GType,
    GraphLangLibrary,
    GraphLangTypeError,
    SubroutineDef,
    expand_expr,
    extract_reusable_subroutines,
    parse_expr,
    parse_program,
    typecheck,
)
from graphlang_runtime import (
    RichGraph,
    eval_ast_frontier,
    pack_rich_graphs,
)
from graphlang_bytecode_vm import compile_frontier_to_vm, execute_vm_gpu


def _sample_triangle_graph() -> RichGraph:
    return RichGraph(
        n_nodes=5,
        edges=[(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)],
        node_states=np.array([1, 1, 1, 1, 1], dtype=np.int64),
        seed=0,
        node_feats=np.array([[10.0], [1.0], [2.0], [30.0], [4.0]]),
        edge_feats=np.array([[2.0], [1.0], [5.0], [3.0], [1.0]]),
    )


def _permute_graph(g: RichGraph, perm: np.ndarray) -> RichGraph:
    """Apply vertex bijection old_v -> perm[old_v]."""
    n = g.n_nodes
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n)
    new_edges = [(int(perm[u]), int(perm[v])) for u, v in g.edges]
    new_st = g.node_states[inv]
    new_nf = g.node_feats[inv] if g.node_feats is not None else None
    new_ef = g.edge_feats.copy() if g.edge_feats is not None else None
    new_seed = int(perm[g.seed]) if g.seed is not None else None
    return RichGraph(n, new_edges, new_st, seed=new_seed, node_feats=new_nf, edge_feats=new_ef, directed=g.directed)


def test_parser_pretty_roundtrip_and_reversible_expansion():
    src = """
    def hop($0: Node, $1: Node) -> Node { mul(agg_any(src($0)), $1) }
    def frontier($0: Node, $1: Node, $2: Node) -> Node { and_not(hop($0, $2), max($0, $1)) }
    def wave2($0: Node, $1: Node) -> Pair {
      fix(pair($0, zeros); $1 => pair(
        max(fst($0), frontier(max(snd($0), frontier(fst($0), snd($0), $1)), fst($0), $1)),
        max(snd($0), frontier(fst($0), snd($0), $1))
      ))
    }
    g_sum(mul(fst(wave2(seed, eq(1))), feat(0)))
    """
    lib, prog = parse_program(src)
    assert typecheck(prog, lib) == GType.SCALAR
    # Roundtrip pretty-printing
    re_src = "\n".join(d.pretty_def() for d in lib.defs.values()) + "\n" + prog.pretty()
    lib2, prog2 = parse_program(re_src)
    assert prog2 == prog

    # Exact semantic equivalence between compressed subroutine call & expanded elementary AST!
    b = pack_rich_graphs([_sample_triangle_graph()], (0, 1))
    v_comp, ok_c, _ = eval_ast_frontier([prog], b, lib, backend="cpu")
    exp_prog = expand_expr(prog, lib)
    assert typecheck(exp_prog, GraphLangLibrary()) == GType.SCALAR
    v_exp, ok_e, _ = eval_ast_frontier([exp_prog], b, GraphLangLibrary(), backend="cpu")
    assert ok_c[0, 0] and ok_e[0, 0]
    np.testing.assert_allclose(v_comp, v_exp, atol=1e-12)
    assert abs(v_comp[0, 0] - 40.0) < 1e-9


def test_static_typechecker_rejects_ill_typed_programs():
    lib = GraphLangLibrary()
    with pytest.raises(GraphLangTypeError):
        # Cannot pass Edge directly to Node unary op `abs`
        typecheck(parse_expr("abs(edge_feat(0))"), lib)
    with pytest.raises(GraphLangTypeError):
        # Cannot call `fst` on a Node
        typecheck(parse_expr("fst(seed)"), lib)
    with pytest.raises(GraphLangTypeError):
        # Cannot pass Node directly to Edge aggregation `agg_sum`
        typecheck(parse_expr("agg_sum(seed)"), lib)
    with pytest.raises(GraphLangTypeError):
        # Fixpoint body type (Pair) mismatches init type (Node)
        typecheck(parse_expr("fix(seed => pair($0, zeros))"), lib)


def test_permutation_invariance_across_node_edge_pair_programs():
    g0 = _sample_triangle_graph()
    rng = np.random.default_rng(42)
    perm = rng.permutation(g0.n_nodes)
    g1 = _permute_graph(g0, perm)
    b = pack_rich_graphs([g0, g1], (0, 1))

    src = """
    def hop($0: Node, $1: Node) -> Node { mul(agg_any(src($0)), $1) }
    def frontier($0: Node, $1: Node, $2: Node) -> Node { and_not(hop($0, $2), max($0, $1)) }
    def relax($0: Node, $1: Edge) -> Node { min($0, agg_min(e_add(src($0), $1))) }
    def wave2($0: Node, $1: Node) -> Pair {
      fix(pair($0, zeros); $1 => pair(
        max(fst($0), frontier(max(snd($0), frontier(fst($0), snd($0), $1)), fst($0), $1)),
        max(snd($0), frontier(fst($0), snd($0), $1))
      ))
    }
    g_sum(mul(fst(wave2(seed, eq(1))), feat(0)))
    """
    lib, p_wave = parse_program(src)
    p_bf = parse_expr("g_sum(fix(inf_mask(seed); edge_feat(0) => relax($0, $1)))")
    p_curl = parse_expr("eg_max(e_abs(e_sub(edge_diff(feat(0)), edge_feat(0))))")
    p_flux = parse_expr("at_seed(agg_sum(e_mul(edge_diff(feat(0)), edge_feat(0))))")

    vals, ok, _ = eval_ast_frontier([p_wave, p_bf, p_curl, p_flux], b, lib, backend="cpu")
    assert np.all(ok)
    np.testing.assert_allclose(vals[0], vals[1], atol=1e-10)


def test_batch_independence_and_rtx3060_gpu_parity():
    assert torch.cuda.is_available(), "CUDA GPU required"
    g0 = _sample_triangle_graph()
    huge = RichGraph(
        n_nodes=90,
        edges=[(i, (i + 1) % 90) for i in range(90)],
        node_states=np.ones(90, dtype=np.int64),
        seed=0,
        node_feats=np.full((90, 1), 77.0),
        edge_feats=np.full((90, 1), 3.0),
    )
    b_alone = pack_rich_graphs([g0], (0, 1))
    b_mixed = pack_rich_graphs([huge, g0], (0, 1))

    src = """
    def hop($0: Node, $1: Node) -> Node { mul(agg_any(src($0)), $1) }
    def frontier($0: Node, $1: Node, $2: Node) -> Node { and_not(hop($0, $2), max($0, $1)) }
    def relax($0: Node, $1: Edge) -> Node { min($0, agg_min(e_add(src($0), $1))) }
    g_sum(fix(inf_mask(seed); edge_feat(0) => relax($0, $1)))
    """
    lib, p_bf = parse_program(src)
    p_wave = parse_expr(
        "g_sum(mul(fst(fix(pair(seed, zeros); eq(1) => pair("
        "max(fst($0), frontier(max(snd($0), frontier(fst($0), snd($0), $1)), fst($0), $1)),"
        "max(snd($0), frontier(fst($0), snd($0), $1))))), feat(0)))"
    )
    p_ppr = parse_expr("g_sum(fix(seed; seed => damp_mix($1, agg_mean(src($0)), 0.75)))")
    progs = [p_bf, p_wave, p_ppr]

    va_c, oka_c, _ = eval_ast_frontier(progs, b_alone, lib, backend="cpu")
    vm_c, okm_c, _ = eval_ast_frontier(progs, b_mixed, lib, backend="cpu")
    va_g, oka_g, _ = eval_ast_frontier(progs, b_alone, lib, backend="gpu_fp64")
    vm_g, okm_g, _ = eval_ast_frontier(progs, b_mixed, lib, backend="gpu_fp64")
    vm_g32, okm_g32, _ = eval_ast_frontier(progs, b_mixed, lib, backend="gpu_fp32")

    np.testing.assert_allclose(va_c[0], vm_c[1], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(va_g[0], vm_g[1], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(vm_g[1], vm_c[1], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(vm_g32[1], vm_c[1], atol=1e-4, rtol=1e-4)
    assert np.array_equal(oka_c[0], okm_c[1])
    assert np.array_equal(oka_g[0], okm_g[1])
    assert np.array_equal(okm_g32[1], okm_c[1])


def test_oscillation_and_divergence_rejected_cpu_and_gpu():
    assert torch.cuda.is_available()
    b = pack_rich_graphs([_sample_triangle_graph()], (0, 1))
    progs = [
        parse_expr("g_sum(fix(seed => sub(ones, $0)))"),          # period-2 toggle
        parse_expr("g_sum(fix(feat(0) => neg($0)))"),             # period-2 sign flip
        parse_expr("g_sum(fix(ones => add($0, $0)))"),            # exponential divergence
        parse_expr("g_sum(fix(seed; seed => damp_mix($1, agg_mean(src($0)), 0.70)))"),  # convergent
    ]
    _, ok_c, _ = eval_ast_frontier(progs, b, GraphLangLibrary(), backend="cpu")
    _, ok_g, _ = eval_ast_frontier(progs, b, GraphLangLibrary(), backend="gpu_fp64")
    assert list(ok_c[0]) == [False, False, False, True]
    assert list(ok_g[0]) == [False, False, False, True]


def test_autonomous_anti_unification_extracts_valid_typed_subroutines():
    lib = GraphLangLibrary()
    solved = [
        ("t1", parse_expr("g_sum(fix(seed; eq(1) => max($0, mul(agg_any(src($0)), $1))))")),
        ("t2", parse_expr("at_seed(sub(feat(0), agg_mean(src(feat(0)))))")),
        ("t3", parse_expr("g_sum(min(inf_mask(seed), agg_min(e_add(src(inf_mask(seed)), edge_feat(0)))))")),
    ]
    subs = extract_reusable_subroutines(solved, lib, level=1)
    assert len(subs) >= 3
    for s in subs:
        lib.register(s)
        env = {i: t for i, t in enumerate(s.arg_types)}
        assert typecheck(s.body, lib, env) == s.ret_type


def test_floyd_period3_and_neg_cycle_witness_cpu_gpu_vm():
    assert torch.cuda.is_available()
    g_neg = RichGraph(
        n_nodes=5,
        edges=[(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)],
        node_states=np.ones(5, dtype=np.int64),
        seed=0,
        node_feats=np.ones((5, 1)),
        edge_feats=np.array([[1.0], [1.0], [-3.0], [2.0], [1.0]]),
        directed=True,
    )
    g_pos = RichGraph(
        n_nodes=5,
        edges=[(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)],
        node_states=np.ones(5, dtype=np.int64),
        seed=0,
        node_feats=np.ones((5, 1)),
        edge_feats=np.array([[1.0], [1.0], [3.0], [2.0], [1.0]]),
        directed=True,
    )
    b = pack_rich_graphs([g_neg, g_pos], (1,))
    p3 = parse_expr("g_sum(fix(zeros => step_mod3($0)))")
    p_nc = parse_expr("g_max(neg_cycle_witness(inf_mask(seed), edge_feat(0)))")
    progs = [p3, p_nc]

    vc, okc, _ = eval_ast_frontier(progs, b, backend="cpu")
    vg, okg, _ = eval_ast_frontier(progs, b, backend="gpu_fp64")
    vm = compile_frontier_to_vm(progs)
    vvm, okvm, _ = execute_vm_gpu(vm, b, dtype=torch.float64)

    # Period-3 oscillation must be rejected across ALL 3 engines!
    assert (not np.any(okc[:, 0])) and (not np.any(okg[:, 0])) and (not np.any(okvm[:, 0]))
    # Negative cycle detected on graph 0 (1.0), absent on graph 1 (0.0) across ALL 3 engines!
    np.testing.assert_allclose(vc[:, 1], [1.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(vg[:, 1], [1.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(vvm[:, 1], [1.0, 0.0], atol=1e-9)


def test_triple_mod3_wave_and_vm_exact_equivalence():
    assert torch.cuda.is_available()
    src = """
    def hop($0: Node, $1: Node) -> Node { mul(agg_any(src($0)), $1) }
    def front($0: Node, $1: Node, $2: Node) -> Node { and_not(hop($0, $2), max($0, $1)) }
    g_sum(t0(fix(triple(seed, zeros, zeros); ones => triple(
      max(t0($0), front(max(t2($0), front(max(t1($0), front(t0($0), max(t1($0), t2($0)), $1)), max(t0($0), t2($0)), $1)), max(t0($0), max(t1($0), front(t0($0), max(t1($0), t2($0)), $1))), $1)),
      max(t1($0), front(t0($0), max(t1($0), t2($0)), $1)),
      max(t2($0), front(max(t1($0), front(t0($0), max(t1($0), t2($0)), $1)), max(t0($0), t2($0)), $1))
    ))))
    """
    lib, prog = parse_program(src)
    g0 = RichGraph(6, [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (4, 5)], np.ones(6, dtype=np.int64), seed=0)
    # Distances from 0: d(0)=0, d(1)=1, d(2)=1, d(3)=2, d(4)=3, d(5)=4 -> d%3==0 are {0, 4} -> count 2.0!
    b = pack_rich_graphs([g0], (1,))
    vc, okc, _ = eval_ast_frontier([prog], b, lib, backend="cpu")
    vm = compile_frontier_to_vm([prog], lib)
    vvm, okvm, _ = execute_vm_gpu(vm, b, dtype=torch.float64)
    assert okc[0, 0] and okvm[0, 0]
    assert abs(vc[0, 0] - 2.0) < 1e-9
    np.testing.assert_allclose(vvm, vc, atol=1e-12)
