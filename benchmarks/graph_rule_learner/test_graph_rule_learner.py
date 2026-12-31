"""Unit & scientific invariant tests for SAN Learnable Graph-Writing Rules."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from graph_rule_learner.active_query import QueryDomainSpec, run_active_disambiguation
from graph_rule_learner.graph_ir import (
    ComputationalGraph,
    Expr,
    GraphBatch,
    GraphInstance,
    MacroDef,
    MacroLibrary,
    anti_unify,
    certify_fixpoint_admissibility,
    detect_repeated_endomorphisms,
    evaluate_expr,
    fit_leashed_graph,
)
from graph_rule_learner.graph_writer import SANGraphWriter
from graph_rule_learner.meta_policy import (
    DESCRIPTOR_NAMES,
    GraphWritingPolicy,
    RedPlentyTransferMixer,
)


def _sample_small_graphs(seed: int = 7, n_graphs: int = 20) -> GraphBatch:
    rng = np.random.default_rng(seed)
    insts = []
    for _ in range(n_graphs):
        n = 10
        edges = [(i, i + 1) for i in range(n - 1)] + [(0, 4), (2, 7), (5, 9)]
        st = rng.choice((-1, 0, 1), size=n).astype(np.int64)
        s = int(rng.integers(0, n))
        st[s] = 1
        nf = rng.uniform(0.2, 1.5, size=(n, 1))
        insts.append(GraphInstance(n, edges, st, seed=s, node_feats=nf))
    return GraphBatch.from_instances(insts, observed_states=(-1, 0, 1), keep_instances=True)


def test_isomorphism_permutation_invariance() -> None:
    """Permuting node indices must leave atomic, macro, and FixPoint predictions invariant."""
    rng = np.random.default_rng(123)
    n = 12
    edges = [(i, (i + 1) % n) for i in range(n)] + [(0, 5), (3, 8)]
    st = np.array([1, 1, 0, -1, 1, 1, 0, 0, -1, 1, 0, 1], dtype=np.int64)
    nf = rng.uniform(0.1, 2.0, size=(n, 1))
    g1 = GraphInstance(n, edges, st, seed=0, node_feats=nf)

    perm = rng.permutation(n)
    inv_p = np.argsort(perm)
    edges_p = [(int(inv_p[u]), int(inv_p[v])) for u, v in edges]
    g2 = GraphInstance(n, edges_p, st[perm], seed=int(inv_p[0]), node_feats=nf[perm])

    b1 = GraphBatch.from_instances([g1], observed_states=(-1, 0, 1))
    b2 = GraphBatch.from_instances([g2], observed_states=(-1, 0, 1))

    lib = MacroLibrary()
    m1 = MacroDef("M1", Expr("or", (Expr("slot", (), 0), Expr("mul", (Expr("nbr_any", (Expr("slot", (), 0),)), Expr("slot", (), 1))))), 2, True, True, "tarski_lattice")
    m2 = MacroDef("M2", Expr("damp_mix", (Expr("slot", (), 1), Expr("nbr_mean", (Expr("slot", (), 0),))), "gamma"), 2, True, True, "banach_contraction", "gamma")
    lib.add(m1)
    lib.add(m2)

    exprs = [
        Expr("sum", (Expr("mul", (Expr("and_not", (Expr("nbr_any", (Expr("fixpoint", (Expr("seed"), Expr("eq_seed")), "M1"),)), Expr("fixpoint", (Expr("seed"), Expr("eq_seed")), "M1"))), Expr("eq_state", (), 0))),)),
        Expr("sum", (Expr("mul", (Expr("fixpoint", (Expr("seed"), Expr("seed")), "M2"), Expr("node_feat", (), 0))),)),
        Expr("max", (Expr("nbr_max", (Expr("node_feat", (), 0),)),)),
    ]
    for e in exprs:
        v1 = evaluate_expr(e, b1, lib=lib, params={"gamma": 0.65})
        v2 = evaluate_expr(e, b2, lib=lib, params={"gamma": 0.65})
        np.testing.assert_allclose(v1, v2, atol=1e-10)


def test_neutral_leash_function_preservation() -> None:
    """Appending a branch with zero weight reproduces the prior computational graph identically."""
    b = _sample_small_graphs(seed=11, n_graphs=15)
    br1 = (Expr("sum", (Expr("nbr_any", (Expr("seed"),)),)),)
    g1 = ComputationalGraph(branches=br1, weights=np.array([1.5]), bias=np.array([0.2]))
    br2 = br1 + (Expr("sum", (Expr("nbr_sum", (Expr("ones"),)),)),)
    g2 = ComputationalGraph(branches=br2, weights=np.array([1.5, 0.0]), bias=np.array([0.2]))
    np.testing.assert_allclose(g1.predict(b), g2.predict(b), atol=1e-12)


def test_tarski_banach_and_divergent_certification() -> None:
    """Tarski lattice & Banach contraction pass certification; divergent nbr_sum is rejected."""
    b = _sample_small_graphs(seed=19, n_graphs=16)

    m_tarski = MacroDef("MT", Expr("or", (Expr("slot", (), 0), Expr("mul", (Expr("nbr_any", (Expr("slot", (), 0),)), Expr("slot", (), 1))))), 2)
    ok_t, mode_t, _ = certify_fixpoint_admissibility(m_tarski, Expr("seed"), (Expr("eq_seed"),), b)
    assert ok_t and mode_t == "tarski_lattice"

    m_banach = MacroDef("MB", Expr("damp_mix", (Expr("slot", (), 1), Expr("nbr_mean", (Expr("slot", (), 0),))), "gamma"), 2, uses_param="gamma")
    ok_b, mode_b, _ = certify_fixpoint_admissibility(m_banach, Expr("seed"), (Expr("seed"),), b, params={"gamma": 0.6})
    assert ok_b and mode_b == "banach_contraction"

    m_div = MacroDef("MD", Expr("nbr_sum", (Expr("slot", (), 0),)), 1)
    ok_d, mode_d, _ = certify_fixpoint_admissibility(m_div, Expr("seed"), (), b)
    assert (not ok_d) and mode_d == "none"


def test_repetition_detection_and_anti_unification() -> None:
    """DAG compressor detects F(F(seed)) autonomously and Plotkin anti-unification abstracts slots."""
    s = Expr("seed")
    m = Expr("eq_seed")
    h1 = Expr("or", (s, Expr("mul", (Expr("nbr_any", (s,)), m))))
    h2 = Expr("or", (h1, Expr("mul", (Expr("nbr_any", (h1,)), m))))
    out = Expr("sum", (Expr("mul", (Expr("and_not", (Expr("nbr_any", (h2,)), h2)), Expr("eq_state", (), 0))),))

    reps = detect_repeated_endomorphisms(out)
    assert len(reps) >= 1
    outer_chain, body, base_init, ctx, k = reps[0]
    assert outer_chain == h2
    assert base_init == s
    assert ctx == (m,)
    assert k == 2
    assert body == Expr("or", (Expr("slot", (), 0), Expr("mul", (Expr("nbr_any", (Expr("slot", (), 0),)), Expr("slot", (), 1)))))

    # Anti-unify two different state masks
    e1 = Expr("mul", (Expr("nbr_any", (s,)), Expr("eq_state", (), 0)))
    e2 = Expr("mul", (Expr("nbr_any", (s,)), Expr("eq_state", (), -1)))
    gen, pairs = anti_unify(e1, e2)
    assert gen == Expr("mul", (Expr("nbr_any", (s,)), Expr("slot", (), 0)))
    assert pairs == [(Expr("eq_state", (), 0), Expr("eq_state", (), -1))]


def test_red_plenty_rejects_inverted_prior() -> None:
    """Red Plenty Kantorovich mixer rejects an inverted/misspecified meta-policy (`alpha -> 0`)."""
    bad_pol = GraphWritingPolicy(weights={"corr_sq": -5.0, "frontier_corr": -3.0})
    mixer = RedPlentyTransferMixer(bad_pol)
    rng = np.random.default_rng(9)
    X = rng.uniform(0, 1, size=(12, len(DESCRIPTOR_NAMES)))
    idx_c = DESCRIPTOR_NAMES.index("corr_sq")
    gains = 10.0 * X[:, idx_c] + rng.normal(0, 0.2, 12)
    alpha = mixer.update(X, gains)
    assert mixer.prior_rejected and alpha == 0.0


def test_null_noise_zero_false_discoveries() -> None:
    """On pure i.i.d. noise independent of graph structure, SAN must accept 0 edits."""
    rng = np.random.default_rng(4242)
    b_tr = _sample_small_graphs(seed=100, n_graphs=120)
    b_va = _sample_small_graphs(seed=200, n_graphs=120)
    y_tr = rng.normal(0.0, 1.0, 120)
    y_va = rng.normal(0.0, 1.0, 120)
    w = SANGraphWriter(mode="level2_scratch", eval_budget_per_round=8, max_rounds=3, use_pioneer=True, seed=42)
    res = w.fit("null_test", b_tr, y_tr, b_va, y_va)
    assert len(res.model.branches) == 0, f"False discovery on pure noise: {res.model.describe()}"


def test_active_disambiguation_separates_bounded_vs_recursive() -> None:
    """Active query synthesizer separates depth-2 vs FixPoint in 1 query without hand-crafted pool."""
    lib = MacroLibrary()
    m1 = MacroDef("M1", Expr("or", (Expr("slot", (), 0), Expr("mul", (Expr("nbr_any", (Expr("slot", (), 0),)), Expr("slot", (), 1))))), 2, True, True, "tarski_lattice")
    lib.add(m1)
    h_b = Expr("macro_call", (Expr("macro_call", (Expr("seed"), Expr("eq_seed")), "M1"), Expr("eq_seed")), "M1")
    h_r = Expr("fixpoint", (Expr("seed"), Expr("eq_seed")), "M1")
    m_b = ComputationalGraph((Expr("sum", (h_b,)),), np.array([1.0]), np.array([0.0]), lib=lib, name="bounded_2")
    m_r = ComputationalGraph((Expr("sum", (h_r,)),), np.array([1.0]), np.array([0.0]), lib=lib, name="recursive")

    from graph_rule_learner.tasks import oracle_comp_size
    spec = QueryDomainSpec(mode="general_graph", n_nodes_range=(8, 14), observed_states=(-1, 0, 1))
    # True = recursive
    d1 = run_active_disambiguation([m_b, m_r], lambda g: oracle_comp_size(g, None, True), spec, query_budget=1, strategy="active", seed=5)
    assert d1.resolved and d1.selected_index == 1
    # True = bounded 2-hop (recursion WRONG!)
    d2 = run_active_disambiguation([m_b, m_r], lambda g: oracle_comp_size(g, 2, True), spec, query_budget=1, strategy="active", seed=5)
    assert d2.resolved and d2.selected_index == 0


if __name__ == "__main__":
    for fn in [
        test_isomorphism_permutation_invariance,
        test_neutral_leash_function_preservation,
        test_tarski_banach_and_divergent_certification,
        test_repetition_detection_and_anti_unification,
        test_red_plenty_rejects_inverted_prior,
        test_null_noise_zero_false_discoveries,
        test_active_disambiguation_separates_bounded_vs_recursive,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL 7/7 INVARIANT TESTS PASSED.")
