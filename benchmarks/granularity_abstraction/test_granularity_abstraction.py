"""Unit & scientific invariant tests for Granularity of Abstraction & Dark-Valley Discovery."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from granularity_abstraction.dark_valley_search import DarkValleyGraphWriter
from granularity_abstraction.granularity_learner import rewrite_with_library
from granularity_abstraction.granularity_tasks import (
    oracle_bridge_121,
    oracle_even_parity,
    oracle_laplacian_at_seed,
)
from granularity_abstraction.ir import (
    Expr,
    GranularLibrary,
    GranularMacro,
    GraphBatch,
    GraphInstance,
    certify_fixpoint_admissibility,
    detect_arbitrary_granularity_repetitions,
    evaluate_expr,
)
from graph_rule_learner.tasks import _gen_tree_edges


def test_tuple_tarski_and_laplacian_rejection() -> None:
    """2-channel tuple parity block is certified `tarski_tuple`; Laplacian `sub(x, nbr_mean(x))` is rejected!"""
    rng = np.random.default_rng(7)
    insts = [
        GraphInstance(12, _gen_tree_edges(12, rng), np.where(rng.random(12) < 0.7, 1, 0), seed=0, node_feats=rng.normal(0, 1, (12, 1)))
        for _ in range(12)
    ]
    for g in insts:
        g.node_states[0] = 1
    batch = GraphBatch.from_instances(insts, observed_states=(0, 1))

    # 1. Coupled 2-channel pair endomorphism -> tarski_tuple admissible!
    p = Expr("slot", (), 0)
    m = Expr("slot", (), 1)
    a, b = Expr("fst", (p,)), Expr("snd", (p,))
    v0 = Expr("or", (a, b))
    bn = Expr("or", (b, Expr("and_not", (Expr("mul", (Expr("nbr_any", (a,)), m)), v0))))
    v1 = Expr("or", (a, bn))
    an = Expr("or", (a, Expr("and_not", (Expr("mul", (Expr("nbr_any", (bn,)), m)), v1))))
    p_macro = GranularMacro("P1", Expr("pair", (an, bn)), 2, 13, 2, True, True)
    ok_p, mode_p, _ = certify_fixpoint_admissibility(p_macro, Expr("pair", (Expr("seed"), Expr("zeros"))), (Expr("eq_seed"),), batch)
    assert ok_p and mode_p == "tarski_tuple", f"Expected tarski_tuple, got {(ok_p, mode_p)}"

    # Verify exact parity agreement on all 12 trees!
    lib = GranularLibrary({"P1": p_macro})
    p_macro.is_fixpoint_admissible = True
    fp_e = Expr("sum", (Expr("mul", (Expr("fst", (Expr("fixpoint", (Expr("pair", (Expr("seed"), Expr("zeros"))), Expr("eq_seed")), "P1"),)), Expr("node_feat", (), 0))),))
    preds = evaluate_expr(fp_e, batch, lib=lib)
    truth = np.array([oracle_even_parity(g, True) for g in insts])
    np.testing.assert_allclose(preds, truth, atol=1e-10)

    # 2. Granularity-5 scalar 2-hop bridge macro -> tarski_lattice admissible AND exact on trees!
    m5 = GranularMacro(
        "M5",
        Expr("or", (Expr("slot", (), 0), Expr("mul", (Expr("nbr_any", (Expr("mul", (Expr("nbr_any", (Expr("slot", (), 0),)), Expr("slot", (), 1))),)), Expr("slot", (), 2))))),
        3, 5, 2, True, False,
    )
    ok5, mode5, _ = certify_fixpoint_admissibility(m5, Expr("seed"), (Expr("eq_seed"), Expr("eq_seed")), batch)
    assert ok5 and mode5 == "tarski_lattice"
    lib5 = GranularLibrary({"M5": m5})
    fp5 = Expr("sum", (Expr("mul", (Expr("fixpoint", (Expr("seed"), Expr("eq_seed"), Expr("eq_seed")), "M5"), Expr("node_feat", (), 0))),))
    np.testing.assert_allclose(evaluate_expr(fp5, batch, lib=lib5), truth, atol=1e-10)

    # 3. Laplacian `sub($0, nbr_mean($0))` -> collapses to 0, so certified INADMISSIBLE!
    mlap = GranularMacro("ML", Expr("sub", (Expr("slot", (), 0), Expr("nbr_mean", (Expr("slot", (), 0),)))), 1, 2, 1, True, False)
    okl, model, _ = certify_fixpoint_admissibility(mlap, Expr("node_feat", (), 0), (), batch)
    assert (not okl) and model == "none"


def test_arbitrary_granularity_repetition_detector() -> None:
    """Detects g=5 repeated 2-hop bridge block and g=2 repeated Laplacian cleanly."""
    s = Expr("seed")
    m1, m2 = Expr("eq_state", (), 2), Expr("eq_seed")
    h1 = Expr("or", (s, Expr("mul", (Expr("nbr_any", (Expr("mul", (Expr("nbr_any", (s,)), m1)),)), m2))))
    h2 = Expr("or", (h1, Expr("mul", (Expr("nbr_any", (Expr("mul", (Expr("nbr_any", (h1,)), m1)),)), m2))))
    reps = detect_arbitrary_granularity_repetitions(Expr("sum", (h2,)))
    assert len(reps) >= 1
    outer, body, base, ctx, k, g = reps[0]
    assert outer == h2 and base == s and k == 2 and g == 5

    # g=2 Laplacian
    x = Expr("node_feat", (), 0)
    l1 = Expr("sub", (x, Expr("nbr_mean", (x,))))
    l2 = Expr("sub", (l1, Expr("nbr_mean", (l1,))))
    reps_l = detect_arbitrary_granularity_repetitions(Expr("at_seed", (l2,)))
    assert len(reps_l) >= 1 and reps_l[0][5] == 2


def test_reversible_disaggregation_and_rewrite() -> None:
    """Coarse macro cleanly unpacks into constituent sub-fragments and rewrites ASTs."""
    x = Expr("slot", (), 0)
    l1 = Expr("sub", (x, Expr("nbr_mean", (x,))))
    l2 = Expr("sub", (l1, Expr("nbr_mean", (l1,))))
    coarse = GranularMacro("W1", l2, 1, 4, 2)
    lib = GranularLibrary({"W1": coarse})
    frags = lib.disaggregate_macro("W1")
    assert l1 in frags, f"Expected inner Laplacian {l1.pretty()} in disaggregated fragments"

    fine_lib = GranularLibrary({"ML": GranularMacro("ML", l1, 1, 2, 1)})
    f0 = Expr("node_feat", (), 0)
    rw = rewrite_with_library(Expr("sub", (Expr("sub", (f0, Expr("nbr_mean", (f0,)))), Expr("nbr_mean", (Expr("sub", (f0, Expr("nbr_mean", (f0,)))),)))), fine_lib)
    assert rw == Expr("macro_call", (Expr("macro_call", (f0,), "ML"),), "ML")


def test_dark_valley_zero_false_discoveries_on_noise() -> None:
    """Even with multi-op dark-valley search + Pioneer critic, pure noise yields 0 accepted edits."""
    rng = np.random.default_rng(999)
    insts_tr = [GraphInstance(14, _gen_tree_edges(14, rng), rng.choice((0, 1, 2), size=14), seed=0, node_feats=rng.normal(0, 1, (14, 1))) for _ in range(140)]
    insts_va = [GraphInstance(14, _gen_tree_edges(14, rng), rng.choice((0, 1, 2), size=14), seed=0, node_feats=rng.normal(0, 1, (14, 1))) for _ in range(140)]
    btr = GraphBatch.from_instances(insts_tr, observed_states=(0, 1, 2), keep_instances=True)
    bva = GraphBatch.from_instances(insts_va, observed_states=(0, 1, 2), keep_instances=True)
    w = DarkValleyGraphWriter(lookahead_depth=4, beam_width=24, eval_budget_per_round=10, max_rounds=3, use_dark_scout=True, use_pioneer=True, enable_pair_states=False, seed=42)
    r = w.fit("noise_dark_test", btr, rng.normal(0, 1, 140), bva, rng.normal(0, 1, 140))
    assert len(r.model.branches) == 0, f"False discovery on noise: {r.model.describe()}"


if __name__ == "__main__":
    for fn in [
        test_tuple_tarski_and_laplacian_rejection,
        test_arbitrary_granularity_repetition_detector,
        test_reversible_disaggregation_and_rewrite,
        test_dark_valley_zero_false_discoveries_on_noise,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
    print("ALL 4/4 GRANULARITY & DARK-VALLEY INVARIANT TESTS PASSED.")
