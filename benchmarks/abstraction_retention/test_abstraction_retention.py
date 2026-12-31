"""Unit tests for sound fixed-point certification, observational equivalence,
corrected whole-program IR, exact MDL separation, and abstraction retention."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from granularity_abstraction.ir import (
    ComputationalGraph,
    Expr,
    GranularLibrary,
    GranularMacro,
    evaluate_expr,
    expr_uses_recursion,
)
from abstraction_retention.sound_certifier import (
    certify_fixpoint_sound,
    get_canonical_adversarial_batch,
)
from abstraction_retention.equivalence_and_whole import (
    build_corrected_whole_program_library,
    collect_observationally_equivalent_rivals,
    compute_exact_two_part_mdl,
    get_diverse_identifiability_probe_batch,
    instantiate_macro_arbitrary_arity,
)


def _macro(mid: str, body: Expr, n_slots: int, *, is_endo: bool = True, is_pair: bool = False, param: str | None = None) -> GranularMacro:
    return GranularMacro(
        macro_id=mid,
        body=body,
        n_slots=n_slots,
        granularity=3,
        hop_span=1,
        is_endomorphism=is_endo,
        is_pair_endo=is_pair,
        is_fixpoint_admissible=False,
        convergence_mode="none",
        uses_param=param,
        usage_count=1,
        origin="test",
    )


def test_sound_certifier_accepts_syntactic_tarski_banach_and_inflationary():
    # 1. Tarski monotone: or($0, mul(nbr_any($0), $1))
    m_tarski = _macro(
        "M_TARSKI",
        Expr("or", (Expr("slot", (), 0), Expr("mul", (Expr("nbr_any", (Expr("slot", (), 0),)), Expr("slot", (), 1))))),
        n_slots=2,
    )
    c_tarski = certify_fixpoint_sound(m_tarski)
    assert c_tarski.admissible and c_tarski.is_syntactically_proven and c_tarski.batch_independent
    assert c_tarski.cert_kind == "syntactic_tarski_monotone"
    assert not c_tarski.oscillation_detected

    # 2. Banach affine damped: damp_mix($1, nbr_mean($0); gamma)
    m_banach = _macro(
        "M_BANACH",
        Expr("damp_mix", (Expr("slot", (), 1), Expr("nbr_mean", (Expr("slot", (), 0),))), "gamma"),
        n_slots=2,
        param="gamma",
    )
    c_banach = certify_fixpoint_sound(m_banach, params={"gamma": 0.75})
    assert c_banach.admissible and c_banach.is_syntactically_proven and c_banach.batch_independent
    assert c_banach.cert_kind == "syntactic_banach_affine"
    assert c_banach.empirical_lipschitz <= 0.76

    # 3. Finite inflationary 2-channel pair wave (non-monotone via and_not, Lean Thm 1!)
    vis = Expr("or", (Expr("fst", (Expr("slot", (), 0),)), Expr("snd", (Expr("slot", (), 0),))))
    new_even = Expr("mul", (Expr("and_not", (Expr("nbr_any", (Expr("snd", (Expr("slot", (), 0),)),)), vis)), Expr("slot", (), 1)))
    new_odd = Expr("mul", (Expr("and_not", (Expr("nbr_any", (Expr("fst", (Expr("slot", (), 0),)),)), vis)), Expr("slot", (), 1)))
    m_pair = _macro(
        "M_PAIR_INFL",
        Expr("pair", (
            Expr("or", (Expr("fst", (Expr("slot", (), 0),)), new_even)),
            Expr("or", (Expr("snd", (Expr("slot", (), 0),)), new_odd)),
        )),
        n_slots=2,
        is_pair=True,
    )
    c_pair = certify_fixpoint_sound(m_pair)
    assert c_pair.admissible and c_pair.is_syntactically_proven and c_pair.batch_independent
    assert c_pair.cert_kind == "syntactic_finite_inflationary"
    assert not c_pair.oscillation_detected


def test_sound_certifier_rejects_oscillation_collapse_and_uncertified():
    # 1. Explicit period-2 oscillating operator: not($0)
    m_flip = _macro("M_FLIP", Expr("not", (Expr("slot", (), 0),)), n_slots=1)
    c_flip = certify_fixpoint_sound(m_flip)
    assert not c_flip.admissible
    assert c_flip.oscillation_detected
    assert c_flip.cert_kind == "oscillating_rejected"

    # 2. Graph-coupled period-2 oscillation on bipartite C4: sub(ones, nbr_mean($0))
    m_bip_osc = _macro("M_BIP_OSC", Expr("sub", (Expr("ones"), Expr("nbr_mean", (Expr("slot", (), 0),)))), n_slots=1)
    c_bip_osc = certify_fixpoint_sound(m_bip_osc)
    assert not c_bip_osc.admissible
    assert c_bip_osc.oscillation_detected
    assert c_bip_osc.cert_kind == "oscillating_rejected"

    # 3. Trivial collapse operator: sub($0, nbr_mean($0)) -> Laplacian residual collapses / oscillates
    m_lap = _macro("M_LAP", Expr("sub", (Expr("slot", (), 0), Expr("nbr_mean", (Expr("slot", (), 0),)))), n_slots=1)
    c_lap = certify_fixpoint_sound(m_lap)
    assert not c_lap.admissible
    assert not c_lap.is_syntactically_proven

    # 4. Non-contractive gamma >= 1.0 in damp_mix must be REJECTED (not syntactically Banach!)
    m_bad_gamma = _macro(
        "M_BAD_GAMMA",
        Expr("damp_mix", (Expr("slot", (), 1), Expr("nbr_mean", (Expr("slot", (), 0),))), "gamma"),
        n_slots=2,
        param="gamma",
    )
    c_bad = certify_fixpoint_sound(m_bad_gamma, params={"gamma": 1.05})
    assert not c_bad.admissible

    # 5. Batch independence: identical certificate across repeated calls (signature takes NO train_batch!)
    c1 = certify_fixpoint_sound(m_bip_osc)
    c2 = certify_fixpoint_sound(m_bip_osc)
    assert c1 == c2


def test_corrected_whole_program_preserves_recursion_and_arbitrary_arity():
    @dataclass
    class _FakeRes:
        model: ComputationalGraph

    lib = GranularLibrary()
    m1 = _macro(
        "M1",
        Expr("or", (Expr("slot", (), 0), Expr("mul", (Expr("nbr_any", (Expr("slot", (), 0),)), Expr("slot", (), 1))))),
        n_slots=2,
    )
    m1.is_fixpoint_admissible = True
    m1.convergence_mode = "syntactic_tarski_monotone"
    lib.add(m1)

    # Whole program with FixPoint AND 4 distinct inputs (seed, eq_seed, eq_state(2), node_feat(0))!
    reach = Expr("fixpoint", (Expr("seed"), Expr("eq_seed")), "M1")
    gated = Expr("mul", (Expr("and_not", (reach, Expr("eq_state", (), 2))), Expr("node_feat", (), 0)))
    cg = ComputationalGraph(
        branches=[Expr("sum", (gated,))],
        weights=np.array([1.0]),
        bias=0.0,
        lib=lib,
    )

    coarse_lib, slot_kinds_map = build_corrected_whole_program_library([_FakeRes(cg)])
    whole_macros = [m for m in coarse_lib.macros.values() if m.origin.startswith("whole_program") and m.origin != "whole_program_helper"]
    assert len(whole_macros) == 1
    wm = whole_macros[0]
    # 1. Recursion MUST be preserved (not unrolled to depth 2!)
    assert expr_uses_recursion(wm.body), f"Recursion was stripped: {wm.body.pretty()}"
    # 2. High arity (n_slots == 4) MUST be preserved and instantiable!
    assert wm.n_slots == 4
    combos = instantiate_macro_arbitrary_arity(
        wm,
        active_fields=[Expr("seed")],
        masks=[Expr("eq_seed"), Expr("eq_state", (), 2)],
        conts=[Expr("node_feat", (), 0)],
        has_seed=True,
        slot_kinds=slot_kinds_map[wm.macro_id],
    )
    assert len(combos) >= 1
    # Verify exact numerical equivalence to original program on canonical batch!
    batch = get_canonical_adversarial_batch()
    expected = evaluate_expr(gated, batch, lib=lib)
    found_exact = False
    for args in combos:
        cand_expr = Expr("macro_call", args, wm.macro_id)
        got = evaluate_expr(cand_expr, batch, lib=coarse_lib)
        if np.allclose(got, expected, atol=1e-7):
            found_exact = True
            break
    assert found_exact, "Corrected whole-program macro failed to reproduce original recursive 4-slot computation!"


def test_observational_equivalence_detects_sum_vs_mean_on_constant_n():
    # Construct constant-N (N=20) batch where sum(f) = 20 * mean(f), so linear readout fits both with MSE=0!
    probe = get_diverse_identifiability_probe_batch()
    lib = GranularLibrary()
    m_ppr = _macro(
        "M_PPR",
        Expr("damp_mix", (Expr("slot", (), 1), Expr("nbr_mean", (Expr("slot", (), 0),))), "gamma"),
        n_slots=2,
        param="gamma",
    )
    m_ppr.is_fixpoint_admissible = True
    m_ppr.convergence_mode = "syntactic_banach_affine"
    lib.add(m_ppr)

    # Create a constant-N=20 batch
    from granularity_abstraction.ir import GraphBatch, GraphInstance
    from graph_rule_learner.tasks import _gen_ws_edges

    rng = np.random.default_rng(18071)
    insts = []
    for _ in range(16):
        e = _gen_ws_edges(20, 4, 0.2, rng)
        st = rng.choice((0, 1), size=20).astype(np.int64)
        st[0] = 1
        nf = rng.uniform(0.5, 2.0, size=(20, 1))
        insts.append(GraphInstance(20, e, st, seed=0, node_feats=nf))
    const_batch = GraphBatch.from_instances(insts, observed_states=(0, 1), keep_instances=True)

    ppr_field = Expr("fixpoint", (Expr("node_feat", (), 0), Expr("node_feat", (), 0)), "M_PPR")
    e_sum = Expr("sum", (ppr_field,))
    y_true = evaluate_expr(e_sum, const_batch, lib=lib, params={"gamma": 0.75})

    model_mean = ComputationalGraph(
        branches=(Expr("mean", (ppr_field,)),),
        weights=np.array([20.0]),
        bias=np.array([0.0]),
        lib=lib,
        internal_params={"gamma": 0.75},
    )
    # On constant-N batch, mean*20 matches sum with ZERO error, yet diverges massively on variable-N probe!
    kept, notes = collect_observationally_equivalent_rivals(
        model_mean,
        [],
        const_batch,
        y_true,
        const_batch,
        y_true,
    )
    assert len(kept) >= 2, f"Failed to detect sum-vs-mean observational equivalence! notes={notes}"
    assert any("sum(" in m.describe() for m in kept), f"Expected sum dual in {[m.describe() for m in kept]}"


def test_exact_mdl_separates_dormant_bits_and_has_no_heuristic_bonus():
    lib_active = GranularLibrary()
    lib_dormant = GranularLibrary()
    m_d = _macro("D1", Expr("mul", (Expr("nbr_any", (Expr("slot", (), 0),)), Expr("slot", (), 1))), n_slots=2)
    lib_dormant.add(m_d)

    e1 = Expr("sum", (Expr("mul", (Expr("nbr_any", (Expr("seed"),)), Expr("eq_seed"))),))
    r_no_dormant = compute_exact_two_part_mdl([e1], lib_active, [GranularLibrary()], dormant_lib=None)
    r_with_dormant = compute_exact_two_part_mdl([e1], lib_active, [GranularLibrary()], dormant_lib=lib_dormant)

    # Exact active two-part MDL MUST be identical and uncontaminated by dormant catalog!
    assert r_no_dormant.exact_total_two_part_bits == r_with_dormant.exact_total_two_part_bits
    assert r_with_dormant.n_dormant_macros == 1
    assert r_with_dormant.dormant_def_bits > 0.0
