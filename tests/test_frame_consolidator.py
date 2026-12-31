"""Tests for `SelfAbstractingFrameConsolidator` (Astra's `FrameCover` / `LocalAssumptions`
conflict graph, bipartite 2-frame construction, odd-cycle triangle detection, self-abstracting
proof rewriting `alternatives_iff`, genome-scale budget blow-up, and `UniversalMathGraphProjector` integration)."""
from __future__ import annotations

import numpy as np

from san.hasa import (
    MechanismPortfolio,
    ProofRoute,
    SelfAbstractingFrameConsolidator,
    UniversalMathGraphProjector,
    extract_checked_witness_pair,
    frame_supports_route,
)


def test_astra_exact_one_two_and_three_frame_conflict_graph():
    cons = SelfAbstractingFrameConsolidator()

    # 1. Zero conflicts (`0**`, `*0*`) -> 1 single frame (`000`)!
    p_one = [
        MechanismPortfolio("m1", [ProofRoute("r1", "L0", {"a0": False}, 12.0, 0.0)]),
        MechanismPortfolio("m2", [ProofRoute("r2", "L1", {"a1": False}, 18.0, 0.0)]),
    ]
    rep1 = cons.consolidate(p_one)
    assert rep1.n_frames_required == 1
    assert rep1.status == "one_frame"
    assert rep1.conflict_edges == []
    assert rep1.odd_cycle_certificate is None
    assert all(frame_supports_route(rep1.frames[0], r) for r in rep1.chosen_routes.values())

    # 2. Astra's bipartite example (`0**`, `1**`, `*0*`) -> exactly 2 frames (`000`, `100`)!
    p_two = [
        MechanismPortfolio("m1", [ProofRoute("r1", "L0", {"a0": False}, 10.0, 0.0)]),
        MechanismPortfolio("m2", [ProofRoute("r2", "L3a", {"a0": True}, 40.0, 0.01)]),
        MechanismPortfolio("m3", [ProofRoute("r3", "L1", {"a1": False}, 15.0, 0.0)]),
    ]
    rep2 = cons.consolidate(p_two)
    assert rep2.n_frames_required == 2
    assert rep2.status == "two_frames_bipartite"
    assert len(rep2.conflict_edges) == 1
    assert rep2.odd_cycle_certificate is None
    for mid, route in rep2.chosen_routes.items():
        assert frame_supports_route(rep2.frames[rep2.frame_assignment[mid]], route)

    # 3. Astra's exact triangle (`00*`, `1*0`, `*11`) with NO alternative proof -> 3 frames + odd-cycle witness!
    p_tri = [
        MechanismPortfolio("m1", [ProofRoute("r1", "Crystal", {"a0": False, "a1": False}, 20.0, 0.0)]),
        MechanismPortfolio("m2", [ProofRoute("r2", "Fluid",   {"a0": True,  "a2": False}, 30.0, 0.01)]),
        MechanismPortfolio("m3", [ProofRoute("r3", "Topo",    {"a1": True,  "a2": True},  25.0, 0.0)]),
    ]
    rep3 = cons.consolidate(p_tri)
    assert rep3.n_frames_required == 3
    assert rep3.status == "three_plus_frames_odd_cycle"
    assert rep3.odd_cycle_certificate is not None and len(rep3.odd_cycle_certificate) == 3
    for mid, route in rep3.chosen_routes.items():
        assert frame_supports_route(rep3.frames[rep3.frame_assignment[mid]], route)


def test_self_abstraction_proof_rewriting_breaks_triangle_and_genome_budget_forces_three():
    cons = SelfAbstractingFrameConsolidator()

    # Mechanism 3 has BOTH native `*11` (cost 25, creates triangle) AND alternative `*00` (cost 60, breaks triangle!)
    # At toy scale (budget = 100), self-abstraction rewrites m3: `*11 -> *00`, collapsing 3 frames -> 2 frames!
    portfolios_toy = [
        MechanismPortfolio("m_crystal", [ProofRoute("c_native", "Crystal", {"a0": False, "a1": False}, 20.0, 0.0)]),
        MechanismPortfolio("m_fluid",   [ProofRoute("f_native", "Fluid",   {"a0": True,  "a2": False}, 30.0, 0.01)]),
        MechanismPortfolio(
            "m_topo",
            [
                ProofRoute("t_native", "Topo_Pi", {"a1": True, "a2": True}, 25.0, 0.0),
                ProofRoute("t_alt_2frame", "Emulated_2Frame", {"a1": False, "a2": False}, 60.0, 0.01),
            ],
            default_route_id="t_native",
        ),
    ]
    rep_toy = cons.consolidate(portfolios_toy, route_budget_bits=100.0)
    assert rep_toy.baseline_n_frames == 3
    assert rep_toy.n_frames_required == 2
    assert rep_toy.status == "two_frames_after_rewrite"
    assert rep_toy.rewritten_mechanisms == ["m_topo"]
    assert rep_toy.chosen_routes["m_topo"].route_id == "t_alt_2frame"
    assert rep_toy.odd_cycle_certificate is None

    # At genome scale (`L = 20`), the 2-frame emulation explodes to `2^20 = 1,048,576` bits > budget `2,000`!
    # The checker prunes `t_alt_2frame`, making the triangle UNBREAKABLE -> 3 frames certified!
    portfolios_genome = [
        MechanismPortfolio("m_crystal", [ProofRoute("c_native", "Crystal", {"a0": False, "a1": False}, 40.0, 0.0)]),
        MechanismPortfolio("m_fluid",   [ProofRoute("f_native", "Fluid",   {"a0": True,  "a2": False}, 350.0, 0.02)]),
        MechanismPortfolio(
            "m_topo_L20",
            [
                ProofRoute("t_native_pi", "Topo_Pi", {"a1": True, "a2": True}, 1184.0, 0.0),
                ProofRoute("t_emul_2pow20", "Emulated_2Frame", {"a1": False, "a2": False}, float(2 ** 20), 0.0),
            ],
            default_route_id="t_native_pi",
        ),
    ]
    rep_genome = cons.consolidate(portfolios_genome, route_budget_bits=2000.0)
    assert rep_genome.n_frames_required == 3
    assert rep_genome.status == "three_plus_frames_odd_cycle"
    assert rep_genome.rewritten_mechanisms == []
    assert rep_genome.odd_cycle_certificate is not None and len(rep_genome.odd_cycle_certificate) == 3


def test_select_pair_and_end_to_end_projector_frame_consolidation():
    # 1. Astra's `selectPair`: 1 check if first candidate passes, 2 checks if fallback passes
    w1, n1 = extract_checked_witness_pair(lambda x: x > 5, 10, 2)
    assert (w1, n1) == (10, 1)
    w2, n2 = extract_checked_witness_pair(lambda x: x > 5, 2, 9)
    assert (w2, n2) == (9, 2)

    # 2. End-to-end with `UniversalMathGraphProjector`:
    #    - Mech 1: exact rational linear law (`Crystal`: `discrete_exact=True`)
    #    - Mech 2: hidden radial law (`Wake` has Fluid route `discrete_exact=False` AND Sleep has Tier-2 Crystal route `discrete_exact=True`!)
    #    Self-abstraction rewrites Mech 2 from Wake Fluid -> Sleep Crystal, collapsing 2 frames -> 1 unified Crystal frame!
    rng = np.random.default_rng(2032)
    X = rng.uniform(-2.0, 2.0, size=(100, 3))
    proj_wake = UniversalMathGraphProjector(max_terms=4, enable_implicit_tier=False, enable_smooth_residual=True)
    proj_sleep = UniversalMathGraphProjector(max_terms=4, enable_implicit_tier=True, enable_smooth_residual=True)

    r_lin = proj_sleep.project_math_to_graph(lambda Z: (1.0 / 9.0) * Z[:, 0] + 2.0 * Z[:, 1], X, er_schedule=(0.2, 1e-3))
    radial_fn = lambda Z: 1.5 * Z[:, 0] + np.sqrt(Z[:, 1] ** 2 + Z[:, 2] ** 2 + 1.0)
    r_rad_wake = proj_wake.project_math_to_graph(radial_fn, X, er_schedule=(0.3, 0.08), reject_tier4_noise=True)
    r_rad_sleep = proj_sleep.consolidate_sleep_graph(r_rad_wake.graph, X, radial_fn(X), er_target=1e-2)
    assert r_rad_sleep.sleep_collapsed is True

    portfolios = [
        MechanismPortfolio(
            "linear_1_9",
            [ProofRoute("lin_crystal", r_lin.graph.stage_tier, {"discrete_exact": True}, r_lin.graph.two_part_mdl_bits, r_lin.hop1_max_err, True, r_lin.math_expression)],
        ),
        MechanismPortfolio(
            "radial_law",
            [
                ProofRoute("rad_wake_fluid", r_rad_wake.graph.stage_tier, {"discrete_exact": False}, r_rad_wake.graph.two_part_mdl_bits, r_rad_wake.graph.measured_rmse, True, r_rad_wake.math_expression),
                ProofRoute("rad_sleep_crystal", r_rad_sleep.graph.stage_tier, {"discrete_exact": True}, r_rad_sleep.graph.two_part_mdl_bits, r_rad_sleep.graph.measured_rmse, True, r_rad_sleep.graph.to_math_expression()),
            ],
            default_route_id="rad_wake_fluid",
        ),
    ]
    cons = SelfAbstractingFrameConsolidator()
    rep = cons.consolidate(portfolios, er_max=0.10)
    assert rep.baseline_n_frames == 2
    assert rep.n_frames_required == 1
    assert rep.status == "one_frame"
    assert rep.rewritten_mechanisms == ["radial_law"]
    assert rep.chosen_routes["radial_law"].route_id == "rad_sleep_crystal"
