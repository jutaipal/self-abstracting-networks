"""Unit tests verifying exact agreement with Astra's 450 finite checks plus all
generalized self-correction, computational-graph obstruction, Z2 holonomy, and Red Plenty theorems."""
from __future__ import annotations

from itertools import combinations_with_replacement, product
from pathlib import Path
import sys
import numpy as np

PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from granularity_abstraction.finite_hasa.check_finite import cycle_error
from cycle_witness_correction.cycle_witness_engine import (
    ConcreteDemand,
    analyze_connectivity_and_intervals,
    compute_max_incoming_decoder,
    detect_comp_graph_fiber_obstruction,
    detect_z2_odd_cycle_holonomy,
    diagnose_abstraction,
    empirical_bernstein_radius,
    karp_max_cycle_mean,
    red_plenty_joint_quadratic_price,
)


def _demands_from_worlds(worlds, pairs):
    dems = []
    for a, b in pairs:
        for i, j in ((a, b), (b, a)):
            w = max(float(f[j] - f[i]) for f in worlds)
            dems.append(ConcreteDemand(i, j, w))
    return dems


def test_karp_matches_all_450_astra_finite_checks_and_triangle_counterexample():
    parts = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)]
    chain = [(0, 1), (1, 2)]
    triangle = chain + [(2, 0)]
    states = [(0, a, b) for a, b in product((-1, 0, 1), repeat=2)]
    n_ok = 0
    for worlds, labels, pairs in product(combinations_with_replacement(states, 2), parts, (chain, triangle)):
        expected = float(cycle_error(worlds, labels, pairs))
        dems = _demands_from_worlds(worlds, pairs)
        got = karp_max_cycle_mean(dems, labels).max_cycle_mean
        assert abs(got - expected) < 1e-9, f"Mismatch on {worlds}, {labels}, {pairs}: got={got}, exp={expected}"
        # Also verify Theorem 1 constructive decoder achieves `got`!
        u, _ = compute_max_incoming_decoder(dems, labels, eps=got)
        for d in dems:
            assert u[labels[d.dst]] - u[labels[d.src]] >= d.weight - got - 1e-7
        n_ok += 1
    assert n_ok == 450

    # Astra's 3-world triangle counterexample: minimax = 2.0 on unmerged triangle!
    tri_worlds = [(0, 1, 2), (0, 1, -1), (0, -2, -1)]
    dems_tri = _demands_from_worlds(tri_worlds, triangle)
    res_tri = karp_max_cycle_mean(dems_tri, (0, 1, 2))
    assert abs(res_tri.max_cycle_mean - 2.0) < 1e-9
    assert res_tri.is_unmerged_cycle


def test_self_correction_trichotomy_all_regimes():
    # 1. WRONG_MERGE: true potential u = [0, 3, 6], merge states 0 and 1 -> glued junction!
    u_true = [0.0, 3.0, 6.0]
    dems_1 = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        diff = u_true[j] - u_true[i]
        dems_1.append(ConcreteDemand(i, j, diff))
        dems_1.append(ConcreteDemand(j, i, -diff))
    diag_wm = diagnose_abstraction(dems_1, [0, 0, 1], n_states=3, tolerance=0.05)
    assert diag_wm.action == "WRONG_MERGE"
    assert diag_wm.eps_merged > 1.0 and diag_wm.eps_unmerged < 1e-9
    assert (0, 0, 1) in diag_wm.witness_merged.glued_junctions

    # 2. MISSING_LINKS: two disconnected components {0,1} and {2,3}
    dems_2 = [
        ConcreteDemand(0, 1, 2.0), ConcreteDemand(1, 0, -2.0),
        ConcreteDemand(2, 3, 1.0), ConcreteDemand(3, 2, -1.0),
    ]
    diag_ml = diagnose_abstraction(dems_2, [0, 1, 2, 3], n_states=4, tolerance=0.05)
    assert diag_ml.action == "MISSING_LINKS"
    assert diag_ml.connectivity.n_components == 2
    assert len(diag_ml.recommended_queries) >= 1
    qa, qb = diag_ml.recommended_queries[0]
    assert diag_ml.connectivity.component_ids[qa] != diag_ml.connectivity.component_ids[qb]

    # 3. UNMERGED_CONFLICT_AMBIGUOUS (multi-world triangle) & UNMERGED_CONFLICT_REPR_FAIL (curl)
    tri_worlds = [(0, 1, 2), (0, 1, -1), (0, -2, -1)]
    dems_tri = _demands_from_worlds(tri_worlds, [(0, 1), (1, 2), (2, 0)])
    diag_amb = diagnose_abstraction(dems_tri, [0, 1, 2], n_states=3, tolerance=0.05, multi_world_possible=True)
    assert diag_amb.action == "UNMERGED_CONFLICT_AMBIGUOUS"

    # Non-conservative curl: 0->1=+1, 1->2=+1, 2->0=+1 (exact sum around cycle = +3!)
    dems_curl = [
        ConcreteDemand(0, 1, 1.0), ConcreteDemand(1, 0, -1.0),
        ConcreteDemand(1, 2, 1.0), ConcreteDemand(2, 1, -1.0),
        ConcreteDemand(2, 0, 1.0), ConcreteDemand(0, 2, -1.0),
    ]
    diag_curl = diagnose_abstraction(dems_curl, [0, 1, 2], n_states=3, tolerance=0.05, multi_world_possible=False)
    assert diag_curl.action == "UNMERGED_CONFLICT_REPR_FAIL"
    assert abs(diag_curl.eps_unmerged - 1.0) < 1e-9

    # 4. SAFE_MERGE_AVAILABLE: states 0 and 1 have identical true score 0.0, state 2 has 5.0!
    u_safe = [0.0, 0.0, 5.0]
    dems_safe = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        diff = u_safe[j] - u_safe[i]
        dems_safe.append(ConcreteDemand(i, j, diff))
        dems_safe.append(ConcreteDemand(j, i, -diff))
    diag_sm = diagnose_abstraction(dems_safe, [0, 1, 2], n_states=3, tolerance=0.05)
    assert diag_sm.action == "SAFE_MERGE_AVAILABLE"
    assert diag_sm.safe_merge_pairs[0][:2] == (0, 1)


def test_comp_graph_fiber_obstruction_and_z2_holonomy():
    # Fiber obstruction: concrete states 2 and 3 merged into code 1 with target gap 4.0 > 2*0.1!
    states = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    codes = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    targets = np.array([0.0, 0.0, 0.02, -0.01, 5.0, 5.0, 1.0, 1.0])
    fib = detect_comp_graph_fiber_obstruction(states, codes, targets, tolerance=0.1)
    assert fib.has_obstruction
    assert fib.witness_pairs[0][:2] == (2, 3)

    # Safe merge when codes 0 and 1 have identical targets!
    codes_sep = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    fib_safe = detect_comp_graph_fiber_obstruction(states, codes_sep, targets, tolerance=0.1)
    assert not fib_safe.has_obstruction
    assert (0, 1) in [p[:2] for p in fib_safe.safe_merge_pairs]

    # Z2 odd-cycle holonomy: C4 bipartite -> False, K3 triangle & C5 -> True with valid odd cycle!
    ok_c4, _ = detect_z2_odd_cycle_holonomy(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    assert not ok_c4
    ok_k3, cyc_k3 = detect_z2_odd_cycle_holonomy(3, [(0, 1), (1, 2), (0, 2)])
    assert ok_k3 and len(cyc_k3) == 4 and cyc_k3[0] == cyc_k3[-1]
    ok_c5, cyc_c5 = detect_z2_odd_cycle_holonomy(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)])
    assert ok_c5 and (len(cyc_c5) - 1) % 2 == 1


def test_red_plenty_joint_interference_and_constructive_synergy():
    # Destructive interference (Lean Thm 6B): r = -2, d1 = +3, d2 = +3
    res_int = red_plenty_joint_quadratic_price(np.array([-2.0]), np.array([[3.0, 3.0]]))
    assert res_int.interference_detected
    assert res_int.independent_selected == [0, 1]
    assert res_int.independent_loss_delta > 0.0        # +12.0 (blows up 4 -> 16!)
    assert len(res_int.joint_discrete_selected) == 1   # picks ONLY ONE (-3.0: 4 -> 1!)
    assert res_int.joint_discrete_loss_delta < 0.0

    # Constructive dark-valley synergy (Lean Thm 6C): r = +2, d1 = -5, d2 = +3
    res_syn = red_plenty_joint_quadratic_price(np.array([2.0]), np.array([[-5.0, 3.0]]))
    assert res_syn.synergy_detected
    assert res_syn.independent_selected == []          # independent rejects BOTH!
    assert res_syn.joint_discrete_selected == [0, 1]   # joint picks BOTH -> exact 0 (-4.0)!
    assert abs(res_syn.joint_discrete_loss_delta - (-4.0)) < 1e-9

    # Empirical Bernstein calibration shrinks smoothly with sample size
    r_small = empirical_bernstein_radius([0.1, -0.1, 0.2, -0.2], value_range=1.0)
    r_large = empirical_bernstein_radius([0.1, -0.1, 0.2, -0.2] * 50, value_range=1.0)
    assert r_large < r_small
