"""Regression checks for BUG-FRAME-001, independent of the projector."""
from itertools import product
from random import Random

from san.hasa.frame_consolidator import MechanismPortfolio, ProofRoute, SelfAbstractingFrameConsolidator


def examples():
    a = ProofRoute("a", "test", {"x": True}, 2.0, 0.0)
    b = ProofRoute("b", "test", {"x": False}, 1.0, 0.0)
    alt = ProofRoute("alt", "test", {"x": True}, 7.0, 0.0)
    return [MechanismPortfolio("A", [a]), MechanismPortfolio("B", [b, alt], "alt")]


def test_over_budget_default_cannot_beat_feasible_two_frame_solution():
    solver = SelfAbstractingFrameConsolidator()
    r = solver.consolidate(examples(), total_budget_bits=3)
    assert r.baseline_n_frames == 1
    assert r.n_frames_required == 2 and r.total_mdl_bits == 3
    assert r.chosen_routes["B"].route_id == "b"
    assert r.rewritten_mechanisms == ["B"]
    assert solver.consolidate(examples(), total_budget_bits=9).total_mdl_bits == 9


def test_no_route_assignment_within_total_budget():
    r = SelfAbstractingFrameConsolidator().consolidate(examples(), total_budget_bits=2)
    assert r.status == "infeasible_total_budget"
    assert not r.chosen_routes and not r.frames and r.n_frames_required == 0


def test_one_frame_default_still_competes_on_description_length():
    p = examples()[1:]
    r = SelfAbstractingFrameConsolidator().consolidate(p, total_budget_bits=9)
    assert r.n_frames_required == 1 and r.total_mdl_bits == 1
    assert r.chosen_routes["B"].route_id == "b"


def oracle(portfolios, cap):
    # Exact enumeration of binary assignments. Independent of conflict graph and DFS.
    choices = []
    for routes in product(*(p.routes for p in portfolios)):
        cost = sum(r.mdl_bits for r in routes)
        if cost > cap:
            continue
        for k in range(1, len(routes)+1):
            def valid(colors):
                return all(len({r.assumptions[key] for r, color in zip(routes, colors)
                                if color == j and r.assumptions[key] is not None}) <= 1
                           for j in range(k) for key in ("a", "b"))
            if any(valid(c) for c in product(range(k), repeat=len(routes))):
                choices.append((k, cost))
                break
    return min(choices, default=(0, 0.0))


def audit():
    rng = Random(280405)
    solver = SelfAbstractingFrameConsolidator()
    rows = []
    for trial in range(96):
        portfolios = []
        for m in range(3):
            routes = [ProofRoute(str(i), "test",
                                 {k:rng.choice([None, True, False]) for k in ("a","b")},
                                 rng.randint(1,9), 0.0) for i in range(3)]
            portfolios.append(MechanismPortfolio(str(m), routes, rng.choice(routes).route_id))
        for cap in (4, 9, 16, 27):
            expected = oracle(portfolios, cap)
            r = solver.consolidate(portfolios, total_budget_bits=cap)
            rows.append((trial, cap, *expected, r.n_frames_required, r.total_mdl_bits))
    return rows


def test_budget_and_price_against_small_exhaustive_oracle():
    rows = audit()
    assert len(rows) == 384
    assert all(row[2:4] == row[4:] for row in rows)
