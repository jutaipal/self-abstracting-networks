"""Tests for `UniversalMathGraphProjector` (Coarse-to-Fine `ε_r`, Staged Operator Ladder,
Zero-Infinite Stern-Brocot Readout, Hop-2 Idempotence, and Universal Bounded-Degree Fallback)."""
from __future__ import annotations

import numpy as np

from san.hasa import (
    UniversalMathGraphProjector,
    project_graph_to_math,
    stern_brocot_snap,
)


def test_stern_brocot_snap_exact_zero_infinite_rationals():
    r1 = stern_brocot_snap(1.0 / 9.0, max_denom=20)
    assert (r1.p, r1.q) == (1, 9) and r1.to_str() == "(1/9)"
    r2 = stern_brocot_snap(-8.0 / 3.0, max_denom=20)
    assert (r2.p, r2.q) == (-8, 3) and r2.to_str() == "(-8/3)"
    r3 = stern_brocot_snap(np.pi, max_denom=8)
    assert (r3.p, r3.q) == (22, 7)


def test_universal_projector_coarse_to_fine_operator_ladder_and_hop2_idempotence():
    rng = np.random.default_rng(2027)
    X = rng.uniform(-2.0, 2.0, size=(64, 3))
    proj = UniversalMathGraphProjector(max_terms=5)

    # 1. L0 Affine with repeating-decimal coefficients `1/9` and `-8/3`!
    res_l0 = proj.project_math_to_graph(
        lambda Z: (1.0 / 9.0) * Z[:, 0] - (8.0 / 3.0) * Z[:, 1] + 0.5,
        X,
        er_schedule=(0.30, 0.05, 1e-4),
    )
    assert res_l0.graph.stage_tier == "L0_affine"
    assert res_l0.graph.max_graph_degree_ok()
    assert res_l0.hop1_max_err <= 1e-4
    assert res_l0.hop2_idempotent_err <= 1e-9
    assert "(1/9)" in res_l0.math_expression and "(-8/3)" in res_l0.math_expression
    assert res_l0.audit.is_converged_fixed_point is True

    # 2. L1 Unary Nonlinear: `2*|x0| - 0.5*sin(x1) + 0.25*x2^2`
    res_l1 = proj.project_math_to_graph(
        lambda Z: 2.0 * np.abs(Z[:, 0]) - 0.5 * np.sin(Z[:, 1]) + 0.25 * (Z[:, 2] ** 2),
        X,
        er_schedule=(0.50, 0.05, 1e-4),
    )
    assert res_l1.graph.stage_tier == "L1_unary"
    assert res_l1.hop1_max_err <= 1e-4
    assert res_l1.hop2_idempotent_err <= 1e-9

    # 3. L2 Bilinear + Michaelis-Menten: `x0*x1 + 3 * x2 / (1 + |x2|)`
    res_l2 = proj.project_math_to_graph(
        lambda Z: Z[:, 0] * Z[:, 1] + 3.0 * (Z[:, 2] / (1.0 + np.abs(Z[:, 2]))),
        X,
        er_schedule=(0.50, 0.05, 1e-4),
    )
    assert res_l2.graph.stage_tier == "L2_bilinear_rational"
    assert res_l2.hop1_max_err <= 1e-4
    assert res_l2.hop2_idempotent_err <= 1e-9
    # Verify reverse projector API `project_graph_to_math(graph)` reproduces exact function!
    fn_back, expr_back = project_graph_to_math(res_l2.graph)
    assert expr_back == res_l2.math_expression
    assert float(np.max(np.abs(fn_back(X) - res_l2.math_fn(X)))) == 0.0


def test_universal_projector_coarse_to_fine_transition_and_universal_fallback():
    rng = np.random.default_rng(2028)
    X = rng.uniform(-2.0, 2.0, size=(64, 2))
    proj = UniversalMathGraphProjector(max_terms=4)

    # 1. Coarse-to-Fine Tier Promotion: `2*x0 + 0.12*sin(x1)`
    #    At coarse `er = 0.20`, L0_affine `2*x0` suffices (tiny MDL!);
    #    at fine `er = 0.01`, projector promotes cleanly to L1_unary!
    res_cf = proj.project_math_to_graph(
        lambda Z: 2.0 * Z[:, 0] + 0.12 * np.sin(Z[:, 1]),
        X,
        er_schedule=(0.20, 0.01),
    )
    assert res_cf.coarse_to_fine_trace[0].selected_tier == "L0_affine"
    assert res_cf.coarse_to_fine_trace[1].selected_tier == "L1_unary"
    assert res_cf.coarse_to_fine_trace[1].max_err <= 0.01
    assert res_cf.hop2_idempotent_err <= 1e-9

    # 2. Universal Bounded-Degree Fallback on Discontinuous Exotic Function (NOT in L0..L2!):
    #    Still GUARANTEES `hop1_max_err <= er` deterministically with bounded fan-in <= 2!
    def exotic_step_fn(Z):
        return np.where((Z[:, 0] * Z[:, 1] > 0.3) & (np.sin(5.0 * Z[:, 0]) > 0.0), 3.7, -1.4)

    res_u = proj.project_math_to_graph(
        exotic_step_fn,
        X,
        er_schedule=(0.50, 0.05),
        sampling_error_es=0.02,
    )
    assert res_u.graph.kind == "universal_bd_table"
    assert res_u.graph.max_graph_degree_ok()
    assert res_u.hop1_max_err <= 0.05 + 1e-9
    assert res_u.hop2_idempotent_err <= 1e-9
    # Strict separation of `ε_r` and `ε_s` in ErrorBudgetAudit!
    assert res_u.audit.sampling_error_es == 0.02
    assert res_u.audit.representation_error_er <= 0.05 + 1e-9
    assert abs(res_u.audit.total_upper_bound - (res_u.audit.representation_error_er + 0.02)) < 1e-6
