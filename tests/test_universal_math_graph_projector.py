"""Tests for `UniversalMathGraphProjector` (Coarse-to-Fine `ε_r`, Staged Operator Ladder,
Zero-Infinite Stern-Brocot Readout, Hop-2 Idempotence, and Universal Bounded-Degree Fallback)."""
from __future__ import annotations

import numpy as np

from san.hasa import (
    UniversalMathGraphProjector,
    heron_quadratic_fixed_point,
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


def test_tier2_implicit_fixed_point_heron_cycle_and_far_ood_extrapolation():
    # Pure arithmetic Heron-Newton cycle hits √2 to machine precision without np.sqrt!
    r_sqrt2 = heron_quadratic_fixed_point(np.array([2.0]), b=0.0, n_iters=8)[0]
    assert abs(r_sqrt2 - np.sqrt(2.0)) < 1e-12

    rng = np.random.default_rng(2029)
    X_tr = rng.uniform(-2.0, 2.0, size=(80, 3))
    # True Tier-2 law: quadratic equilibrium `y^2 + y = |x0| + 1` PLUS 2D radial norm `sqrt(x1^2 + x2^2)`
    def true_tier2_fn(Z):
        eq_root = (-1.0 + np.sqrt(1.0 + 4.0 * (np.abs(Z[:, 0]) + 1.0))) / 2.0
        radial = np.sqrt(Z[:, 1] ** 2 + Z[:, 2] ** 2)
        return 2.0 * eq_root + 0.5 * radial

    proj = UniversalMathGraphProjector(max_terms=5)
    res = proj.project_math_to_graph(true_tier2_fn, X_tr, er_schedule=(0.30, 0.05, 1e-3))
    assert res.graph.stage_tier == "L2b_implicit_fixed_point"
    assert res.graph.kind == "operator_dag"
    assert res.graph.max_graph_degree_ok()
    assert res.audit.is_cyclic_object is True
    assert res.hop1_max_err <= 1e-3
    assert "FixPt(" in res.math_expression

    # Far-OOD test (10x outside training box!): Heron fixed-point extrapolates EXACTLY!
    X_ood = rng.uniform(10.0, 20.0, size=(32, 3))
    ood_err = float(np.max(np.abs(res.math_fn(X_ood) - true_tier2_fn(X_ood))))
    assert ood_err < 1e-3


def test_tier3b_orthogonal_smooth_residual_ood_shrinkage_and_sleep_collapse():
    rng = np.random.default_rng(2030)
    X_tr = rng.uniform(-2.0, 2.0, size=(120, 3))
    X_te = rng.uniform(-2.0, 2.0, size=(60, 3))
    X_far_ood = rng.uniform(10.0, 15.0, size=(30, 3))

    # Unknown smooth many-body surface = exact Crystal backbone `2*x0 - 0.5*x1` + smooth Gaussian-cosine bump!
    def smooth_manybody_fn(Z):
        crystal = 2.0 * Z[:, 0] - 0.5 * Z[:, 1]
        smooth_bump = 1.4 * np.exp(-0.35 * (Z[:, 0] ** 2 + Z[:, 1] ** 2 + Z[:, 2] ** 2)) * np.cos(Z[:, 1] - Z[:, 2])
        return crystal + smooth_bump

    proj = UniversalMathGraphProjector(max_terms=5)
    res = proj.project_math_to_graph(
        smooth_manybody_fn,
        X_tr,
        er_schedule=(0.50, 0.15),
        reject_tier4_noise=True,
    )
    assert res.graph.kind == "crystal_plus_smooth_residual"
    assert res.graph.stage_tier == "L3a_orthogonal_smooth_residual"
    assert res.graph.smooth_residual_leaf is not None
    assert res.graph.smooth_residual_leaf.holdout_resid_r2 > 0.70

    # 1. Verify EXACT algebraic orthogonality `⟨f_C, f_F^⊥⟩ = 0` on training domain!
    f_c = res.graph.eval_crystal_batch(X_tr)
    f_f_raw = res.graph.smooth_residual_leaf.eval_raw(X_tr)
    f_f_deflated = f_f_raw - res.graph.smooth_residual_leaf.proj_coef_crystal * f_c
    assert abs(float(np.dot(f_c, f_f_deflated))) < 1e-8

    # 2. Verify far-OOD Mahalanobis leverage shrinks Fluid gate toward 0 (falls back to physical Crystal)!
    gate_id = float(np.mean(res.graph.smooth_residual_leaf.ood_gate(X_tr)))
    gate_ood = float(np.mean(res.graph.smooth_residual_leaf.ood_gate(X_far_ood)))
    assert gate_id > 0.90 and gate_ood < 0.05

    # 3. Verify unseen held-out generalization crushes flat discrete lookup table!
    bd_fallback = proj._fit_universal_bd_fallback(X_tr, smooth_manybody_fn(X_tr), target_er=0.05)
    rmse_smooth_te = float(np.sqrt(np.mean((res.math_fn(X_te) - smooth_manybody_fn(X_te)) ** 2)))
    rmse_table_te = float(np.sqrt(np.mean((bd_fallback.eval_batch(X_te) - smooth_manybody_fn(X_te)) ** 2)))
    assert rmse_smooth_te < 0.4 * rmse_table_te

    # 4. Verify Sleep Consolidation Collapse: Wake hybrid on a hidden Tier-2 law collapses to pure Crystal!
    def hidden_radial_law(Z):
        return 1.5 * Z[:, 0] + np.sqrt(Z[:, 1] ** 2 + Z[:, 2] ** 2 + 1.0)

    proj_wake = UniversalMathGraphProjector(max_terms=4, enable_implicit_tier=False, enable_smooth_residual=True)
    wake_res = proj_wake.project_math_to_graph(hidden_radial_law, X_tr, er_schedule=(0.30, 0.08), reject_tier4_noise=True)
    assert wake_res.graph.kind == "crystal_plus_smooth_residual"

    proj_sleep = UniversalMathGraphProjector(max_terms=4, enable_implicit_tier=True, enable_smooth_residual=True)
    sleep_res = proj_sleep.consolidate_sleep_graph(wake_res.graph, X_tr, hidden_radial_law(X_tr), er_target=1e-2)
    assert sleep_res.sleep_collapsed is True
    assert sleep_res.graph.kind == "operator_dag"
    assert sleep_res.graph.stage_tier == "L2b_implicit_fixed_point"
    assert sleep_res.mdl_saved_bits > 50.0
    # Collapsed Crystal extrapolates cleanly far OOD!
    assert float(np.max(np.abs(sleep_res.graph.eval_batch(X_far_ood) - hidden_radial_law(X_far_ood)))) < 1e-2


def test_tier4_pure_noise_holdout_rejection():
    rng = np.random.default_rng(2031)
    X = rng.normal(size=(100, 4))
    y_noise = rng.normal(size=(100,))

    proj = UniversalMathGraphProjector(max_terms=4)
    res = proj.project_math_to_graph(
        lambda Z: y_noise,
        X,
        er_schedule=(0.50, 0.10),
        sampling_error_es=1.0,
        reject_tier4_noise=True,
    )
    assert res.graph.stage_tier == "L4_tier4_noise_rejected"
    assert res.audit.termination_status == "tier4_noise_rejected"
    assert res.graph.smooth_residual_leaf is None
