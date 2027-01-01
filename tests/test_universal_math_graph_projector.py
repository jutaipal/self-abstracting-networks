"""Tests for `UniversalMathGraphProjector` (Coarse-to-Fine `ε_r`, Staged Operator Ladder,
Zero-Infinite Stern-Brocot Readout, Hop-2 Idempotence, and Universal Bounded-Degree Fallback)."""
from __future__ import annotations

import numpy as np

from san.hasa import (
    SelfAbstractingFrameConsolidator,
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


def test_pole3_global_parity_switch_4way_cis_regulatory_logic():
    """Pole-3 (`Π`) test: 4-way combinatorial XOR/parity switch where BOTH flat Crystal (`L0..L2b`)
    AND smooth local Fluid (`L3a`) fail, yet `L2c_global_parity_switch` solves in `fan-in <= 2`
    with exact unseen & far-OOD generalization!"""
    rng = np.random.default_rng(2033)
    X_tr = rng.uniform(-2.0, 2.0, size=(160, 5))
    X_te = rng.uniform(-2.0, 2.0, size=(80, 5))
    X_ood = rng.uniform(5.0, 15.0, size=(40, 5)) * rng.choice([-1.0, 1.0], size=(40, 5))

    def parity4_fn(Z):
        return 2.5 * np.sign(Z[:, 0]) * np.sign(Z[:, 1]) * np.sign(Z[:, 2]) * np.sign(Z[:, 3]) - 0.5

    proj = UniversalMathGraphProjector(max_terms=5)
    res = proj.project_math_to_graph(parity4_fn, X_tr, er_schedule=(0.50, 0.05))
    assert res.graph.stage_tier == "L2c_global_parity_switch"
    assert res.graph.max_graph_degree_ok()  # strictly fan-in <= 2 binary mul tree!
    assert res.hop1_max_err <= 1e-6
    assert res.hop2_idempotent_err <= 1e-6
    assert "sgn(x0)" in res.math_expression and "sgn(x3)" in res.math_expression
    # Exact unseen & far-OOD generalization (impossible for lookup table OR smooth RBF!)
    assert float(np.max(np.abs(res.math_fn(X_te) - parity4_fn(X_te)))) <= 1e-6
    assert float(np.max(np.abs(res.math_fn(X_ood) - parity4_fn(X_ood)))) <= 1e-6


def test_fit_empirical_noisy_three_poles_and_pure_noise_rejection():
    """Real noisy empirical data (`fit_empirical`): recovers exact Tier-1/2/3c/3b laws
    under Gaussian observation noise via Holdout Two-Part MDL, and rejects pure Tier-4 noise!"""
    rng = np.random.default_rng(2034)
    X = rng.uniform(-2.0, 2.0, size=(200, 4))
    eps = rng.normal(0.0, 0.15, size=(200,))
    proj = UniversalMathGraphProjector(max_terms=5)

    # 1. Noisy Tier-2 radial law (`1.5*x0 + sqrt(x1^2 + x2^2 + 1) + noise`)
    y_rad = 1.5 * X[:, 0] + np.sqrt(X[:, 1] ** 2 + X[:, 2] ** 2 + 1.0) + eps
    e_rad = proj.fit_empirical(X, y_rad)
    assert e_rad.selected_tier == "L2b_implicit_fixed_point"
    assert e_rad.holdout_r2 > 0.95
    assert 0.08 <= e_rad.estimated_noise_es <= 0.30

    # 2. Noisy Pole-3 4-way combinatorial switch (`2*sgn(x0)*sgn(x1)*sgn(x2)*sgn(x3) + noise`)
    y_par = 2.0 * np.sign(X[:, 0]) * np.sign(X[:, 1]) * np.sign(X[:, 2]) * np.sign(X[:, 3]) + eps
    e_par = proj.fit_empirical(X, y_par)
    assert e_par.selected_tier == "L2c_global_parity_switch"
    assert e_par.holdout_r2 > 0.95

    # 3. Noisy Pole-2 Crystal + genuine non-additive 3D off-center smooth binding pocket
    y_sm = (
        2.0 * X[:, 0]
        + 3.0 * np.exp(-0.6 * ((X[:, 0] - 0.7) ** 2 + (X[:, 1] + 0.6) ** 2 + (X[:, 2] - 0.5) ** 2))
        + eps
    )
    e_sm = proj.fit_empirical(X, y_sm)
    assert e_sm.selected_tier == "L3a_orthogonal_smooth_residual"
    assert e_sm.holdout_r2 > 0.98

    # 4. Pure Gaussian Tier-4 noise -> REJECTED cleanly on holdout MDL!
    y_null = rng.normal(0.0, 1.0, size=(200,))
    e_null = proj.fit_empirical(X, y_null)
    assert e_null.selected_tier == "L4_tier4_noise_rejected"
    assert e_null.audit.termination_status == "tier4_noise_rejected"


def test_project_portfolio_directly_feeds_frame_consolidator():
    """End-to-end integration: `UniversalMathGraphProjector.project_portfolio` feeds
    multiple mechanisms directly into `SelfAbstractingFrameConsolidator`!"""
    rng = np.random.default_rng(2035)
    X = rng.uniform(-2.0, 2.0, size=(120, 4))
    proj = UniversalMathGraphProjector(max_terms=5)

    p_crys, _ = proj.project_portfolio(lambda Z: (1.0 / 9.0) * Z[:, 0] + 2.0 * Z[:, 1], X, "m_crystal", er_target=0.05)
    p_fluid, _ = proj.project_portfolio(
        lambda Z: 2.0 * Z[:, 0] + 1.4 * np.exp(-0.35 * (Z[:, 0] ** 2 + Z[:, 1] ** 2 + Z[:, 2] ** 2)) * np.cos(Z[:, 1] - Z[:, 2]),
        X,
        "m_fluid",
        er_target=0.50,
    )
    p_pi, _ = proj.project_portfolio(
        lambda Z: 2.0 * np.sign(Z[:, 0]) * np.sign(Z[:, 1]) * np.sign(Z[:, 2]) * np.sign(Z[:, 3]),
        X,
        "m_parity_pi",
        er_target=0.05,
    )

    # Crystal + Fluid alone -> 2 frames (bipartite: `discrete_exact=True` vs `False`)!
    cons = SelfAbstractingFrameConsolidator()
    rep2 = cons.consolidate([p_crys, p_fluid], er_max=0.50)
    assert rep2.n_frames_required == 2
    assert rep2.odd_cycle_certificate is None

    # Adding Pole-3 (`m_parity_pi`: `global_parity_pi=True, smooth_local=False`) alongside
    # Crystal (`discrete_exact=True, global_parity_pi=False`) + Fluid (`discrete_exact=False, smooth_local=True`)
    # forms a REAL 3-mechanism conflict triangle -> consolidator certifies 3 frames!
    rep3 = cons.consolidate([p_crys, p_fluid, p_pi], er_max=0.50)
    assert rep3.n_frames_required == 3
    assert rep3.odd_cycle_certificate is not None and len(rep3.odd_cycle_certificate) == 3


def test_context_gated_regulation_chromatin_switch():
    """Object-in-context law (`y = 2*x0 * I(x1 >= 0) + noise` — e.g. TF activation gated by
    open chromatin): cleanly recovered by `L2d_context_gate` under Holdout MDL with exact far-OOD!"""
    rng = np.random.default_rng(2036)
    X = rng.uniform(-2.0, 2.0, size=(200, 4))
    y = 2.0 * X[:, 0] * (X[:, 1] >= 0.0).astype(np.float64) + rng.normal(0.0, 0.12, size=(200,))
    proj = UniversalMathGraphProjector(max_terms=5)
    res = proj.fit_empirical(X, y)
    assert res.selected_tier == "L2d_context_gate"
    assert res.graph.max_graph_degree_ok()
    assert res.holdout_r2 > 0.96
    assert "I(x1>=0)" in res.math_expression
    # Far-OOD test (10x outside training box): exact context-gated extrapolation!
    X_ood = rng.uniform(-15.0, 15.0, size=(40, 4))
    y_ood_true = 2.0 * X_ood[:, 0] * (X_ood[:, 1] >= 0.0).astype(np.float64)
    ood_r2 = 1.0 - float(np.mean((res.graph.eval_batch(X_ood) - y_ood_true) ** 2)) / float(np.var(y_ood_true))
    assert ood_r2 > 0.995


def test_layer1_bounded_iterative_deepening_hill_n2_sin_product_sleep_and_noise():
    """Tests bounded beam Iterative Deepening Search (`L1d_iterative_deepening`):
      1. Cooperative Hill n=2 binding: `x0^2 / (1 + x0^2)` (depth-2 composition),
      2. Coupled oscillation: `sin(x0 * x1)` (depth-2 non-monotonic precursor!),
      3. Depth-3 nested composition: `|sin(x0 * x1)|`,
      4. Sleep collapse: Wake Smooth Fluid holding hidden Hill n=2 collapses to pure IDS Crystal,
      5. Anti-overfit / guaranteed termination: pure Gaussian noise STILL rejected cleanly!"""
    rng = np.random.default_rng(2037)
    X_tr = rng.uniform(-2.0, 2.0, size=(160, 3))
    X_ood = rng.uniform(5.0, 12.0, size=(40, 3))
    proj = UniversalMathGraphProjector(max_terms=5)

    # 1. Cooperative Hill n=2: `3 * x0^2 / (1 + x0^2)`
    hill_fn = lambda Z: 3.0 * (Z[:, 0] ** 2) / (1.0 + Z[:, 0] ** 2)
    r_hill = proj.project_math_to_graph(hill_fn, X_tr, er_schedule=(0.30, 1e-3))
    assert r_hill.graph.stage_tier == "L1d_iterative_deepening"
    assert r_hill.graph.max_graph_degree_ok()
    assert r_hill.hop1_max_err <= 1e-3
    assert r_hill.hop2_idempotent_err <= 1e-6
    assert float(np.max(np.abs(r_hill.math_fn(X_ood) - hill_fn(X_ood)))) <= 1e-3

    # 2. Coupled oscillation: `2 * sin(x0 * x1)` (requires non-monotonic depth-1 precursor `x0*x1`!)
    sin_prod_fn = lambda Z: 2.0 * np.sin(Z[:, 0] * Z[:, 1])
    r_sp = proj.project_math_to_graph(sin_prod_fn, X_tr, er_schedule=(0.30, 1e-3))
    assert r_sp.graph.stage_tier == "L1d_iterative_deepening"
    assert r_sp.hop1_max_err <= 1e-3
    assert float(np.max(np.abs(r_sp.math_fn(X_ood) - sin_prod_fn(X_ood)))) <= 1e-3

    # 3. Depth-3 nested composition: `|sin(x0 * x1)|`
    d3_fn = lambda Z: np.abs(np.sin(Z[:, 0] * Z[:, 1]))
    r_d3 = proj.project_math_to_graph(d3_fn, X_tr, er_schedule=(0.30, 1e-3))
    assert r_d3.graph.stage_tier == "L1d_iterative_deepening"
    assert r_d3.hop1_max_err <= 1e-3

    # 4. Sleep collapse: Wake Fluid (with IDS disabled) on `2*sin(x0*x1)` -> Sleep collapses to pure IDS Crystal!
    proj_wake = UniversalMathGraphProjector(max_terms=4, enable_iterative_deepening=False, enable_smooth_residual=True)
    w_res = proj_wake.project_math_to_graph(sin_prod_fn, X_tr, er_schedule=(0.30, 0.05), reject_tier4_noise=True)
    assert w_res.graph.kind == "crystal_plus_smooth_residual"
    s_res = proj.consolidate_sleep_graph(w_res.graph, X_tr, sin_prod_fn(X_tr), er_target=1e-2)
    assert s_res.sleep_collapsed is True
    assert s_res.graph.stage_tier == "L1d_iterative_deepening"
    assert float(np.max(np.abs(s_res.graph.eval_batch(X_ood) - sin_prod_fn(X_ood)))) <= 1e-2

    # 5. Pure noisy Tier-4 data: IDS MUST NOT overfit noise!
    y_noise = rng.normal(0.0, 1.0, size=(160,))
    e_noise = proj.fit_empirical(X_tr, y_noise)
    assert e_noise.selected_tier == "L4_tier4_noise_rejected"


def test_singularity_free_log1p_abs_primitive_flat_and_composed_ids():
    """Tests singularity-free `log(1 + |x|)` primitive (`log1p_abs`):
      1. Flat L1 thermodynamic/octave law: `-2 * log(1 + |x0|) + 0.5 * x1`,
      2. Composed depth-2 Lorentzian / Student-t energy law via IDS: `3 * log(1 + x0^2)`,
      3. Zero NaN/Inf at `x = 0` and exact `10x` far-OOD extrapolation!"""
    rng = np.random.default_rng(2038)
    X_tr = rng.uniform(-2.0, 2.0, size=(120, 3))
    X_tr[0] = 0.0  # Explicitly include exact zero to verify zero log(0) singularity!
    X_ood = rng.uniform(8.0, 20.0, size=(32, 3))
    proj = UniversalMathGraphProjector(max_terms=5)

    # 1. Flat L1_unary log law
    f_log = lambda Z: -2.0 * np.log1p(np.abs(Z[:, 0])) + 0.5 * Z[:, 1]
    r_l1 = proj.project_math_to_graph(f_log, X_tr, er_schedule=(0.30, 1e-4))
    assert r_l1.graph.stage_tier == "L1_unary"
    assert r_l1.hop1_max_err <= 1e-4
    assert r_l1.hop2_idempotent_err <= 1e-9
    assert "log(1+|x0|)" in r_l1.math_expression
    assert float(np.max(np.abs(r_l1.math_fn(X_ood) - f_log(X_ood)))) <= 1e-4

    # 2. Composed depth-2 Lorentzian / Student-t log-energy via IDS: `3 * log(1 + x0^2)`
    f_lor = lambda Z: 3.0 * np.log1p(Z[:, 0] ** 2)
    r_lor = proj.project_math_to_graph(f_lor, X_tr, er_schedule=(0.30, 1e-3))
    assert r_lor.graph.stage_tier == "L1d_iterative_deepening"
    assert r_lor.hop1_max_err <= 1e-3
    assert "log(1+|(x0)^2|)" in r_lor.math_expression
    assert float(np.max(np.abs(r_lor.math_fn(X_ood) - f_lor(X_ood)))) <= 1e-3


def test_fit_empirical_unit_invariant_small_slope_and_centered_hinge():
    """Verify fit_empirical never zeros out small physical-unit slopes (e.g. MW ~ 200 Da)
    and natively recovers nonzero-mean scale-break knees via centered empirical hinge."""
    rng = np.random.default_rng(2027)
    n = 360
    # 1. Large-unit linear predictor (MW ~ 50..500 Da, true slope -0.008)
    X_mw = np.column_stack([
        rng.uniform(50.0, 500.0, size=n),
        rng.normal(0.0, 1.0, size=(n, 2)),
    ])
    y_mw = 1.2 - 0.008 * X_mw[:, 0] + 0.05 * rng.normal(size=n)
    proj = UniversalMathGraphProjector()
    res_mw = proj.fit_empirical(X_mw, y_mw)
    assert res_mw.holdout_r2 > 0.98
    assert "x0" in res_mw.math_expression

    # 2. Nonzero-mean scale-break knee (like SPARC log10_gbar ~ -12.5 .. -7.5)
    X_knee = np.column_stack([
        rng.uniform(-12.5, -7.5, size=n),
        rng.normal(0.0, 1.0, size=n),
    ])
    y_knee = -5.0 + 0.5 * X_knee[:, 0] + 0.5 * np.maximum(0.0, X_knee[:, 0] + 10.0) + 0.03 * rng.normal(size=n)
    res_k = proj.fit_empirical(X_knee, y_knee)
    assert res_k.holdout_r2 > 0.99
