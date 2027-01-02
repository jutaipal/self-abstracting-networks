"""
Comprehensive 8-Universe Test Suite for `RecursiveSCurHASA`
(Minimal 5-Primitive Universal Recursive Solver on branch `recursive-sc-urhasa`).
"""

from __future__ import annotations

import numpy as np
import pytest

from san.recursive_universal import (
    GraphLanVM,
    RecursiveSCurHASA,
    build_recursive_solver_graphlan,
    project_to_interpretable,
)


def test_1_pure_noise_universe_zero_fp():
    """d=0 Kolmogorov noise: must stop at Depth 0 with ZERO false-positive seams."""
    rng = np.random.default_rng(1)
    X = rng.normal(0.0, 1.0, size=(500, 6))
    y = rng.normal(0.0, 1.0, size=500)
    solver = RecursiveSCurHASA(seed=1)
    rep = solver.fit(X, y, universe_name="noise_null")
    assert rep.detected_depth == 0
    assert len(rep.accepted_seams) == 0


def test_2_heteroscedastic_glitch_f49_whitening():
    """Depth-1 linear world corrupted by 50-sigma sensor glitches + 100x loud noise channel."""
    rng = np.random.default_rng(2)
    X = rng.normal(0.0, 1.0, size=(600, 5))
    X[:, 3] *= 100.0  # 100x loud nuisance axis (F49)
    y = 2.5 * X[:, 0] - 1.8 * X[:, 1] + rng.normal(0.0, 0.2, size=600)
    # Inject extreme 50-sigma glitches in raw X
    X[5, 0] = 50.0
    X[12, 2] = -60.0
    solver = RecursiveSCurHASA(seed=2)
    rep = solver.fit(X, y, universe_name="f49_glitch_linear")
    assert rep.detected_depth == 1
    assert rep.confirm_r2 > 0.90


def test_3_depth2_and_depth3_nested_mdl_depth_elbow():
    """Automatically recurses to exact Depth 2 and Depth 3 on orthogonal Rademacher trees!"""
    rng = np.random.default_rng(3)
    # Depth-2 world: (x0*x1) + (x2*x3)
    X2 = rng.choice([-1.0, 1.0], size=(800, 6))
    y2 = 1.5 * (X2[:, 0] * X2[:, 1]) - 1.2 * (X2[:, 2] * X2[:, 3]) + rng.normal(0, 0.25, 800)
    s2 = RecursiveSCurHASA(seed=3)
    r2 = s2.fit(X2, y2, universe_name="nested_depth2")
    assert r2.detected_depth == 2
    assert r2.confirm_r2 > 0.90

    # Depth-3 world: x0*x1 + (x0*x1)*(x2*x3) -> forces true recursive depth 3!
    X3 = rng.choice([-1.0, 1.0], size=(1200, 6))
    z0 = X3[:, 0] * X3[:, 1]
    z1 = X3[:, 2] * X3[:, 3]
    y3 = 0.9 * z0 + 0.8 * z1 + 1.4 * (z0 * z1) + rng.normal(0, 0.25, 1200)
    s3 = RecursiveSCurHASA(seed=4)
    r3 = s3.fit(X3, y3, universe_name="nested_depth3")
    assert r3.detected_depth == 3
    assert r3.confirm_r2 > 0.92


def test_4_downward_context_sign_flip_f58c():
    """Exact biological F58c switch: x0 activates when ctx>0 and represses when ctx<0 (marginal=0!)."""
    rng = np.random.default_rng(5)
    X = rng.normal(0.0, 1.0, size=(700, 5))
    ctx = X[:, 1]
    y = 1.8 * X[:, 0] * np.where(ctx >= 0.0, 1.0, -1.0) + rng.normal(0, 0.25, 700)
    solver = RecursiveSCurHASA(seed=5)
    rep = solver.fit(X, y, universe_name="bio_f58c_sign_flip")
    assert rep.detected_depth == 2
    assert rep.confirm_r2 > 0.92
    assert any(sp.kind in ("sign_gate", "prod") for sp in rep.accepted_seams)


def test_5_dual_basis_kaleidoscope_f57():
    """Periodic wave cos(2*pi*1.25*x0) has ~0 linear correlation -> caught by SC Dual Explorer!"""
    rng = np.random.default_rng(6)
    X = rng.normal(0.0, 1.0, size=(700, 4))
    y = 2.0 * np.cos(2.0 * np.pi * 1.25 * X[:, 0]) + rng.normal(0, 0.2, 700)
    solver = RecursiveSCurHASA(seed=6)
    rep = solver.fit(X, y, universe_name="f57_dual_wave")
    assert rep.dual_basis_triggered is True
    assert rep.confirm_r2 > 0.90


def test_6_urhasa_oblique_intervention_breaks_collinearity_f48():
    """Wave-0 collinear data along (1, 1): Primitive 4 MUST propose orthogonal probe ~ (1, -1)!"""
    rng = np.random.default_rng(7)
    t = rng.normal(0.0, 1.0, size=300)
    # Strongly confounded Wave-0 measurements: x1 ≈ x0
    X_w0 = np.column_stack([t, t + rng.normal(0.0, 0.02, size=300)])
    y_w0 = 1.5 * X_w0[:, 0] + 0.5 * X_w0[:, 1] + rng.normal(0.0, 0.2, size=300)
    solver = RecursiveSCurHASA(seed=7)
    rep = solver.fit(X_w0, y_w0, universe_name="f48_collinear_wave0")
    assert rep.is_degenerate_f54 is True
    prop = solver.propose_oblique_intervention()
    assert prop.is_degenerate is True
    # Proposed probe vector must be nearly orthogonal to (1, 1) -> opposite signs!
    v = prop.probe_vector
    assert v[0] * v[1] < -0.45
    assert prop.expected_info_gain_bits > 2.0


def test_7_braess_leave_one_out_pruning_f51():
    """Solver runs Braess LOO pruning and never keeps strictly MDL-harmful terms."""
    rng = np.random.default_rng(8)
    X = rng.normal(0.0, 1.0, size=(600, 5))
    y = 2.0 * X[:, 0] + rng.normal(0.0, 0.3, size=600)
    solver = RecursiveSCurHASA(seed=8)
    rep = solver.fit(X, y, universe_name="f51_clean_sparse")
    # Should keep ONLY x0 (exact sparsity = 1!)
    assert len(rep.accepted_seams) == 1
    assert rep.accepted_seams[0].cols == (0,)


def test_8_recursive_meta_sleep_collapses_solver_bloat():
    """SAN on SAN: solving 6 distinct universes and running meta_sleep() strictly collapses library MDL!"""
    solver = RecursiveSCurHASA(seed=10)
    rng = np.random.default_rng(10)
    for u_idx in range(6):
        X = rng.normal(0.0, 1.0, size=(500, 4))
        # Different variable permutations / labels across 6 universes (isomorphic F52!)
        i, j = u_idx % 4, (u_idx + 1) % 4
        y = 1.6 * X[:, i] * np.where(X[:, j] >= 0, 1.0, -1.0) + rng.normal(0, 0.25, 500)
        rep = solver.fit(X, y, universe_name=f"universe_{u_idx}")
        assert rep.confirm_r2 > 0.78
        assert rep.detected_depth == 2

    sleep_rep = solver.meta_sleep()
    assert sleep_rep.fixed_point_reached is True
    assert sleep_rep.bits_collapsed > 0.0
    assert sleep_rep.after_library_bits < sleep_rep.before_library_bits
    assert len(sleep_rep.unified_invariants) >= 1


def test_9_graphlan_homoiconic_execution_compression_and_projection():
    """Write RecursiveSCurHASA itself in GraphLan, execute on 3 worlds, compress macros, project to math!"""
    vm = GraphLanVM(build_recursive_solver_graphlan(), seed=42)
    rng = np.random.default_rng(42)

    # World A: Biological context sign-flip
    Xa = rng.normal(0, 1, size=(600, 4))
    ya = 1.7 * Xa[:, 0] * np.where(Xa[:, 1] >= 0, 1.0, -1.0) + rng.normal(0, 0.25, 600)
    ga, ra = vm.execute_solver_graph(Xa, ya, "bio_switch_A", feature_names=["ΔHydro", "Burial_8A", "Vol", "ProGly"])
    assert ra.confirm_r2 > 0.85

    # World B: Isomorphic context sign-flip on different features
    Xb = rng.normal(0, 1, size=(600, 4))
    yb = -1.5 * Xb[:, 2] * np.where(Xb[:, 3] >= 0, 1.0, -1.0) + rng.normal(0, 0.25, 600)
    gb, rb = vm.execute_solver_graph(Xb, yb, "bio_switch_B", feature_names=["GC", "CpG", "ETS_occ", "Chromatin"])
    assert rb.confirm_r2 > 0.85

    # World C: Pure noise null
    Xc = rng.normal(0, 1, size=(400, 4))
    yc = rng.normal(0, 1, size=400)
    gc, rc = vm.execute_solver_graph(Xc, yc, "noise_null_C")
    assert rc.detected_depth == 0
    assert gc.to_compact_wire() == "#G{}"

    # Project unreadable GraphLan wire strings back to human-readable math + English!
    proj_a = project_to_interpretable(ga)
    assert "ΔHydro" in proj_a["equation"] and "sgn(Burial_8A)" in proj_a["equation"]
    proj_solver = project_to_interpretable(vm.solver_graph)
    assert "MetaSleep" in proj_solver["equation"]

    # Homoiconic macro compression across emitted GraphLan models!
    comp = vm.compress_graphlan_corpus()
    assert "@0" in comp["macros_abstracted"]
    assert comp["compressed_corpus_bits"] <= comp["raw_corpus_bits"] + 150.0  # macro defined cleanly
    assert any("@0(" in w for w in comp["compressed_wires"])


def test_10_sana_arc_mdl_recursive_quotient_and_bravais_wave():
    """SANA v3 pure-MDL ARC engine solves diagonal Bravais waves & non-0 bg gauge transfer with zero NN."""
    from san.recursive_universal.arc_mdl_solver import synthesize_sana_arc_program

    # 1. Diagonal Bravais wave (r + c) % 3 with masked zeros
    def make_diag_pair(H, W, mask_pts):
        full = np.array([[[2, 3, 8][(r + c) % 3] for c in range(W)] for r in range(H)], dtype=int)
        inp = full.copy()
        for r, c in mask_pts:
            inp[r, c] = 0
        return inp, full

    tr = [
        make_diag_pair(6, 6, [(0, 0), (1, 1), (2, 2), (4, 5), (5, 4)]),
        make_diag_pair(5, 5, [(0, 1), (2, 0), (3, 3), (4, 2)]),
    ]
    prog = synthesize_sana_arc_program(tr)
    assert prog is not None
    name, fn = prog
    assert "diag_plus" in name or "lattice" in name
    test_in, test_out = make_diag_pair(7, 7, [(0, 0), (3, 3), (6, 6), (2, 5)])
    assert np.array_equal(fn(test_in), test_out)

    # 2. Non-zero background gauge transfer (bg=8) + exact hole filling (distinct ring sizes + exterior dot)
    def make_hole_pair(H, W, r0, r1, c0, c1, bg=8, border=2, hole=4):
        inp = np.full((H, W), bg, dtype=int)
        inp[r0 : r1 + 1, c0 : c1 + 1] = border
        inp[r0 + 1 : r1, c0 + 1 : c1] = bg
        inp[0, 0] = border  # exterior dot prevents rank/area shortcut
        out = inp.copy()
        out[r0 + 1 : r1, c0 + 1 : c1] = hole
        return inp, out

    prog2 = synthesize_sana_arc_program([
        make_hole_pair(6, 6, 1, 4, 1, 4),
        make_hole_pair(7, 7, 2, 5, 1, 5),
    ])
    assert prog2 is not None
    name2, fn2 = prog2
    assert "bg_gauge(8)" in name2 and "fill_holes" in name2
    t_in, t_out = make_hole_pair(8, 8, 2, 6, 2, 6)
    assert np.array_equal(fn2(t_in), t_out)


def test_11_reversible_topological_peeler_concentric_shell_and_zero_fp():
    """Native reversible Topological Peeler discovers signed concentric shell radial norms without harming pure-noise 0 FP."""
    rng = np.random.default_rng(11)
    # Signed concentric shell manifold in (x0, x1) + 6 isotropic noise dimensions, y = 2.0 * (r - 2.2)
    def gen(n):
        rad = rng.choice([0.3, 1.8, 6.2], size=n) + rng.normal(0.0, 0.05, size=n)
        th = rng.uniform(0.0, 2.0 * np.pi, size=n)
        X = np.column_stack([rad * np.cos(th), rad * np.sin(th), rng.normal(0.0, 1.0, size=(n, 6))])
        y = 2.0 * (rad - 2.6)
        return X, y

    Xtr, ytr = gen(600)
    ytr = ytr + rng.normal(0.0, 0.15, size=len(ytr))
    Xte, yte = gen(250)
    solver = RecursiveSCurHASA(enable_topological_peeler=True, seed=11)
    rep = solver.fit(Xtr, ytr, universe_name="concentric_shell_peeler")
    pred = solver.predict(Xte)
    r2 = 1.0 - float(np.mean((yte - pred) ** 2)) / float(np.var(yte))
    assert r2 > 0.95
    assert any(sp.kind == "topo_shell" for sp in rep.accepted_seams)


def test_12_relational_object_graph_lock_and_key_docking():
    """First-order typed relational object-graph morphism docks floating ligands into D_4-congruent cavities."""
    from san.recursive_universal.relational_morphism import synthesize_relational_morphism

    def make_dock_pair(rot_k: int):
        # 8x8 grid with a solid receptor block (color 8) containing an L-shaped pocket cavity,
        # and a floating ligand (color 2) rotated by rot_k outside the receptor!
        inp = np.zeros((8, 8), dtype=int)
        inp[0:5, 0:5] = 8
        # Carve an L-shaped 3-cell pocket at (1,1), (2,1), (2,2)
        inp[1, 1] = 0
        inp[2, 1] = 0
        inp[2, 2] = 0
        lig = np.array([[2, 0], [2, 2]], dtype=int)
        lig_r = np.rot90(lig, rot_k)
        inp[6 : 6 + lig_r.shape[0], 5 : 5 + lig_r.shape[1]] = lig_r
        out = np.zeros((8, 8), dtype=int)
        out[0:5, 0:5] = 8
        out[1, 1] = 2
        out[2, 1] = 2
        out[2, 2] = 2
        return inp, out

    prog = synthesize_relational_morphism([make_dock_pair(0), make_dock_pair(1)])
    assert prog is not None
    name, fn = prog
    assert "morph_dock" in name
    t_in, t_out = make_dock_pair(3)
    assert np.array_equal(fn(t_in), t_out)




