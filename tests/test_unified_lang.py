"""Unit tests for Unified Typed Self-Abstracting Language (`san.lang`)."""
from __future__ import annotations

import numpy as np


def test_pillar1_nonlinear_fixpoint_ift_and_contractivity_certificate():
    """Verify exact O(1)-memory Nonlinear IFT gradient (<1e-8) and rejection of unstable loops."""
    from san.lang import (
        TypedGraphTask,
        nonlinear_ift_param_gradient_1reg,
        solve_nonlinear_fixpoint_1reg,
        solve_nonlinear_fixpoint_2reg,
    )

    rng = np.random.default_rng(11)
    V = 10
    A = np.zeros((2, V, V), dtype=np.float64)
    for g in range(2):
        for i in range(V - 1):
            A[g, i, i + 1] = A[g, i + 1, i] = 1.0
        A[g, 0, V - 1] = A[g, V - 1, 0] = 1.0
    X = rng.normal(size=(2, 2, V))
    t = TypedGraphTask(A=A, X=X, y=np.zeros((2, V)))

    # 1. 1-reg Fisher-KPP convergence + exact IFT gradient vs finite diff
    a0, b0, g0 = 0.55, 0.25, 0.75
    sol = solve_nonlinear_fixpoint_1reg(t.A_norm, X[:, 0, :], alpha=a0, beta=b0, gamma=g0, reaction="fisher_kpp")
    assert sol.converged and sol.certified_contractive and sol.max_jacobian_norm < 0.985
    g_out = rng.normal(size=(2, V))
    ga, gb, gg = nonlinear_ift_param_gradient_1reg(
        t.A_norm, X[:, 0, :], sol.state[:, 0, :], g_out, alpha=a0, beta=b0, gamma=g0, reaction="fisher_kpp"
    )
    eps = 1e-6
    sp = solve_nonlinear_fixpoint_1reg(t.A_norm, X[:, 0, :], alpha=a0 + eps, beta=b0, gamma=g0, reaction="fisher_kpp").state[:, 0, :]
    sm = solve_nonlinear_fixpoint_1reg(t.A_norm, X[:, 0, :], alpha=a0 - eps, beta=b0, gamma=g0, reaction="fisher_kpp").state[:, 0, :]
    assert abs(ga - float(np.sum(g_out * (sp - sm)) / (2.0 * eps))) < 1e-8

    # 2. Unstable/non-contractive loop must be flagged NOT contractive!
    sol_bad = solve_nonlinear_fixpoint_1reg(t.A_norm, X[:, 0, :], alpha=1.8, beta=1.5, gamma=0.05, reaction="fisher_kpp")
    assert not sol_bad.certified_contractive

    # 3. 2-reg Gray-Scott coupled equilibrium
    sol2 = solve_nonlinear_fixpoint_2reg(t.A_norm, X[:, 0, :], X[:, 1, :], coupling="gray_scott")
    assert sol2.converged and sol2.certified_contractive and sol2.state.shape == (2, 2, V)


def test_pillar1_dirichlet_and_pure_noise_null():
    """Verify exact Dirichlet harmonic recovery and 0% FD on pure-noise graphs."""
    from san.lang import TypedGraphTask, discover_unified_graph_program, solve_nonlinear_fixpoint_1reg

    rng = np.random.default_rng(19)
    n_tot, V = 30, 12
    A = np.zeros((n_tot, V, V), dtype=np.float64)
    for g in range(n_tot):
        for i in range(V - 1):
            A[g, i, i + 1] = A[g, i + 1, i] = 1.0
        for _ in range(8):
            u, v = int(rng.integers(0, V)), int(rng.integers(0, V))
            if u != v:
                A[g, u, v] = A[g, v, u] = 1.0
    mask = np.zeros((n_tot, V), dtype=np.float64)
    mask[:, [0, 5, 11]] = 1.0
    X = np.zeros((n_tot, 3, V), dtype=np.float64)
    X[:, 0, :] = rng.uniform(-2.0, 2.0, size=(n_tot, V)) * mask
    X[:, 1, :] = mask
    X[:, 2, :] = rng.normal(size=(n_tot, V))
    tmp = TypedGraphTask(A=A, X=X, y=np.zeros((n_tot, V)))
    sol = solve_nonlinear_fixpoint_1reg(
        tmp.A_norm, np.zeros_like(X[:, 0, :]), alpha=1.0, gamma=0.0,
        reaction="dirichlet", boundary_mask=mask, boundary_val=X[:, 0, :],
    )
    y_sig = 1.5 * sol.state[:, 0, :] + rng.normal(scale=0.05, size=(n_tot, V))
    full = TypedGraphTask(A=A, X=X, y=y_sig)
    res = discover_unified_graph_program(full.slice_graphs(np.arange(16)), full.slice_graphs(np.arange(16, 24)), seed=0)
    pred_te = res.predict_fn(full.slice_graphs(np.arange(24, 30)))
    rmse = float(np.sqrt(np.mean((pred_te - 1.5 * sol.state[24:, 0, :]) ** 2)))
    assert rmse < 0.05, f"Expected exact Dirichlet recovery, got rmse={rmse}"

    # Pure noise null -> 0 terms!
    y_null = rng.normal(scale=1.0, size=(n_tot, V))
    full_n = TypedGraphTask(A=A, X=X, y=y_null)
    res_n = discover_unified_graph_program(full_n.slice_graphs(np.arange(16)), full_n.slice_graphs(np.arange(16, 24)), seed=0)
    assert len(res_n.selected_terms) == 0, res_n.selected_terms


def test_pillar2_reconvergent_nand_xor_and_deep_multiplier():
    """Verify exact 4-NAND reconvergent XOR recovery (p=0.5000 vs wrong 0.6094 indep BP),
    exact contradiction/cancellation, and non-saturating depth-119 multiplier propagation."""
    from san.lang import (
        build_circuit_dag,
        dag_gate_belief_propagation,
        dag_topo_backward_observability,
        dag_topo_depth,
        make_array_multiplier_circuit,
    )

    # 1. Exact 4-NAND XOR reconvergent diamond
    dag_xor = build_circuit_dag(
        "nand_xor",
        inputs=["a", "b"],
        gates={
            "x1": ("NAND", ["a", "b"]),
            "x2": ("NAND", ["a", "x1"]),
            "x3": ("NAND", ["b", "x1"]),
            "s": ("NAND", ["x2", "x3"]),
            "na": ("NOT", ["a"]),
            "contra": ("AND", ["a", "na"]),
            "cancel": ("XOR", ["a", "a"]),
        },
    )
    p_ind, _ = dag_gate_belief_propagation(dag_xor, reconvergence=False)
    p_rec, _ = dag_gate_belief_propagation(dag_xor, reconvergence=True)
    idx_s = dag_xor.nodes.index("s")
    idx_c = dag_xor.nodes.index("contra")
    idx_x = dag_xor.nodes.index("cancel")
    assert abs(p_ind[idx_s] - 0.609375) < 1e-6
    assert abs(p_rec[idx_s] - 0.500000) < 1e-9, f"Expected exact 0.5 on 4-NAND XOR, got {p_rec[idx_s]}"
    assert p_rec[idx_c] == 0.0 and p_rec[idx_x] == 0.0

    # 2. Deep 16x16 array multiplier (c6288 scale: >2000 gates, depth > 110)
    mult16 = make_array_multiplier_circuit(16)
    d_fwd, d_bwd = dag_topo_depth(mult16)
    assert mult16.n_nodes > 2000 and int(np.max(d_fwd)) > 110
    p_m, _ = dag_gate_belief_propagation(mult16, reconvergence=True)
    obs_m = dag_topo_backward_observability(mult16, p_m)
    assert np.all((p_m >= 0.0) & (p_m <= 1.0))
    assert np.all((obs_m >= 0.0) & (obs_m <= 1.0))
