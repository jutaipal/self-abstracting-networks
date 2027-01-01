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

    # 2. Nested 8-NAND XOR(a, XOR(a, AND(b1, b2))) == AND(b1, b2) -> exact p = 0.2500 via Cutset BP!
    from san.lang import dag_cutset_conditioned_bp
    dag_nest = build_circuit_dag(
        "nested_8nand_xor",
        inputs=["a", "b1", "b2"],
        gates={
            "b": ("AND", ["b1", "b2"]),
            "n1": ("NAND", ["a", "b"]), "n2": ("NAND", ["a", "n1"]), "n3": ("NAND", ["b", "n1"]), "x1": ("NAND", ["n2", "n3"]),
            "m1": ("NAND", ["a", "x1"]), "m2": ("NAND", ["a", "m1"]), "m3": ("NAND", ["x1", "m1"]), "out": ("NAND", ["m2", "m3"]),
        },
    )
    p_cut, csz = dag_cutset_conditioned_bp(dag_nest, max_cone_depth=6, max_cutset=5)
    idx_out = dag_nest.nodes.index("out")
    assert abs(p_cut[idx_out] - 0.250000) < 1e-9, f"Expected exact 0.25 on nested 8-NAND XOR, got {p_cut[idx_out]}"
    assert csz[idx_out] == 3.0

    # 3. Deep 16x16 array multiplier (c6288 scale: >2000 gates, depth > 110)
    mult16 = make_array_multiplier_circuit(16)
    d_fwd, d_bwd = dag_topo_depth(mult16)
    assert mult16.n_nodes > 2000 and int(np.max(d_fwd)) > 110
    p_m, _ = dag_gate_belief_propagation(mult16, reconvergence=True)
    obs_m = dag_topo_backward_observability(mult16, p_m)
    assert np.all((p_m >= 0.0) & (p_m <= 1.0))
    assert np.all((obs_m >= 0.0) & (obs_m <= 1.0))


def test_pillar3_smiles_parser_scaffolds_and_topocycle():
    """Verify pure-Python SMILES parser (zero RDKit), Bemis-Murcko scaffold separation,
    and FIXPOINT_MINPLUS + CYCLE_BASIS fused-ring detection."""
    from san.lang import extract_molecular_graph_primitives, parse_smiles_to_graph

    # Benzene, Naphthalene (2 fused rings -> 2 junction atoms!), Ethanol (acyclic), Indole ([nH])
    m_benz = parse_smiles_to_graph("c1ccccc1", y=-2.0)
    m_naph = parse_smiles_to_graph("c1ccc2ccccc2c1", y=-3.6)
    m_eth = parse_smiles_to_graph("CCO", y=1.1)
    m_ind = parse_smiles_to_graph("c1ccc2[nH]ccc2c1", y=-1.5)
    assert all(m is not None for m in (m_benz, m_naph, m_eth, m_ind))
    assert m_benz.scaffold_id != m_naph.scaffold_id
    assert m_eth.scaffold_id.startswith("ACYCLIC_")
    # Indole [nH] must have exactly 1 explicit H on N!
    n_idx = m_ind.atoms.index("N")
    assert m_ind.n_hydrogens[n_idx] == 1.0

    pr = extract_molecular_graph_primitives([m_benz, m_naph, m_eth, m_ind])
    names = pr["unified_topocycle_names"]
    X = pr["unified_topocycle"]
    fused_col = names.index("CYCLE_FUSED_ATOMS")
    diam_col = names.index("MINPLUS_DIAM")
    assert X[0, fused_col] == 0.0  # Benzene: 1 ring, 0 fused atoms
    assert X[1, fused_col] == 2.0  # Naphthalene: 2 fused junction atoms!
    assert X[2, fused_col] == 0.0  # Ethanol: acyclic
    assert X[1, diam_col] == 5.0   # Naphthalene topological diameter == 5


def test_pillar4_continuous_degenerate_pwm_and_random_null():
    """Verify discover_denovo_pwms_fhs recovers degenerate variable-width motifs (e.g. TGANTCA)
    under 5% ±9.0 spikes while returning 0 PWMs on pure random ACGT null."""
    from san.fhs import discover_denovo_pwms_fhs, extract_denovo_pwm_features

    rng = np.random.default_rng(3042)
    N, L = 1000, 120
    bases = np.array(list("ACGT"))
    seqs = []
    occ = np.zeros((N, 2), dtype=np.float64)
    for i in range(N):
        arr = rng.choice(bases, size=L)
        if rng.random() < 0.28:
            # Degenerate 7-bp AP-1: TGA[ACGT]TCA
            mid = str(rng.choice(bases))
            pos = int(rng.integers(5, 50))
            arr[pos : pos + 7] = list(f"TGA{mid}TCA")
            occ[i, 0] = 1.0
        if rng.random() < 0.28:
            # Exact 6-bp E-box: CACGTG
            pos = int(rng.integers(60, 105))
            arr[pos : pos + 6] = list("CACGTG")
            occ[i, 1] = 1.0
        seqs.append("".join(arr))
    y = 2.4 * occ[:, 0] - 2.0 * occ[:, 1] + rng.normal(scale=0.4, size=N)
    sp = rng.choice(N, size=50, replace=False)
    y[sp] += rng.choice((-1.0, 1.0), size=50) * 9.0
    splits = [arr for arr in np.array_split(np.arange(N), 4)]

    res = discover_denovo_pwms_fhs(seqs, y, splits, max_pwms=10)
    assert len(res.pwms) >= 2
    X_f, names = extract_denovo_pwm_features(seqs[:40], res.pwms, n_prox_top=2)
    assert X_f.shape[0] == 40 and X_f.shape[1] == len(names)

    # Pure random ACGT null with identical 5% ±9.0 spikes -> 0 PWMs!
    seqs_n = ["".join(rng.choice(bases, size=L)) for _ in range(N)]
    y_n = rng.normal(scale=0.5, size=N)
    y_n[sp] += rng.choice((-1.0, 1.0), size=50) * 9.0
    res_n = discover_denovo_pwms_fhs(seqs_n, y_n, splits, max_pwms=10)
    assert len(res_n.pwms) == 0, [p.consensus for p in res_n.pwms]


def test_pillar5_anytime_kraft_ville_and_eb_registry():
    """Verify monotonic anytime Kraft-Ville penalty and sign-invariant EB macro promotion."""
    from san.lang import MacroRegistryEntry, anytime_kraft_ville_penalty_bits

    b1 = anytime_kraft_ville_penalty_bits(1, alpha=0.05)
    b10 = anytime_kraft_ville_penalty_bits(10, alpha=0.05)
    b100 = anytime_kraft_ville_penalty_bits(100, alpha=0.05)
    assert 4.0 < b1 < b10 < b100
    # Sign-invariant Variance-Component EB promotes opposite-sign (+1.2, -1.2) reuse!
    ent = MacroRegistryEntry(name="DAG_BP_SW", modality="dag_logic")
    ent.update_eb(+1.2, 0.05)
    assert not ent.promoted
    ent.update_eb(-1.2, 0.05)
    assert ent.promoted and ent.tau2_eb > 1.4


def test_pillar6_egraph_confluence_and_semantic_4nand_xor():
    """Verify E-Graph algebraic saturation, 100% permutation confluence, and FHS semantic collapse."""
    from san.lang import Const, EGraph, Op, Var, compile_and_compress_expr, eval_expr_numpy

    rng = np.random.default_rng(77)
    a, b, x = Var("a"), Var("b"), Var("x")
    n1 = Op("NAND", a, b)
    nand_xor = Op("NAND", Op("NAND", a, n1), Op("NAND", b, n1))
    env = {"a": rng.integers(0, 2, size=64).astype(float), "b": rng.integers(0, 2, size=64).astype(float)}
    opt, st = compile_and_compress_expr(nand_xor, env_probe=env, library_hints=[Op("XOR", a, b)])
    assert opt.describe() == "XOR(a, b)"
    assert st["bits_saved"] > 20.0

    # Spectral cancellation: ADD(SUB(x, NBR_MEAN(x)), NBR_MEAN(x)) ==> x
    expr_spec = Op("ADD", Op("SUB", x, Op("NBR_MEAN", x)), Op("NBR_MEAN", x))
    opt2, _ = compile_and_compress_expr(expr_spec)
    assert opt2.describe() == "x"


def test_pillar7_robust_fhs_vc_eb_beats_gaussian_under_outliers_and_null():
    """Verify Robust_FHS_VC_EB recovers weak random-sign signals under 10x hetero + 5% spikes
    while keeping 0% FWER on a matched outlier pure-noise null."""
    from san.lang import run_multitask_eb_pool

    rng = np.random.default_rng(505)
    M, n_tr, n_va, n_te, d = 8, 500, 250, 400, 8
    tasks_sig, tasks_null = [], []
    for m in range(M):
        n_tot = n_tr + n_va + n_te
        X = rng.normal(size=(n_tot, d))
        Phi = np.column_stack([X, X[:, 1] * X[:, 2], rng.normal(size=(n_tot, 80))])
        s1 = 1.0 if (m % 2 == 0) else -1.0
        s2 = 1.0 if ((m // 2) % 2 == 0) else -1.0
        yc = s1 * 0.22 * X[:, 0] + s2 * 0.22 * (X[:, 1] * X[:, 2])
        sig = 0.20 + 0.90 * (X[:, 3] ** 2)
        eps = rng.normal(size=n_tot) * sig
        sp = rng.choice(n_tot, size=int(0.05 * n_tot), replace=False)
        eps[sp] += rng.choice((-1.0, 1.0), size=len(sp)) * 10.0
        ys = yc + eps
        i1, i2 = n_tr, n_tr + n_va
        tasks_sig.append((Phi[:i1], Phi[i1:i2], Phi[i2:], ys[:i1], ys[i1:i2], yc[i2:]))
        tasks_null.append((Phi[:i1], Phi[i1:i2], Phi[i2:], eps[:i1], eps[i1:i2], np.zeros(n_te)))

    res_g = run_multitask_eb_pool(tasks_sig, method="gaussian_vc_eb")
    res_r = run_multitask_eb_pool(tasks_sig, method="robust_fhs_vc_eb")
    assert {0, d}.issubset(set(res_r.selected_features)), res_r.selected_features
    assert res_r.mean_test_r2 > res_g.mean_test_r2 + 0.5

    res_null = run_multitask_eb_pool(tasks_null, method="robust_fhs_vc_eb")
    assert len(res_null.selected_features) == 0, res_null.selected_features


def test_pillar3b_electronic_ionization_and_smiles_permutation_invariance():
    """Verify formal charge parsing, acid/base pH-7.4 ionization detection, and exact SMILES atom-order invariance."""
    from san.lang import extract_molecular_electronic_primitives, parse_smiles_to_graph

    # Ibuprofen (carboxylic acid) in two different SMILES atom orderings + piperazine (basic amine) + zwitterion (glycine)
    m_ibu_a = parse_smiles_to_graph("CC(C)Cc1ccc(cc1)C(C)C(=O)O")
    m_ibu_b = parse_smiles_to_graph("OC(=O)C(C)c1ccc(CC(C)C)cc1")
    m_pip = parse_smiles_to_graph("C1CNCCN1")
    m_gly = parse_smiles_to_graph("NCC(=O)O")
    m_nitro = parse_smiles_to_graph("c1ccc(cc1)[N+](=O)[O-]")
    assert all(m is not None for m in (m_ibu_a, m_ibu_b, m_pip, m_gly, m_nitro))
    assert m_ibu_a.scaffold_id == m_ibu_b.scaffold_id
    assert float(np.sum(np.abs(m_nitro.formal_charge))) == 2.0

    pr = extract_molecular_electronic_primitives([m_ibu_a, m_ibu_b, m_pip, m_gly, m_nitro])
    X = pr["unified_electronic_topocycle"]
    names = pr["unified_electronic_topocycle_names"]
    # Exact SMILES atom-order invariance (< 1e-12)
    assert float(np.max(np.abs(X[0] - X[1]))) < 1e-12
    assert X[0, names.index("ION_CARBOXYL_OH")] == 1.0
    assert X[2, names.index("ION_BASIC_AMINE")] == 2.0
    assert X[3, names.index("ION_ZWITTERION")] == 1.0
    assert X[4, names.index("FG_NITRO_N")] == 1.0


def test_pillar8_matrix_free_spectral_exactness_and_cycle_guard():
    """Verify matrix-free Chebyshev heat/Green's & deflated Lanczos Fiedler match dense eigh,
    and verify `dag_logic.build_circuit_dag` catches directed combinational cycles."""
    import pytest
    from scipy import sparse
    from san.lang import (
        build_circuit_dag,
        build_normalized_laplacian_sparse,
        cg_greens_resolvent_apply,
        extract_matrix_free_spectral_features,
    )

    # 1. Cycle detection guard
    cyc_gates = {"g1": ("NAND", ["x", "g2"]), "g2": ("NAND", ["x", "g1"])}
    d_cyc = build_circuit_dag("cyc", ["x"], cyc_gates, strict_dag=False)
    assert d_cyc.has_cycle and not d_cyc.is_dag
    with pytest.raises(ValueError):
        build_circuit_dag("cyc", ["x"], cyc_gates, strict_dag=True)

    # 2. Matrix-free spectral exactness vs dense eigh on a 2-community graph (V = 60)
    rng = np.random.default_rng(812)
    V = 60
    A = np.zeros((V, V), dtype=np.float64)
    for i in range(V):
        A[i, (i + 1) % V] = A[(i + 1) % V, i] = 1.0
    for _ in range(90):
        u, v = int(rng.integers(0, V // 2)), int(rng.integers(0, V // 2))
        if u != v:
            A[u, v] = A[v, u] = 1.0
        u2, v2 = int(rng.integers(V // 2, V)), int(rng.integers(V // 2, V))
        if u2 != v2:
            A[u2, v2] = A[v2, u2] = 1.0
    L_sym, _, _ = build_normalized_laplacian_sparse(sparse.csr_matrix(A))
    evals, evecs = np.linalg.eigh(L_sym.toarray())
    exact_h3 = np.sum((evecs ** 2) * np.exp(-3.0 * evals)[None, :], axis=1)
    exact_gr = np.sum((evecs ** 2) * (1.0 / (evals + 0.25))[None, :], axis=1)
    exact_fe = float(V) * (evecs[:, 1] ** 2)

    cert = extract_matrix_free_spectral_features(sparse.csr_matrix(A), exact_if_small_v=120)
    assert float(np.max(np.abs(cert.heat_diag_t3 - exact_h3))) < 1e-12
    assert float(np.max(np.abs(cert.greens_diag - exact_gr))) < 1e-9
    assert float(np.max(np.abs(cert.fiedler_energy - exact_fe))) < 1e-6
    assert cert.heat_t3_err_bound < 1e-12 and cert.fiedler_residual < 1e-6

    b = rng.normal(size=V)
    x_cg, _ = cg_greens_resolvent_apply(L_sym, b, alpha=0.25)
    x_ex = np.linalg.solve(L_sym.toarray() + 0.25 * np.eye(V), b)
    assert float(np.max(np.abs(x_cg - x_ex))) < 1e-6


def test_pillar9_se3_exact_invariance_wtzero_and_antisymmetry():
    """Verify exact SO(3) x R^3 rigid-motion invariance (<1e-11), WT->WT == 0, and f(A->B)+f(B->A)==0."""
    from san.lang import (
        ProteinStructure3D,
        extract_mutation_se3_features,
        extract_se3_residue_environment,
        fit_boltzmann_assay_nuisance_link,
        predict_boltzmann_assay_link,
    )

    rng = np.random.default_rng(919)
    L = 24
    # Build a helical 3D protein with authentic non-collinear backbone
    N_p, CA, C_p, O_p, CB = [np.zeros((L, 3)) for _ in range(5)]
    heav = []
    for i in range(L):
        th = i * (2.0 * np.pi / 3.6)
        CA[i] = [2.3 * np.cos(th), 2.3 * np.sin(th), 1.5 * i]
        rad = np.array([np.cos(th), np.sin(th), 0.1])
        rad /= np.linalg.norm(rad)
        tang = np.array([-np.sin(th), np.cos(th), 0.65])
        tang /= np.linalg.norm(tang)
        CB[i] = CA[i] + 1.53 * rad
        N_p[i] = CA[i] - 0.95 * tang + 0.4 * np.cross(rad, tang) - 0.3 * rad
        C_p[i] = CA[i] + 0.95 * tang - 0.4 * np.cross(rad, tang) - 0.3 * rad
        O_p[i] = C_p[i] + np.array([0.0, 0.0, 1.23])
        heav.append(np.vstack([N_p[i], CA[i], C_p[i], O_p[i], CB[i], CB[i] + 1.5 * rad]))
    prot = ProteinStructure3D("test_helix", "ALIVFMWDEKRQNSHTGPYCALIV", N_p, CA, C_p, O_p, CB, heav)
    env0 = extract_se3_residue_environment(prot)

    # Random SO(3) rotation (det = +1) + translation
    M = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(M)
    Q = Q * np.sign(np.diag(R))[None, :]
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    env1 = extract_se3_residue_environment(prot.apply_rigid_se3(Q, np.array([42.0, -17.5, 99.1])))
    for k in env0:
        assert float(np.max(np.abs(env0[k] - env1[k]))) < 1e-11, f"SE(3) drift in {k}"

    # Exact WT->WT == 0 and antisymmetry f(A->B) + f(B->A) == 0
    v_wt, _ = extract_mutation_se3_features(env0, 8, prot.seq[8], prot.seq[8], mode="se3_full_wtzero")
    assert float(np.max(np.abs(v_wt))) == 0.0
    v_ab, _ = extract_mutation_se3_features(env0, 8, "L", "D", mode="se3_antisym")
    v_ba, _ = extract_mutation_se3_features(env0, 8, "D", "L", mode="se3_antisym")
    assert float(np.max(np.abs(v_ab + v_ba))) < 1e-12

    # Boltzmann nuisance calibration recovers nonlinear sigmoid under spikes
    ddg = np.linspace(-4.0, 2.0, 80)
    y_ab = 0.2 + 1.0 / (1.0 + np.exp((1.0 + ddg) / 0.7))
    y_noisy = y_ab.copy()
    y_noisy[[5, 25, 60]] += 2.5
    pars = fit_boltzmann_assay_nuisance_link(ddg, y_noisy)
    pred = predict_boltzmann_assay_link(ddg, pars)
    assert float(np.sqrt(np.mean((pred - y_ab) ** 2))) < 0.03


def test_pillar10_coupled_ast_fixpoint_ift_and_pruning():
    """Verify exact O(1)-memory 2-register coupled AST IFT gradients (<1e-8) and
    automatic block-JVP pruning of unstable supercritical mutated ASTs."""
    from san.lang import (
        CoupledASTProgram,
        coupled_ift_adjoint_and_grad,
        solve_coupled_ast_fixpoint,
    )

    rng = np.random.default_rng(1010)
    G, V = 2, 10
    M = np.zeros((G, V, V), dtype=np.float64)
    for g in range(G):
        A = np.zeros((V, V), dtype=np.float64)
        for i in range(V):
            A[i, (i + 1) % V] = A[(i + 1) % V, i] = 1.0
        M[g] = A / np.maximum(A.sum(axis=1, keepdims=True), 1.0)
    x0 = rng.normal(size=(G, V))
    x1 = rng.normal(size=(G, V))

    prog = CoupledASTProgram(
        atoms_u=["M_u", "cubic_u", "v", "x0"],
        atoms_v=["M_v", "uv2", "u", "x1"],
        weights_u=np.array([0.40, -0.25, -0.20, 0.45]),
        weights_v=np.array([0.35, 0.18, 0.25, 0.35]),
    )
    sol = solve_coupled_ast_fixpoint(prog, M, x0, x1)
    assert sol.converged and sol.certified_contractive and sol.max_block_jnorm < 0.985

    gu = rng.normal(size=(G, V))
    gv = rng.normal(size=(G, V))
    _, _, gwu, gwv = coupled_ift_adjoint_and_grad(prog, M, x0, x1, sol.u, sol.v, gu, gv)
    eps = 1e-6
    for k in range(len(prog.weights_u)):
        wp = prog.weights_u.copy(); wp[k] += eps
        wm = prog.weights_u.copy(); wm[k] -= eps
        sp = solve_coupled_ast_fixpoint(CoupledASTProgram(prog.atoms_u, prog.atoms_v, wp, prog.weights_v), M, x0, x1)
        sm = solve_coupled_ast_fixpoint(CoupledASTProgram(prog.atoms_u, prog.atoms_v, wm, prog.weights_v), M, x0, x1)
        fd = float(np.sum(gu * (sp.u - sm.u) + gv * (sp.v - sm.v)) / (2.0 * eps))
        assert abs(gwu[k] - fd) < 1e-8

    # Supercritical unstable loop must be rejected (`certified_contractive == False`, zero NaN!)
    prog_bad = CoupledASTProgram(
        atoms_u=["M_u", "v", "x0"], atoms_v=["M_v", "u", "x1"],
        weights_u=np.array([1.65, -0.4, 0.5]), weights_v=np.array([1.50, 0.5, 0.5]),
    )
    sol_bad = solve_coupled_ast_fixpoint(prog_bad, M, x0, x1)
    assert not sol_bad.certified_contractive
    assert np.all(np.isfinite(sol_bad.u)) and np.all(np.isfinite(sol_bad.v))


def test_pillar5b_voi_lifelong_router_speedup_and_null_guard():
    """Verify Pillar 5B structural-signature + VoI template router achieves one-shot macro reuse
    on sign-flipped matching tasks with far fewer ridge solves and 0% FD on pure noise."""
    from san.lang import PolymorphicLifelongLanguageDirector, PolymorphicTaskItem

    rng = np.random.default_rng(5050)
    names = [f"f{i}" for i in range(16)]

    def _mk(tid: str, sgn: float, is_null: bool = False) -> PolymorphicTaskItem:
        X = rng.normal(size=(450, 16))
        yc = np.zeros(450) if is_null else sgn * (1.8 * X[:, 2] - 1.4 * X[:, 7])
        yo = yc + rng.normal(scale=0.15 if not is_null else 1.0, size=450)
        return PolymorphicTaskItem(
            task_id=tid,
            modality="graph_node",
            is_null=is_null,
            has_noise_shift=False,
            payload={
                "X_tr": X[:200], "y_tr": yo[:200],
                "X_cf": X[200:300], "y_cf": yo[200:300],
                "X_te": X[300:], "y_te_clean": yc[300:],
                "feat_names": names,
            },
        )

    director = PolymorphicLifelongLanguageDirector(
        enable_eb_macro_reuse=True, enable_anytime_guard=True, enable_voi_router=True
    )
    r1 = director.run_task(_mk("t1_pos", +1.0))
    r2 = director.run_task(_mk("t2_neg_signflip", -1.0))  # exact sign flip -> VoI 1-shot hit!
    r3 = director.run_task(_mk("t3_null", 0.0, is_null=True))
    assert r1.test_r2 > 0.95 and r2.test_r2 > 0.95
    assert r2.action_taken == "fast_macro_reuse"
    assert r2.ridge_solves <= 2 and r2.ridge_solves < r1.ridge_solves
    assert not r3.false_discovery and r3.n_terms == 0


def test_pillar3c_hammett_inductive_and_intramolecular_hbond():
    """Verify Pillar 3C pure-graph inductive FIXPOINT diffusion, intramolecular 5/6-ring H-bond
    detection, rotatable bond counting, and exact SMILES atom-order invariance (<1e-12)."""
    from san.lang import extract_molecular_hammett_primitives, parse_smiles_to_graph

    m_sal_a = parse_smiles_to_graph("O=C(O)c1ccccc1O")          # salicylic acid (intra 6-ring H-bond!)
    m_sal_b = parse_smiles_to_graph("Oc1ccccc1C(=O)O")          # salicylic acid permuted SMILES!
    m_tfe = parse_smiles_to_graph("FC(F)(F)CCN")                # strong inductive EWG on amine N
    m_pra = parse_smiles_to_graph("CCCN")                       # unsubstituted aliphatic amine N
    m_pen = parse_smiles_to_graph("CCCCC")                      # pentane: 2 rotatable bonds (C2-C3, C3-C4)
    assert all(m is not None for m in (m_sal_a, m_sal_b, m_tfe, m_pra, m_pen))

    pr = extract_molecular_hammett_primitives([m_sal_a, m_sal_b, m_tfe, m_pra, m_pen])
    X = pr["unified_hammett_topocycle"]
    names = pr["unified_hammett_topocycle_names"]
    assert float(np.max(np.abs(X[0] - X[1]))) < 1e-12  # exact SMILES permutation invariance!
    assert X[0, names.index("TOPO_INTRA_HBOND_56")] >= 2.0      # salicylic acid intra H-bond detected!
    assert X[2, names.index("IND_FIXP_ON_N")] > X[3, names.index("IND_FIXP_ON_N")] + 0.015  # 3-bond CF3 inductive pull on N!
    assert X[4, names.index("TOPO_N_ROTBONDS")] == 2.0          # pentane has exactly 2 rotatable bonds!

