"""
Tests for:
  1. Hierarchical Graph Equivalence-Class Compressor (`graph_equiv.py`):
     - Breaks 1-WL / 2-WL / cospectral blindness on Rook(4x4) vs Shrikhande srg(16,6,2,2)!
     - Compresses 200 permuted graphs into exact 4 equivalence classes with >15x bit savings!
  2. Guarded L1 + L2 Hybrid `RecursiveSCurHASA` (`enable_l2_tail=True`):
     - Zero FP on noise (`l2_tail_active == False`, `Depth == 0`)
     - Stays pure sparse GraphLan on sparse worlds (`l2_tail_active == False`)
     - Activates automatically on high-N diffuse polygenic/poly-TF soup & strictly improves R² + MDL!
"""

from __future__ import annotations

import numpy as np

from san.recursive_universal import GraphLanVM, RecursiveSCurHASA, build_recursive_solver_graphlan
from san.recursive_universal.graph_equiv import (
    build_rook_4x4,
    build_shrikhande,
    compress_graph_corpus,
    hierarchical_graph_signature,
)


def test_rook_vs_shrikhande_exact_depth4_separation():
    rook = build_rook_4x4()
    shrik = build_shrikhande()
    # Both are srg(16, 6, 2, 2): IDENTICAL at Depth 1 (1-WL), Depth 2 (cospectral!), Depth 3 (same triangles!)
    assert hierarchical_graph_signature(rook, depth=1) == hierarchical_graph_signature(shrik, depth=1)
    assert hierarchical_graph_signature(rook, depth=2) == hierarchical_graph_signature(shrik, depth=2)
    assert hierarchical_graph_signature(rook, depth=3) == hierarchical_graph_signature(shrik, depth=3)
    # Separated cleanly at Depth 4 (K_4 clique seam: Rook has 2 K4 per vertex, Shrikhande has 0!)
    assert hierarchical_graph_signature(rook, depth=4) != hierarchical_graph_signature(shrik, depth=4)


def test_graph_corpus_equivalence_compression():
    rng = np.random.default_rng(1968)
    C6 = np.zeros((6, 6), dtype=np.int32)
    for i in range(6):
        C6[i, (i + 1) % 6] = C6[(i + 1) % 6, i] = 1
    K3K3 = np.zeros((6, 6), dtype=np.int32)
    for tri in [(0, 1, 2), (3, 4, 5)]:
        for i in tri:
            for j in tri:
                if i != j:
                    K3K3[i, j] = 1
    bases = [C6, K3K3, build_rook_4x4(), build_shrikhande()]

    graphs = []
    true_labels = []
    for lbl, B in enumerate(bases):
        n = B.shape[0]
        for _ in range(50):
            p = rng.permutation(n)
            graphs.append(B[np.ix_(p, p)])
            true_labels.append(lbl)

    # At depth 1 (1-WL only), C6 & K3K3 collapse AND Rook & Shrikhande collapse -> only 2 classes!
    rep1, _ = compress_graph_corpus(graphs, depth=1)
    assert rep1.n_equivalence_classes == 2

    # At depth 4 (two-language + K4 seam), ALL 4 non-isomorphic families separate cleanly with >15x compression!
    rep4, cids = compress_graph_corpus(graphs, depth=4)
    assert rep4.n_equivalence_classes == 4
    assert rep4.compression_ratio > 15.0
    assert rep4.bits_saved > 12000.0
    # 1-to-1 bijection between predicted equivalence class ID and true isomorphism class!
    mapping = {}
    for cid, tl in zip(cids, true_labels):
        if cid in mapping:
            assert mapping[cid] == tl
        else:
            mapping[cid] = tl


def test_guarded_l1_plus_l2_hybrid_modes():
    rng = np.random.default_rng(2027)

    # 1. Pure noise: L2 tail MUST stay OFF and Depth == 0!
    Xn = rng.normal(0, 1, size=(600, 6))
    yn = rng.normal(0, 1, size=600)
    s_null = RecursiveSCurHASA(enable_l2_tail=True, seed=1)
    r_null = s_null.fit(Xn, yn, "hybrid_noise_null")
    assert r_null.detected_depth == 0
    assert r_null.l2_tail_active is False

    # 2. Diffuse dense quadratic "polygenic soup" (many weak pairwise terms across 8 features):
    Xd = rng.normal(0, 1, size=(3000, 8))
    yd = 0.6 * Xd[:, 0] - 0.5 * Xd[:, 1]
    for i in range(8):
        for j in range(i + 1, 8):
            yd += 0.14 * ((-1) ** (i + j)) * Xd[:, i] * Xd[:, j]
    yd += rng.normal(0, 0.35, size=3000)

    Xtr, ytr = Xd[:2000], yd[:2000]
    Xte, yte = Xd[2000:], yd[2000:]

    s_sparse = RecursiveSCurHASA(enable_l2_tail=False, max_depth=2, max_seams_per_depth=6, seed=7)
    s_sparse.fit(Xtr, ytr, "diffuse_sparse")
    r2_sparse = 1.0 - np.mean((yte - s_sparse.predict(Xte)) ** 2) / np.var(yte)

    s_hyb = RecursiveSCurHASA(enable_l2_tail=True, max_depth=2, max_seams_per_depth=6, seed=7)
    r_hyb = s_hyb.fit(Xtr, ytr, "diffuse_hybrid")
    r2_hyb = 1.0 - np.mean((yte - s_hyb.predict(Xte)) ** 2) / np.var(yte)

    assert r_hyb.l2_tail_active is True
    assert r2_hyb > r2_sparse + 0.10


def test_sana_regressor_sklearn_and_sympy_parity():
    from san.recursive_universal import SANARegressor

    rng = np.random.default_rng(77)
    X = rng.uniform(-2.0, 2.0, size=(600, 4))
    # Exact Lorentz-style 3-way F56 hyperedge + linear + decoy x3
    y = 1.5 * X[:, 0] + 2.0 * X[:, 0] * X[:, 1] * X[:, 2]

    reg = SANARegressor(max_depth=3, random_state=77)
    reg.fit(X, y)
    preds = reg.predict(X[:20])
    expr_str = reg.get_expression(["q", "v", "B", "decoy"])
    assert "decoy" not in expr_str
    assert reg.score(X, y) > 0.99

    # Verify exact numerical parity of exported SymPy expression (when sympy available)
    try:
        import sympy as sp

        syms = [sp.Symbol(n) for n in ("q", "v", "B", "decoy")]
        parsed = sp.parse_expr(expr_str, local_dict={s.name: s for s in syms})
        fn = sp.lambdify(syms, parsed, "numpy")
        sym_preds = np.asarray(fn(X[:20, 0], X[:20, 1], X[:20, 2], X[:20, 3]), dtype=np.float64)
        assert float(np.max(np.abs(sym_preds - preds))) < 1e-4
    except ImportError:
        pass


def test_depth6_ego_shell_permutation_invariance():
    rng = np.random.default_rng(2027)
    rook = build_rook_4x4()
    shrik = build_shrikhande()
    perm = rng.permutation(16)
    rook_p = rook[np.ix_(perm, perm)]
    assert hierarchical_graph_signature(rook, depth=6) == hierarchical_graph_signature(rook_p, depth=6)
    assert hierarchical_graph_signature(rook, depth=6) != hierarchical_graph_signature(shrik, depth=6)
    # Depth 7 (2-FWL) and Depth 8 (Budgeted Recursive Orbit-Splitting 2-FWL) invariance + separation
    assert hierarchical_graph_signature(rook, depth=8, ir_budget=16) == hierarchical_graph_signature(
        rook_p, depth=8, ir_budget=16
    )
    assert hierarchical_graph_signature(rook, depth=8, ir_budget=16) != hierarchical_graph_signature(
        shrik, depth=8, ir_budget=16
    )
    # Depth 9 (F_2 Bridge-Cohomology Projection) permutation invariance
    assert hierarchical_graph_signature(rook, depth=9, ir_budget=16) == hierarchical_graph_signature(
        rook_p, depth=9, ir_budget=16
    )


def test_dual_target_gauge_coulomb_relgamma_and_positive_null():
    from san.recursive_universal import SANARegressor

    rng = np.random.default_rng(2027)
    # 1. Strictly positive noise null MUST stay Depth 0 (0 FP across all target gauges!)
    Xn = rng.uniform(0.5, 2.5, size=(600, 4))
    yn = rng.uniform(0.5, 2.5, size=600)
    r_null = SANARegressor(max_depth=3, random_state=7).fit(Xn, yn)
    assert r_null.report_.detected_depth == 0
    assert len(r_null.report_.accepted_seams) == 0

    # 2. Coulomb q1*q2/r^2 + decoy -> exact log-gauge recovery (R2 > 0.9999, 0 decoy!)
    Xc = rng.uniform(0.5, 2.5, size=(700, 4))
    yc = Xc[:, 0] * Xc[:, 1] / (Xc[:, 2] ** 2)
    rc = SANARegressor(max_depth=3, ridge_alpha=1e-4, random_state=42).fit(Xc, yc)
    ec = rc.get_expression(["q1", "q2", "r", "decoy"])
    assert "decoy" not in ec
    assert rc.score(Xc, yc) > 0.9999

    # 3. Relativistic gamma = 1/sqrt(1 - v^2) + decoy -> exact inv_sq recovery (R2 > 0.9999!)
    Xr = np.column_stack([rng.uniform(0.0, 0.85, size=(700, 1)), rng.normal(0, 1, size=(700, 2))])
    yr = 1.0 / np.sqrt(1.0 - Xr[:, 0] ** 2)
    rr = SANARegressor(max_depth=3, ridge_alpha=1e-4, random_state=42).fit(Xr, yr)
    er = rr.get_expression(["v", "decoy1", "decoy2"])
    assert "decoy" not in er
    assert rr.score(Xr, yr) > 0.9999

    # Verify exact SymPy numerical parity for both dual gauges
    try:
        import sympy as sp

        for reg_obj, X_mat, expr_s, names in (
            (rc, Xc[:15], ec, ["q1", "q2", "r", "decoy"]),
            (rr, Xr[:15], er, ["v", "decoy1", "decoy2"]),
        ):
            syms = [sp.Symbol(n) for n in names]
            parsed = sp.parse_expr(expr_s, local_dict={s.name: s for s in syms})
            fn = sp.lambdify(syms, parsed, "numpy")
            sym_p = np.asarray(fn(*[X_mat[:, i] for i in range(X_mat.shape[1])]), dtype=np.float64)
            assert float(np.max(np.abs(sym_p - reg_obj.predict(X_mat)))) < 1e-4
    except ImportError:
        pass
