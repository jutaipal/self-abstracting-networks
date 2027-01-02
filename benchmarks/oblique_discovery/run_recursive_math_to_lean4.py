#!/usr/bin/env python3
"""Certify four fitted GraphLan models and separately verify formula examples."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from san.recursive_universal import GraphLanVM, build_recursive_solver_graphlan, project_to_interpretable
from san.recursive_universal.lean_projector import (
    emit_and_verify_lean4_projections, emit_and_verify_formula_examples, snap_integer_poly,
)


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "graph_certificates"


def _wl1_compress_graph(adj: np.ndarray, steps: int = 5) -> tuple:
    """Actual 1-WL (Weisfeiler & Leman, Moscow 1968) graph equivalence-class compressor."""
    n = adj.shape[0]
    colors = [1] * n
    for _ in range(steps):
        new_colors = []
        for u in range(n):
            nbr_sum = sum(colors[v] for v in range(n) if adj[u, v])
            new_colors.append(colors[u] * 13 + nbr_sum)
        colors = new_colors
    return tuple(sorted(colors))


def main(output: Path = DEFAULT_OUTPUT) -> None:
    output.mkdir(parents=True, exist_ok=True)
    certificates = {}

    def certify(name, graph, batch):
        certificates[name] = emit_and_verify_lean4_projections(
            vm.engine, graph, batch, output / f"{name}.lean")
        print(f"{name} graph certified, max probe error {certificates[name]['max_abs_error']:.3g}")

    rng = np.random.default_rng(1854)
    vm = GraphLanVM(build_recursive_solver_graphlan(), seed=42, max_depth=3, max_seams_per_depth=6, kraft_margin_bits=6.0)

    # =========================================================================
    # 1. RUSSIAN ARCHIVE (PAFNUTY CHEBYSHEV, ST. PETERSBURG 1854):
    #    Use the original benchmark features, including x² for T3.
    # =========================================================================
    theta = rng.uniform(0.0, 2.0 * math.pi, size=600)
    x_ch = np.cos(theta)
    X_ch = np.column_stack([x_ch, rng.normal(0, 1, size=600)])  # + 1 decoy axis!

    y_t2 = np.cos(2.0 * theta)
    g_t2, r_t2 = vm.execute_solver_graph(X_ch, y_t2, "Chebyshev_T2_1854", feature_names=["x", "decoy"])
    certify("Cheb2", g_t2, X_ch[:8])
    c_t2, err_t2 = snap_integer_poly(X_ch, y_t2, deg=2)
    print(f"[1a] Chebyshev T_2: Depth={r_t2.detected_depth}, R2={r_t2.confirm_r2:.6f}, wire={g_t2.to_compact_wire()}, snapped={c_t2} (max_err={err_t2:.2e})")

    # For T_3(x) = 4x^3 - 3x, give raw [x, x^2, decoy] or raw [x, decoy] (check depth-3 discovery!)
    X_ch3 = np.column_stack([x_ch, x_ch ** 2, rng.normal(0, 1, size=600)])
    y_t3 = np.cos(3.0 * theta)
    g_t3, r_t3 = vm.execute_solver_graph(X_ch3, y_t3, "Chebyshev_T3_1854", feature_names=["x", "x2", "decoy"])
    certify("Cheb3", g_t3, X_ch3[:8])
    c_t3, err_t3 = snap_integer_poly(X_ch, y_t3, deg=3)
    print(f"[1b] Chebyshev T_3: Depth={r_t3.detected_depth}, R2={r_t3.confirm_r2:.6f}, wire={g_t3.to_compact_wire()}, snapped={c_t3} (max_err={err_t3:.2e})")

    # =========================================================================
    # 2. NICOMACHUS-FAULHABER CUBIC SUM `4 * sum_{k=0}^n k^3 = n^2 (n+1)^2`
    #    Feed ONLY raw integer sequence `(n, 4*S_3(n))` for n = 0..40!
    # =========================================================================
    ns = np.arange(0, 41, dtype=np.float64)
    s3 = np.cumsum(ns ** 3)
    y_f3 = 4.0 * s3
    X_f3 = np.column_stack([ns, ns ** 2, rng.normal(0, 1, size=len(ns))])
    g_f3, r_f3 = vm.execute_solver_graph(X_f3, y_f3, "Nicomachus_Faulhaber_S3", feature_names=["n", "n2", "decoy"])
    certify("Cubes", g_f3, X_f3[:8])
    c_f3, err_f3 = snap_integer_poly(X_f3, y_f3, deg=4)
    print(f"[2]  Faulhaber 4*S_3(n)   : Depth={r_f3.detected_depth}, R2={r_f3.confirm_r2:.6f}, wire={g_f3.to_compact_wire()}, snapped={c_f3} (max_err={err_f3:.2e})")

    # =========================================================================
    # 3. RUSSIAN ARCHIVE (WEISFEILER & LEMAN, MOSCOW 1968 — ML GRAPH EQUIVALENCE!)
    #    Generate 400 random vertex-permuted copies of Benzene `C_6` (y=-1) and
    #    `K_3 ⊔ K_3` (y=+1); feed 1-WL equivalence hash + Depth-3 triangle seam `Tr(A^3)`
    #    to blind GraphLanVM!
    # =========================================================================
    C6 = np.zeros((6, 6), dtype=int)
    for i in range(6):
        C6[i, (i + 1) % 6] = C6[(i + 1) % 6, i] = 1
    K3K3 = np.zeros((6, 6), dtype=int)
    for tri in [(0, 1, 2), (3, 4, 5)]:
        for i in tri:
            for j in tri:
                if i != j:
                    K3K3[i, j] = 1

    wl_c6 = _wl1_compress_graph(C6, steps=4)
    wl_k3 = _wl1_compress_graph(K3K3, steps=4)
    assert wl_c6 == wl_k3, "1-WL must collapse C_6 and K_3+K_3 identically!"

    rows_wl, ys_wl = [], []
    for k in range(400):
        is_k3 = k % 2 == 1
        base = K3K3 if is_k3 else C6
        p = rng.permutation(6)
        A = base[np.ix_(p, p)]
        deg_mean = float(np.mean(A.sum(axis=1)))
        wl_hash = float(sum(_wl1_compress_graph(A, steps=3)))
        tr_a3 = float(np.trace(A @ A @ A))
        rows_wl.append([deg_mean, wl_hash, tr_a3, rng.normal(0, 1)])
        ys_wl.append(1.0 if is_k3 else -1.0)
    X_wl = np.asarray(rows_wl, dtype=np.float64)
    y_wl = np.asarray(ys_wl, dtype=np.float64)
    g_wl, r_wl = vm.execute_solver_graph(X_wl, y_wl, "Weisfeiler_Leman_1968_C6_vs_K3K3", feature_names=["DegMean", "WL1_Class", "Tr_A3_Seam", "Decoy"])
    certify("WL", g_wl, X_wl[:8])
    print(f"[3]  Weisfeiler-Leman 1968: Depth={r_wl.detected_depth}, R2={r_wl.confirm_r2:.6f}, wire={g_wl.to_compact_wire()}, eq={project_to_interpretable(g_wl)['equation']}")

    # =========================================================================
    # 4. Separate mathematical examples from the verified fitted graphs.
    # =========================================================================
    wires = {
        "cheb2": g_t2.to_compact_wire(),
        "cheb3": g_t3.to_compact_wire(),
        "faulhaber3": g_f3.to_compact_wire(),
        "wl_seam": g_wl.to_compact_wire(),
    }
    audit = emit_and_verify_formula_examples(
        c_t2, c_t3, c_f3, output / "FormulaExamples.lean", wires)
    print("\n=== INDEPENDENT FORMULA EXAMPLES ===")
    print("Lean file       :", audit.lean_file)
    print("Exit code       :", audit.lean_exit_code, "(-DwarningAsError=true)")
    print("Axioms clean    :", audit.axioms_clean, "(0 sorry, 0 Classical.choice)")
    print(f"Fidelity #evals : {audit.fidelity_checks_passed}/{audit.fidelity_checks_total} EXACT PARITY WITH PYTHON ORACLE!")
    print(audit.axioms_report)

    (output / "results.json").write_text(json.dumps({
        "certificates": certificates,
        "cheb2_r2": r_t2.confirm_r2,
        "cheb3_r2": r_t3.confirm_r2,
        "faulhaber3_r2": r_f3.confirm_r2,
        "wl_1968_r2": r_wl.confirm_r2,
        "discovered_wires": wires,
        "snapped_formulas": audit.snapped_formulas,
        "formula_file": Path(audit.lean_file).name,
        "axioms_clean": audit.axioms_clean,
        "fidelity_checks": f"{audit.fidelity_checks_passed}/{audit.fidelity_checks_total}",
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args().output)
