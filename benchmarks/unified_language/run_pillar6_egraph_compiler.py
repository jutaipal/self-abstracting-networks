"""Pillar 6 Benchmark (`run_pillar6_egraph_compiler.py`): Algebraic + FHS-Semantic E-Graph Compiler
Confluence, MDL Bit Compression, FLOP Reduction & Cross-Topology Equivalence Verification.

Tests `san.lang.egraph`:
  1. **100% Church-Rosser Confluence Audit** across 40 randomized rewrite-rule permutations on
     complex nested graph-Laplacian, algebraic, and Boolean expressions.
  2. **Algebraic + Graph-Operator + FHS-Semantic Compression Suite** (8 benchmark programs,
     including collapsing a 4-NAND reconvergent XOR subcircuit to 1-op `XOR(a, b)` via FHS
     cross-probe semantic equivalence, collapsing `ADD(SUB(x, NBR_MEAN(x)), NBR_MEAN(x))` -> `x`,
     collapsing redundant double involutions/idempotencies/Laplacians, measuring exact MDL bits
     saved, FLOPs reduced, and probe numerical exactness `< 1e-12`).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.lang.egraph import (
    Const,
    EGraph,
    Expr,
    Op,
    Var,
    compile_and_compress_expr,
    eval_expr_numpy,
)


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2027)
    Ng, V = 12, 14
    A = np.zeros((Ng, V, V), dtype=np.float64)
    for g in range(Ng):
        for i in range(V - 1):
            A[g, i, i + 1] = A[g, i + 1, i] = 1.0
        for _ in range(10):
            u, v = int(rng.integers(0, V)), int(rng.integers(0, V))
            if u != v:
                A[g, u, v] = A[g, v, u] = 1.0
    An = A / np.maximum(np.sum(A, axis=-1, keepdims=True), 1.0)
    Ln = np.eye(V)[None, :, :] - An

    env_cont = {
        "x0": rng.normal(size=(Ng, V)),
        "x1": rng.normal(size=(Ng, V)),
    }
    env_bool = {
        "a": rng.integers(0, 2, size=(Ng, V)).astype(np.float64),
        "b": rng.integers(0, 2, size=(Ng, V)).astype(np.float64),
    }

    x0, x1 = Var("x0"), Var("x1")
    a, b = Var("a"), Var("b")

    # 4-NAND reconvergent XOR circuit (exact c6288 full-adder XOR subcircuit!)
    n1 = Op("NAND", a, b)
    n2 = Op("NAND", a, n1)
    n3 = Op("NAND", b, n1)
    nand_xor = Op("NAND", n2, n3)

    # 8 benchmark test cases covering algebraic, graph-Laplacian, Boolean, and FHS-semantic compression
    cases = [
        ("C1_Laplacian_Def",         Op("SUB", x0, Op("NBR_MEAN", x0)), env_cont, []),
        ("C2_Spectral_Cancel",       Op("ADD", Op("SUB", x0, Op("NBR_MEAN", x0)), Op("NBR_MEAN", x0)), env_cont, []),
        ("C3_Nested_Idempotent",     Op("ABS", Op("SQ", Op("MUL", Op("RELU", Op("RELU", x0)), Const(1.0)))), env_cont, []),
        ("C4_Square_And_ZeroFold",   Op("ADD", Op("MUL", Op("L_NORM", x0), Op("L_NORM", x0)), Op("SUB", x1, x1)), env_cont, []),
        ("C5_DoubleNeg_SubFlip",     Op("NEG", Op("NEG", Op("NEG", Op("SUB", x0, x1)))), env_cont, []),
        ("C6_Bool_Contradiction",    Op("OR", Op("AND", a, Op("NOT", a)), Op("XOR", b, b)), env_bool, []),
        ("C7_DeMorgan_NAND_OR",      Op("NAND", Op("NOT", a), Op("NOT", b)), env_bool, []),
        ("C8_FHS_4NAND_to_XOR",      nand_xor, env_bool, [Op("XOR", a, b), Op("AND", a, b), Op("OR", a, b)]),
    ]

    rule_names = [
        "const_fold", "identities_annihilators", "double_involution",
        "idempotency", "graph_laplacian", "boolean_laws", "comm_assoc_collect",
    ]

    results_list: List[Dict[str, Any]] = []
    tot_orig_bits, tot_opt_bits = 0.0, 0.0
    tot_orig_flops, tot_opt_flops = 0, 0
    confluence_passes = 0

    for cname, expr, env, hints in cases:
        opt_expr, st = compile_and_compress_expr(expr, env_probe=env, library_hints=hints, A=A, A_norm=An, L_norm=Ln)
        # Verify exact functional preservation on probe (< 1e-12!)
        v_orig = eval_expr_numpy(expr, env, A=A, A_norm=An, L_norm=Ln)
        v_opt = eval_expr_numpy(opt_expr, env, A=A, A_norm=An, L_norm=Ln)
        max_err = float(np.max(np.abs(v_orig - v_opt)))
        assert max_err < 1e-12, f"{cname}: max_err={max_err}"

        # 40 randomized rule-order permutations confluence check!
        canonical_set = set()
        for p_i in range(40):
            perm_rules = list(rng.permutation(rule_names))
            eg = EGraph()
            r_id = eg.add_expr(expr)
            for h in hints:
                eg.add_expr(h)
            eg.saturate(max_iters=12, rule_order=perm_rules)
            if hints:
                eg.merge_fhs_semantic_equivalences(env, A=A, A_norm=An, L_norm=Ln)
            canonical_set.add(eg.extract(r_id).describe())
        is_confluent = (len(canonical_set) == 1)
        if is_confluent:
            confluence_passes += 1

        st["case"] = cname
        st["max_probe_err"] = max_err
        st["confluent_40_perms"] = is_confluent
        results_list.append(st)
        tot_orig_bits += st["orig_bits"]
        tot_opt_bits += st["opt_bits"]
        tot_orig_flops += st["orig_flops"]
        tot_opt_flops += st["opt_flops"]
        print(
            f"  [{cname:22s}] {st['orig_desc']}  ==>  {st['opt_desc']}  "
            f"(bits: {st['orig_bits']} -> {st['opt_bits']}, flops: {st['orig_flops']} -> {st['opt_flops']}, "
            f"err={max_err:.1e}, confluent={is_confluent})",
            flush=True,
        )

    out = {
        "n_cases": len(cases),
        "confluence_rate_pct": round(100.0 * confluence_passes / len(cases), 1),
        "total_orig_bits": round(tot_orig_bits, 2),
        "total_opt_bits": round(tot_opt_bits, 2),
        "total_bits_compression_pct": round(100.0 * (1.0 - tot_opt_bits / max(tot_orig_bits, 1e-9)), 1),
        "total_orig_flops": tot_orig_flops,
        "total_opt_flops": tot_opt_flops,
        "total_flops_reduction_pct": round(100.0 * (1.0 - tot_opt_flops / max(tot_orig_flops, 1e-9)), 1),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "cases": results_list,
    }
    res_path = ROOT / "benchmarks" / "unified_language" / "results" / "pillar6_egraph_compiler_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2))
    print(
        f"\n=== PILLAR 6 E-GRAPH SUMMARY ({out['wall_seconds']}s) ===\n"
        f"  Confluence (40 perms × 8 cases): {out['confluence_rate_pct']}% | "
        f"MDL Bits: {out['total_orig_bits']} -> {out['total_opt_bits']} (-{out['total_bits_compression_pct']}%) | "
        f"FLOPs: {out['total_orig_flops']} -> {out['total_opt_flops']} (-{out['total_flops_reduction_pct']}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
