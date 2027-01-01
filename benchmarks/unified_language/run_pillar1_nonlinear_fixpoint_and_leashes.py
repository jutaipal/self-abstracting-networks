"""Pillar 1 Controlled Multi-Seed Benchmark (`run_pillar1_nonlinear_fixpoint_and_leashes.py`).

Tests the Unified Typed Self-Abstracting Language IR (`san.lang.ir`) across 7 regimes × 5 seeds,
comparing:
  1. `Base_Local_Linear`    : Local/1-2 hop graph library only (no nonlinear FIXPOINT, no vector leash)
  2. `Fixed_LinearPDE_v4`   : Fixed linear screened PDE proxy (LangV4 baseline) + fixed threshold (0.5)
  3. `UnifiedLang_Full`     : Contractivity-certified nonlinear 1-reg/2-reg FIXPOINT (Newton-IFT)
                              + multi-parameter vector leashes (Remaining Wall B)
                              + adaptive random-noise primitives (`san.fhs.noise_primitives`)!

Regimes (5 fresh seeds each, strictly disjoint train / confirm / test graphs):
  - P1_Nonlinear_FisherKPP       : Nonlinear reaction-diffusion u* = tanh(0.62 M u* + 0.30 u*(1-u*) + 0.85 x0)
  - P2_Coupled_GrayScott_2Reg    : Coupled 2-register nonlinear PDE (u*, v*) with u*v^2 & u*v coupling
  - P3_VectorLeash_Percolation   : Joint L_norm(x0) + 2-hop percolation with asymmetric thresholds (th1=1.5, th2=2.0)
  - P4_Dirichlet_Harmonic        : Unscreened Dirichlet boundary-pinned harmonic interpolation on graphs
  - P5_FisherKPP_CompoundNoise   : Nonlinear Fisher-KPP under simultaneous heteroscedastic + 5% ±8-sigma spikes!
  - P6_PureNoise_Null            : Matched Gaussian pure-noise null -> 0% FD, 0 leashed params
  - P7_Outlier_Null              : Matched 5% ±10-sigma impulsive spike pure-noise null -> 0% FD!

Also runs a standalone numerical verification of:
  - Exact O(1)-memory Nonlinear IFT gradient vs central finite differences (< 1e-8 error)
  - Automatic rejection of divergent/non-contractive loop candidates (`certified_contractive == False`).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.lang.ir import (
    TypedGraphTask,
    discover_unified_graph_program,
    eval_vector_leashed_percolation,
    nonlinear_ift_param_gradient_1reg,
    solve_nonlinear_fixpoint_1reg,
    solve_nonlinear_fixpoint_2reg,
)


def _gen_connected_graphs(n_graphs: int, n_nodes: int, p_edge: float, rng: np.random.Generator) -> np.ndarray:
    A = np.zeros((n_graphs, n_nodes, n_nodes), dtype=np.float64)
    for g in range(n_graphs):
        # Connected random spanning chain + Erdos-Renyi edges
        perm = rng.permutation(n_nodes)
        for k in range(n_nodes - 1):
            u, v = perm[k], perm[k + 1]
            A[g, u, v] = A[g, v, u] = 1.0
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if rng.random() < p_edge:
                    A[g, i, j] = A[g, j, i] = 1.0
    return A


def _make_regime(regime: str, seed: int, n_tr: int = 24, n_cf: int = 12, n_te: int = 20, V: int = 18) -> Tuple[TypedGraphTask, TypedGraphTask, TypedGraphTask, np.ndarray]:
    """Return `(tr, cf, te, y_te_clean)` where `y_te_clean` is noiseless test ground truth."""
    rng = np.random.default_rng(seed * 101 + 17)
    n_tot = n_tr + n_cf + n_te
    A = _gen_connected_graphs(n_tot, V, p_edge=0.22, rng=rng)
    X = np.zeros((n_tot, 3, V), dtype=np.float64)

    if regime == "P3_VectorLeash_Percolation":
        # Dense binary seeds & permissive nodes so 2-hop threshold (th1=1.5, th2=2.0) activates ~20-35%
        X[:, 0, :] = (rng.random((n_tot, V)) < 0.42).astype(np.float64)
        X[:, 1, :] = rng.normal(0.0, 1.0, size=(n_tot, V))
        X[:, 2, :] = (rng.random((n_tot, V)) < 0.78).astype(np.float64)
    elif regime == "P4_Dirichlet_Harmonic":
        # Binary boundary mask in channel 1 (~25% pinned boundary nodes per graph!), boundary value in channel 0
        mask = np.zeros((n_tot, V), dtype=np.float64)
        for g in range(n_tot):
            b_idx = rng.choice(V, size=max(4, V // 4), replace=False)
            mask[g, b_idx] = 1.0
        X[:, 0, :] = rng.uniform(-2.0, 2.0, size=(n_tot, V)) * mask
        X[:, 1, :] = mask
        X[:, 2, :] = rng.normal(size=(n_tot, V))
    else:
        X[:, 0, :] = rng.normal(0.0, 1.0, size=(n_tot, V))
        X[:, 1, :] = rng.normal(0.0, 1.0, size=(n_tot, V))
        X[:, 2, :] = rng.normal(0.0, 1.0, size=(n_tot, V))

    tmp = TypedGraphTask(A=A, X=X, y=np.zeros((n_tot, V)))
    sigma_base = 0.08

    if regime == "P1_Nonlinear_FisherKPP":
        sol = solve_nonlinear_fixpoint_1reg(tmp.A_norm, X[:, 0, :], alpha=0.62, beta=0.30, gamma=0.85, reaction="fisher_kpp")
        y_clean = 2.4 * sol.state[:, 0, :]
        noise = rng.normal(0.0, sigma_base, size=y_clean.shape)
    elif regime == "P2_Coupled_GrayScott_2Reg":
        sol = solve_nonlinear_fixpoint_2reg(
            tmp.A_norm, X[:, 0, :], X[:, 1, :],
            alpha_u=0.52, alpha_v=0.38, beta_uv=0.34, beta_vu=0.40,
            gamma_u=0.70, gamma_v=0.40, coupling="gray_scott",
        )
        y_clean = 1.8 * sol.state[:, 0, :] - 1.5 * sol.state[:, 1, :]
        noise = rng.normal(0.0, sigma_base, size=y_clean.shape)
    elif regime == "P3_VectorLeash_Percolation":
        phi = eval_vector_leashed_percolation(tmp, np.array([1.0, 1.5, 2.0]), hard_step=True)
        y_clean = 1.2 * phi[:, :, 0] + 2.2 * phi[:, :, 1]
        noise = rng.normal(0.0, 0.12, size=y_clean.shape)
    elif regime == "P4_Dirichlet_Harmonic":
        sol = solve_nonlinear_fixpoint_1reg(
            tmp.A_norm, np.zeros_like(X[:, 0, :]), alpha=1.0, gamma=0.0,
            reaction="dirichlet", boundary_mask=X[:, 1, :], boundary_val=X[:, 0, :],
        )
        y_clean = 1.6 * sol.state[:, 0, :]
        noise = rng.normal(0.0, sigma_base, size=y_clean.shape)
    elif regime == "P5_FisherKPP_CompoundNoise":
        sol = solve_nonlinear_fixpoint_1reg(tmp.A_norm, X[:, 0, :], alpha=0.60, beta=0.28, gamma=0.80, reaction="fisher_kpp")
        y_clean = 2.4 * sol.state[:, 0, :]
        sig_x = 0.06 + 0.55 * (X[:, 2, :] ** 2)
        noise = rng.normal(size=y_clean.shape) * sig_x
        flat_n = noise.ravel()
        sp = rng.choice(len(flat_n), size=int(0.055 * len(flat_n)), replace=False)
        flat_n[sp] += rng.choice((-1.0, 1.0), size=len(sp)) * 8.0
        noise = flat_n.reshape(y_clean.shape)
    elif regime == "P6_PureNoise_Null":
        y_clean = np.zeros((n_tot, V), dtype=np.float64)
        noise = rng.normal(0.0, 1.0, size=(n_tot, V))
    elif regime == "P7_Outlier_Null":
        y_clean = np.zeros((n_tot, V), dtype=np.float64)
        noise = rng.normal(0.0, 0.6, size=(n_tot, V))
        flat_n = noise.ravel()
        sp = rng.choice(len(flat_n), size=int(0.05 * len(flat_n)), replace=False)
        flat_n[sp] += rng.choice((-1.0, 1.0), size=len(sp)) * 10.0
        noise = flat_n.reshape(y_clean.shape)
    else:
        raise ValueError(regime)

    y_obs = y_clean + noise
    full = TypedGraphTask(A=A, X=X, y=y_obs, domain="pde")
    tr = full.slice_graphs(np.arange(0, n_tr))
    cf = full.slice_graphs(np.arange(n_tr, n_tr + n_cf))
    te = full.slice_graphs(np.arange(n_tr + n_cf, n_tot))
    y_te_clean = y_clean[n_tr + n_cf :]
    return tr, cf, te, y_te_clean


def _verify_ift_and_contractivity_certificates() -> Dict[str, Any]:
    """Verify exact O(1)-memory Nonlinear IFT gradient (<1e-8 vs finite diff) AND automatic
    contraction rejection on divergent parameters."""
    rng = np.random.default_rng(7)
    A = _gen_connected_graphs(2, 12, 0.25, rng)
    X = rng.normal(size=(2, 1, 12))
    t = TypedGraphTask(A=A, X=X, y=np.zeros((2, 12)))
    a0, b0, g0 = 0.55, 0.25, 0.75
    sol = solve_nonlinear_fixpoint_1reg(t.A_norm, X[:, 0, :], alpha=a0, beta=b0, gamma=g0, reaction="fisher_kpp")
    g_out = rng.normal(size=(2, 12))
    ga, gb, gg = nonlinear_ift_param_gradient_1reg(t.A_norm, X[:, 0, :], sol.state[:, 0, :], g_out, alpha=a0, beta=b0, gamma=g0, reaction="fisher_kpp")
    eps = 1e-6
    fd = []
    for da, db, dg in ((eps, 0, 0), (0, eps, 0), (0, 0, eps)):
        sp = solve_nonlinear_fixpoint_1reg(t.A_norm, X[:, 0, :], alpha=a0 + da, beta=b0 + db, gamma=g0 + dg, reaction="fisher_kpp").state[:, 0, :]
        sm = solve_nonlinear_fixpoint_1reg(t.A_norm, X[:, 0, :], alpha=a0 - da, beta=b0 - db, gamma=g0 - dg, reaction="fisher_kpp").state[:, 0, :]
        fd.append(float(np.sum(g_out * (sp - sm)) / (2.0 * eps)))
    ift_err = float(max(abs(ga - fd[0]), abs(gb - fd[1]), abs(gg - fd[2])))

    # Divergent / non-contractive test: alpha=1.8, beta=1.5 -> must be flagged NOT contractive!
    sol_bad = solve_nonlinear_fixpoint_1reg(t.A_norm, X[:, 0, :], alpha=1.8, beta=1.5, gamma=0.05, reaction="fisher_kpp")
    return {
        "ift_max_abs_error": ift_err,
        "good_certified_contractive": sol.certified_contractive,
        "good_jnorm": round(sol.max_jacobian_norm, 4),
        "good_newton_iters": round(sol.mean_newton_iters, 2),
        "unstable_rejected_contractive": (not sol_bad.certified_contractive),
        "unstable_jnorm": round(sol_bad.max_jacobian_norm, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    cert_check = _verify_ift_and_contractivity_certificates()
    print(f"=== IFT & Contractivity Certificate Audit ===\n  {cert_check}", flush=True)
    assert cert_check["ift_max_abs_error"] < 1e-8
    assert cert_check["good_certified_contractive"]
    assert cert_check["unstable_rejected_contractive"]

    regimes = [
        "P1_Nonlinear_FisherKPP",
        "P2_Coupled_GrayScott_2Reg",
        "P3_VectorLeash_Percolation",
        "P4_Dirichlet_Harmonic",
        "P5_FisherKPP_CompoundNoise",
        "P6_PureNoise_Null",
        "P7_Outlier_Null",
    ]
    seeds = [0, 1, 2, 3, 4]
    out: Dict[str, Any] = {"certificate_audit": cert_check, "regimes": {}}

    for reg in regimes:
        arms_metrics: Dict[str, List[Dict[str, Any]]] = {
            "Base_Local_Linear": [],
            "Fixed_LinearPDE_v4": [],
            "UnifiedLang_Full": [],
        }
        for s in seeds:
            tr, cf, te, y_te_clean = _make_regime(reg, seed=s)
            is_null = "Null" in reg
            cat_thr = 0.5 if not is_null else 0.5

            # Arm 1: Base local/1-2 hop graph library (no nonlinear FIXPOINT, no vector leash)
            r_base = discover_unified_graph_program(
                tr, cf, enable_nonlinear_fixpoint=False, enable_vector_leash=False, enable_adaptive_noise=False, seed=s,
            )
            p_base = r_base.predict_fn(te)

            # Arm 2: Fixed linear screened PDE proxy (LangV4 baseline: u = (I - 0.65 A_norm)^{-1} (0.35 x0)) + fixed 0.5 step
            def _eval_fixed_v4(task: TypedGraphTask) -> np.ndarray:
                V_n = task.n_nodes
                I_n = np.eye(V_n, dtype=np.float64)
                u_lin = np.array([np.linalg.solve(I_n - 0.65 * task.A_norm[g], 0.35 * task.X[g, 0, :]) for g in range(task.n_graphs)])
                s_fix = eval_vector_leashed_percolation(task, np.array([1.0, 0.5, 0.5]), hard_step=True)
                return np.column_stack([
                    task.X[:, 0, :].ravel(),
                    u_lin.ravel(),
                    s_fix[:, :, 0].ravel(),
                    s_fix[:, :, 1].ravel(),
                ])
            Phi_v4_tr = _eval_fixed_v4(tr)
            Phi_v4_te = _eval_fixed_v4(te)
            Xa_v4 = np.column_stack([Phi_v4_tr, np.ones(len(Phi_v4_tr))])
            w_v4 = np.linalg.solve(Xa_v4.T @ Xa_v4 / len(Xa_v4) + 1e-4 * np.eye(Xa_v4.shape[1]), (Xa_v4.T @ tr.y.ravel()) / len(Xa_v4))
            p_v4 = (np.column_stack([Phi_v4_te, np.ones(len(Phi_v4_te))]) @ w_v4).reshape(te.y.shape)

            # Arm 3: UnifiedLang_Full (Contractivity-Certified Nonlinear FIXPOINT + Vector Leash + Adaptive Noise!)
            r_full = discover_unified_graph_program(
                tr, cf, enable_nonlinear_fixpoint=True, enable_vector_leash=True, enable_adaptive_noise=True, seed=s,
            )
            p_full = r_full.predict_fn(te)

            for name, pred, res_obj in (
                ("Base_Local_Linear", p_base, r_base),
                ("Fixed_LinearPDE_v4", p_v4, None),
                ("UnifiedLang_Full", p_full, r_full),
            ):
                err = pred.ravel() - y_te_clean.ravel()
                rmse = float(np.sqrt(np.mean(err ** 2)))
                cat_pct = 100.0 * float(np.mean(np.abs(err) > cat_thr))
                var_y = float(np.var(y_te_clean.ravel()))
                r2 = 1.0 - (rmse * rmse) / max(var_y, 1e-12) if var_y > 1e-8 else 0.0
                arms_metrics[name].append({
                    "seed": s,
                    "rmse_clean": round(rmse, 4),
                    "r2_clean": round(r2, 4),
                    "cat_pct": round(cat_pct, 2),
                    "n_terms": len(res_obj.selected_terms) if res_obj is not None else 4,
                    "n_leashed": res_obj.n_leashed_params if res_obj is not None else 0,
                    "noise_prim": res_obj.noise_primitive if res_obj is not None else "gaussian_l2",
                    "certified_contractive": res_obj.certified_contractive if res_obj is not None else True,
                    "jnorm": round(res_obj.max_jacobian_norm, 3) if res_obj is not None else 0.0,
                    "terms": res_obj.selected_terms if res_obj is not None else ["fixed_v4"],
                })

        summary = {}
        for arm, rows in arms_metrics.items():
            summary[arm] = {
                "rmse_mean": round(float(np.mean([r["rmse_clean"] for r in rows])), 4),
                "r2_mean": round(float(np.mean([r["r2_clean"] for r in rows])), 4),
                "cat_pct_mean": round(float(np.mean([r["cat_pct"] for r in rows])), 2),
                "n_terms_mean": round(float(np.mean([r["n_terms"] for r in rows])), 2),
                "n_leashed_mean": round(float(np.mean([r["n_leashed"] for r in rows])), 2),
                "fd_rate_pct": round(100.0 * float(np.mean([r["n_terms"] > 0 for r in rows])), 1),
            }
        out["regimes"][reg] = {"summary": summary, "runs": arms_metrics}
        print(
            f"[{reg:26s}] Base={summary['Base_Local_Linear']['rmse_mean']:.4f} | "
            f"FixedV4={summary['Fixed_LinearPDE_v4']['rmse_mean']:.4f} | "
            f"UnifiedFull={summary['UnifiedLang_Full']['rmse_mean']:.4f} "
            f"(R2={summary['UnifiedLang_Full']['r2_mean']:.4f}, Cat={summary['UnifiedLang_Full']['cat_pct_mean']:.1f}%, "
            f"Terms={summary['UnifiedLang_Full']['n_terms_mean']:.2f}, FD={summary['UnifiedLang_Full']['fd_rate_pct']:.0f}%)",
            flush=True,
        )

    out["wall_seconds"] = round(time.perf_counter() - t0, 2)
    res_path = ROOT / "benchmarks" / "unified_language" / "results" / "pillar1_nonlinear_fixpoint_results.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=2))
    print(f"Saved Pillar 1 results ({out['wall_seconds']}s) -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
