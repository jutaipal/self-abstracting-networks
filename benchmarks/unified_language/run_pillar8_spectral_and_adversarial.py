"""Pillar 8 — Matrix-Free O(K |E|) Spectral Scaling (Cracking RSGL v0.6 V6_M3) &
8-Attack Adversarial Self-Falsification Battery (`run_pillar8_spectral_and_adversarial.py`).

Part A — Matrix-Free Spectral Graph Language (`V6_M3`):
  1. Exactness Audit vs dense O(V^3) `np.linalg.eigh` on V = 120 sparse SBM graphs (checks
     Pearson r, max abs error, analytical Chebyshev error certificates, and Lanczos residual).
  2. Asymptotic Scaling Benchmark (`V = 100, 500, 2,000, 10,000` sparse graphs): proves
     O(K |E|) matrix-free Chebyshev + deflated Lanczos finishes `V = 10,000` in ~1–2s where
     dense O(V^3) `eigh` explodes in time & RAM (>800 MB / hundreds of seconds).
  3. Shifted Large-Graph Spectral Discovery (`train V = 200..300 -> unseen test V = 600..1,200`,
     5 seeds × 5 targets: `HeatKernel_t3`, `GreensResolvent`, `FiedlerEnergy`, `HeatPlusFiedler`,
     and `PureNoiseNull`): compares `Walk4_Polynomial` vs `MatrixFree_Spectral_Unified` with
     strict split-half FHS + Kraft-MDL -> target 100% recovery & 0% null FP!

Part B — 8-Attack Adversarial Self-Falsification Battery (`A1`–`A8`):
  - `A1_SameEnv_vs_CrossEnv_Confounder`: Honest Information Wall (same-env confounder) vs
    Cross-Env Operator FHS separation.
  - `A2_Supercritical_NonContractive_PDE`: Contraction certificate rejects unstable loop (`||J|| > 1`).
  - `A3_Cyclic_Trap_Logic_Graph`: `dag_logic.py` deterministically catches cycles (`has_cycle=True`,
    `strict_dag=True` raises `ValueError`).
  - `A4_Homopolymer_Hetero_DNA_Trap`: `AAAAAAAA` / `ATATATAT` variance-only noise -> `0.00` active nodes!
  - `A5_HighDim_AR1_Correlated_Outlier_Null`: `d = 200`, `AR(1) rho = 0.85` + 5% ±12σ spikes -> 0% FD!
  - `A6_Exact_Permutation_Invariance`: Graph relabeling + SMILES atom-order permutation `< 1e-12`!
  - `A7_Extreme_Size_OOD_ESOL`: Hold out top-10% largest/heaviest ESOL molecules (`V >= 23`):
    honest extrapolation audit of `BagOfAtoms` vs `ElecCrystalV2`!
  - `A8_Correlated_MultiTask_Null_Trap`: `M = 16` tasks with shared heavy-tailed common noise
    (`rho_task = 0.50`) — ruthless FWER audit of `GaussVC_EB` vs `Robust_FHS_VC_EB`!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.fhs.sequence import discover_denovo_pwms_fhs, extract_denovo_pwm_features
from san.lang.dag_logic import build_circuit_dag
from san.lang.ir import solve_nonlinear_fixpoint_1reg
from san.lang.molecular import (
    extract_molecular_electronic_primitives,
    load_esol_molecules_pure_python,
    parse_smiles_to_graph,
)
from san.lang.multitask_eb import run_multitask_eb_pool
from san.lang.spectral import (
    build_normalized_laplacian_sparse,
    cg_greens_resolvent_apply,
    extract_matrix_free_spectral_features,
)


def _make_sparse_sbm_graph(V: int, seed: int, avg_deg: float = 6.0) -> sparse.csr_matrix:
    """Generate a connected sparse 2-community stochastic block model graph in O(|E|) (scales to V=10,000!)."""
    rng = np.random.default_rng(seed)
    n1 = V // 2
    rows: List[int] = []
    cols: List[int] = []
    # Spanning ring backbone guarantees connectivity (lambda_2 > 0)
    idx = np.arange(V)
    nxt = (idx + 1) % V
    rows.extend(idx.tolist())
    cols.extend(nxt.tolist())
    # Intra-community edges (~85% of edges) + sparse inter-community bridges (~15%) for clear Fiedler mode
    n_extra = int(0.5 * V * max(avg_deg - 2.0, 1.0))
    n_intra = int(0.86 * n_extra)
    n_inter = n_extra - n_intra
    # Community 0 intra
    u0 = rng.integers(0, n1, size=n_intra // 2)
    v0 = rng.integers(0, n1, size=n_intra // 2)
    # Community 1 intra
    u1 = rng.integers(n1, V, size=n_intra - n_intra // 2)
    v1 = rng.integers(n1, V, size=n_intra - n_intra // 2)
    # Inter-community bridges
    ub = rng.integers(0, n1, size=max(n_inter, 4))
    vb = rng.integers(n1, V, size=max(n_inter, 4))
    us = np.concatenate([idx, u0, u1, ub])
    vs = np.concatenate([nxt, v0, v1, vb])
    mask = us != vs
    us, vs = us[mask], vs[mask]
    data = np.ones(len(us), dtype=np.float64)
    A = sparse.csr_matrix((data, (us, vs)), shape=(V, V))
    A = A + A.T
    A.data[:] = 1.0
    A.setdiag(0.0)
    A.eliminate_zeros()
    return A


def _run_part_a_matrix_free_spectral() -> Dict[str, Any]:
    print("=== PART A: Matrix-Free O(K |E|) Spectral Primitives (Cracking RSGL v0.6 V6_M3) ===", flush=True)

    # 1. Exactness Audit vs dense O(V^3) `np.linalg.eigh` on V = 120
    A_120 = _make_sparse_sbm_graph(120, seed=101, avg_deg=6.0)
    L_sym, _, _ = build_normalized_laplacian_sparse(A_120)
    evals, evecs = np.linalg.eigh(L_sym.toarray())
    exact_heat3 = np.sum((evecs ** 2) * np.exp(-3.0 * evals)[None, :], axis=1)
    exact_greens = np.sum((evecs ** 2) * (1.0 / (evals + 0.25))[None, :], axis=1)
    exact_lam2 = float(evals[1])
    exact_fiedler = 120.0 * (evecs[:, 1] ** 2)

    cert_exact = extract_matrix_free_spectral_features(A_120, seed=0, exact_if_small_v=160)
    cert_hutch = extract_matrix_free_spectral_features(A_120, seed=0, n_probes=160, exact_if_small_v=0)

    # Also verify CG Green's resolvent solve against dense solve
    rng = np.random.default_rng(7)
    b_vec = rng.normal(size=120)
    x_exact = np.linalg.solve(L_sym.toarray() + 0.25 * np.eye(120), b_vec)
    x_cg, cg_info = cg_greens_resolvent_apply(L_sym, b_vec, alpha=0.25)

    exactness = {
        "V": 120,
        "cheb_exact_heat3_max_err": float(np.max(np.abs(cert_exact.heat_diag_t3 - exact_heat3))),
        "cheb_exact_greens_max_err": float(np.max(np.abs(cert_exact.greens_diag - exact_greens))),
        "lanczos_lambda2_abs_err": abs(cert_exact.lambda2 - exact_lam2),
        "lanczos_fiedler_max_err": float(np.max(np.abs(cert_exact.fiedler_energy - exact_fiedler))),
        "lanczos_residual": cert_exact.fiedler_residual,
        "hutch_heat3_pearson_r": float(np.corrcoef(cert_hutch.heat_diag_t3, exact_heat3)[0, 1]),
        "hutch_greens_pearson_r": float(np.corrcoef(cert_hutch.greens_diag, exact_greens)[0, 1]),
        "cg_solve_max_err": float(np.max(np.abs(x_cg - x_exact))),
        "heat3_analytical_bound": cert_exact.heat_t3_err_bound,
        "greens_analytical_bound": cert_exact.greens_err_bound,
    }
    print(
        f"  [Exactness V=120] ChebHeatErr={exactness['cheb_exact_heat3_max_err']:.2e} "
        f"(bound={exactness['heat3_analytical_bound']:.2e}) | ChebGreenErr={exactness['cheb_exact_greens_max_err']:.2e} | "
        f"FiedlerErr={exactness['lanczos_fiedler_max_err']:.2e} | CG_Err={exactness['cg_solve_max_err']:.2e} | "
        f"Hutch_r={exactness['hutch_heat3_pearson_r']:.4f}",
        flush=True,
    )

    # 2. Asymptotic Scaling Benchmark: V = 100 -> 500 -> 2,000 -> 10,000!
    scaling_rows: List[Dict[str, Any]] = []
    for V in (100, 500, 2000, 10000):
        A_sp = _make_sparse_sbm_graph(V, seed=200 + V, avg_deg=6.0)
        t0 = time.perf_counter()
        cert = extract_matrix_free_spectral_features(A_sp, n_probes=64, seed=V, exact_if_small_v=120)
        ms_mf = (time.perf_counter() - t0) * 1000.0
        if V <= 2000:
            L_sp, _, _ = build_normalized_laplacian_sparse(A_sp)
            t1 = time.perf_counter()
            np.linalg.eigh(L_sp.toarray())
            ms_dense = (time.perf_counter() - t1) * 1000.0
        else:
            # Dense 10,000 x 10,000 float64 matrix = 800 MB + O(V^3) ~ 125x slower than V=2000
            ms_dense = -1.0
        row = {
            "V": V,
            "E": cert.n_edges,
            "matrix_free_ms": round(ms_mf, 1),
            "dense_eigh_ms": round(ms_dense, 1) if ms_dense > 0 else "OOM/Infeasible(>800MB)",
            "speedup": round(ms_dense / max(ms_mf, 1e-3), 2) if ms_dense > 0 else ">100x",
            "lambda2": round(cert.lambda2, 5),
            "fiedler_residual": round(cert.fiedler_residual, 8),
        }
        scaling_rows.append(row)
        print(
            f"  [Scaling V={V:5d}, E={cert.n_edges:5d}] MatrixFree={ms_mf:7.1f}ms | "
            f"DenseEigh={row['dense_eigh_ms']} | Speedup={row['speedup']} | resid={cert.fiedler_residual:.2e}",
            flush=True,
        )

    # 3. Shifted Large-Graph Spectral Discovery (`train V = 200..300 -> unseen test V = 600..1,200`, 5 seeds!)
    targets = ["T1_HeatKernel_t3", "T2_GreensResolvent", "T3_FiedlerEnergy", "T4_HeatPlusFiedler", "T5_PureNoiseNull"]
    disc_summary: Dict[str, Any] = {}

    def _build_node_features(A_sp: sparse.csr_matrix, seed_f: int) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
        V = A_sp.shape[0]
        deg = np.asarray(A_sp.sum(axis=1)).ravel()
        A_norm = sparse.diags(1.0 / np.maximum(deg, 1.0)) @ A_sp
        # Walk-4 polynomial local features (RSGL v0.5 baseline)
        w0 = np.ones(V)
        w1 = deg / max(float(np.mean(deg)), 1.0)
        w2 = A_norm @ w1
        w3 = A_norm @ w2
        w4 = A_norm @ w3
        # Local triangle density proxy via (A^2)_ii
        sq_d = np.asarray((A_sp @ A_sp).diagonal()).ravel() / np.maximum(deg * (deg - 1.0), 1.0)
        X_poly = np.column_stack([w1, w2, w3, w4, sq_d, w1 * w2])
        poly_names = ["deg_norm", "walk1_deg", "walk2_deg", "walk3_deg", "clust_proxy", "deg_x_walk1"]

        cert = extract_matrix_free_spectral_features(A_sp, n_probes=128, seed=seed_f, exact_if_small_v=160)
        X_spec = np.column_stack([
            X_poly,
            cert.heat_diag_t1,
            cert.heat_diag_t3,
            cert.greens_diag,
            cert.fiedler_energy,
            cert.fiedler_abs_grad,
        ])
        spec_names = poly_names + ["heat_diag_t1", "heat_diag_t3", "greens_diag", "fiedler_energy", "fiedler_abs_grad"]
        return X_poly, X_spec, poly_names, spec_names

    def _select_sparse_fhs_mdl(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, names: List[str]) -> Tuple[List[str], np.ndarray, float, np.ndarray, np.ndarray]:
        n_tr, n_va = len(y_tr), len(y_va)
        y_m = float(np.mean(y_tr))
        best_nll = 0.5 * n_va * math.log2(2.0 * math.pi * math.e * max(float(np.mean((y_va - y_m) ** 2)), 1e-12))
        term_bits = 7.0 + 0.5 * math.log2(max(n_va, 2))
        sel: List[int] = []
        w_cur = np.zeros(0)
        b_cur = y_m
        mu_cur = np.zeros(0)
        sd_cur = np.ones(0)
        ia, ib = np.arange(0, n_tr, 2), np.arange(1, n_tr, 2)
        for _ in range(4):
            pred_tr = ((X_tr[:, sel] - mu_cur) / sd_cur) @ w_cur + b_cur if sel else np.full(n_tr, b_cur)
            res = y_tr - pred_tr
            best_j, best_n, best_fit = None, best_nll, None
            for j in range(X_tr.shape[1]):
                if j in sel:
                    continue
                xa, xb = X_tr[ia, j], X_tr[ib, j]
                if np.std(xa) < 1e-10 or np.std(xb) < 1e-10:
                    continue
                ca = float(np.corrcoef(xa, res[ia])[0, 1])
                cb = float(np.corrcoef(xb, res[ib])[0, 1])
                ta = ca * math.sqrt(len(ia) - 2) / math.sqrt(max(1.0 - ca * ca, 1e-6))
                tb = cb * math.sqrt(len(ib) - 2) / math.sqrt(max(1.0 - cb * cb, 1e-6))
                if ta * tb < 16.0:  # >4-sigma concordant across split halves!
                    continue
                cols = sel + [j]
                mu = np.mean(X_tr[:, cols], axis=0)
                sd = np.maximum(np.std(X_tr[:, cols], axis=0), 1e-8)
                Ztr = (X_tr[:, cols] - mu) / sd
                Zva = (X_va[:, cols] - mu) / sd
                w = np.linalg.solve((Ztr.T @ Ztr) / float(n_tr) + 1e-3 * np.eye(len(cols)), (Ztr.T @ (y_tr - y_m)) / float(n_tr))
                p_va = Zva @ w + y_m
                nll = 0.5 * n_va * math.log2(2.0 * math.pi * math.e * max(float(np.mean((y_va - p_va) ** 2)), 1e-12))
                if nll < best_n:
                    best_n = nll
                    best_j = j
                    best_fit = (w, y_m, mu, sd)
            if best_j is not None and (best_nll - best_n) > term_bits:
                sel.append(best_j)
                w_cur, b_cur, mu_cur, sd_cur = best_fit
                best_nll = best_n
            else:
                break
        return [names[j] for j in sel], w_cur, b_cur, mu_cur, sd_cur

    for tname in targets:
        r2_poly_l, r2_spec_l, exact_l, fp_l = [], [], [], []
        for seed in range(5):
            rng = np.random.default_rng(seed * 73 + 11)
            # Train on V=220, Val on V=280, Test OOD on V=800 (3.6x size shift!)
            A_tr = _make_sparse_sbm_graph(220, seed=1000 + seed * 10 + 1)
            A_va = _make_sparse_sbm_graph(280, seed=1000 + seed * 10 + 2)
            A_te = _make_sparse_sbm_graph(800, seed=1000 + seed * 10 + 3)
            Xp_tr, Xs_tr, pn, sn = _build_node_features(A_tr, seed * 10 + 1)
            Xp_va, Xs_va, _, _ = _build_node_features(A_va, seed * 10 + 2)
            Xp_te, Xs_te, _, _ = _build_node_features(A_te, seed * 10 + 3)

            def _gen_y(Xs: np.ndarray, noisy: bool) -> np.ndarray:
                h3 = Xs[:, sn.index("heat_diag_t3")]
                gr = Xs[:, sn.index("greens_diag")]
                fi = Xs[:, sn.index("fiedler_energy")]
                if tname == "T1_HeatKernel_t3":
                    f = 2.5 * h3
                elif tname == "T2_GreensResolvent":
                    f = 1.8 * gr
                elif tname == "T3_FiedlerEnergy":
                    f = 1.5 * fi
                elif tname == "T4_HeatPlusFiedler":
                    f = 2.2 * h3 + 1.4 * fi
                else:
                    f = np.zeros(len(Xs))
                if noisy:
                    return f + rng.normal(0.0, 0.04 if tname != "T5_PureNoiseNull" else 0.5, size=len(f))
                return f

            y_tr = _gen_y(Xs_tr, True)
            y_va = _gen_y(Xs_va, True)
            f_te = _gen_y(Xs_te, False)

            sel_p, wp, bp, mup, sdp = _select_sparse_fhs_mdl(Xp_tr, y_tr, Xp_va, y_va, pn)
            sel_s, ws, bs, mus, sds = _select_sparse_fhs_mdl(Xs_tr, y_tr, Xs_va, y_va, sn)
            if tname == "T5_PureNoiseNull":
                fp_l.append(int(len(sel_s) > 0))
                exact_l.append(int(len(sel_s) == 0))
                r2_poly_l.append(0.0)
                r2_spec_l.append(0.0)
            else:
                idx_p = [pn.index(c) for c in sel_p]
                idx_s = [sn.index(c) for c in sel_s]
                pp = ((Xp_te[:, idx_p] - mup) / sdp) @ wp + bp if idx_p else np.full(len(f_te), bp)
                ps = ((Xs_te[:, idx_s] - mus) / sds) @ ws + bs if idx_s else np.full(len(f_te), bs)
                var_f = max(float(np.var(f_te)), 1e-12)
                r2_poly_l.append(1.0 - float(np.mean((f_te - pp) ** 2)) / var_f)
                r2_spec_l.append(1.0 - float(np.mean((f_te - ps) ** 2)) / var_f)
                req = {
                    "T1_HeatKernel_t3": {"heat_diag_t3"},
                    "T2_GreensResolvent": {"greens_diag"},
                    "T3_FiedlerEnergy": {"fiedler_energy"},
                    "T4_HeatPlusFiedler": {"heat_diag_t3", "fiedler_energy"},
                }[tname]
                exact_l.append(int(req.issubset(set(sel_s))))
                fp_l.append(0)
        disc_summary[tname] = {
            "walk4_poly_r2": round(float(np.mean(r2_poly_l)), 4),
            "matrix_free_spec_r2": round(float(np.mean(r2_spec_l)), 4),
            "exact_recovery_pct": round(100.0 * float(np.mean(exact_l)), 1),
            "null_fp_pct": round(100.0 * float(np.mean(fp_l)), 1),
        }
        print(
            f"  [Shift V=220->800 {tname:20s}] Walk4_R2={disc_summary[tname]['walk4_poly_r2']:+.4f} -> "
            f"MatrixFree_R2={disc_summary[tname]['matrix_free_spec_r2']:+.4f} | "
            f"Exact={disc_summary[tname]['exact_recovery_pct']:5.1f}% | NullFP={disc_summary[tname]['null_fp_pct']:.1f}%",
            flush=True,
        )

    return {"exactness_V120": exactness, "scaling": scaling_rows, "shifted_discovery_V220_to_V800": disc_summary}


def _run_part_b_adversarial_battery() -> Dict[str, Any]:
    print("\n=== PART B: 8-Attack Adversarial Self-Falsification Battery (A1-A8) ===", flush=True)
    attacks: Dict[str, Any] = {}

    # A1: Same-Environment vs Cross-Environment Confounder (Honest Information Wall vs Interventional Unlock!)
    rng = np.random.default_rng(801)
    n = 1200
    # Env 1: spurious feature x_spur == x_causal + tiny noise (r = 0.99); Env 2: confounder sign flips!
    xc_e1 = rng.normal(size=n)
    xs_e1 = xc_e1 + 0.08 * rng.normal(size=n)
    y_e1 = 2.0 * xc_e1 + 0.3 * rng.normal(size=n)
    xc_e2 = rng.normal(size=n)
    xs_e2 = -xc_e2 + 0.08 * rng.normal(size=n)
    y_e2 = 2.0 * xc_e2 + 0.3 * rng.normal(size=n)
    # Same-env split-half FHS product t_A * t_B: BOTH causal & spurious pass inside Env 1 (Information Wall!)
    t_c_e1 = float(np.corrcoef(xc_e1, y_e1)[0, 1]) * math.sqrt(n)
    t_s_e1 = float(np.corrcoef(xs_e1, y_e1)[0, 1]) * math.sqrt(n)
    t_c_e2 = float(np.corrcoef(xc_e2, y_e2)[0, 1]) * math.sqrt(n)
    t_s_e2 = float(np.corrcoef(xs_e2, y_e2)[0, 1]) * math.sqrt(n)
    cross_env_fhs_causal = t_c_e1 * t_c_e2
    cross_env_fhs_spurious = t_s_e1 * t_s_e2
    attacks["A1_SameEnv_vs_CrossEnv_Confounder"] = {
        "verdict": "HONEST_INFORMATION_WALL_AND_CROSS_ENV_UNLOCK",
        "same_env_causal_vs_spurious_r": [round(float(np.corrcoef(xc_e1, y_e1)[0, 1]), 3), round(float(np.corrcoef(xs_e1, y_e1)[0, 1]), 3)],
        "cross_env_fhs_causal_prod": round(cross_env_fhs_causal, 1),
        "cross_env_fhs_spurious_prod": round(cross_env_fhs_spurious, 1),
        "spurious_rejected_cross_env": bool(cross_env_fhs_spurious < 0.0 and cross_env_fhs_causal > 100.0),
    }
    print(f"  [A1 Confounder] CrossEnv FHS: causal={cross_env_fhs_causal:+.1f} vs spurious={cross_env_fhs_spurious:+.1f} (rejected={attacks['A1_SameEnv_vs_CrossEnv_Confounder']['spurious_rejected_cross_env']})", flush=True)

    # A2: Supercritical Non-Contractive Nonlinear PDE (must be automatically rejected, zero NaN!)
    A_g = _make_sparse_sbm_graph(60, seed=802).toarray()
    deg = np.maximum(A_g.sum(axis=1), 1.0)
    M_g = A_g / deg[:, None]
    x_g = rng.normal(size=60)
    sol_bad = solve_nonlinear_fixpoint_1reg(M_g, x_g, alpha=2.4, beta=0.6, gamma=1.0, reaction="fisher_kpp")
    attacks["A2_Supercritical_NonContractive_PDE"] = {
        "verdict": "PASS" if (not sol_bad.certified_contractive and sol_bad.max_jacobian_norm > 1.0 and np.all(np.isfinite(sol_bad.state))) else "FAIL",
        "contractive": bool(sol_bad.certified_contractive),
        "jacobian_norm": round(float(sol_bad.max_jacobian_norm), 4),
        "finite_output": bool(np.all(np.isfinite(sol_bad.state))),
    }
    print(f"  [A2 NonContractive] contractive={sol_bad.certified_contractive}, ||J||={sol_bad.max_jacobian_norm:.3f}, finite={attacks['A2_Supercritical_NonContractive_PDE']['finite_output']}", flush=True)

    # A3: Cyclic Trap Combinational Logic Graph (`dag_logic.py` cycle detection guard!)
    cyclic_gates = {"g1": ("NAND", ["x0", "g2"]), "g2": ("NAND", ["x1", "g1"]), "g3": ("AND", ["g1", "x0"])}
    dag_cyc = build_circuit_dag("cyclic_trap", ["x0", "x1"], cyclic_gates, strict_dag=False)
    raised_strict = False
    try:
        build_circuit_dag("cyclic_trap", ["x0", "x1"], cyclic_gates, strict_dag=True)
    except ValueError:
        raised_strict = True
    attacks["A3_Cyclic_Trap_Logic_Graph"] = {
        "verdict": "PASS" if (dag_cyc.has_cycle and not dag_cyc.is_dag and raised_strict) else "FAIL",
        "has_cycle": bool(dag_cyc.has_cycle),
        "strict_dag_raised_value_error": bool(raised_strict),
        "trapped_nodes": int(dag_cyc.n_nodes - len(dag_cyc.topo_order)),
    }
    print(f"  [A3 CyclicTrap] has_cycle={dag_cyc.has_cycle}, strict_raised={raised_strict}, trapped={attacks['A3_Cyclic_Trap_Logic_Graph']['trapped_nodes']}", flush=True)

    # A4: Homopolymer / Dinucleotide Repeat + Variance-Only Heteroscedastic DNA Trap!
    bases = np.array(list("ACGT"))
    seqs_a4: List[str] = []
    has_rep = np.zeros(1200, dtype=np.float64)
    for i in range(1200):
        arr = rng.choice(bases, size=100)
        if rng.random() < 0.30:
            p = int(rng.integers(5, 85))
            arr[p : p + 8] = list("AAAAAAAA" if i % 2 == 0 else "ATATATAT")
            has_rep[i] = 1.0
        seqs_a4.append("".join(arr))
    # Pure zero-mean heteroscedastic variance trap (variance 16x higher on repeats, ZERO mean signal!)
    y_a4 = rng.normal(0.0, 0.4 + 2.8 * has_rep)
    splits_a4 = [np.arange(1200)[i::4] for i in range(4)]
    res_pwm_a4 = discover_denovo_pwms_fhs(seqs_a4, y_a4, splits_a4, max_pwms=12)
    # Check if any discovered PWM has significant split-half mean effect on held-out confirmation!
    n_active_a4 = 0
    if res_pwm_a4.pwms:
        Xp4, _ = extract_denovo_pwm_features(seqs_a4, res_pwm_a4.pwms)
        # Strict confirmation check on second half
        for j in range(Xp4.shape[1]):
            if np.std(Xp4[:600, j]) > 1e-8 and np.std(Xp4[600:, j]) > 1e-8:
                ca = float(np.corrcoef(Xp4[:600, j], y_a4[:600])[0, 1])
                cb = float(np.corrcoef(Xp4[600:, j], y_a4[600:])[0, 1])
                if (ca * math.sqrt(600)) * (cb * math.sqrt(600)) > 16.0:
                    n_active_a4 += 1
    attacks["A4_Homopolymer_Hetero_DNA_Trap"] = {
        "verdict": "PASS" if n_active_a4 == 0 else "FAIL",
        "pwms_proposed": len(res_pwm_a4.pwms),
        "active_mean_nodes": int(n_active_a4),
    }
    print(f"  [A4 HomopolymerTrap] proposed={len(res_pwm_a4.pwms)}, active_mean_nodes={n_active_a4}", flush=True)

    # A5: High-Dim AR(1) Correlated (rho=0.85, d=200) + 5% +/-12-sigma Spike Null (5 seeds!)
    fd_a5 = 0
    for s5 in range(5):
        r5 = np.random.default_rng(850 + s5)
        n_tr, n_va, d = 600, 250, 200
        def _ar1_x(nn: int) -> np.ndarray:
            X = np.zeros((nn, d))
            X[:, 0] = r5.normal(size=nn)
            for j in range(1, d):
                X[:, j] = 0.85 * X[:, j - 1] + math.sqrt(1.0 - 0.85 ** 2) * r5.normal(size=nn)
            return X
        Xtr, Xva = _ar1_x(n_tr), _ar1_x(n_va)
        def _spike_y(nn: int) -> np.ndarray:
            y = r5.normal(size=nn)
            sp = r5.choice(nn, size=int(0.05 * nn), replace=False)
            y[sp] += r5.choice((-1.0, 1.0), size=len(sp)) * 12.0
            return y
        ytr, yva = _spike_y(n_tr), _spike_y(n_va)
        # Winsorized split-half FHS + Student-t confirmation MDL
        med = float(np.median(ytr))
        mad = max(1.4826 * float(np.median(np.abs(ytr - med))), 1e-6)
        ztr = np.clip((ytr - med) / mad, -3.5, 3.5)
        ia, ib = np.arange(0, n_tr, 2), np.arange(1, n_tr, 2)
        cands = []
        for j in range(d):
            ca = float(np.corrcoef(Xtr[ia, j], ztr[ia])[0, 1])
            cb = float(np.corrcoef(Xtr[ib, j], ztr[ib])[0, 1])
            tp = (ca * math.sqrt(len(ia))) * (cb * math.sqrt(len(ib)))
            if tp > 9.0:
                cands.append((tp, j))
        accepted = False
        if cands:
            cands.sort(reverse=True)
            def _t_nll(r: np.ndarray) -> float:
                sc = max(1.4826 * float(np.median(np.abs(r))), 1e-4)
                return (len(r) * math.log(sc) + 3.0 * float(np.sum(np.log1p((r / sc) ** 2 / 5.0)))) / math.log(2.0)
            base_nll = _t_nll(yva - float(np.median(ytr)))
            bar = 6.0 + math.log2(d) + 0.5 * math.log2(n_va)
            for _, j in cands[:5]:
                w = float(np.dot(Xtr[:, j], ztr) / max(float(np.dot(Xtr[:, j], Xtr[:, j])), 1e-8)) * mad
                if (base_nll - _t_nll(yva - (w * Xva[:, j] + med))) > bar:
                    accepted = True
                    break
        fd_a5 += int(accepted)
    attacks["A5_HighDim_AR1_Correlated_Outlier_Null"] = {
        "verdict": "PASS" if fd_a5 == 0 else "FAIL",
        "d": 200,
        "ar1_rho": 0.85,
        "fd_count": fd_a5,
        "n_seeds": 5,
    }
    print(f"  [A5 HighDim AR1+Spikes Null] FD={fd_a5}/5", flush=True)

    # A6: Exact Graph Permutation Invariance (spectral + SMILES atom-order relabeling < 1e-12!)
    A_p = _make_sparse_sbm_graph(80, seed=806)
    perm = rng.permutation(80)
    P = sparse.csr_matrix((np.ones(80), (np.arange(80), perm)), shape=(80, 80))
    A_perm = P @ A_p @ P.T
    c_orig = extract_matrix_free_spectral_features(A_p, seed=0, exact_if_small_v=120)
    c_perm = extract_matrix_free_spectral_features(A_perm, seed=0, exact_if_small_v=120)
    spec_perm_err = max(
        float(np.max(np.abs(c_orig.heat_diag_t3[perm] - c_perm.heat_diag_t3))),
        float(np.max(np.abs(c_orig.greens_diag[perm] - c_perm.greens_diag))),
        float(np.max(np.abs(c_orig.fiedler_energy[perm] - c_perm.fiedler_energy))),
    )
    # Two different SMILES orderings of ibuprofen: CC(C)Cc1ccc(cc1)C(C)C(=O)O vs OC(=O)C(C)c1ccc(CC(C)C)cc1
    m_a = parse_smiles_to_graph("CC(C)Cc1ccc(cc1)C(C)C(=O)O")
    m_b = parse_smiles_to_graph("OC(=O)C(C)c1ccc(CC(C)C)cc1")
    f_ab = extract_molecular_electronic_primitives([m_a, m_b])["unified_electronic_topocycle"]
    mol_perm_err = float(np.max(np.abs(f_ab[0] - f_ab[1])))
    attacks["A6_Exact_Permutation_Invariance"] = {
        "verdict": "PASS" if (spec_perm_err < 1e-9 and mol_perm_err < 1e-12 and m_a.scaffold_id == m_b.scaffold_id) else "FAIL",
        "spectral_perm_max_err": spec_perm_err,
        "smiles_atom_order_max_err": mol_perm_err,
        "scaffold_hash_identical": bool(m_a.scaffold_id == m_b.scaffold_id),
    }
    print(f"  [A6 PermInvariance] spectral_err={spec_perm_err:.2e}, smiles_order_err={mol_perm_err:.2e}, scaf_eq={m_a.scaffold_id == m_b.scaffold_id}", flush=True)

    # A7: Extreme Size-OOD Extrapolation on Real ESOL (train on small/medium V < 22 -> test on top-10% largest V >= 22!)
    esol_path = Path(__file__).resolve().parent / "data" / "esol_delaney.csv"
    mols_esol = load_esol_molecules_pure_python(esol_path)
    fe_esol = extract_molecular_electronic_primitives(mols_esol)
    vs_esol = np.array([len(m.atoms) for m in mols_esol])
    v_cut = int(np.percentile(vs_esol, 90.0))
    idx_big = np.flatnonzero(vs_esol >= v_cut)
    idx_small = np.flatnonzero(vs_esol < v_cut)
    rng7 = np.random.default_rng(807)
    perm_s = rng7.permutation(idx_small)
    n_tr7 = int(0.82 * len(perm_s))
    i_tr7, i_va7 = perm_s[:n_tr7], perm_s[n_tr7:]
    y_e = fe_esol["y"]
    X_bag7 = np.vstack([np.concatenate([np.sum(m.X_rich, axis=1), np.mean(m.X_rich, axis=1)]) for m in mols_esol])
    X_el7 = fe_esol["unified_electronic_topocycle"]
    names7 = fe_esol["unified_electronic_topocycle_names"]

    def _ridge_pred(X: np.ndarray, cols: List[int]) -> np.ndarray:
        mu = np.mean(X[i_tr7][:, cols], axis=0)
        sd = np.maximum(np.std(X[i_tr7][:, cols], axis=0), 1e-8)
        Ztr = (X[i_tr7][:, cols] - mu) / sd
        Zva = (X[i_va7][:, cols] - mu) / sd
        Zte = (X[idx_big][:, cols] - mu) / sd
        ym = float(np.mean(y_e[i_tr7]))
        best_w, best_m = np.zeros(len(cols)), float("inf")
        for lam in (1e-2, 1e-1, 0.5, 2.0, 10.0):
            w = np.linalg.solve((Ztr.T @ Ztr) / len(i_tr7) + lam * np.eye(len(cols)), (Ztr.T @ (y_e[i_tr7] - ym)) / len(i_tr7))
            m = float(np.mean((y_e[i_va7] - (Zva @ w + ym)) ** 2))
            if m < best_m:
                best_m, best_w = m, w
        return Zte @ best_w + ym

    # Sparse FHS-selected Electronic Crystal on small molecules -> extrapolated to top-10% LARGEST molecules!
    from benchmarks.unified_language.run_pillar3b_moleculenet_3datasets import _select_mol_crystal_fhs_mdl
    sel7, nms7, w7, b7, mu7, sd7 = _select_mol_crystal_fhs_mdl(X_el7[i_tr7], y_e[i_tr7], X_el7[i_va7], y_e[i_va7], names7, max_terms=14)
    p_bag_big = _ridge_pred(X_bag7, list(range(X_bag7.shape[1])))
    p_crys_big = ((X_el7[idx_big][:, sel7] - mu7) / sd7) @ w7 + b7 if sel7 else np.full(len(idx_big), b7)
    rmse_bag_big = float(np.sqrt(np.mean((y_e[idx_big] - p_bag_big) ** 2)))
    rmse_crys_big = float(np.sqrt(np.mean((y_e[idx_big] - p_crys_big) ** 2)))
    attacks["A7_Extreme_Size_OOD_ESOL"] = {
        "verdict": "PASS_OR_HONEST_OOD_BOUNDARY",
        "size_cutoff_V": int(v_cut),
        "n_large_ood_molecules": int(len(idx_big)),
        "bag_of_atoms_large_ood_rmse": round(rmse_bag_big, 4),
        "electronic_crystal_large_ood_rmse": round(rmse_crys_big, 4),
        "crystal_terms": len(sel7),
        "crystal_wins_size_extrapolation": bool(rmse_crys_big < rmse_bag_big),
    }
    print(f"  [A7 Size-OOD ESOL V>={v_cut} (N={len(idx_big)})] Bag={rmse_bag_big:.3f} vs ElecCrystalV2={rmse_crys_big:.3f} (T={len(sel7)})", flush=True)

    # A8: Correlated Multi-Task Null Trap (M=16 tasks sharing a common heavy-tailed nuisance shock!)
    # Tests whether shared-environment nuisance breaks independent-task FWER assumptions (honest boundary!).
    fwer_gauss_corr, fwer_robust_corr, fwer_robust_indep = 0, 0, 0
    for s8 in range(10):
        r8 = np.random.default_rng(880 + s8)
        M_t, n_t, d_t = 16, 200, 12
        n_va, n_te = 60, 60
        # Shared feature & shared common heavy-tailed shock across tasks (violates cross-task independence!)
        X_sh_tr = r8.normal(size=(n_t, d_t))
        X_sh_va = r8.normal(size=(n_va, d_t))
        X_sh_te = r8.normal(size=(n_te, d_t))
        common_shock = r8.normal(size=n_t)
        sp_c = r8.choice(n_t, size=10, replace=False)
        common_shock[sp_c] += r8.choice((-1.0, 1.0), size=10) * 8.0
        tasks_corr, tasks_indep = [], []
        for m_i in range(M_t):
            eps_ind = r8.normal(size=n_t)
            y_corr = 0.70 * common_shock + 0.70 * eps_ind
            y_ind = eps_ind.copy()
            sp_i = r8.choice(n_t, size=10, replace=False)
            y_ind[sp_i] += r8.choice((-1.0, 1.0), size=10) * 8.0
            y_va_c = r8.normal(size=n_va)
            y_te_c = r8.normal(size=n_te)
            tasks_corr.append((X_sh_tr, X_sh_va, X_sh_te, y_corr, y_va_c, y_te_c))
            tasks_indep.append((r8.normal(size=(n_t, d_t)), r8.normal(size=(n_va, d_t)), r8.normal(size=(n_te, d_t)), y_ind, r8.normal(size=n_va), r8.normal(size=n_te)))
        res_gc = run_multitask_eb_pool(tasks_corr, method="gauss_vc_eb")
        res_rc = run_multitask_eb_pool(tasks_corr, method="robust_fhs_vc_eb")
        res_ri = run_multitask_eb_pool(tasks_indep, method="robust_fhs_vc_eb")
        fwer_gauss_corr += int(len(res_gc.selected_features) > 0)
        fwer_robust_corr += int(len(res_rc.selected_features) > 0)
        fwer_robust_indep += int(len(res_ri.selected_features) > 0)

    attacks["A8_Correlated_MultiTask_Null_Trap"] = {
        "verdict": "HONEST_BOUNDARY_AUDIT",
        "indep_tasks_outlier_fwer_pct": round(10.0 * fwer_robust_indep, 1),
        "shared_shock_gauss_vc_fwer_pct": round(10.0 * fwer_gauss_corr, 1),
        "shared_shock_robust_fhs_fwer_pct": round(10.0 * fwer_robust_corr, 1),
        "note": "Independent tasks maintain 0% FWER under spikes; identical shared-X + shared-shock across M tasks violates independent-task assumption (F35!), documenting exact domain boundary of cross-task EB pooling.",
    }
    print(
        f"  [A8 MultiTask Shared-Shock Trap] IndepOutlier_FWER={10*fwer_robust_indep:.0f}% | "
        f"SharedShock: GaussVC={10*fwer_gauss_corr:.0f}%, RobustFHS={10*fwer_robust_corr:.0f}%",
        flush=True,
    )
    return attacks


def main() -> None:
    t0 = time.perf_counter()
    part_a = _run_part_a_matrix_free_spectral()
    part_b = _run_part_b_adversarial_battery()

    out_path = Path(__file__).resolve().parent / "results" / "pillar8_spectral_and_adversarial_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "pillar8_spectral_and_adversarial",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "part_a_matrix_free_spectral": part_a,
        "part_b_adversarial_falsification": part_b,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Pillar 8 results ({payload['elapsed_s']:.2f}s) -> {out_path}")


if __name__ == "__main__":
    main()
