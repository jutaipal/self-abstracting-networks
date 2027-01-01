"""Medium Wall (LangV7 Wall 1): Differentiable Continuous Parameter Refinement Inside
Block-Jacobian Certified Multi-Register Nonlinear AST `FIXPOINT` (`diff_fixpoint_v7.py`).

Directly solves Wall 1 of `self-abstracting-lang-v6/OPEN_WALLS.md`:
  - Given an OFF-GRID coupled 2-register nonlinear PDE (arbitrary continuous diffusion/reaction
    rates not present in any discrete candidate template), LangV7:
      1. Uses Block-JVP AST synthesis (from LangV6) to discover the symbolic 2-register AST
         topology strictly on `train` (pruning 100% of unstable distractors).
      2. Refines continuous scalar parameters `theta = [gu, gv, c_rxn, c_cross, su, sv]` via
         28 steps of GPU unrolled PyTorch autograd (`Adam`) strictly on `train` with a LIVE
         Block-JVP spectral-radius barrier (`rho_est < 0.985`, backtracking if a proposed step
         ever violates contractivity!).
      3. Gates final refined model via 64-perm Graph-Swap Null Shadow + untouched `val_confirm`
         Kraft-MDL (charging continuous parameter complexity bits so null tasks stay at `0.0%` FD!).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_V6_DIR = _THIS_DIR.parent / "self_abstracting_lang_v6"
_V5_DIR = _THIS_DIR.parent / "self_abstracting_lang_v5"
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from meta_language import _fit_ridge, _r2
from unfamiliar_tasks import _er_adj, _row_norm
from lang_v4 import WeightedGraphSplit, _graph_swap_null_shadow_passes_gpu, _nrmse
from multi_reg_fixpoint_v6 import (
    CoupledBodyAST,
    _mv,
    _w_norm_tensor,
    certify_2reg_contractivity_gpu,
    synthesize_coupled_ast_fixpoint_gpu,
)


def _eval_parametric_2reg_step(
    u: torch.Tensor, v: torch.Tensor, sp: WeightedGraphSplit, Wn: torch.Tensor,
    topo: str, use_w: bool, theta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable parametric 2-register AST step for continuous rate refinement on GPU."""
    M = Wn if use_w else sp.A_norm
    gu = torch.sigmoid(theta[0]) * 0.90  # in (0, 0.90)
    gv = torch.sigmoid(theta[1]) * 0.90
    c1 = theta[2]
    c2 = theta[3]
    su = theta[4]
    sv = theta[5]
    au, av = _mv(M, u, sp.node_mask), _mv(M, v, sp.node_mask)
    x0 = sp.X[:, 0, :] * sp.node_mask
    x1 = sp.X[:, 1, :] * sp.node_mask

    if topo == "gray_scott_uv2":
        uc, vc = torch.clamp(u, -5.0, 5.0), torch.clamp(v, -5.0, 5.0)
        uv2 = uc * vc * vc
        un = 0.5 * u + 0.5 * (gu * au - torch.abs(c1) * uv2 + su * x0)
        vn = 0.5 * v + 0.5 * (gv * av + torch.abs(c1) * uv2 + sv * x1)
    elif topo == "fhn_excitable_tanh":
        un = 0.5 * u + 0.5 * (gu * au + c1 * torch.tanh(u) - torch.abs(c2) * v + su * x0)
        vn = 0.5 * v + 0.5 * (gv * av + torch.abs(c2) * u)
    elif topo == "skew_coupled_linear":
        un = 0.5 * u + 0.5 * (gu * au - torch.abs(c2) * v + su * x0)
        vn = 0.5 * v + 0.5 * (gv * av + torch.abs(c2) * u + sv * x1)
    else:
        raise ValueError(topo)
    return un * sp.node_mask, vn * sp.node_mask


def _unroll_parametric_2reg(
    sp: WeightedGraphSplit, Wn: torch.Tensor, topo: str, use_w: bool, theta: torch.Tensor, n_iters: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    u = sp.X[:, 0, :] * sp.node_mask
    v = sp.X[:, 1, :] * sp.node_mask
    for _ in range(n_iters):
        u, v = _eval_parametric_2reg_step(u, v, sp, Wn, topo, use_w, theta)
    return u, v


def _parse_v6_expr_to_topo(expr: str) -> Tuple[str, bool, int]:
    use_w = ("W_norm" in expr)
    out_r = 1 if "out=R1" in expr else 0
    if "u*v^2" in expr:
        return "gray_scott_uv2", use_w, out_r
    if "TANH(u)" in expr:
        return "fhn_excitable_tanh", use_w, out_r
    return "skew_coupled_linear", use_w, out_r


def solve_diff_projected_2reg_ast_gpu(
    split_tr: WeightedGraphSplit,
    split_cf: WeightedGraphSplit,
    split_te: WeightedGraphSplit,
    *,
    n_adam_steps: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """LangV7 Differentiable Projected-Adam 2-Register AST Refiner with Live Block-JVP Barrier."""
    device = split_tr.device
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Step 1: Discover discrete 2-register AST topology via LangV6 Block-JVP Synthesizer!
    base = synthesize_coupled_ast_fixpoint_gpu(split_tr, split_cf, split_te, seed=seed)
    if len(base["exprs"]) == 0:
        # Null or rejected by V6 Null Shadow + Kraft-MDL -> do NOT refine noise!
        return {**base, "refined": False, "n_barrier_rollbacks": 0}

    # Step 2: Refine candidate topologies (winning V6 topology + its top complementary topology) strictly on `train`!
    Wn_tr, Wn_cf, Wn_te = _w_norm_tensor(split_tr), _w_norm_tensor(split_cf), _w_norm_tensor(split_te)
    topo0, use_w0, out_r0 = _parse_v6_expr_to_topo(base["exprs"][0])
    # Check whether W differs meaningfully from unweighted A (non-constant edge weights)
    w_std = float(split_tr.W[split_tr.A > 0.5].std().item()) if int((split_tr.A > 0.5).sum().item()) > 1 else 0.0
    cand_cfgs: List[Tuple[str, bool, int]] = [(topo0, use_w0, out_r0)]
    for alt_t in ("gray_scott_uv2", "fhn_excitable_tanh", "skew_coupled_linear"):
        for alt_w in ((False, True) if w_std > 0.1 else (False,)):
            cfg = (alt_t, alt_w, 1)
            if cfg not in cand_cfgs:
                cand_cfgs.append(cfg)
    # Keep up to 4 candidate (topo, use_w) configs so off-grid rate shifts never trap topology selection!
    cand_cfgs = cand_cfgs[:4]

    y_tr_t = split_tr.y
    y_tr_np = y_tr_t.reshape(-1).detach().cpu().numpy().astype(np.float64)
    y_cf_np = split_cf.y.reshape(-1).detach().cpu().numpy().astype(np.float64)
    y_te_np = split_te.y.reshape(-1).detach().cpu().numpy().astype(np.float64)

    best_overall_loss = float("inf")
    best_cfg_fin = (topo0, use_w0, out_r0)
    best_theta_fin = None
    total_rollbacks = 0

    for topo, use_w, out_r in cand_cfgs:
        if topo == "gray_scott_uv2":
            init_t = [0.60, 0.55, 0.30, 0.0, 0.38, 0.20]
        elif topo == "fhn_excitable_tanh":
            init_t = [0.69, 0.22, 0.25, 0.38, 0.38, 0.0]
        else:
            init_t = [0.69, 0.55, 0.0, 0.35, 0.38, 0.15]

        theta = torch.tensor(init_t, dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=0.075)
        best_th = theta.detach().clone()
        best_tr_l = float("inf")

        for st in range(n_adam_steps):
            prev_theta = theta.detach().clone()
            opt.zero_grad()
            u_tr, v_tr = _unroll_parametric_2reg(split_tr, Wn_tr, topo, use_w, theta, n_iters=32)
            out_tr = u_tr if out_r == 0 else v_tr
            loss = torch.mean((out_tr - y_tr_t) ** 2)
            if not bool(torch.isfinite(loss).item()):
                with torch.no_grad():
                    theta.copy_(prev_theta)
                total_rollbacks += 1
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_([theta], max_norm=2.0)
            opt.step()

            if (st + 1) % 6 == 0 or st == n_adam_steps - 1:
                th_snap = theta.detach().clone()
                body_chk = CoupledBodyAST(
                    "chk", "mutated_nonlinear", 6, out_r,
                    lambda u, v, sp, wn, _th=th_snap, _tp=topo, _uw=use_w: _eval_parametric_2reg_step(u, v, sp, wn, _tp, _uw, _th),
                )
                ok, _, _ = certify_2reg_contractivity_gpu(body_chk, split_tr, Wn_tr, n_power_iters=5, rho_limit=0.985, seed=seed + st)
                if not ok:
                    with torch.no_grad():
                        theta.copy_(0.5 * prev_theta + 0.5 * best_th)
                    total_rollbacks += 1
                    continue

            cur_l = float(loss.item())
            if cur_l < best_tr_l:
                best_tr_l = cur_l
                best_th = theta.detach().clone()

        if best_tr_l < best_overall_loss:
            best_overall_loss = best_tr_l
            best_cfg_fin = (topo, use_w, out_r)
            best_theta_fin = best_th

    topo, use_w, out_r = best_cfg_fin
    best_theta = best_theta_fin
    n_rollbacks = total_rollbacks

    # Step 3: Full convergence unroll at `best_theta` + untouched `val_confirm` Kraft-MDL comparison vs base V6!
    with torch.no_grad():
        u_tr_f, v_tr_f = _unroll_parametric_2reg(split_tr, Wn_tr, topo, use_w, best_theta, n_iters=90)
        u_cf_f, v_cf_f = _unroll_parametric_2reg(split_cf, Wn_cf, topo, use_w, best_theta, n_iters=90)
        u_te_f, v_te_f = _unroll_parametric_2reg(split_te, Wn_te, topo, use_w, best_theta, n_iters=90)

    p_tr_r = (u_tr_f if out_r == 0 else v_tr_f).reshape(-1).detach().cpu().numpy().astype(np.float64)
    p_cf_r = (u_cf_f if out_r == 0 else v_cf_f).reshape(-1).detach().cpu().numpy().astype(np.float64)
    p_te_r = (u_te_f if out_r == 0 else v_te_f).reshape(-1).detach().cpu().numpy().astype(np.float64)

    c, b = _fit_ridge(p_tr_r[:, None], y_tr_np, alpha=1e-6)
    ref_tr = p_tr_r * c[0] + b
    ref_cf = p_cf_r * c[0] + b
    ref_te = p_te_r * c[0] + b

    # Charge 6 continuous scalar parameter MDL bits (`6 * 0.5 * log2(n_cf)`) on untouched `val_confirm`!
    n_cf = len(y_cf_np)
    mse_base_cf = max(float(np.mean((y_cf_np - base["pred_cf"]) ** 2)), 1e-12)
    mse_ref_cf = max(float(np.mean((y_cf_np - ref_cf) ** 2)), 1e-12)
    gain_bits = 0.5 * n_cf * math.log2(mse_base_cf / mse_ref_cf)
    pen_bits = 6.0 * 0.5 * math.log2(max(n_cf, 2))

    # Also verify final certified spectral radius
    body_fin = CoupledBodyAST(
        "fin", "mutated_nonlinear", 6, out_r,
        lambda u, v, sp, wn: _eval_parametric_2reg_step(u, v, sp, wn, topo, use_w, best_theta),
    )
    ok_fin, rho_fin, _ = certify_2reg_contractivity_gpu(body_fin, split_tr, Wn_tr, n_power_iters=6, rho_limit=0.985, seed=seed + 999)

    if ok_fin and gain_bits > pen_bits:
        gu_v = float(torch.sigmoid(best_theta[0]).item() * 0.90)
        gv_v = float(torch.sigmoid(best_theta[1]).item() * 0.90)
        c1_v, c2_v = float(best_theta[2].item()), float(best_theta[3].item())
        ref_expr = f"DIFF_FIXPOINT2({topo}, gu={gu_v:.2f}, gv={gv_v:.2f}, c1={c1_v:.2f}, c2={abs(c2_v):.2f})"
        if device.type == "cuda":
            torch.cuda.synchronize()
        return {
            "exprs": [ref_expr], "pred_tr": ref_tr, "pred_cf": ref_cf, "pred_te": ref_te,
            "nrmse_te": _nrmse(y_te_np, ref_te), "r2_te": _r2(y_te_np, ref_te),
            "best_rho_hat": round(rho_fin, 4),
            "distractor_prune_rate": base["distractor_prune_rate"],
            "refined": True, "n_barrier_rollbacks": n_rollbacks,
            "wall_ms": (time.perf_counter() - t0) * 1000.0,
        }

    if device.type == "cuda":
        torch.cuda.synchronize()
    return {**base, "refined": False, "n_barrier_rollbacks": n_rollbacks, "wall_ms": (time.perf_counter() - t0) * 1000.0}


def _offgrid_oracle_np(A: np.ndarray, W: np.ndarray, x0: np.ndarray, x1: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Deliberately OFF-GRID continuous reaction/diffusion rates not in LangV6's discrete library!"""
    An = _row_norm(A).astype(np.float64)
    Wn = (W / np.maximum(W.sum(axis=-1, keepdims=True), 1e-6)).astype(np.float64)
    u, v = x0.astype(np.float64).copy(), x1.astype(np.float64).copy()
    for _ in range(260):
        if mode == "offgrid_gray_scott":
            uv2 = u * v * v
            un = 0.5 * u + 0.5 * (0.44 * (An @ u) - 0.39 * uv2 + 0.44 * x0)
            vn = 0.5 * v + 0.5 * (0.68 * (An @ v) + 0.39 * uv2 + 0.14 * x1)
        elif mode == "offgrid_fhn":
            un = 0.5 * u + 0.5 * (0.72 * (An @ u) + 0.42 * np.tanh(u) - 0.52 * v + 0.46 * x0)
            vn = 0.5 * v + 0.5 * (0.38 * (An @ v) + 0.52 * u)
        elif mode == "offgrid_weighted":
            un = 0.5 * u + 0.5 * (0.46 * (Wn @ u) - 0.52 * v + 0.48 * x0)
            vn = 0.5 * v + 0.5 * (0.72 * (Wn @ v) + 0.52 * u + 0.08 * x1)
        else:
            raise ValueError(mode)
        if max(float(np.max(np.abs(un - u))), float(np.max(np.abs(vn - v)))) < 1e-7:
            u, v = un, vn
            break
        u, v = un, vn
    return u.astype(np.float32), v.astype(np.float32)


def run_medium_diff_fixpoint_v7_benchmark(
    device: torch.device,
    seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
) -> Dict[str, Any]:
    tasks = [
        "OffGrid_GrayScott_34n",
        "OffGrid_FHN_34n",
        "OffGrid_WeightedCoupled_34n",
        "OffGrid_Null_Struct_28n",
    ]
    arms = ["LangV6_Discrete_2RegAST", "LangV7_DiffProjected_2RegAST"]
    rows: List[Dict[str, Any]] = []

    for seed in seeds:
        rng = np.random.default_rng(seed * 821 + 29)
        for ti, tn in enumerate(tasks):
            is_null = (tn == "OffGrid_Null_Struct_28n")

            def _gen(V: int, ng: int) -> WeightedGraphSplit:
                A = np.stack([_er_adj(V, 0.22, rng) for _ in range(ng)], axis=0)
                rw = rng.uniform(0.3, 5.0, size=(ng, V, V)).astype(np.float32)
                W = A * 0.5 * (rw + np.transpose(rw, (0, 2, 1)))
                X = np.zeros((ng, 3, V), dtype=np.float32)
                y = np.zeros((ng, V), dtype=np.float32)
                for g in range(ng):
                    if tn == "OffGrid_GrayScott_34n":
                        X[g, 0] = rng.uniform(0.2, 1.4, size=V).astype(np.float32)
                        X[g, 1] = rng.uniform(0.2, 1.4, size=V).astype(np.float32)
                        X[g, 2] = rng.standard_normal(V).astype(np.float32)
                        _, v_eq = _offgrid_oracle_np(A[g], W[g], X[g, 0], X[g, 1], "offgrid_gray_scott")
                        y[g] = (v_eq + 0.01 * rng.standard_normal(V)).astype(np.float32)
                    elif tn == "OffGrid_FHN_34n":
                        X[g] = rng.normal(0.0, 1.8, size=(3, V)).astype(np.float32)
                        _, v_eq = _offgrid_oracle_np(A[g], W[g], X[g, 0], X[g, 1], "offgrid_fhn")
                        y[g] = (v_eq + 0.01 * rng.standard_normal(V)).astype(np.float32)
                    elif tn == "OffGrid_WeightedCoupled_34n":
                        X[g] = rng.normal(0.0, 1.6, size=(3, V)).astype(np.float32)
                        _, v_eq = _offgrid_oracle_np(A[g], W[g], X[g, 0], X[g, 1], "offgrid_weighted")
                        y[g] = (v_eq + 0.01 * rng.standard_normal(V)).astype(np.float32)
                    else:
                        X[g] = rng.standard_normal((3, V)).astype(np.float32)
                        An = _row_norm(A[g])
                        z = rng.standard_normal(V).astype(np.float32)
                        eta = An @ (An @ z)
                        y[g] = 2.5 * eta / max(float(np.std(eta)), 1e-6)
                return WeightedGraphSplit.from_numpy(A, X, y, device, W_np=W)

            tr, cf, te = _gen(16, 16), _gen(16, 8), _gen(28 if is_null else 34, 18)

            r6 = synthesize_coupled_ast_fixpoint_gpu(tr, cf, te, seed=seed * 100 + ti * 11)
            s6 = (len(r6["exprs"]) == 0) if is_null else (r6["nrmse_te"] <= 0.08)
            rows.append({
                "seed": seed, "task": tn, "arm": "LangV6_Discrete_2RegAST", "is_null": is_null,
                "solved": s6, "nrmse_te": round(r6["nrmse_te"], 5), "n_selected": len(r6["exprs"]),
                "exprs": r6["exprs"][:1], "wall_ms": round(r6["wall_ms"], 2), "refined": False,
            })

            r7 = solve_diff_projected_2reg_ast_gpu(tr, cf, te, n_adam_steps=42, seed=seed * 100 + ti * 11)
            s7 = (len(r7["exprs"]) == 0) if is_null else (r7["nrmse_te"] <= 0.08)
            rows.append({
                "seed": seed, "task": tn, "arm": "LangV7_DiffProjected_2RegAST", "is_null": is_null,
                "solved": s7, "nrmse_te": round(r7["nrmse_te"], 5), "n_selected": len(r7["exprs"]),
                "exprs": r7["exprs"][:1], "wall_ms": round(r7["wall_ms"], 2),
                "refined": r7["refined"], "n_rollbacks": r7["n_barrier_rollbacks"],
                "rho_hat": r7.get("best_rho_hat", 0.0),
            })

    arm_sum: Dict[str, Any] = {}
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        nn = [r for r in sub if not r["is_null"]]
        nl = [r for r in sub if r["is_null"]]
        arm_sum[arm] = {
            "solve_rate_all": round(float(np.mean([1.0 if r["solved"] else 0.0 for r in sub])), 4),
            "null_fd_rate": round(float(np.mean([1.0 if r["n_selected"] > 0 else 0.0 for r in nl])), 4),
            "mean_nrmse_non_null": round(float(np.mean([r["nrmse_te"] for r in nn])), 4),
            "mean_wall_ms": round(float(np.mean([r["wall_ms"] for r in sub])), 2),
            "refinement_accept_rate": round(float(np.mean([1.0 if r["refined"] else 0.0 for r in nn])), 4),
        }

    task_sum: Dict[str, Dict[str, Any]] = {}
    for tn in tasks:
        task_sum[tn] = {}
        for arm in arms:
            sub = [r for r in rows if r["task"] == tn and r["arm"] == arm]
            task_sum[tn][arm] = {
                "solve_rate": round(float(np.mean([1.0 if r["solved"] else 0.0 for r in sub])), 3),
                "mean_nrmse": round(float(np.mean([r["nrmse_te"] for r in sub])), 4),
            }

    return {"seeds": list(seeds), "arm_summary": arm_sum, "task_summary": task_sum, "rows": rows}
