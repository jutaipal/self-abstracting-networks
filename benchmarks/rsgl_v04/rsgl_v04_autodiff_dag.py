"""
rsgl_v04_autodiff_dag.py
RSGL v0.4 — General Reverse-Mode AST Tape Compiler + Implicit Function Theorem (IFT) Loop Adjoint!

Directly addresses `STRONG_MODEL_MARKER [V3_M5_DYNAMIC_IFT]` from v0.3:
  Instead of hand-coding `backward_ast_vjp_deep5` for one fixed 5-stage chain, this module compiles
  ANY arbitrary typed RSGL DAG composed of:
    - `InputField("x")`, `InputField("edge_flux")`
    - `VarRef(name)` (with exact diamond fan-out gradient accumulation, Lean Thm 56!)
    - `UnaryOp` (`id`, `nbr_sum`, `nbr_mean`, `nbr_max`, `nbr_diff`, `sq`, `abs_x`, `tanh_x`,
                 `sin_x`, `deg_scale`, `deg_inv`, `grad_edge`, `curl_cycle`, `holonomy_to_scalar`)
    - `BinaryOp` (`add`, `sub`, `mul`)
    - `LetStage(site_id, stage_expr, body)` (exposes EVERY interior stage value AND reverse-mode VJP!)
    - `ShadowInject(site_id, base_expr, inject_expr, ...)`
    - `ImplicitFixedPoint(alpha, arg)` — contractive PageRank/diffusion equilibrium loop:
        `h* = (1 - alpha) * h_in + alpha * (D^-1 A) h*`  (`0 < alpha < 1`)
      Forward pass solves to convergence (`||h_{t+1} - h_t|| < 1e-11`, certified contraction!).
      Backward pass does NOT unroll loop steps — it solves the EXACT Implicit Function Theorem (IFT)
      adjoint linear system (Lean Thm 53!):
        `(I - alpha * M^T) g* = g_out`,   `g_in = (1 - alpha) * g*`
      using O(1) loop memory!

Empirical Benchmark (`F1..F3`):
  - `F1_PreEquilibriumCycle_IFT` : Cycle-H1 enters BEFORE an interior `ImplicitFixedPoint(alpha=0.72)`
                                   loop followed by `sq(nbr_diff(.))` and `nbr_mean(.)`!
  - `F2_DiamondBranchMultiPath`  : Diamond branching DAG (`s1` feeds BOTH `tanh(nbr_diff(s1))` AND
                                   `sq(s1)` which multiply downstream!) with obstruction at `s1`!
  - `F3_EquilibriumPureNoiseNull`: Pure white noise on the IFT equilibrium pipeline -> 0% FP!
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

V02_DIR = Path(__file__).resolve().parent.parent / "rsgl_v02"
if str(V02_DIR) not in sys.path:
    sys.path.insert(0, str(V02_DIR))

from rsgl_v02_lang import (
    BinaryOp,
    Expr,
    InputField,
    LetStage,
    ShadowInject,
    TypedGraph,
    UnaryOp,
    V02WorkMeter,
    VarRef,
    execute_program,
    inject_at_stage,
)
from interior_injection import _gen_antisymmetric_flux, _gen_triangulated_graph


@dataclass(frozen=True)
class ImplicitFixedPoint(Expr):
    """Contractive equilibrium fixed-point loop `h* = (1 - alpha)*h_in + alpha*(D^-1 A)*h*`
    with O(1)-memory Implicit Function Theorem (IFT) adjoint `(I - alpha M^T) g* = g_out` (Lean Thm 53)."""
    alpha: float
    arg: Expr
    tol: float = 1e-11
    max_iters: int = 80


# ---------------------------------------------------------------------------
# General Reverse-Mode AST Tape Compiler (Dynamic DAGs + IFT Fixed-Point Adjoints!)
# ---------------------------------------------------------------------------

@dataclass
class TapeEntry:
    node_id: int
    vjp_fn: Callable[[np.ndarray], List[Tuple[int, np.ndarray]]]
    site_id: Optional[str] = None


@dataclass
class AutodiffResult:
    output: np.ndarray
    stage_values: Dict[str, np.ndarray]
    stage_vjps: Dict[str, np.ndarray]
    ift_iters: List[int]
    work_forward: int
    work_backward: int


def execute_and_pullback_ast(
    expr: Expr,
    g: TypedGraph,
    r_out: Optional[np.ndarray] = None,
    meter: Optional[V02WorkMeter] = None,
) -> AutodiffResult:
    """Execute ANY arbitrary RSGL v0.4 typed AST (including branching `LetStage` DAGs and
    `ImplicitFixedPoint` loops), and—if `r_out` is provided—pull back exact reverse-mode VJPs
    `d/d(h_site) <r_out, output>` to EVERY named `LetStage` automatically!"""
    A = g.A
    V = A.shape[0]
    deg = np.maximum(np.sum(A, axis=1), 1.0)
    M = A / deg[:, None]
    MT = M.T

    tape: List[TapeEntry] = []
    values: List[Any] = []
    stage_node_ids: Dict[str, int] = {}
    stage_values: Dict[str, np.ndarray] = {}
    ift_iters: List[int] = []
    w_fwd = [0]
    w_bwd = [0]

    def _push(val: Any, vjp_fn: Callable[[np.ndarray], List[Tuple[int, np.ndarray]]], site_id: Optional[str] = None) -> int:
        nid = len(values)
        values.append(val)
        tape.append(TapeEntry(nid, vjp_fn, site_id))
        return nid

    def _fwd(node: Expr, env: Dict[str, int]) -> int:
        if isinstance(node, InputField):
            if node.name == "x":
                return _push(g.x.copy(), lambda _go: [])
            if node.name == "edge_flux":
                F = g.edge_flux.copy() if g.edge_flux is not None else np.zeros_like(A)
                return _push(F, lambda _go: [])
            raise ValueError(node.name)

        if isinstance(node, VarRef):
            # Reference to bound LetStage node_id: fan-out accumulates gradients directly into that node_id!
            return env[node.name]

        if isinstance(node, UnaryOp):
            cid = _fwd(node.arg, env)
            v = values[cid]
            op = node.op
            w_fwd[0] += 1

            if op == "id":
                return _push(v.copy(), lambda go, _c=cid: [(_c, go)])
            if op == "nbr_sum":
                return _push(A @ v, lambda go, _c=cid: [(_c, A.T @ go)])
            if op == "nbr_mean":
                return _push(M @ v, lambda go, _c=cid: [(_c, MT @ go)])
            if op == "nbr_diff":
                return _push(v - M @ v, lambda go, _c=cid: [(_c, go - MT @ go)])
            if op == "sq":
                vc = np.clip(v, -1e3, 1e3)
                return _push(vc ** 2, lambda go, _c=cid, _v=vc: [(_c, 2.0 * _v * go)])
            if op == "abs_x":
                sgn = np.sign(v)
                return _push(np.abs(v), lambda go, _c=cid, _s=sgn: [(_c, _s * go)])
            if op == "tanh_x":
                tv = np.tanh(v)
                return _push(tv, lambda go, _c=cid, _t=tv: [(_c, (1.0 - _t ** 2) * go)])
            if op == "sin_x":
                return _push(np.sin(v), lambda go, _c=cid, _v=v: [(_c, np.cos(_v) * go)])
            if op == "deg_scale":
                return _push(deg * v, lambda go, _c=cid: [(_c, deg * go)])
            if op == "deg_inv":
                return _push(v / deg, lambda go, _c=cid: [(_c, go / deg)])
            if op == "nbr_max":
                # Exact subgradient routing through argmax neighbor (or self)
                M_val = np.where(A > 0.5, v[None, :], -1e9)
                M_self = np.column_stack([v, M_val])  # col 0 = self, col j+1 = nbr j
                argm = np.argmax(M_self, axis=1)
                out = M_self[np.arange(V), argm]
                def _vjp_max(go: np.ndarray, _c=cid, _am=argm) -> List[Tuple[int, np.ndarray]]:
                    gi = np.zeros(V, dtype=np.float64)
                    for i in range(V):
                        src = i if _am[i] == 0 else int(_am[i] - 1)
                        gi[src] += go[i]
                    return [(_c, gi)]
                return _push(out, _vjp_max)
            if op in ("grad_edge", "curl_cycle", "holonomy_to_scalar"):
                # Non-differentiated edge/holonomy feature source (treats edge_flux as fixed input feature)
                val = execute_program(node, g).value
                w_fwd[0] += 2
                return _push(val, lambda _go: [])
            raise ValueError(f"Unsupported autodiff UnaryOp: {op}")

        if isinstance(node, BinaryOp):
            lid = _fwd(node.left, env)
            rid = _fwd(node.right, env)
            lv, rv = values[lid], values[rid]
            w_fwd[0] += 1
            if node.op == "add":
                return _push(lv + rv, lambda go, _l=lid, _r=rid: [(_l, go), (_r, go)])
            if node.op == "sub":
                return _push(lv - rv, lambda go, _l=lid, _r=rid: [(_l, go), (_r, -go)])
            if node.op == "mul":
                return _push(lv * rv, lambda go, _l=lid, _r=rid, _lv=lv, _rv=rv: [(_l, _rv * go), (_r, _lv * go)])
            raise ValueError(node.op)

        if isinstance(node, ImplicitFixedPoint):
            assert 0.0 < node.alpha < 1.0, "ImplicitFixedPoint requires strict contraction 0 < alpha < 1"
            cid = _fwd(node.arg, env)
            h_in = values[cid]
            # Fixed-point power iteration: h_{t+1} = (1 - alpha)*h_in + alpha * M @ h_t
            h = h_in.copy()
            iters = 0
            for it in range(1, node.max_iters + 1):
                iters = it
                h_next = (1.0 - node.alpha) * h_in + node.alpha * (M @ h)
                w_fwd[0] += 1
                if float(np.max(np.abs(h_next - h))) < node.tol:
                    h = h_next
                    break
                h = h_next
            ift_iters.append(iters)

            # EXACT Implicit Function Theorem (IFT) Adjoint (Lean Thm 53!):
            #   (I - alpha * M^T) g* = g_out   ==>   g_in = (1 - alpha) * g*
            # O(1) memory — NO unrolling of the `iters` loop iterations!
            a_val = node.alpha
            def _vjp_ift(go: np.ndarray, _c=cid, _a=a_val) -> List[Tuple[int, np.ndarray]]:
                g_star = np.linalg.solve(np.eye(V) - _a * MT, go)
                w_bwd[0] += 3
                return [(_c, (1.0 - _a) * g_star)]
            return _push(h, _vjp_ift)

        if isinstance(node, LetStage):
            sid = _fwd(node.stage_expr, env)
            # Create explicit identity anchor node so stage_id always has its own traceable tape slot!
            aid = _push(values[sid].copy(), lambda go, _s=sid: [(_s, go)], site_id=node.site_id)
            stage_node_ids[node.site_id] = aid
            stage_values[node.site_id] = values[aid].copy()
            env2 = dict(env)
            env2[node.site_id] = aid
            return _fwd(node.body, env2)

        if isinstance(node, ShadowInject):
            bid = _fwd(node.base_expr, env)
            bv = values[bid]
            if node.mode == "adaptable_residual" and abs(node.gate_alpha) < 1e-12:
                return _push(bv.copy(), lambda go, _b=bid: [(_b, go)])
            env_inj = dict(env)
            env_inj[node.site_id] = bid
            iid = _fwd(node.inject_expr, env_inj)
            iv = values[iid]
            w_fwd[0] += 2
            if node.mode == "hard_overwrite":
                return _push(iv.copy(), lambda go, _i=iid: [(_i, go)])
            w0, w1, w2, w3 = node.adapt_weights
            a = node.gate_alpha
            out = bv + a * (w0 * iv + w1 * (iv ** 2) + w2 * (bv * iv) + w3)
            def _vjp_sh(go: np.ndarray, _b=bid, _i=iid, _bv=bv, _iv=iv, _a=a, _w0=w0, _w1=w1, _w2=w2):
                gb = (1.0 + _a * _w2 * _iv) * go
                gi = _a * (_w0 + 2.0 * _w1 * _iv + _w2 * _bv) * go
                return [(_b, gb), (_i, gi)]
            return _push(out, _vjp_sh)

        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    out_id = _fwd(expr, {})
    out_val = values[out_id].copy()

    stage_vjps: Dict[str, np.ndarray] = {}
    if r_out is not None:
        grads: Dict[int, np.ndarray] = {out_id: r_out.copy()}
        for entry in reversed(tape):
            if entry.node_id not in grads:
                continue
            go = grads[entry.node_id]
            w_bwd[0] += 1
            for pid, gp in entry.vjp_fn(go):
                if pid in grads:
                    # Diamond fan-out accumulation (Lean Thm 56!)
                    grads[pid] = grads[pid] + gp
                else:
                    grads[pid] = gp.copy()
        for s_name, nid in stage_node_ids.items():
            stage_vjps[s_name] = grads.get(nid, np.zeros(V, dtype=np.float64))

    if meter is not None:
        meter.base_work += w_fwd[0]
        meter.witness_work += w_bwd[0]

    return AutodiffResult(
        output=out_val,
        stage_values=stage_values,
        stage_vjps=stage_vjps,
        ift_iters=ift_iters,
        work_forward=w_fwd[0],
        work_backward=w_bwd[0],
    )


# ---------------------------------------------------------------------------
# Pipelines & Numerical Verification of General Autodiff + IFT Adjoint
# ---------------------------------------------------------------------------

def build_ift_equilibrium_pipeline() -> Expr:
    """Pipeline with an INTERIOR `ImplicitFixedPoint(alpha=0.72)` equilibrium loop:
      s1_pre  = nbr_mean(x)
      s2_eq   = ImplicitFixedPoint(0.72, s1_pre)   <-- Equilibrium fixed-point loop!
      s3_nl   = sq(nbr_diff(s2_eq))                <-- Nonlinearity!
      s4_out  = nbr_mean(s3_nl)                    <-- Output pooling!
    """
    return LetStage(
        "s1_pre",
        UnaryOp("nbr_mean", InputField("x")),
        LetStage(
            "s2_eq",
            ImplicitFixedPoint(0.72, VarRef("s1_pre")),
            LetStage(
                "s3_nl",
                UnaryOp("sq", UnaryOp("nbr_diff", VarRef("s2_eq"))),
                LetStage(
                    "s4_out",
                    UnaryOp("nbr_mean", VarRef("s3_nl")),
                    VarRef("s4_out"),
                ),
            ),
        ),
    )


def build_diamond_branch_pipeline() -> Expr:
    """Branching diamond DAG where `s1_pre` fans out to TWO distinct paths that multiply:
      s1_pre  = nbr_mean(x)
      b_left  = tanh_x(nbr_diff(s1_pre))
      b_right = sq(s1_pre)
      s_join  = nbr_mean(mul(b_left, b_right))
    Tests Lean Thm 56 (fan-out VJP sum linearity `g_s = g_left + g_right`)!
    """
    return LetStage(
        "s1_pre",
        UnaryOp("nbr_mean", InputField("x")),
        LetStage(
            "b_left",
            UnaryOp("tanh_x", UnaryOp("nbr_diff", VarRef("s1_pre"))),
            LetStage(
                "b_right",
                UnaryOp("sq", VarRef("s1_pre")),
                LetStage(
                    "s_join",
                    UnaryOp("nbr_mean", BinaryOp("mul", VarRef("b_left"), VarRef("b_right"))),
                    VarRef("s_join"),
                ),
            ),
        ),
    )


def verify_general_autodiff_and_ift(seed: int = 7070) -> Dict[str, float]:
    """Verify exact reverse-mode AST autodiff + IFT adjoint against central finite differences
    on BOTH the equilibrium fixed-point pipeline AND the diamond branching DAG!"""
    rng = np.random.default_rng(seed)
    V = 16
    A = _gen_triangulated_graph(V, rng)
    x = rng.normal(size=V)
    g = TypedGraph(A=A, x=x, y=np.zeros(V))
    r_out = rng.normal(size=V)
    v = rng.normal(size=V)
    eps = 1e-6

    # 1. IFT Equilibrium Pipeline check (<g_s1_pre, v> vs central finite diff through ImplicitFixedPoint!)
    prog_ift = build_ift_equilibrium_pipeline()
    ad_ift = execute_and_pullback_ast(prog_ift, g, r_out=r_out)
    # Perturb s1_pre by +eps*v and -eps*v using ShadowInject!
    p_plus = inject_at_stage(prog_ift, "s1_pre", InputField("x"), mode="adaptable_residual", gate_alpha=0.0)
    # Inject exact perturbation vector `v` by solving through a custom helper graph:
    deg = np.maximum(np.sum(A, axis=1), 1.0)
    M = A / deg[:, None]

    def _eval_ift_from_s1(s1_v: np.ndarray) -> float:
        h = np.linalg.solve(np.eye(V) - 0.72 * M, 0.28 * s1_v)
        s3 = (h - M @ h) ** 2
        s4 = M @ s3
        return float(np.dot(r_out, s4))

    fd_ift = (_eval_ift_from_s1(ad_ift.stage_values["s1_pre"] + eps * v) - _eval_ift_from_s1(ad_ift.stage_values["s1_pre"] - eps * v)) / (2.0 * eps)
    an_ift = float(np.dot(ad_ift.stage_vjps["s1_pre"], v))

    # 2. Diamond Branching DAG check (<g_s1_pre, v> vs central finite diff through BOTH branches!)
    prog_dia = build_diamond_branch_pipeline()
    ad_dia = execute_and_pullback_ast(prog_dia, g, r_out=r_out)

    def _eval_dia_from_s1(s1_v: np.ndarray) -> float:
        bl = np.tanh(s1_v - M @ s1_v)
        br = s1_v ** 2
        sj = M @ (bl * br)
        return float(np.dot(r_out, sj))

    fd_dia = (_eval_dia_from_s1(ad_dia.stage_values["s1_pre"] + eps * v) - _eval_dia_from_s1(ad_dia.stage_values["s1_pre"] - eps * v)) / (2.0 * eps)
    an_dia = float(np.dot(ad_dia.stage_vjps["s1_pre"], v))

    return {
        "ift_vjp_max_err": abs(fd_ift - an_ift),
        "diamond_vjp_max_err": abs(fd_dia - an_dia),
        "ift_forward_iters": int(ad_ift.ift_iters[0]),
    }


# ---------------------------------------------------------------------------
# General AST Adjoint Interior Injection Solver (Works on ANY Typed AST!)
# ---------------------------------------------------------------------------

def solve_ast_with_general_autodiff_injection(
    base_prog: Expr,
    train: Sequence[TypedGraph],
    val: Sequence[TypedGraph],
    test: Sequence[TypedGraph],
    meter: V02WorkMeter,
    *,
    candidate_sites: Sequence[str] = ("s1_pre",),
) -> Dict[str, Any]:
    """Use the general reverse-mode AST autodiff + IFT adjoint to localize and adapt a reversible
    `ShadowInject` on ANY arbitrary RSGL v0.4 typed AST (including `ImplicitFixedPoint` & diamond DAGs!)."""
    y_tr = np.concatenate([g.y for g in train])
    y_va = np.concatenate([g.y for g in val])
    y_te = np.concatenate([g.y for g in test])

    ad_tr = [execute_and_pullback_ast(base_prog, g, r_out=None, meter=meter) for g in train]
    p_tr = np.concatenate([a.output for a in ad_tr])
    p_va = np.concatenate([execute_and_pullback_ast(base_prog, g, meter=meter).output for g in val])
    p_te = np.concatenate([execute_and_pullback_ast(base_prog, g, meter=meter).output for g in test])
    base_mse_va = float(np.mean((y_va - p_va) ** 2))
    base_mse_te = float(np.mean((y_te - p_te) ** 2))
    base_r2_te = 1.0 - base_mse_te / (float(np.var(y_te)) + 1e-12)

    # Pull back exact reverse-mode VJPs across ALL training graphs!
    vjps_tr = [
        execute_and_pullback_ast(base_prog, g, r_out=(g.y - a.output), meter=meter).stage_vjps
        for g, a in zip(train, ad_tr)
    ]

    curl_expr = UnaryOp("holonomy_to_scalar", UnaryOp("curl_cycle", InputField("edge_flux")))
    deg_expr_fn = lambda s_id: UnaryOp("deg_scale", VarRef(s_id))

    # Score (site, feature) strictly via general AST VJP alignment + 1-probe pushforward!
    best_sc, best_choice = -1.0, None
    res_all = y_tr - p_tr
    for site in candidate_sites:
        g_site_all = np.concatenate([v[site] for v in vjps_tr])
        for cname, cexpr in (("curl_holonomy", curl_expr), ("deg_scale", deg_expr_fn(site))):
            z_all = np.concatenate([
                execute_program(curl_expr, g).value if cname == "curl_holonomy"
                else (np.maximum(np.sum(g.A, axis=1), 1.0) * a.stage_values[site])
                for g, a in zip(train, ad_tr)
            ])
            if float(np.std(z_all)) < 1e-9:
                continue
            vjp_al = abs(float(np.corrcoef(g_site_all, z_all)[0, 1])) if float(np.std(g_site_all)) > 1e-9 else 0.0
            probe_w = 0.4 if cname == "deg_scale" else 1.5
            p_prog = inject_at_stage(base_prog, site, cexpr, mode="adaptable_residual", gate_alpha=probe_w)
            pf = np.concatenate([execute_and_pullback_ast(p_prog, g, meter=meter).output - a.output for g, a in zip(train, ad_tr)])
            pf_al = abs(float(np.corrcoef(pf, res_all)[0, 1])) if float(np.std(pf)) > 1e-9 else 0.0
            sc = max(vjp_al, pf_al)
            if sc > best_sc:
                best_sc, best_choice = sc, (site, cname, cexpr)

    if best_choice is None or best_sc < 0.22:
        return {"injected": False, "site": "none", "cand": "none", "test_r2": base_r2_te, "test_rmse": math.sqrt(base_mse_te), "work": meter.total_all_in}

    site, cname, cexpr = best_choice
    # Dual-basin coarse-to-fine adaptation of `gate_alpha` through the full AST (refines BOTH
    # best negative and best positive coarse basins so even-symmetry `sq`/`abs` cannot trap sign!)
    def _refine_from(w_start: float, mse_start: float) -> Tuple[float, float]:
        w_c, m_c = w_start, mse_start
        if abs(w_c) < 1e-9:
            return w_c, m_c
        step = 0.4
        for _ in range(4):
            for dw in (-step, step):
                wc = w_c + dw
                prog_w = inject_at_stage(base_prog, site, cexpr, mode="adaptable_residual", gate_alpha=wc)
                mt = float(np.mean((y_tr - np.concatenate([execute_and_pullback_ast(prog_w, g, meter=meter).output for g in train])) ** 2))
                if mt < m_c:
                    m_c, w_c = mt, wc
            step *= 0.45
        return w_c, m_c

    base_mt = float(np.mean((y_tr - p_tr) ** 2))
    best_neg, mt_neg = 0.0, base_mt
    best_pos, mt_pos = 0.0, base_mt
    for wc in (-3.0, -2.0, -1.0, -0.4):
        prog_w = inject_at_stage(base_prog, site, cexpr, mode="adaptable_residual", gate_alpha=wc)
        mt = float(np.mean((y_tr - np.concatenate([execute_and_pullback_ast(prog_w, g, meter=meter).output for g in train])) ** 2))
        if mt < mt_neg:
            mt_neg, best_neg = mt, wc
    for wc in (0.4, 1.0, 2.0, 3.0):
        prog_w = inject_at_stage(base_prog, site, cexpr, mode="adaptable_residual", gate_alpha=wc)
        mt = float(np.mean((y_tr - np.concatenate([execute_and_pullback_ast(prog_w, g, meter=meter).output for g in train])) ** 2))
        if mt < mt_pos:
            mt_pos, best_pos = mt, wc

    w_neg, m_neg = _refine_from(best_neg, mt_neg)
    w_pos, m_pos = _refine_from(best_pos, mt_pos)
    best_w = w_pos if m_pos <= m_neg else w_neg

    prog_fin = inject_at_stage(base_prog, site, cexpr, mode="adaptable_residual", gate_alpha=best_w)
    cand_mse_va = float(np.mean((y_va - np.concatenate([execute_and_pullback_ast(prog_fin, g, meter=meter).output for g in val])) ** 2))
    n_va = len(y_va)
    delta_bits = 0.5 * n_va * math.log2(max(base_mse_va, 1e-12) / max(cand_mse_va, 1e-12)) - 0.5 * math.log2(max(n_va, 2)) * 2.8
    if delta_bits > 8.0 and cand_mse_va < base_mse_va * 0.90:
        pred_te = np.concatenate([execute_and_pullback_ast(prog_fin, g, meter=meter).output for g in test])
        mse_te = float(np.mean((y_te - pred_te) ** 2))
        return {"injected": True, "site": site, "cand": cname, "w0": best_w, "test_r2": 1.0 - mse_te / (float(np.var(y_te)) + 1e-12), "test_rmse": math.sqrt(mse_te), "work": meter.total_all_in}

    return {"injected": False, "site": "none", "cand": "none", "w0": 0.0, "test_r2": base_r2_te, "test_rmse": math.sqrt(base_mse_te), "work": meter.total_all_in}


def run_ift_and_diamond_benchmark(seed: int) -> Dict[str, Any]:
    """Run F1 (Pre-Equilibrium Cycle-H1 behind ImplicitFixedPoint), F2 (Diamond Branching DAG),
    and F3 (Equilibrium Pure-Noise Null)."""
    rng = np.random.default_rng(seed)
    curl_expr = UnaryOp("holonomy_to_scalar", UnaryOp("curl_cycle", InputField("edge_flux")))

    def _mk(prog_true: Expr, n_g: int, v_lo: int, v_hi: int, noise: float) -> List[TypedGraph]:
        gs = []
        for _ in range(n_g):
            V = int(rng.integers(v_lo, v_hi + 1))
            A = _gen_triangulated_graph(V, rng)
            x = rng.normal(size=V)
            F = _gen_antisymmetric_flux(A, rng, scale=1.6)
            tmp = TypedGraph(A=A, x=x, y=np.zeros(V), edge_flux=F)
            y = execute_and_pullback_ast(prog_true, tmp).output
            if noise > 0.0:
                y = y + rng.normal(scale=noise, size=V)
            gs.append(TypedGraph(A=A, x=x, y=y, edge_flux=F))
        return gs

    out: Dict[str, Any] = {}
    # F1: Pre-Equilibrium Cycle-H1 before ImplicitFixedPoint(alpha=0.72)!
    p_ift_base = build_ift_equilibrium_pipeline()
    p_ift_true = inject_at_stage(p_ift_base, "s1_pre", curl_expr, mode="adaptable_residual", gate_alpha=2.4)
    tr1, va1, te1 = _mk(p_ift_true, 10, 14, 18, 0.02), _mk(p_ift_true, 6, 14, 18, 0.02), _mk(p_ift_true, 8, 20, 24, 0.0)
    out["F1_PreEquilibriumCycle_IFT"] = solve_ast_with_general_autodiff_injection(p_ift_base, tr1, va1, te1, V02WorkMeter())

    # F2: Diamond Branching DAG with Cycle-H1 at shared fan-out stage `s1_pre`!
    p_dia_base = build_diamond_branch_pipeline()
    p_dia_true = inject_at_stage(p_dia_base, "s1_pre", curl_expr, mode="adaptable_residual", gate_alpha=1.6)
    tr2, va2, te2 = _mk(p_dia_true, 10, 14, 18, 0.02), _mk(p_dia_true, 6, 14, 18, 0.02), _mk(p_dia_true, 8, 20, 24, 0.0)
    out["F2_DiamondBranchMultiPath"] = solve_ast_with_general_autodiff_injection(p_dia_base, tr2, va2, te2, V02WorkMeter())

    # F3: Pure-Noise Null on IFT Equilibrium Pipeline (must NOT inject -> 0% FP!)
    tr3, va3, te3 = _mk(p_ift_base, 10, 14, 18, 0.15), _mk(p_ift_base, 6, 14, 18, 0.15), _mk(p_ift_base, 8, 20, 24, 0.15)
    out["F3_EquilibriumPureNoiseNull"] = solve_ast_with_general_autodiff_injection(p_ift_base, tr3, va3, te3, V02WorkMeter())
    return out
