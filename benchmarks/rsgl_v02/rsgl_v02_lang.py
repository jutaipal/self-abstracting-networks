"""
rsgl_v02_lang.py
RSGL v0.2 — Typed Graph-Program AST/IR, Static Type Checker, Oscillation-Checked Bounded Loops,
and First-Class Reversible Adaptable Interior Feature Injection (`ShadowInject`).

Directly upgrades RSGL v0.1 (flat string chains + fixed outer boundaries) by introducing:
  1. Explicit Graph Value Types (`GType`: NODE_SCALAR, EDGE_FLOW, CYCLE_HOLONOMY, NODE_MASK, REG_STATE_2)
  2. Addressable Interior Pipeline Stages (`LetStage`) emitting runtime `ExecTrace` for local structural witnesses
  3. First-Class `ShadowInject` AST node supporting BOTH destructive `hard_overwrite` (control) AND
     reversible zero-init `adaptable_residual` (with bit-exact rollback when gate_alpha == 0.0!)
  4. `BoundedIterate` with explicit fixed-point AND period-2 oscillation detection (no unverified convergence!)
  5. Strict static type-checker (`typecheck_expr`) and exact all-in field-work accounting (`V02WorkMeter`)

STRONG_MODEL_MARKER [M1_PRIMITIVE_INVENTION]:
  The typed operator table `OP_SIGNATURES` (including `grad_edge`, `curl_cycle`, `deg_scale`, and
  `two_reg_parity_step`) is still SUPPLIED as a typed execution substrate. Discovering genuinely new
  typed graph operators or state-machine transition rules from raw data without a supplied signature
  table remains an open frontier for a stronger model.

STRONG_MODEL_MARKER [M2_GENERAL_REWRITE_COMPILER]:
  `BoundedIterate` supports finite bounded loops with fixed-point/oscillation certificates, but does NOT
  yet implement a general higher-order graph-rewriting compiler with automatic confluence & termination
  proofs (e.g., Knuth-Bendix / Wolfram multiway normalization inside arbitrary nested scopes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class GType(str, Enum):
    NODE_SCALAR = "NodeScalar"
    EDGE_FLOW = "EdgeFlow"
    CYCLE_HOLONOMY = "CycleHolonomy"
    NODE_MASK = "NodeMask"
    REG_STATE_2 = "RegState2"


class TypeCheckError(TypeError):
    """Raised statically when a graph program violates RSGL v0.2 typing rules."""


@dataclass
class V02WorkMeter:
    """Exact all-in field-work accounting ledger for RSGL v0.2."""
    setup_work: int = 0
    base_work: int = 0
    witness_work: int = 0
    inject_work: int = 0
    adapt_work: int = 0
    search_work: int = 0
    query_work: int = 0
    neural_work: int = 0

    @property
    def solve_work(self) -> int:
        return (
            self.base_work
            + self.witness_work
            + self.inject_work
            + self.adapt_work
            + self.search_work
            + self.query_work
            + self.neural_work
        )

    @property
    def total_all_in(self) -> int:
        return self.setup_work + self.solve_work


@dataclass
class TypedGraph:
    """Typed graph instance carrying node scalar field, optional oriented edge flux, and target."""
    A: np.ndarray                          # (V, V) binary undirected adjacency
    x: np.ndarray                          # (V,) NodeScalar input
    y: np.ndarray                          # (V,) NodeScalar target
    edge_flux: Optional[np.ndarray] = None # (V, V) antisymmetric EdgeFlow (F_ij = -F_ji)
    aux_pocket_coords: Optional[np.ndarray] = None  # optional (V, 2) local spatial coordinates


# Static typed operator signature table: op_name -> (in_type, out_type, op_cost)
UNARY_OP_SIGNATURES: Dict[str, Tuple[GType, GType, int]] = {
    "id": (GType.NODE_SCALAR, GType.NODE_SCALAR, 1),
    "nbr_sum": (GType.NODE_SCALAR, GType.NODE_SCALAR, 1),
    "nbr_mean": (GType.NODE_SCALAR, GType.NODE_SCALAR, 1),
    "nbr_max": (GType.NODE_SCALAR, GType.NODE_SCALAR, 1),
    "nbr_diff": (GType.NODE_SCALAR, GType.NODE_SCALAR, 1),
    "sq": (GType.NODE_SCALAR, GType.NODE_SCALAR, 1),
    "abs_x": (GType.NODE_SCALAR, GType.NODE_SCALAR, 1),
    "tanh_x": (GType.NODE_SCALAR, GType.NODE_SCALAR, 1),
    "sin_x": (GType.NODE_SCALAR, GType.NODE_SCALAR, 1),
    "sin_mean": (GType.NODE_SCALAR, GType.NODE_SCALAR, 1),
    "deg_scale": (GType.NODE_SCALAR, GType.NODE_SCALAR, 1),
    "deg_inv": (GType.NODE_SCALAR, GType.NODE_SCALAR, 1),
    "grad_edge": (GType.NODE_SCALAR, GType.EDGE_FLOW, 2),
    "div_edge": (GType.EDGE_FLOW, GType.NODE_SCALAR, 2),
    "curl_cycle": (GType.EDGE_FLOW, GType.CYCLE_HOLONOMY, 3),
    "holonomy_to_scalar": (GType.CYCLE_HOLONOMY, GType.NODE_SCALAR, 1),
    "threshold_mask": (GType.NODE_SCALAR, GType.NODE_MASK, 1),
    "mask_to_scalar": (GType.NODE_MASK, GType.NODE_SCALAR, 1),
    "init_reg2": (GType.NODE_MASK, GType.REG_STATE_2, 1),
    "reg2_even": (GType.REG_STATE_2, GType.NODE_SCALAR, 1),
    "reg2_odd": (GType.REG_STATE_2, GType.NODE_SCALAR, 1),
}


# ---------------------------------------------------------------------------
# Typed Graph-Program AST Nodes
# ---------------------------------------------------------------------------

class Expr:
    """Base class for all RSGL v0.2 typed graph-program AST expressions."""


@dataclass(frozen=True)
class InputField(Expr):
    name: str = "x"  # "x" -> NODE_SCALAR, "edge_flux" -> EDGE_FLOW


@dataclass(frozen=True)
class VarRef(Expr):
    name: str


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str
    arg: Expr


@dataclass(frozen=True)
class BinaryOp(Expr):
    op: str  # "add", "sub", "mul"
    left: Expr
    right: Expr


@dataclass(frozen=True)
class LetStage(Expr):
    """Named interior pipeline stage exposing `site_id` in runtime `ExecTrace`."""
    site_id: str
    stage_expr: Expr
    body: Expr


@dataclass(frozen=True)
class ShadowInject(Expr):
    """First-class interior feature injection node inside the graph IR!
    - mode='adaptable_residual': h' = h + gate_alpha * (w0*z + w1*z^2 + w2*(h*z) + w3)
      Guarantees exact zero-regret rollback when gate_alpha == 0.0 (Lean Thm 38)!
    - mode='hard_overwrite': h' = z (destructive control; can erase orthogonal signal, Lean Thm 39!)
    """
    site_id: str
    base_expr: Expr
    inject_expr: Expr
    mode: str = "adaptable_residual"
    gate_alpha: float = 0.0
    adapt_weights: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    reversible: bool = True


@dataclass(frozen=True)
class BoundedIterate(Expr):
    """Bounded graph-state fixed-point loop with explicit convergence & period-2 oscillation check."""
    step_kind: str  # "monotone_reach", "two_reg_parity", "diffusion_smooth", "oscillating_flip"
    init_expr: Expr
    max_steps: int = 16


# ---------------------------------------------------------------------------
# Static Type Checker
# ---------------------------------------------------------------------------

def typecheck_expr(expr: Expr, env: Optional[Dict[str, GType]] = None) -> GType:
    """Statically verify RSGL v0.2 types before execution. Raises `TypeCheckError` on violation."""
    env = dict(env or {})
    if isinstance(expr, InputField):
        if expr.name == "x":
            return GType.NODE_SCALAR
        if expr.name == "edge_flux":
            return GType.EDGE_FLOW
        raise TypeCheckError(f"Unknown InputField: {expr.name}")

    if isinstance(expr, VarRef):
        if expr.name not in env:
            raise TypeCheckError(f"Unbound graph variable: {expr.name}")
        return env[expr.name]

    if isinstance(expr, UnaryOp):
        if expr.op not in UNARY_OP_SIGNATURES:
            raise TypeCheckError(f"Unknown unary op: {expr.op}")
        in_t, out_t, _ = UNARY_OP_SIGNATURES[expr.op]
        got_t = typecheck_expr(expr.arg, env)
        if got_t != in_t:
            raise TypeCheckError(f"Op '{expr.op}' expects {in_t.value}, got {got_t.value}")
        return out_t

    if isinstance(expr, BinaryOp):
        if expr.op not in ("add", "sub", "mul"):
            raise TypeCheckError(f"Unknown binary op: {expr.op}")
        lt = typecheck_expr(expr.left, env)
        rt = typecheck_expr(expr.right, env)
        if lt != rt or lt not in (GType.NODE_SCALAR, GType.EDGE_FLOW):
            raise TypeCheckError(f"BinaryOp '{expr.op}' requires matching NodeScalar/EdgeFlow, got {lt.value}, {rt.value}")
        return lt

    if isinstance(expr, LetStage):
        st_t = typecheck_expr(expr.stage_expr, env)
        env2 = dict(env)
        env2[expr.site_id] = st_t
        return typecheck_expr(expr.body, env2)

    if isinstance(expr, ShadowInject):
        if expr.mode not in ("adaptable_residual", "hard_overwrite"):
            raise TypeCheckError(f"Invalid ShadowInject mode: {expr.mode}")
        bt = typecheck_expr(expr.base_expr, env)
        it = typecheck_expr(expr.inject_expr, env)
        if bt != GType.NODE_SCALAR or it != GType.NODE_SCALAR:
            raise TypeCheckError(
                f"ShadowInject '{expr.site_id}' requires NodeScalar base & inject, got {bt.value} and {it.value}"
            )
        return GType.NODE_SCALAR

    if isinstance(expr, BoundedIterate):
        it = typecheck_expr(expr.init_expr, env)
        if expr.step_kind == "two_reg_parity":
            if it != GType.REG_STATE_2:
                raise TypeCheckError(f"two_reg_parity requires RegState2, got {it.value}")
            return GType.REG_STATE_2
        if expr.step_kind in ("monotone_reach", "diffusion_smooth", "oscillating_flip"):
            if it != GType.NODE_SCALAR:
                raise TypeCheckError(f"{expr.step_kind} requires NodeScalar, got {it.value}")
            return GType.NODE_SCALAR
        raise TypeCheckError(f"Unknown BoundedIterate step_kind: {expr.step_kind}")

    raise TypeCheckError(f"Unsupported AST node: {type(expr).__name__}")


# ---------------------------------------------------------------------------
# Runtime Evaluator with Interior Stage Trace & Loop Certification
# ---------------------------------------------------------------------------

@dataclass
class LoopCertificate:
    step_kind: str
    steps_taken: int
    converged: bool
    oscillated_period2: bool
    hit_cap: bool


@dataclass
class ExecResult:
    value: Any
    gtype: GType
    stage_traces: Dict[str, Any] = field(default_factory=dict)
    loop_certs: List[LoopCertificate] = field(default_factory=list)
    work_used: int = 0


def _apply_typed_unary(op: str, g: TypedGraph, val: Any) -> Tuple[Any, int]:
    A = g.A
    deg = np.maximum(np.sum(A, axis=1), 1.0)
    _, _, cost = UNARY_OP_SIGNATURES[op]

    if op == "id":
        return val.copy(), cost
    if op == "nbr_sum":
        return A @ val, cost
    if op == "nbr_mean":
        return (A @ val) / deg, cost
    if op == "nbr_max":
        M = np.where(A > 0.5, val[None, :], -1e9)
        mx = np.max(M, axis=1)
        has_nbr = np.sum(A, axis=1) > 0.5
        return np.where(has_nbr, np.maximum(val, mx), val), cost
    if op == "nbr_diff":
        return val - (A @ val) / deg, cost
    if op == "sq":
        return np.clip(val, -1e3, 1e3) ** 2, cost
    if op == "abs_x":
        return np.abs(val), cost
    if op == "tanh_x":
        return np.tanh(val), cost
    if op == "sin_x":
        return np.sin(val), cost
    if op == "sin_mean":
        return np.sin((A @ val) / deg), cost
    if op == "deg_scale":
        return val * deg, cost
    if op == "deg_inv":
        return val / deg, cost
    if op == "grad_edge":
        # Exact discrete gradient F_ij = A_ij * (v_j - v_i) (antisymmetric, identically curl-free!)
        return A * (val[None, :] - val[:, None]), cost
    if op == "div_edge":
        # Divergence (div F)_i = sum_j A_ij * F_ij / deg_i
        return np.sum(A * val, axis=1) / deg, cost
    if op == "curl_cycle":
        # Exact triangle cycle holonomy! For any exact gradient F = grad(v), F_ij + F_jk + F_ki == 0!
        # Vectorized: for each node i, sum over triangles (i, j, k) of (F_ij + F_jk + F_ki):
        #   sum_{j,k} A_ij A_jk A_ki (F_ij + F_jk + F_ki)
        #   = sum_j A_ij F_ij (A^2)_ij + sum_{j,k} A_ij A_ki (A_jk F_jk) + sum_k A_ki F_ki (A^2)_ki
        F = A * val
        tri = A @ A
        # Note: for antisymmetric F, sum_k A_ki F_ki (A^2)_ki = -sum_k A_ik F_ik (A^2)_ik, wait:
        # Careful with orientation! Triangle (i -> j -> k -> i) has circulation F_ij + F_jk + F_ki.
        # Since (i, j, k) and (i, k, j) have OPPOSITE signs if summed blindly over unordered pairs,
        # compute oriented circulation energy sqrt(mean_triangles (F_ij + F_jk + F_ki)^2) signed by
        # canonical vertex-index orientation (j < k) so exact gradients give 0.0 AND non-zero curl is nonzero!
        V = A.shape[0]
        hol = np.zeros(V, dtype=np.float64)
        for i in range(V):
            nbrs = np.flatnonzero(A[i] > 0.5)
            if len(nbrs) < 2:
                continue
            acc = 0.0
            cnt = 0
            for idx_a in range(len(nbrs)):
                j = int(nbrs[idx_a])
                for idx_b in range(idx_a + 1, len(nbrs)):
                    k = int(nbrs[idx_b])
                    if A[j, k] > 0.5:
                        acc += float(F[i, j] + F[j, k] + F[k, i])
                        cnt += 1
            if cnt > 0:
                hol[i] = acc / float(cnt)
        return hol, cost
    if op == "holonomy_to_scalar":
        return val.copy(), cost
    if op == "threshold_mask":
        return (val > 0.5).astype(np.float64), cost
    if op == "mask_to_scalar":
        return val.copy(), cost
    if op == "init_reg2":
        X = (val > 0.5).astype(np.float64)
        Y = np.zeros_like(X)
        return (X, Y), cost
    if op == "reg2_even":
        return val[0].copy(), cost
    if op == "reg2_odd":
        return val[1].copy(), cost
    raise ValueError(f"Unsupported unary op: {op}")


def execute_program(
    expr: Expr,
    graph: TypedGraph,
    meter: Optional[V02WorkMeter] = None,
    *,
    charge_bucket: str = "base_work",
) -> ExecResult:
    """Statically type-check and execute an RSGL v0.2 typed AST, capturing all interior stage traces
    and bounded-loop convergence/oscillation certificates."""
    out_type = typecheck_expr(expr)
    traces: Dict[str, Any] = {}
    certs: List[LoopCertificate] = []
    work_acc = [0]

    def _charge(n: int, bucket: str = charge_bucket) -> None:
        work_acc[0] += n
        if meter is not None:
            setattr(meter, bucket, getattr(meter, bucket) + n)

    def _eval(node: Expr, env: Dict[str, Any]) -> Any:
        if isinstance(node, InputField):
            if node.name == "x":
                return graph.x.copy()
            if node.name == "edge_flux":
                if graph.edge_flux is None:
                    return np.zeros_like(graph.A)
                return graph.edge_flux.copy()
            raise ValueError(f"Unknown InputField: {node.name}")

        if isinstance(node, VarRef):
            return env[node.name]

        if isinstance(node, UnaryOp):
            v = _eval(node.arg, env)
            res, cost = _apply_typed_unary(node.op, graph, v)
            _charge(cost)
            return res

        if isinstance(node, BinaryOp):
            lv = _eval(node.left, env)
            rv = _eval(node.right, env)
            _charge(1)
            if node.op == "add":
                return lv + rv
            if node.op == "sub":
                return lv - rv
            if node.op == "mul":
                return lv * rv
            raise ValueError(node.op)

        if isinstance(node, LetStage):
            sv = _eval(node.stage_expr, env)
            traces[node.site_id] = sv.copy() if isinstance(sv, np.ndarray) else sv
            env2 = dict(env)
            env2[node.site_id] = sv
            return _eval(node.body, env2)

        if isinstance(node, ShadowInject):
            bv = _eval(node.base_expr, env)
            if node.mode == "adaptable_residual" and abs(node.gate_alpha) < 1e-12:
                # Exact zero-cost / bit-exact rollback when gate_alpha == 0.0!
                traces[f"{node.site_id}_post_inject"] = bv.copy()
                return bv
            iv = _eval(node.inject_expr, env)
            _charge(2, "inject_work")
            if node.mode == "hard_overwrite":
                out = iv.copy()
            else:
                w0, w1, w2, w3 = node.adapt_weights
                adapted = w0 * iv + w1 * (np.clip(iv, -1e3, 1e3) ** 2) + w2 * (bv * iv) + w3
                out = bv + node.gate_alpha * adapted
            traces[f"{node.site_id}_post_inject"] = out.copy()
            return out

        if isinstance(node, BoundedIterate):
            cur = _eval(node.init_expr, env)
            A = graph.A
            deg = np.maximum(np.sum(A, axis=1), 1.0)
            prev_prev: Any = None
            converged = False
            oscillated = False
            steps = 0

            for s in range(1, node.max_steps + 1):
                steps = s
                if node.step_kind == "two_reg_parity":
                    X, Y = cur
                    nX = ((A @ X) > 0.5).astype(np.float64)
                    new_odd = np.where((nX > 0.5) & (X < 0.5) & (Y < 0.5), 1.0, 0.0)
                    Y2 = np.maximum(Y, new_odd)
                    nY = ((A @ Y2) > 0.5).astype(np.float64)
                    new_even = np.where((nY > 0.5) & (X < 0.5) & (Y2 < 0.5), 1.0, 0.0)
                    X2 = np.maximum(X, new_even)
                    nxt = (X2, Y2)
                    _charge(2)
                    diff1 = max(float(np.max(np.abs(X2 - X))), float(np.max(np.abs(Y2 - Y))))
                    diff2 = (
                        max(float(np.max(np.abs(X2 - prev_prev[0]))), float(np.max(np.abs(Y2 - prev_prev[1]))))
                        if prev_prev is not None
                        else 1e9
                    )
                elif node.step_kind == "monotone_reach":
                    M = np.where(A > 0.5, cur[None, :], -1e9)
                    nxt = np.maximum(cur, np.where(np.sum(A, axis=1) > 0.5, np.max(M, axis=1), cur))
                    _charge(1)
                    diff1 = float(np.max(np.abs(nxt - cur)))
                    diff2 = float(np.max(np.abs(nxt - prev_prev))) if prev_prev is not None else 1e9
                elif node.step_kind == "diffusion_smooth":
                    nxt = 0.5 * cur + 0.5 * ((A @ cur) / deg)
                    _charge(1)
                    diff1 = float(np.max(np.abs(nxt - cur)))
                    diff2 = float(np.max(np.abs(nxt - prev_prev))) if prev_prev is not None else 1e9
                elif node.step_kind == "oscillating_flip":
                    # Deliberate non-contractive step (period-2 oscillation test!)
                    nxt = -((A @ cur) / deg)
                    _charge(1)
                    diff1 = float(np.max(np.abs(nxt - cur)))
                    diff2 = float(np.max(np.abs(nxt - prev_prev))) if prev_prev is not None else 1e9
                else:
                    raise ValueError(node.step_kind)

                if diff1 < 1e-8:
                    cur = nxt
                    converged = True
                    break
                if prev_prev is not None and diff2 < 1e-6:
                    cur = nxt
                    oscillated = True
                    break
                prev_prev = cur
                cur = nxt

            certs.append(
                LoopCertificate(
                    step_kind=node.step_kind,
                    steps_taken=steps,
                    converged=converged,
                    oscillated_period2=oscillated,
                    hit_cap=(not converged and not oscillated),
                )
            )
            return cur

        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    val = _eval(expr, {})
    return ExecResult(value=val, gtype=out_type, stage_traces=traces, loop_certs=certs, work_used=work_acc[0])


def inject_at_stage(
    program: Expr,
    target_site_id: str,
    inject_expr: Expr,
    *,
    mode: str = "adaptable_residual",
    gate_alpha: float = 1.0,
    adapt_weights: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> Expr:
    """Reversibly rewrite an RSGL v0.2 AST by wrapping the named `LetStage(target_site_id, ...)`
    in a typed `ShadowInject` node without mutating the original AST!"""
    if isinstance(program, LetStage):
        new_stage = program.stage_expr
        if program.site_id == target_site_id:
            new_stage = ShadowInject(
                site_id=target_site_id,
                base_expr=program.stage_expr,
                inject_expr=inject_expr,
                mode=mode,
                gate_alpha=gate_alpha,
                adapt_weights=adapt_weights,
                reversible=(mode == "adaptable_residual"),
            )
        else:
            new_stage = inject_at_stage(
                program.stage_expr, target_site_id, inject_expr,
                mode=mode, gate_alpha=gate_alpha, adapt_weights=adapt_weights,
            )
        new_body = inject_at_stage(
            program.body, target_site_id, inject_expr,
            mode=mode, gate_alpha=gate_alpha, adapt_weights=adapt_weights,
        )
        return LetStage(program.site_id, new_stage, new_body)
    if isinstance(program, UnaryOp):
        return UnaryOp(
            program.op,
            inject_at_stage(program.arg, target_site_id, inject_expr, mode=mode, gate_alpha=gate_alpha, adapt_weights=adapt_weights),
        )
    if isinstance(program, BinaryOp):
        return BinaryOp(
            program.op,
            inject_at_stage(program.left, target_site_id, inject_expr, mode=mode, gate_alpha=gate_alpha, adapt_weights=adapt_weights),
            inject_at_stage(program.right, target_site_id, inject_expr, mode=mode, gate_alpha=gate_alpha, adapt_weights=adapt_weights),
        )
    return program
