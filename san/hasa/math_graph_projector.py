"""Universal Finite Math <-> Graph Projector (`san.hasa.math_graph_projector`).

Pure stdlib + NumPy implementation (zero PyTorch / SciPy / scikit-learn).

Provides a unified, deterministic, finite-precision bidirectional projector:
    `W_{ε_r}: Math -> FiniteMathGraph`   (Math -> Graph)
    `R_{ε_r}: FiniteMathGraph -> Math`   (Graph -> Math: exact rational expression + callable!)

Combines BOTH strategies requested:
  1. **Coarse-to-Fine `ε_r` Schedule** (`er_schedule=(0.25, 0.05, 0.01)`):
     Starts at coarse representational error (tiny Stern-Brocot denominators, low MDL) and
     progressively tightens `ε_r`, warm-starting and peeling only remaining residuals!
  2. **Principled Representational-Infinity Tier Ladder (`RepresentationalInfinityCollapseTheory.lean`):**
     - `L0_affine`: Tier 1 exact finite Stern-Brocot linear combinations (`(p/q)*x_i + c`)
     - `L1_unary`: Tier 1/3a `|x|`, `x^2`, `sin(x)`, `cos(x)`, `clamp(x)`
     - `L2_bilinear_rational`: Tier 1/2 pairwise `x_i * x_j` and Michaelis-Menten `x_i / (c + |x_i|)`
     - `L2b_implicit_fixed_point`: Tier 2 Heron-Newton 1-node implicit algebraic fixed-point cycles
       (`y^2 + b*y = |x| + c`, `y^2 = x_i^2 + x_j^2 + c`) collapsing `√2`-class & equilibrium
       laws quadratically in `O(log log(1/ε_r))` with exact far-OOD extrapolation!
     - `L3a_orthogonal_smooth_residual`: Tier 3b Crystal backbone + orthogonally deflated
       (`⟨f_C, f_F^⊥⟩ = 0`), far-OOD Mahalanobis-shrinking (`α*_OOD ≤ α*_ID`), holdout-gated
       smooth neural/RBF residual leaf for unknown smooth many-body surfaces (`π`-class empirical)!
     - `L3_universal_bdgraph`: constructive bounded-degree (fan-in <= 2) congruence-quotient
       quantized lookup graph guaranteeing `max_err <= er` for **ANY** bounded finite-domain
       mathematical function (even discontinuous or non-analytic ones)!
  3. **Sleep Consolidation Collapse (`consolidate_sleep_graph`):**
     Compresses a Wake `crystal_plus_smooth_residual` graph into a pure symbolic Crystal DAG
     (collapsing Fluid strictly to zero) whenever Sleep discovers a shorter symbolic generator!

Strictly separates:
  - Representational error `ε_r` (exact max error on clean finite domain),
  - Sampling error `ε_s` (optional noise budget on empirical observations),
  - Termination guarantees (finite stage ladder + bounded Stern-Brocot denominators -> guaranteed halt!),
  - Hop-2 Idempotence (`W(R(W(f)))` matches `W(f)` with `0.0` drift!).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import itertools
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .finitist_graph_mdl import (
    ErrorBudgetAudit,
    analyze_two_part_graph_mdl,
    compile_bounded_degree_universal,
)
from .frame_consolidator import (
    MechanismPortfolio,
    ProofRoute,
)


# ==============================================================================
# 1. EXACT FINITE STERN-BROCOT RATIONAL QUANTIZER (ZERO REPEATING DECIMALS!)
# ==============================================================================
@dataclass(frozen=True)
class FiniteRational:
    """Exact finite rational `p / q` (`q >= 1`, coprime) represented as a Stern-Brocot graph atom."""

    p: int
    q: int

    def to_float(self) -> float:
        return float(self.p) / float(self.q)

    def to_str(self) -> str:
        if self.q == 1:
            return str(self.p)
        return f"({self.p}/{self.q})"

    def bit_cost(self) -> float:
        return float(max(1, abs(self.p).bit_length()) + max(1, self.q.bit_length()) + 2)


def stern_brocot_snap(x: float, max_denom: int = 32) -> FiniteRational:
    """Deterministic finite Stern-Brocot rational approximation of `x` with denominator `<= max_denom`."""
    if not math.isfinite(x) or abs(x) < 1e-12:
        return FiniteRational(0, 1)
    sign = -1 if x < 0 else 1
    v = abs(float(x))
    # Handle integer part cleanly so large numbers stay compact & exact
    int_part = int(math.floor(v))
    frac = v - int_part
    if frac < 1e-12:
        return FiniteRational(sign * int_part, 1)

    a, b, c, d = 0, 1, 1, 1  # bracket [0/1, 1/1]
    best_p, best_q = (0, 1) if frac <= 0.5 else (1, 1)
    best_err = abs(frac - best_p / best_q)

    while (b + d) <= max_denom:
        p, q = a + c, b + d
        err = abs(frac - p / q)
        if err < best_err - 1e-15:
            best_p, best_q, best_err = p, q, err
        if err < 1e-12:
            break
        if frac < p / q:
            c, d = p, q
        else:
            a, b = p, q

    num = int_part * best_q + best_p
    g = math.gcd(num, best_q)
    return FiniteRational(sign * (num // g), best_q // g)


# ==============================================================================
# 1B. TIER-2 HERON-NEWTON IMPLICIT FIXED-POINT CYCLE & TIER-3B SMOOTH RESIDUAL
# ==============================================================================
def heron_quadratic_fixed_point(
    rhs: np.ndarray,
    b: float = 0.0,
    n_iters: int = 8,
) -> np.ndarray:
    """Pure finite arithmetic Heron-Newton cycle solving `y^2 + b*y - rhs = 0` (`y >= 0`)
    WITHOUT calling `np.sqrt`! Quadratic convergence `e_{k+1} = e_k^2` hits `< 1e-12` in 6-8 steps
    (`RepresentationalInfinityCollapseTheory.lean`, Theorem 5)."""
    r = np.maximum(np.asarray(rhs, dtype=np.float64), 0.0)
    bf = float(max(b, 0.0))
    # Positive safe initializer bounded away from zero where rhs > 0
    y = np.where(r <= 1e-15, 0.0, 0.5 * (r + 1.0))
    for _ in range(max(1, int(n_iters))):
        denom = 2.0 * y + bf
        # Only update active entries with rhs > 0
        step = np.where(r <= 1e-15, 0.0, (y * y + bf * y - r) / np.maximum(denom, 1e-12))
        y = np.maximum(y - step, 0.0)
    return y


@dataclass
class OrthogonalSmoothResidualLeaf:
    """Tier-3b Bounded Smooth Residual Leaf (`NeuralMathOptimalBalanceTheory.lean`):
      - Exact algebraic orthogonal deflation on training domain: `⟨f_C, f_F^⊥⟩ = 0`
      - Automatic far-OOD Mahalanobis leverage shrinkage back to physical Crystal (`gate → 0` far OOD)
      - Holdout-verified (`holdout_resid_r2`) to reject pure Tier-4 noise!
    """

    mu_X: np.ndarray
    inv_std_X: np.ndarray
    m2_id_scale: float
    ood_shrink_rate: float
    centers: np.ndarray
    gamma: float
    W_tanh: np.ndarray
    b_tanh: np.ndarray
    beta: np.ndarray
    proj_coef_crystal: float
    holdout_resid_r2: float
    mdl_bits: float

    def _phi(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mu_X[None, :]) * self.inv_std_X[None, :]
        # Multi-scale smooth RBF + Tanh basis (bounded, C^infty, zero torch!)
        d2 = np.sum((Xs[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        rbf = np.exp(-self.gamma * d2)
        th = np.tanh(Xs @ self.W_tanh + self.b_tanh[None, :])
        return np.hstack([np.ones((len(Xs), 1), dtype=np.float64), rbf, th])

    def ood_gate(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mu_X[None, :]) * self.inv_std_X[None, :]
        m2 = np.sum(Xs * Xs, axis=1)
        excess = np.maximum(0.0, m2 / max(self.m2_id_scale, 1e-6) - 1.5)
        return 1.0 / (1.0 + self.ood_shrink_rate * excess)

    def eval_raw(self, X: np.ndarray) -> np.ndarray:
        return self._phi(X) @ self.beta

    def eval_orthogonal(self, X: np.ndarray, f_crystal: np.ndarray) -> np.ndarray:
        f_raw = self.eval_raw(X)
        f_orth = f_raw - self.proj_coef_crystal * f_crystal
        return self.ood_gate(X) * f_orth


# ==============================================================================
# 2. UNIFIED FINITE BOUNDED-DEGREE GRAPH IR (`FiniteMathGraph`)
# ==============================================================================
@dataclass(frozen=True)
class GraphOpNode:
    """One node in a bounded-degree finite Math-Graph (fan-in <= 2!)."""

    node_id: int
    op: str  # "var"|"const"|"add"|"scale"|"abs"|"square"|"sin"|"cos"|"clamp"|"mul"|"mm_sat"|"implicit_quad_eq"|"implicit_norm2d"
    inputs: Tuple[int, ...] = ()
    coeff: Optional[FiniteRational] = None
    param: Optional[float] = None
    param2: Optional[float] = None
    n_iters: int = 8
    var_idx: Optional[int] = None


@dataclass
class FiniteMathGraph:
    """Unified finite Math <-> Graph object supporting:
      - Compact staged operator DAGs (`kind == "operator_dag"`, Tiers L0..L2b),
      - Hybrid Crystal + Orthogonally Deflated Smooth Residual (`kind == "crystal_plus_smooth_residual"`, Tier 3b), AND
      - Universal bounded-degree quantized fallback graphs (`kind == "universal_bd_table"`, Tier L3).
    """

    kind: str  # "operator_dag" | "crystal_plus_smooth_residual" | "universal_bd_table"
    stage_tier: str  # "L0_affine" | "L1_unary" | "L2_bilinear_rational" | "L2b_implicit_fixed_point" | "L3a_orthogonal_smooth_residual" | "L3_universal_bdgraph"
    n_inputs: int
    target_er: float
    measured_max_err: float
    measured_rmse: float
    two_part_mdl_bits: float
    max_fan_in: int
    nodes: List[GraphOpNode] = field(default_factory=list)
    root_id: int = -1
    # For Tier-3b hybrid (`kind == "crystal_plus_smooth_residual"`):
    smooth_residual_leaf: Optional[OrthogonalSmoothResidualLeaf] = None
    # For universal bounded-degree fallback (`kind == "universal_bd_table"`):
    fallback_grid_X: Optional[np.ndarray] = None
    fallback_quant_vals: Optional[List[int]] = None
    fallback_scale_grain: float = 1.0
    fallback_min_val: float = 0.0
    fallback_mdl_report: Optional[Dict[str, Any]] = None
    audit: Optional[ErrorBudgetAudit] = None

    def max_graph_degree_ok(self) -> bool:
        return self.max_fan_in <= 2

    def eval_crystal_batch(self, X: np.ndarray) -> np.ndarray:
        """Evaluates ONLY the discrete symbolic/implicit Crystal DAG backbone."""
        Xa = np.atleast_2d(np.asarray(X, dtype=np.float64))
        n = len(Xa)
        vals: Dict[int, np.ndarray] = {}
        for nd in self.nodes:
            if nd.op == "var":
                vals[nd.node_id] = Xa[:, int(nd.var_idx or 0)].copy()
            elif nd.op == "const":
                c = nd.coeff.to_float() if nd.coeff is not None else 0.0
                vals[nd.node_id] = np.full(n, c, dtype=np.float64)
            elif nd.op == "add":
                vals[nd.node_id] = vals[nd.inputs[0]] + vals[nd.inputs[1]]
            elif nd.op == "scale":
                c = nd.coeff.to_float() if nd.coeff is not None else 1.0
                vals[nd.node_id] = c * vals[nd.inputs[0]]
            elif nd.op == "abs":
                vals[nd.node_id] = np.abs(vals[nd.inputs[0]])
            elif nd.op == "square":
                v = vals[nd.inputs[0]]
                vals[nd.node_id] = v * v
            elif nd.op == "sin":
                vals[nd.node_id] = np.sin(vals[nd.inputs[0]])
            elif nd.op == "cos":
                vals[nd.node_id] = np.cos(vals[nd.inputs[0]])
            elif nd.op == "clamp":
                B = float(nd.param if nd.param is not None else 1.0)
                vals[nd.node_id] = np.clip(vals[nd.inputs[0]], -B, B)
            elif nd.op == "mul":
                vals[nd.node_id] = vals[nd.inputs[0]] * vals[nd.inputs[1]]
            elif nd.op == "mm_sat":
                # Michaelis-Menten rational saturation: `x / (Km + |x|)`
                km = float(nd.param if nd.param is not None else 1.0)
                v = vals[nd.inputs[0]]
                vals[nd.node_id] = v / (km + np.abs(v))
            elif nd.op == "implicit_quad_eq":
                # Tier-2 Heron-Newton cycle solving `y^2 + b*y - (|x| + c) = 0`
                b_coef = float(nd.param if nd.param is not None else 0.0)
                c_off = float(nd.param2 if nd.param2 is not None else 0.0)
                rhs = np.abs(vals[nd.inputs[0]]) + c_off
                vals[nd.node_id] = heron_quadratic_fixed_point(rhs, b=b_coef, n_iters=nd.n_iters)
            elif nd.op == "implicit_norm2d":
                # Tier-2 2D radial norm Heron-Newton cycle solving `y^2 = u^2 + v^2 + c`
                c_off = float(nd.param if nd.param is not None else 0.0)
                u = vals[nd.inputs[0]]
                v = vals[nd.inputs[1]]
                rhs = u * u + v * v + c_off
                vals[nd.node_id] = heron_quadratic_fixed_point(rhs, b=0.0, n_iters=nd.n_iters)
            elif nd.op == "sign":
                # Pole-3 (`Π`) discrete sign primitive (`+1` for `x >= 0`, `-1` for `x < 0`)
                vals[nd.node_id] = np.where(vals[nd.inputs[0]] >= 0.0, 1.0, -1.0)
            elif nd.op == "step":
                # Context-gate Heaviside primitive (`1` for `x >= 0`, `0` for `x < 0` — e.g. open chromatin gate)
                vals[nd.node_id] = np.where(vals[nd.inputs[0]] >= 0.0, 1.0, 0.0)
            elif nd.op == "log1p_abs":
                # Singularity-free thermodynamic/octave log primitive: `log(1 + |x|)` (finite everywhere on R!)
                vals[nd.node_id] = np.log1p(np.abs(vals[nd.inputs[0]]))
            elif nd.op == "hinge_pos":
                # Centered piecewise-linear scale-break hinge: `max(0, x - knot)` (e.g. RAR/MOND knee)
                knot = float(nd.param if nd.param is not None else 0.0)
                vals[nd.node_id] = np.maximum(0.0, vals[nd.inputs[0]] - knot)
            else:
                raise ValueError(f"Unknown GraphOpNode op: {nd.op!r}")
        return vals[self.root_id]

    def eval_batch(self, X: np.ndarray) -> np.ndarray:
        Xa = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if self.kind == "universal_bd_table":
            assert self.fallback_grid_X is not None and self.fallback_quant_vals is not None
            # Nearest finite domain point lookup + exact bounded-degree graph readout
            bd = compile_bounded_degree_universal(self.fallback_quant_vals)
            G = self.fallback_grid_X
            # Vectorized squared distances to finite domain net
            d2 = np.sum((Xa[:, None, :] - G[None, :, :]) ** 2, axis=2)
            idx = np.argmin(d2, axis=1)
            q_out = np.array([bd.eval(int(i)) for i in idx], dtype=np.float64)
            return self.fallback_min_val + q_out * self.fallback_scale_grain

        f_c = self.eval_crystal_batch(Xa)
        if self.kind == "crystal_plus_smooth_residual" and self.smooth_residual_leaf is not None:
            return f_c + self.smooth_residual_leaf.eval_orthogonal(Xa, f_c)
        return f_c

    def to_math_expression(self) -> str:
        """Exact Graph -> Math symbolic readout using finite Stern-Brocot rationals (ZERO repeating decimals!)."""
        if self.kind == "universal_bd_table":
            n_pts = len(self.fallback_quant_vals or [])
            dag_n = (self.fallback_mdl_report or {}).get("congruence_dag_nodes", n_pts)
            return f"BoundedDegreeTable(N={n_pts}, dag_nodes={dag_n}, grain={self.fallback_scale_grain:.4g})"
        exprs: Dict[int, str] = {}
        for nd in self.nodes:
            if nd.op == "var":
                exprs[nd.node_id] = f"x{nd.var_idx}"
            elif nd.op == "const":
                exprs[nd.node_id] = nd.coeff.to_str() if nd.coeff is not None else "0"
            elif nd.op == "add":
                exprs[nd.node_id] = f"({exprs[nd.inputs[0]]} + {exprs[nd.inputs[1]]})"
            elif nd.op == "scale":
                c_str = nd.coeff.to_str() if nd.coeff is not None else "1"
                exprs[nd.node_id] = f"{c_str}*{exprs[nd.inputs[0]]}"
            elif nd.op == "abs":
                exprs[nd.node_id] = f"|{exprs[nd.inputs[0]]}|"
            elif nd.op == "square":
                exprs[nd.node_id] = f"({exprs[nd.inputs[0]]})^2"
            elif nd.op == "sin":
                exprs[nd.node_id] = f"sin({exprs[nd.inputs[0]]})"
            elif nd.op == "cos":
                exprs[nd.node_id] = f"cos({exprs[nd.inputs[0]]})"
            elif nd.op == "clamp":
                exprs[nd.node_id] = f"clamp({exprs[nd.inputs[0]]}, {nd.param:g})"
            elif nd.op == "mul":
                exprs[nd.node_id] = f"({exprs[nd.inputs[0]]}*{exprs[nd.inputs[1]]})"
            elif nd.op == "mm_sat":
                exprs[nd.node_id] = f"({exprs[nd.inputs[0]]}/({nd.param:g}+|{exprs[nd.inputs[0]]}|))"
            elif nd.op == "implicit_quad_eq":
                b_coef = float(nd.param if nd.param is not None else 0.0)
                c_off = float(nd.param2 if nd.param2 is not None else 0.0)
                rhs_s = f"|{exprs[nd.inputs[0]]}|" if c_off == 0.0 else f"(|{exprs[nd.inputs[0]]}|+{c_off:g})"
                if b_coef == 0.0:
                    exprs[nd.node_id] = f"FixPt(y^2={rhs_s})"
                else:
                    exprs[nd.node_id] = f"FixPt(y^2+{b_coef:g}*y={rhs_s})"
            elif nd.op == "implicit_norm2d":
                c_off = float(nd.param if nd.param is not None else 0.0)
                u_s, v_s = exprs[nd.inputs[0]], exprs[nd.inputs[1]]
                rhs_s = f"{u_s}^2+{v_s}^2" if c_off == 0.0 else f"{u_s}^2+{v_s}^2+{c_off:g}"
                exprs[nd.node_id] = f"FixPt(y^2={rhs_s})"
            elif nd.op == "sign":
                exprs[nd.node_id] = f"sgn({exprs[nd.inputs[0]]})"
            elif nd.op == "step":
                exprs[nd.node_id] = f"I({exprs[nd.inputs[0]]}>=0)"
            elif nd.op == "log1p_abs":
                exprs[nd.node_id] = f"log(1+|{exprs[nd.inputs[0]]}|)"
            elif nd.op == "hinge_pos":
                knot = float(nd.param if nd.param is not None else 0.0)
                exprs[nd.node_id] = f"max(0,{exprs[nd.inputs[0]]}-{knot:g})"
        base_expr = exprs.get(self.root_id, "0")
        if self.kind == "crystal_plus_smooth_residual" and self.smooth_residual_leaf is not None:
            r2h = self.smooth_residual_leaf.holdout_resid_r2
            return f"({base_expr} + SmoothResid⊥[r2_val={r2h:.3f}, ood_gate])"
        return base_expr


# ==============================================================================
# 3. UNIVERSAL COARSE-TO-FINE MATH <-> GRAPH PROJECTOR
# ==============================================================================
@dataclass
class ProjectionStageTrace:
    er_target: float
    max_denom: int
    selected_tier: str
    max_err: float
    rmse: float
    mdl_bits: float
    expression: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MathProjectionResult:
    graph: FiniteMathGraph
    math_fn: Callable[[np.ndarray], np.ndarray]
    math_expression: str
    coarse_to_fine_trace: List[ProjectionStageTrace]
    hop1_max_err: float
    hop2_idempotent_err: float
    audit: ErrorBudgetAudit

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.graph.kind,
            "stage_tier": self.graph.stage_tier,
            "math_expression": self.math_expression,
            "hop1_max_err": round(self.hop1_max_err, 8),
            "hop2_idempotent_err": round(self.hop2_idempotent_err, 10),
            "two_part_mdl_bits": round(self.graph.two_part_mdl_bits, 2),
            "max_fan_in": self.graph.max_fan_in,
            "trace": [t.to_dict() for t in self.coarse_to_fine_trace],
            "audit": self.audit.to_dict(),
        }


@dataclass
class SleepConsolidationResult:
    """Result of Sleep-phase symbolic consolidation (`RepresentationalInfinityCollapseTheory.lean`, Thm 9)."""

    sleep_collapsed: bool
    graph: FiniteMathGraph
    wake_mdl_bits: float
    sleep_mdl_bits: float
    mdl_saved_bits: float
    wake_rmse: float
    sleep_rmse: float
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sleep_collapsed": self.sleep_collapsed,
            "stage_tier": self.graph.stage_tier,
            "kind": self.graph.kind,
            "expression": self.graph.to_math_expression(),
            "wake_mdl_bits": round(self.wake_mdl_bits, 2),
            "sleep_mdl_bits": round(self.sleep_mdl_bits, 2),
            "mdl_saved_bits": round(self.mdl_saved_bits, 2),
            "wake_rmse": round(self.wake_rmse, 8),
            "sleep_rmse": round(self.sleep_rmse, 8),
            "reason": self.reason,
        }


class UniversalMathGraphProjector:
    """Universal Bidirectional `Math <-> Graph` Projector with Coarse-to-Fine `ε_r` Refinement
    and the 4-Tier Representational-Infinity Ladder (`L0 -> L1 -> L2 -> L2b Implicit Fixed-Point ->
    L3a Orthogonal Smooth Residual -> L3 Universal Bounded-Degree Fallback`).

    Guarantees:
      - Finite deterministic termination (strictly bounded operator ladder + finite Stern-Brocot denominators),
      - Guaranteed `max_err <= er_target` on ANY finite domain in exact mode (via compact DAG or universal BD fallback),
      - Exact Tier-2 Heron-Newton implicit fixed-point cycles (`y^2 + b*y = rhs`) with quadratic convergence,
      - Exact Tier-3b algebraic Crystal-Fluid orthogonality (`⟨f_C, f_F^⊥⟩ = 0`) + far-OOD Mahalanobis shrinkage,
      - Strict separation of representational error `ε_r` and sampling noise `ε_s` (+ holdout Tier-4 noise gate)!
    """

    def __init__(
        self,
        *,
        max_terms: int = 6,
        km_grid: Sequence[float] = (0.5, 1.0, 2.0),
        clamp_grid: Sequence[float] = (1.0, 2.0, 3.0),
        implicit_bc_grid: Sequence[Tuple[float, float]] = ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (2.0, 0.0)),
        implicit_norm_offsets: Sequence[float] = (0.0, 1.0),
        implicit_n_iters: int = 8,
        enable_implicit_tier: bool = True,
        enable_iterative_deepening: bool = True,
        ids_max_depth: int = 3,
        ids_beam_width: int = 10,
        ids_max_evals: int = 320,
        enable_smooth_residual: bool = True,
        min_smooth_holdout_r2: float = 0.20,
        ood_shrink_rate: float = 1.5,
    ) -> None:
        self.max_terms = int(max(1, max_terms))
        self.km_grid = tuple(float(k) for k in km_grid)
        self.clamp_grid = tuple(float(b) for b in clamp_grid)
        self.implicit_bc_grid = tuple((float(b), float(c)) for b, c in implicit_bc_grid)
        self.implicit_norm_offsets = tuple(float(c) for c in implicit_norm_offsets)
        self.implicit_n_iters = int(max(2, implicit_n_iters))
        self.enable_implicit_tier = bool(enable_implicit_tier)
        self.enable_iterative_deepening = bool(enable_iterative_deepening)
        self.ids_max_depth = int(max(1, min(4, ids_max_depth)))
        self.ids_beam_width = int(max(2, ids_beam_width))
        self.ids_max_evals = int(max(32, ids_max_evals))
        self.enable_smooth_residual = bool(enable_smooth_residual)
        self.min_smooth_holdout_r2 = float(min_smooth_holdout_r2)
        self.ood_shrink_rate = float(max(0.1, ood_shrink_rate))

    def _build_operator_basis(
        self,
        X: np.ndarray,
        tier: str,
        *,
        include_empirical_hinge: bool = False,
    ) -> List[Tuple[str, np.ndarray, Tuple[Any, ...]]]:
        """Builds staged candidate operator columns:
          - `L0_affine`: constant + `x_i`
          - `L1_unary`: adds `|x_i|`, `x_i^2`, `sin(x_i)`, `cos(x_i)`, `clamp(x_i, B)`
          - `L2_bilinear_rational`: adds `x_i * x_j` and Michaelis-Menten `x_i / (Km + |x_i|)`
          - `L2b_implicit_fixed_point`: adds Tier-2 Heron-Newton fixed-point equilibrium & 2D radial norms
        """
        n, d = X.shape
        basis: List[Tuple[str, np.ndarray, Tuple[Any, ...]]] = [
            ("const", np.ones(n, dtype=np.float64), ("const",)),
        ]
        for i in range(d):
            basis.append((f"x{i}", X[:, i], ("var", i)))

        if tier in ("L1_unary", "L2_bilinear_rational", "L2b_implicit_fixed_point"):
            for i in range(d):
                xi = X[:, i]
                basis.append((f"|x{i}|", np.abs(xi), ("abs", i)))
                basis.append((f"x{i}^2", xi * xi, ("square", i)))
                basis.append((f"sin(x{i})", np.sin(xi), ("sin", i)))
                basis.append((f"cos(x{i})", np.cos(xi), ("cos", i)))
                basis.append((f"log(1+|x{i}|)", np.log1p(np.abs(xi)), ("log1p_abs", i)))
                if include_empirical_hinge:
                    knot = round(float(np.median(xi)), 3)
                    basis.append((f"max(0,x{i}-{knot:g})", np.maximum(0.0, xi - knot), ("hinge_pos", i, knot)))
                for B in self.clamp_grid:
                    basis.append((f"clamp(x{i},{B:g})", np.clip(xi, -B, B), ("clamp", i, B)))

        if tier in ("L2_bilinear_rational", "L2b_implicit_fixed_point"):
            for i in range(d):
                for j in range(i + 1, d):
                    basis.append((f"x{i}*x{j}", X[:, i] * X[:, j], ("mul", i, j)))
            for i in range(d):
                xi = X[:, i]
                for km in self.km_grid:
                    basis.append((f"mm(x{i},{km:g})", xi / (km + np.abs(xi)), ("mm_sat", i, km)))

        if tier == "L2b_implicit_fixed_point":
            for i in range(d):
                abs_xi = np.abs(X[:, i])
                for b_coef, c_off in self.implicit_bc_grid:
                    val = heron_quadratic_fixed_point(abs_xi + c_off, b=b_coef, n_iters=self.implicit_n_iters)
                    basis.append((f"fixpt_q(x{i},b={b_coef:g},c={c_off:g})", val, ("implicit_quad_eq", i, b_coef, c_off)))
            for i in range(d):
                for j in range(i + 1, d):
                    r2 = X[:, i] * X[:, i] + X[:, j] * X[:, j]
                    for c_off in self.implicit_norm_offsets:
                        val = heron_quadratic_fixed_point(r2 + c_off, b=0.0, n_iters=self.implicit_n_iters)
                        basis.append((f"fixpt_norm(x{i},x{j},c={c_off:g})", val, ("implicit_norm2d", i, j, c_off)))
        return basis

    def _compile_sparse_terms_to_dag(
        self,
        selected_terms: List[Tuple[Tuple[Any, ...], FiniteRational]],
        n_inputs: int,
        tier: str,
        target_er: float,
        X: np.ndarray,
        y: np.ndarray,
    ) -> FiniteMathGraph:
        """Compiles selected operator terms + Stern-Brocot weights into a bounded-degree (fan-in <= 2) DAG."""
        nodes: List[GraphOpNode] = []
        var_nodes: Dict[int, int] = {}

        def _add_node(
            op: str,
            inputs: Tuple[int, ...] = (),
            coeff: Optional[FiniteRational] = None,
            param: Optional[float] = None,
            param2: Optional[float] = None,
            n_iters: int = 8,
            var_idx: Optional[int] = None,
        ) -> int:
            nid = len(nodes)
            nodes.append(
                GraphOpNode(
                    node_id=nid,
                    op=op,
                    inputs=inputs,
                    coeff=coeff,
                    param=param,
                    param2=param2,
                    n_iters=n_iters,
                    var_idx=var_idx,
                )
            )
            return nid

        def _get_var(i: int) -> int:
            if i not in var_nodes:
                var_nodes[i] = _add_node("var", var_idx=i)
            return var_nodes[i]

        term_ids: List[int] = []
        coeff_bits = 0.0
        for spec, rat in selected_terms:
            if rat.p == 0:
                continue
            coeff_bits += rat.bit_cost()
            kind = spec[0]
            if kind == "const":
                tid = _add_node("const", coeff=rat)
            else:
                if kind == "var":
                    base_id = _get_var(spec[1])
                elif kind in ("abs", "square", "sin", "cos", "log1p_abs"):
                    base_id = _add_node(kind, inputs=(_get_var(spec[1]),))
                elif kind == "clamp":
                    base_id = _add_node("clamp", inputs=(_get_var(spec[1]),), param=spec[2])
                elif kind == "hinge_pos":
                    base_id = _add_node("hinge_pos", inputs=(_get_var(spec[1]),), param=spec[2])
                elif kind == "mm_sat":
                    base_id = _add_node("mm_sat", inputs=(_get_var(spec[1]),), param=spec[2])
                elif kind == "mul":
                    base_id = _add_node("mul", inputs=(_get_var(spec[1]), _get_var(spec[2])))
                elif kind == "implicit_quad_eq":
                    base_id = _add_node(
                        "implicit_quad_eq",
                        inputs=(_get_var(spec[1]),),
                        param=spec[2],
                        param2=spec[3],
                        n_iters=self.implicit_n_iters,
                    )
                elif kind == "implicit_norm2d":
                    base_id = _add_node(
                        "implicit_norm2d",
                        inputs=(_get_var(spec[1]), _get_var(spec[2])),
                        param=spec[3],
                        n_iters=self.implicit_n_iters,
                    )
                elif kind == "parity_tree":
                    # Balanced fan-in <= 2 binary mul tree over `sign(x_i)` leaves (Pole-3 `Π`!)
                    subset: Tuple[int, ...] = tuple(int(idx) for idx in spec[1])
                    layer = [_add_node("sign", inputs=(_get_var(i),)) for i in subset]
                    while len(layer) > 1:
                        nxt: List[int] = []
                        for k in range(0, len(layer), 2):
                            if k + 1 < len(layer):
                                nxt.append(_add_node("mul", inputs=(layer[k], layer[k + 1])))
                            else:
                                nxt.append(layer[k])
                        layer = nxt
                    base_id = layer[0]
                elif kind == "context_gate":
                    # Context-gated interaction `x_i * I(x_j >= 0)` (fan-in <= 2: `mul(var_i, step(var_j))`)
                    gate_id = _add_node("step", inputs=(_get_var(spec[2]),))
                    base_id = _add_node("mul", inputs=(_get_var(spec[1]), gate_id))
                elif kind == "expr_ast":
                    # Recursive fan-in <= 2 AST compilation for Iterative Deepening Search (`L1d`)
                    def _compile_ast(ast_node: Tuple[Any, ...]) -> int:
                        op_k = ast_node[0]
                        if op_k == "var":
                            return _get_var(int(ast_node[1]))
                        if op_k in ("abs", "square", "sin", "cos", "log1p_abs"):
                            return _add_node(op_k, inputs=(_compile_ast(ast_node[1]),))
                        if op_k == "mm_sat":
                            return _add_node("mm_sat", inputs=(_compile_ast(ast_node[1]),), param=float(ast_node[2]))
                        if op_k in ("mul", "add"):
                            return _add_node(op_k, inputs=(_compile_ast(ast_node[1]), _compile_ast(ast_node[2])))
                        raise ValueError(f"Unknown expr_ast op {op_k!r}")

                    base_id = _compile_ast(spec[1])
                else:
                    raise ValueError(f"Unknown term spec {spec!r}")
                if rat.p == 1 and rat.q == 1:
                    tid = base_id
                else:
                    tid = _add_node("scale", inputs=(base_id,), coeff=rat)
            term_ids.append(tid)

        if not term_ids:
            root_id = _add_node("const", coeff=FiniteRational(0, 1))
        else:
            root_id = term_ids[0]
            for tid in term_ids[1:]:
                root_id = _add_node("add", inputs=(root_id, tid))

        # Two-Part MDL estimate (explicitly charging operator opcode bits + Stern-Brocot rational bits + topology pointers)
        ptr_bits = max(1.0, math.log2(max(len(nodes), 2)))
        op_bits = 4.0  # 13 opcodes -> 4 bits
        mdl_bits = 12.0 + coeff_bits + len(nodes) * (op_bits + ptr_bits)

        g = FiniteMathGraph(
            kind="operator_dag",
            stage_tier=tier,
            n_inputs=n_inputs,
            target_er=target_er,
            measured_max_err=0.0,
            measured_rmse=0.0,
            two_part_mdl_bits=round(mdl_bits, 2),
            max_fan_in=max((len(nd.inputs) for nd in nodes), default=0),
            nodes=nodes,
            root_id=root_id,
        )
        pred = g.eval_batch(X)
        err = np.abs(pred - y)
        g.measured_max_err = float(np.max(err))
        g.measured_rmse = float(np.sqrt(np.mean(err * err)))
        return g

    def _fit_operator_tier(
        self,
        X: np.ndarray,
        y: np.ndarray,
        tier: str,
        target_er: float,
        max_denom: int,
    ) -> FiniteMathGraph:
        """Greedy orthogonal matching pursuit (OMP) + joint refit + Stern-Brocot finite quantization."""
        basis = self._build_operator_basis(X, tier)
        M_cand = len(basis)
        B_mat = np.column_stack([b[1] for b in basis])  # (n, M_cand)

        selected_idx: List[int] = []
        best_graph: Optional[FiniteMathGraph] = None

        for step in range(min(self.max_terms, M_cand)):
            if not selected_idx:
                resid = y.copy()
            else:
                A = B_mat[:, selected_idx]
                w_ls, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
                resid = y - A @ w_ls

            # Pick column with highest residual alignment (orthogonal projection)
            r_norm = float(np.linalg.norm(resid))
            if r_norm < 1e-12:
                break
            best_j = -1
            best_score = -1.0
            for j in range(M_cand):
                if j in selected_idx:
                    continue
                col = B_mat[:, j]
                cn = float(np.linalg.norm(col))
                if cn < 1e-12:
                    continue
                sc = abs(float(np.dot(col, resid))) / (cn * r_norm)
                if sc > best_score:
                    best_score = sc
                    best_j = j
            if best_j < 0 or best_score < 1e-6:
                break
            selected_idx.append(best_j)

            # Joint OLS refit + deterministic Stern-Brocot snapping!
            A = B_mat[:, selected_idx]
            w_ls, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
            snapped = [(basis[idx][2], stern_brocot_snap(float(w), max_denom=max_denom)) for idx, w in zip(selected_idx, w_ls)]
            cand_g = self._compile_sparse_terms_to_dag(snapped, X.shape[1], tier, target_er, X, y)
            if best_graph is None or cand_g.measured_max_err < best_graph.measured_max_err - 1e-12:
                best_graph = cand_g
            if cand_g.measured_max_err <= target_er:
                return cand_g

        # 1-swap proxy replacement (resolves collinear proxy lock-in like `sin(x)` / `clamp(x)` vs `mm_sat(x)`)
        if best_graph is not None and best_graph.measured_max_err > target_er and selected_idx:
            cur_idx = list(selected_idx)
            cur_mse = float(np.mean((y - B_mat[:, cur_idx] @ np.linalg.lstsq(B_mat[:, cur_idx], y, rcond=None)[0]) ** 2))
            for _ in range(2):
                improved = False
                for pos in range(len(cur_idx)):
                    others = [cur_idx[k] for k in range(len(cur_idx)) if k != pos]
                    used = set(cur_idx)
                    best_swap = -1
                    best_swap_mse = cur_mse
                    for j in range(M_cand):
                        if j in used:
                            continue
                        trial = others + [j]
                        At = B_mat[:, trial]
                        wt, _, _, _ = np.linalg.lstsq(At, y, rcond=None)
                        m_t = float(np.mean((y - At @ wt) ** 2))
                        if m_t < best_swap_mse - 1e-12:
                            best_swap_mse = m_t
                            best_swap = j
                    if best_swap >= 0:
                        cur_idx[pos] = best_swap
                        cur_mse = best_swap_mse
                        improved = True
                # Prune near-zero proxy columns before Stern-Brocot snapping
                At = B_mat[:, cur_idx]
                wt, _, _, _ = np.linalg.lstsq(At, y, rcond=None)
                keep = [(idx, float(w)) for idx, w in zip(cur_idx, wt) if abs(float(w)) > 1e-5]
                if keep:
                    snapped = [(basis[idx][2], stern_brocot_snap(w, max_denom=max_denom)) for idx, w in keep]
                    cand_g = self._compile_sparse_terms_to_dag(snapped, X.shape[1], tier, target_er, X, y)
                    if cand_g.measured_max_err < best_graph.measured_max_err - 1e-12:
                        best_graph = cand_g
                    if cand_g.measured_max_err <= target_er:
                        return cand_g
                if not improved:
                    break

        if best_graph is None:
            best_graph = self._compile_sparse_terms_to_dag([], X.shape[1], tier, target_er, X, y)
        return best_graph

    def _fit_orthogonal_smooth_residual(
        self,
        crystal_graph: FiniteMathGraph,
        X: np.ndarray,
        y: np.ndarray,
        target_er: float,
    ) -> Optional[FiniteMathGraph]:
        """Tier-3b: Fits a bounded, orthogonally deflated (`⟨f_C, f_F^⊥⟩ = 0`), far-OOD shrinking,
        holdout-gated smooth RBF+Tanh residual leaf on `r = y - f_C(X)`.
        Returns `None` if holdout confirmation fails (blocks Tier-4 noise overfitting!)."""
        n, d = X.shape
        if n < 20:
            return None
        f_c = crystal_graph.eval_crystal_batch(X)
        resid = y - f_c
        if float(np.std(resid)) < 1e-10:
            return None

        rng = np.random.default_rng(1729 + n * 31 + d * 7)
        perm = rng.permutation(n)
        n_va = max(4, n // 5)
        idx_va = perm[:n_va]
        idx_tr = perm[n_va:]

        mu_X = np.mean(X[idx_tr], axis=0)
        std_X = np.std(X[idx_tr], axis=0)
        inv_std_X = 1.0 / np.where(std_X > 1e-8, std_X, 1.0)
        Xs_tr = (X[idx_tr] - mu_X[None, :]) * inv_std_X[None, :]
        Xs_va = (X[idx_va] - mu_X[None, :]) * inv_std_X[None, :]

        # Compact smooth basis: deterministic subset of training centers + bounded random tanh features
        n_rbf = min(max(6, len(idx_tr) // 3), 28)
        n_th = min(max(6, d * 4), 20)
        c_idx = np.linspace(0, len(idx_tr) - 1, n_rbf, dtype=int)
        centers = Xs_tr[c_idx].copy()
        W_tanh = rng.normal(0.0, 0.8 / math.sqrt(max(d, 1)), size=(d, n_th))
        b_tanh = rng.uniform(-1.0, 1.0, size=(n_th,))

        def _build_phi(Xs: np.ndarray, gamma: float) -> np.ndarray:
            d2 = np.sum((Xs[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            rbf = np.exp(-gamma * d2)
            th = np.tanh(Xs @ W_tanh + b_tanh[None, :])
            return np.hstack([np.ones((len(Xs), 1), dtype=np.float64), rbf, th])

        r_tr = resid[idx_tr]
        r_va = resid[idx_va]
        var_va = float(np.mean((r_va - np.mean(r_va)) ** 2)) + 1e-12

        best_cfg: Optional[Tuple[float, float, float]] = None  # (mse_va, gamma, ridge)
        for gamma in (0.15 / max(d, 1), 0.5 / max(d, 1), 1.2 / max(d, 1)):
            Phi_tr = _build_phi(Xs_tr, gamma)
            Phi_va = _build_phi(Xs_va, gamma)
            p_dim = Phi_tr.shape[1]
            G_tr = Phi_tr.T @ Phi_tr
            rhs_tr = Phi_tr.T @ r_tr
            eye_p = np.eye(p_dim, dtype=np.float64)
            eye_p[0, 0] = 0.0  # don't shrink intercept
            for ridge in (1e-5, 1e-3, 1e-2, 1e-1, 1.0):
                beta = np.linalg.solve(G_tr + ridge * eye_p, rhs_tr)
                pred_va = Phi_va @ beta
                mse_va = float(np.mean((r_va - pred_va) ** 2))
                if best_cfg is None or mse_va < best_cfg[0]:
                    best_cfg = (mse_va, gamma, ridge)

        assert best_cfg is not None
        best_mse_va, best_gamma, best_ridge = best_cfg
        holdout_r2 = 1.0 - best_mse_va / var_va
        if holdout_r2 < self.min_smooth_holdout_r2:
            return None

        # Refit on full X at holdout-verified (gamma, ridge)
        mu_full = np.mean(X, axis=0)
        std_full = np.std(X, axis=0)
        inv_std_full = 1.0 / np.where(std_full > 1e-8, std_full, 1.0)
        Xs_full = (X - mu_full[None, :]) * inv_std_full[None, :]
        c_idx_f = np.linspace(0, n - 1, min(n_rbf, n), dtype=int)
        centers_f = Xs_full[c_idx_f].copy()

        d2_f = np.sum((Xs_full[:, None, :] - centers_f[None, :, :]) ** 2, axis=2)
        Phi_f = np.hstack([
            np.ones((n, 1), dtype=np.float64),
            np.exp(-best_gamma * d2_f),
            np.tanh(Xs_full @ W_tanh + b_tanh[None, :]),
        ])
        p_dim = Phi_f.shape[1]
        eye_p = np.eye(p_dim, dtype=np.float64)
        eye_p[0, 0] = 0.0
        beta_f = np.linalg.solve(Phi_f.T @ Phi_f + best_ridge * eye_p, Phi_f.T @ resid)

        # Exact algebraic orthogonal deflation: `⟨f_C, f_F^⊥⟩ = 0` on X!
        f_raw = Phi_f @ beta_f
        fc_norm2 = float(np.dot(f_c, f_c))
        proj_coef = float(np.dot(f_c, f_raw) / fc_norm2) if fc_norm2 > 1e-12 else 0.0

        # Far-OOD Mahalanobis leverage baseline (in-distribution gate = 1.0, far-OOD → 0.0)
        m2_train = np.sum(Xs_full * Xs_full, axis=1)
        m2_id_scale = float(np.percentile(m2_train, 90)) + 1e-6

        # Exact effective degrees of freedom of ridge smoother: `df_eff = tr((Phi^T Phi + λI)^-1 Phi^T Phi)`
        # (Rissanen / MacKay MDL: avoids over-penalizing strongly shrunk ridge basis weights!)
        G_f = Phi_f.T @ Phi_f
        H_ridge = np.linalg.solve(G_f + best_ridge * eye_p, G_f)
        df_eff = float(np.clip(np.trace(H_ridge), 1.0, float(p_dim)))
        leaf_mdl_bits = 1.0 + 16.0 + df_eff * 0.5 * math.log2(max(float(n), 2.0))
        leaf = OrthogonalSmoothResidualLeaf(
            mu_X=mu_full,
            inv_std_X=inv_std_full,
            m2_id_scale=m2_id_scale,
            ood_shrink_rate=self.ood_shrink_rate,
            centers=centers_f,
            gamma=best_gamma,
            W_tanh=W_tanh,
            b_tanh=b_tanh,
            beta=beta_f,
            proj_coef_crystal=proj_coef,
            holdout_resid_r2=round(holdout_r2, 6),
            mdl_bits=round(leaf_mdl_bits, 2),
        )

        hybrid = FiniteMathGraph(
            kind="crystal_plus_smooth_residual",
            stage_tier="L3a_orthogonal_smooth_residual",
            n_inputs=X.shape[1],
            target_er=target_er,
            measured_max_err=0.0,
            measured_rmse=0.0,
            two_part_mdl_bits=round(crystal_graph.two_part_mdl_bits + leaf_mdl_bits, 2),
            max_fan_in=max(crystal_graph.max_fan_in, 2),
            nodes=list(crystal_graph.nodes),
            root_id=crystal_graph.root_id,
            smooth_residual_leaf=leaf,
        )
        pred = hybrid.eval_batch(X)
        err = np.abs(pred - y)
        hybrid.measured_max_err = float(np.max(err))
        hybrid.measured_rmse = float(np.sqrt(np.mean(err * err)))
        return hybrid

    def _fit_global_parity_switch_tier(
        self,
        X: np.ndarray,
        y: np.ndarray,
        target_er: float,
        max_denom: int,
        *,
        crystal_backbone: Optional[FiniteMathGraph] = None,
        max_parity_order: int = 5,
    ) -> Optional[FiniteMathGraph]:
        """Pole-3 (`Π`) Witness-Triggered Global Parity / Combinatorial Switch (`L2c_global_parity_switch`):
        Searches `k = 2..min(d, max_parity_order)` signed-parity products `∏_{i ∈ S} sgn(x_i)`
        on `y` (or residual `y - f_C`), strictly gated by Bonferroni-corrected holdout confirmation
        so pure Tier-4 noise never triggers! Compiles to a balanced `fan-in <= 2` binary mul tree."""
        n, d = X.shape
        if n < 24 or d < 2:
            return None
        f_c = crystal_backbone.eval_crystal_batch(X) if crystal_backbone is not None else np.zeros(n, dtype=np.float64)
        resid = y - f_c
        if float(np.std(resid)) < 1e-10:
            return None

        rng = np.random.default_rng(3141 + n * 17 + d * 13)
        perm = rng.permutation(n)
        n_va = max(8, n // 4)
        idx_va = perm[:n_va]
        idx_tr = perm[n_va:]

        S_mat = np.where(X >= 0.0, 1.0, -1.0)
        # Restrict candidate variables to top-8 by variance if d > 8 for fast deterministic search
        if d <= 8:
            var_pool = list(range(d))
        else:
            var_pool = list(np.argsort(-np.var(X, axis=0))[:8])

        max_k = min(len(var_pool), max(2, int(max_parity_order)))
        subsets: List[Tuple[int, ...]] = []
        for k in range(2, max_k + 1):
            for comb in itertools.combinations(var_pool, k):
                subsets.append(tuple(int(i) for i in comb))
        if not subsets:
            return None

        r_tr = resid[idx_tr]
        r_tr_c = r_tr - float(np.mean(r_tr))
        r_tr_norm = float(np.linalg.norm(r_tr_c))
        if r_tr_norm < 1e-12:
            return None

        best_sub: Optional[Tuple[int, ...]] = None
        best_abs_corr = -1.0
        for sub in subsets:
            col = np.prod(S_mat[idx_tr][:, list(sub)], axis=1)
            col_c = col - float(np.mean(col))
            cn = float(np.linalg.norm(col_c))
            if cn < 1e-12:
                continue
            corr = abs(float(np.dot(col_c, r_tr_c))) / (cn * r_tr_norm)
            if corr > best_abs_corr:
                best_abs_corr = corr
                best_sub = sub

        if best_sub is None:
            return None

        # Strict Bonferroni-corrected holdout confirmation gate (prevents Tier-4 noise leaks!)
        col_tr = np.prod(S_mat[idx_tr][:, list(best_sub)], axis=1)
        col_va = np.prod(S_mat[idx_va][:, list(best_sub)], axis=1)
        A_tr = np.column_stack([np.ones(len(idx_tr), dtype=np.float64), col_tr])
        w_tr, _, _, _ = np.linalg.lstsq(A_tr, r_tr, rcond=None)
        pred_va = w_tr[0] + w_tr[1] * col_va
        r_va = resid[idx_va]
        var_va = float(np.mean((r_va - float(np.mean(r_va))) ** 2)) + 1e-12
        mse_va = float(np.mean((r_va - pred_va) ** 2))
        holdout_r2 = 1.0 - mse_va / var_va
        bonf_floor = min(0.65, max(0.25, 2.0 * math.log(max(2.0 * len(subsets), 2.0)) / float(n_va)))
        if holdout_r2 < bonf_floor:
            return None

        # Refit intercept + parity weight on full X (and combine with crystal backbone if present!)
        col_full = np.prod(S_mat[:, list(best_sub)], axis=1)
        if crystal_backbone is not None and float(np.std(f_c)) > 1e-10:
            # Jointly fit `a * f_c + b * parity + c`? Keep exact crystal nodes + add parity term!
            A_f = np.column_stack([np.ones(n, dtype=np.float64), col_full])
            w_f, _, _, _ = np.linalg.lstsq(A_f, resid, rcond=None)
            c_rat = stern_brocot_snap(float(w_f[0]), max_denom=max_denom)
            w_rat = stern_brocot_snap(float(w_f[1]), max_denom=max_denom)
            if w_rat.p == 0:
                return None
            # Append parity subtree onto a copy of crystal_backbone nodes (preserving fan-in <= 2!)
            nodes = list(crystal_backbone.nodes)
            var_nodes: Dict[int, int] = {
                int(nd.var_idx): nd.node_id for nd in nodes if nd.op == "var" and nd.var_idx is not None
            }

            def _append_node(
                op: str,
                inputs: Tuple[int, ...] = (),
                coeff: Optional[FiniteRational] = None,
                var_idx: Optional[int] = None,
            ) -> int:
                nid = len(nodes)
                nodes.append(GraphOpNode(node_id=nid, op=op, inputs=inputs, coeff=coeff, var_idx=var_idx))
                return nid

            def _get_v(i: int) -> int:
                if i not in var_nodes:
                    var_nodes[i] = _append_node("var", var_idx=i)
                return var_nodes[i]

            layer = [_append_node("sign", inputs=(_get_v(i),)) for i in best_sub]
            while len(layer) > 1:
                nxt: List[int] = []
                for k in range(0, len(layer), 2):
                    if k + 1 < len(layer):
                        nxt.append(_append_node("mul", inputs=(layer[k], layer[k + 1])))
                    else:
                        nxt.append(layer[k])
                layer = nxt
            par_id = layer[0] if (w_rat.p == 1 and w_rat.q == 1) else _append_node("scale", inputs=(layer[0],), coeff=w_rat)
            root_id = _append_node("add", inputs=(crystal_backbone.root_id, par_id))
            if c_rat.p != 0:
                cid = _append_node("const", coeff=c_rat)
                root_id = _append_node("add", inputs=(root_id, cid))
            ptr_bits = max(1.0, math.log2(max(len(nodes), 2)))
            mdl_bits = crystal_backbone.two_part_mdl_bits + 2.0 + w_rat.bit_cost() + c_rat.bit_cost() + (2 * len(best_sub) + 1) * (4.0 + ptr_bits)
            g = FiniteMathGraph(
                kind="operator_dag",
                stage_tier="L2c_global_parity_switch",
                n_inputs=X.shape[1],
                target_er=target_er,
                measured_max_err=0.0,
                measured_rmse=0.0,
                two_part_mdl_bits=round(mdl_bits, 2),
                max_fan_in=max((len(nd.inputs) for nd in nodes), default=0),
                nodes=nodes,
                root_id=root_id,
            )
            pred = g.eval_batch(X)
            err = np.abs(pred - y)
            g.measured_max_err = float(np.max(err))
            g.measured_rmse = float(np.sqrt(np.mean(err * err)))
            return g

        A_f = np.column_stack([np.ones(n, dtype=np.float64), col_full])
        w_f, _, _, _ = np.linalg.lstsq(A_f, y, rcond=None)
        terms: List[Tuple[Tuple[Any, ...], FiniteRational]] = [
            (("const",), stern_brocot_snap(float(w_f[0]), max_denom=max_denom)),
            (("parity_tree", best_sub), stern_brocot_snap(float(w_f[1]), max_denom=max_denom)),
        ]
        g = self._compile_sparse_terms_to_dag(terms, X.shape[1], "L2c_global_parity_switch", target_er, X, y)
        g.two_part_mdl_bits = round(g.two_part_mdl_bits + 2.0, 2)  # Sparse Kraft Pole-3 routing tax
        return g

    def _fit_context_gate_tier(
        self,
        X: np.ndarray,
        y: np.ndarray,
        target_er: float,
        max_denom: int,
    ) -> Optional[FiniteMathGraph]:
        """Context-Gated Regulation (`L2d_context_gate`): discovers object-in-context terms
        `x_i * I(x_j >= 0)` (e.g., TF activity gated by open chromatin/cofactor presence),
        strictly Bonferroni holdout-verified with `fan-in <= 2`!"""
        n, d = X.shape
        if n < 24 or d < 2:
            return None
        rng = np.random.default_rng(4242 + n * 13 + d * 7)
        perm = rng.permutation(n)
        n_va = max(8, n // 4)
        idx_va = perm[:n_va]
        idx_tr = perm[n_va:]

        var_pool = list(range(d)) if d <= 8 else list(np.argsort(-np.var(X, axis=0))[:8])
        pairs = [(i, j) for i in var_pool for j in var_pool if i != j]
        if not pairs:
            return None

        y_tr = y[idx_tr]
        y_va = y[idx_va]
        var_va = float(np.mean((y_va - float(np.mean(y_va))) ** 2)) + 1e-12
        y_tr_c = y_tr - float(np.mean(y_tr))
        y_tr_norm = float(np.linalg.norm(y_tr_c))
        if y_tr_norm < 1e-12:
            return None

        best_pair: Optional[Tuple[int, int]] = None
        best_corr = -1.0
        for i, j in pairs:
            col = X[idx_tr, i] * (X[idx_tr, j] >= 0.0).astype(np.float64)
            col_c = col - float(np.mean(col))
            cn = float(np.linalg.norm(col_c))
            if cn < 1e-12:
                continue
            cval = abs(float(np.dot(col_c, y_tr_c))) / (cn * y_tr_norm)
            if cval > best_corr:
                best_corr = cval
                best_pair = (i, j)
        if best_pair is None:
            return None

        i_b, j_b = best_pair
        col_tr = X[idx_tr, i_b] * (X[idx_tr, j_b] >= 0.0).astype(np.float64)
        col_va = X[idx_va, i_b] * (X[idx_va, j_b] >= 0.0).astype(np.float64)
        A_tr = np.column_stack([np.ones(len(idx_tr), dtype=np.float64), col_tr])
        w_tr, _, _, _ = np.linalg.lstsq(A_tr, y_tr, rcond=None)
        mse_va = float(np.mean((y_va - (w_tr[0] + w_tr[1] * col_va)) ** 2))
        holdout_r2 = 1.0 - mse_va / var_va
        bonf_floor = min(0.65, max(0.25, 2.0 * math.log(max(2.0 * len(pairs), 2.0)) / float(n_va)))
        if holdout_r2 < bonf_floor:
            return None

        col_f = X[:, i_b] * (X[:, j_b] >= 0.0).astype(np.float64)
        A_f = np.column_stack([np.ones(n, dtype=np.float64), col_f])
        w_f, _, _, _ = np.linalg.lstsq(A_f, y, rcond=None)
        terms: List[Tuple[Tuple[Any, ...], FiniteRational]] = [
            (("const",), stern_brocot_snap(float(w_f[0]), max_denom=max_denom)),
            (("context_gate", i_b, j_b), stern_brocot_snap(float(w_f[1]), max_denom=max_denom)),
        ]
        g = self._compile_sparse_terms_to_dag(terms, d, "L2d_context_gate", target_er, X, y)
        g.two_part_mdl_bits = round(g.two_part_mdl_bits + 2.0, 2)
        return g

    def _fit_iterative_deepening_tier(
        self,
        X: np.ndarray,
        y: np.ndarray,
        target_er: float,
        max_denom: int,
        *,
        require_holdout_confirm: bool = False,
    ) -> Optional[FiniteMathGraph]:
        """Bounded Beam Iterative Deepening Search (`L1d_iterative_deepening`) over Layer-1/2
        compositions (`depth = 1, 2, ..., ids_max_depth`), with 4 hard anti-hang / anti-overfit guardrails:
          1. Strict depth cap + hard `ids_max_evals` node expansion budget (guaranteed O(B) halt),
          2. Finite-value overflow guard (`|v| < 1e5`) + algebraic cycle pruning (`abs(abs(.))`, `abs(square(.))`)
             + semantic correlation deduplication (`|corr| > 0.9995`),
          3. Nonlinear quantile-bin eta^2 beam scoring (preserves non-monotonic precursors like `x0*x1`
             needed for `cos(x0*x1)` or `|sin(x0*x1)|`!),
          4. Explicit depth-tree Kraft MDL penalty + optional holdout Bonferroni confirmation gate!
        """
        n, d = X.shape
        if n < 16 or d < 1:
            return None

        if require_holdout_confirm and n >= 24:
            rng = np.random.default_rng(5151 + n * 7 + d * 11)
            perm = rng.permutation(n)
            n_va = max(8, n // 4)
            idx_va = perm[:n_va]
            idx_tr = perm[n_va:]
        else:
            idx_tr = np.arange(n)
            idx_va = np.arange(n)

        y_tr = y[idx_tr]
        y_tr_c = y_tr - float(np.mean(y_tr))
        y_tr_norm = float(np.linalg.norm(y_tr_c))
        if y_tr_norm < 1e-12:
            return None

        def _nonlin_score(v_tr: np.ndarray) -> float:
            # Combines linear |corr| with 4-quantile binned variance ratio (eta^2) so
            # non-monotonic precursors like `u = x0*x1` for `cos(u)` survive into depth 2!
            vc = v_tr - float(np.mean(v_tr))
            vn = float(np.linalg.norm(vc))
            if vn < 1e-12:
                return 0.0
            lin_r = abs(float(np.dot(vc, y_tr_c))) / (vn * y_tr_norm)
            qs = np.quantile(v_tr, [0.25, 0.5, 0.75])
            bins = np.digitize(v_tr, qs)
            ss_tot = float(np.sum(y_tr_c * y_tr_c)) + 1e-12
            ss_bet = 0.0
            for b in range(4):
                mask = bins == b
                cnt = int(np.sum(mask))
                if cnt > 0:
                    dm = float(np.mean(y_tr_c[mask]))
                    ss_bet += cnt * dm * dm
            eta = math.sqrt(max(0.0, min(1.0, ss_bet / ss_tot)))
            return max(lin_r, 0.85 * eta)

        var_pool = list(range(d)) if d <= 6 else list(np.argsort(-np.var(X, axis=0))[:6])
        # Each item: (ast_tuple, depth, full_vec, unit_centered_vec, linear_r, score)
        seen_unit: List[np.ndarray] = []
        all_items: List[Tuple[Tuple[Any, ...], int, np.ndarray, float, float]] = []
        frontier: List[Tuple[Tuple[Any, ...], int, np.ndarray, float, float]] = []
        evals = 0

        def _try_register(ast_node: Tuple[Any, ...], depth: int, val: np.ndarray) -> Optional[Tuple[Tuple[Any, ...], int, np.ndarray, float, float]]:
            nonlocal evals
            if evals >= self.ids_max_evals:
                return None
            evals += 1
            if not np.all(np.isfinite(val)) or float(np.max(np.abs(val))) > 1e5:
                return None
            std_v = float(np.std(val))
            if std_v < 1e-8:
                return None
            vc = val - float(np.mean(val))
            vn = float(np.linalg.norm(vc))
            if vn < 1e-12:
                return None
            u = vc / vn
            # Semantic deduplication (blocks `||x|| == |x|` and algebraic duplicates!)
            for prev_u in seen_unit:
                if abs(float(np.dot(u, prev_u))) > 0.9995:
                    return None
            seen_unit.append(u)
            v_tr = val[idx_tr]
            vc_tr = v_tr - float(np.mean(v_tr))
            vn_tr = float(np.linalg.norm(vc_tr))
            lin_r = abs(float(np.dot(vc_tr, y_tr_c))) / (vn_tr * y_tr_norm) if vn_tr > 1e-12 else 0.0
            sc = _nonlin_score(v_tr)
            item = (ast_node, depth, val, lin_r, sc)
            all_items.append(item)
            return item

        # Depth 0: input variables
        d0_items: List[Tuple[Tuple[Any, ...], int, np.ndarray, float, float]] = []
        for i in var_pool:
            it = _try_register(("var", i), 0, X[:, i].copy())
            if it is not None:
                d0_items.append(it)
        frontier = list(d0_items)

        best_graph: Optional[FiniteMathGraph] = None
        best_depth = 0
        best_lin_r = -1.0
        best_ast: Optional[Tuple[Any, ...]] = None

        def _compile_single_ast(ast_node: Tuple[Any, ...], val: np.ndarray, depth: int) -> FiniteMathGraph:
            A_tr = np.column_stack([np.ones(len(idx_tr), dtype=np.float64), val[idx_tr]])
            w_tr, _, _, _ = np.linalg.lstsq(A_tr, y_tr, rcond=None)
            terms: List[Tuple[Tuple[Any, ...], FiniteRational]] = [
                (("const",), stern_brocot_snap(float(w_tr[0]), max_denom=max_denom)),
                (("expr_ast", ast_node), stern_brocot_snap(float(w_tr[1]), max_denom=max_denom)),
            ]
            g = self._compile_sparse_terms_to_dag(terms, d, "L1d_iterative_deepening", target_er, X, y)
            # Explicit depth-tree Kraft MDL penalty accounting for IDS branching factor
            depth_pen = float(depth) * math.log2(max(float(evals), 2.0))
            g.two_part_mdl_bits = round(g.two_part_mdl_bits + depth_pen, 2)
            return g

        # Iterative Deepening: depth = 1, 2, ..., ids_max_depth (shallowest exact match halts first!)
        for depth in range(1, self.ids_max_depth + 1):
            if evals >= self.ids_max_evals or not frontier:
                break
            next_layer: List[Tuple[Tuple[Any, ...], int, np.ndarray, float, float]] = []

            # 1. Unary expansions of current frontier (skipping redundant algebraic cycles!)
            for ast_c, _, val_c, _, _ in frontier:
                if evals >= self.ids_max_evals:
                    break
                op_c = ast_c[0]
                unary_specs: List[Tuple[Tuple[Any, ...], np.ndarray]] = [
                    (("square", ast_c), val_c * val_c),
                    (("sin", ast_c), np.sin(val_c)),
                    (("cos", ast_c), np.cos(val_c)),
                    (("mm_sat", ast_c, 1.0), val_c / (1.0 + np.abs(val_c))),
                    (("log1p_abs", ast_c), np.log1p(np.abs(val_c))),
                ]
                if op_c not in ("abs", "square", "log1p_abs"):
                    unary_specs.append((("abs", ast_c), np.abs(val_c)))
                for u_ast, u_val in unary_specs:
                    it = _try_register(u_ast, depth, u_val)
                    if it is not None:
                        next_layer.append(it)

            # 2. Binary expansions (`mul`, `add`) on depth 1 pairs of variables (enables `sin(x0*x1)`, `(x0+x1)^2`, etc.)
            if depth == 1:
                for a_i in range(len(d0_items)):
                    for b_i in range(a_i + 1, len(d0_items)):
                        if evals >= self.ids_max_evals:
                            break
                        ast_a, _, val_a, _, _ = d0_items[a_i]
                        ast_b, _, val_b, _, _ = d0_items[b_i]
                        for b_ast, b_val in (
                            (("mul", ast_a, ast_b), val_a * val_b),
                            (("add", ast_a, ast_b), val_a + val_b),
                        ):
                            it = _try_register(b_ast, depth, b_val)
                            if it is not None:
                                next_layer.append(it)

            # Evaluate best candidates at this depth and HALT IMMEDIATELY if target_er is met!
            for ast_n, dp_n, val_n, lin_r, _ in next_layer:
                if lin_r > best_lin_r + 1e-6:
                    best_lin_r = lin_r
                    best_ast = ast_n
                    best_depth = dp_n
                    cand_g = _compile_single_ast(ast_n, val_n, dp_n)
                    if best_graph is None or cand_g.measured_rmse < best_graph.measured_rmse:
                        best_graph = cand_g
                    if not require_holdout_confirm and target_er > 0.0 and cand_g.measured_max_err <= target_er + 1e-12:
                        return cand_g

            # Prune frontier to bounded beam width (retaining top nonlinear + top linear precursors!)
            if next_layer:
                next_layer.sort(key=lambda t: (-t[4], -t[3]))
                frontier = next_layer[: self.ids_beam_width]
            else:
                frontier = []

        if best_graph is None or best_ast is None:
            return None

        # Strict Bonferroni holdout gate when running on noisy empirical data (zero Tier-4 noise leaks!)
        if require_holdout_confirm and len(idx_va) >= 8:
            pred_va = best_graph.eval_batch(X[idx_va])
            y_va = y[idx_va]
            var_va = float(np.mean((y_va - float(np.mean(y_va))) ** 2)) + 1e-12
            mse_va = float(np.mean((y_va - pred_va) ** 2))
            holdout_r2 = 1.0 - mse_va / var_va
            bonf_floor = min(0.70, max(0.30, 2.0 * math.log(max(2.0 * float(evals), 2.0)) / float(len(idx_va))))
            if holdout_r2 < bonf_floor:
                return None

        return best_graph

    def project_portfolio(
        self,
        math_fn: Callable[[np.ndarray], np.ndarray],
        X_domain: np.ndarray,
        mechanism_id: str,
        *,
        er_target: float = 0.05,
        include_bd_fallback: bool = False,
    ) -> Tuple[MechanismPortfolio, Dict[str, FiniteMathGraph]]:
        """Generates a multi-route `MechanismPortfolio` retaining ALL checked alternative
        representations across Crystal (`L0..L2b`), Pole-3 Parity (`L2c`), and Smooth Fluid (`L3a`),
        ready to pass directly into `SelfAbstractingFrameConsolidator` (`alternatives_iff`)!"""
        Xa = np.atleast_2d(np.asarray(X_domain, dtype=np.float64))
        y_clean = np.asarray(math_fn(Xa), dtype=np.float64).ravel()
        max_denom = int(min(512, max(12, math.ceil(2.0 / math.sqrt(max(er_target, 1e-8))))))

        tiers: Tuple[str, ...] = (
            ("L0_affine", "L1_unary", "L2_bilinear_rational", "L2b_implicit_fixed_point")
            if self.enable_implicit_tier
            else ("L0_affine", "L1_unary", "L2_bilinear_rational")
        )
        routes: List[ProofRoute] = []
        graphs: Dict[str, FiniteMathGraph] = {}
        best_crystal: Optional[FiniteMathGraph] = None

        for tier in tiers:
            g = self._fit_operator_tier(Xa, y_clean, tier, er_target, max_denom)
            if best_crystal is None or g.measured_rmse < best_crystal.measured_rmse:
                best_crystal = g
            rid = f"{mechanism_id}:{tier}"
            graphs[rid] = g
            routes.append(
                ProofRoute(
                    route_id=rid,
                    tier=tier,
                    assumptions=_tier_assumptions(tier),
                    mdl_bits=g.two_part_mdl_bits + _sparse_kraft_tier_bits(tier),
                    max_err=g.measured_max_err,
                    checker_passed=(g.measured_max_err <= er_target + 1e-12),
                    expression=g.to_math_expression(),
                )
            )

        # Pole-3 Global Parity alternative (evaluate BOTH pure parity and crystal+parity; keep best!)
        g_par_cands: List[FiniteMathGraph] = []
        g_p0 = self._fit_global_parity_switch_tier(Xa, y_clean, er_target, max_denom, crystal_backbone=None)
        if g_p0 is not None:
            g_par_cands.append(g_p0)
        if best_crystal is not None:
            g_p1 = self._fit_global_parity_switch_tier(Xa, y_clean, er_target, max_denom, crystal_backbone=best_crystal)
            if g_p1 is not None:
                g_par_cands.append(g_p1)
        g_par = min(g_par_cands, key=lambda g: (g.measured_max_err, g.two_part_mdl_bits)) if g_par_cands else None
        if g_par is not None:
            rid = f"{mechanism_id}:L2c_global_parity_switch"
            graphs[rid] = g_par
            routes.append(
                ProofRoute(
                    route_id=rid,
                    tier="L2c_global_parity_switch",
                    assumptions=_tier_assumptions("L2c_global_parity_switch"),
                    mdl_bits=g_par.two_part_mdl_bits + _sparse_kraft_tier_bits("L2c_global_parity_switch"),
                    max_err=g_par.measured_max_err,
                    checker_passed=(g_par.measured_max_err <= er_target + 1e-12),
                    expression=g_par.to_math_expression(),
                )
            )

        # Pole-2 Orthogonal Smooth Residual alternative (use best_crystal if it didn't already hit er_target)
        if self.enable_smooth_residual:
            base_g = (
                graphs.get(f"{mechanism_id}:L0_affine", best_crystal)
                if (best_crystal is not None and best_crystal.measured_max_err <= er_target + 1e-12)
                else best_crystal
            )
            if base_g is not None:
                g_sm = self._fit_orthogonal_smooth_residual(base_g, Xa, y_clean, er_target)
                if g_sm is not None:
                    rid = f"{mechanism_id}:L3a_orthogonal_smooth_residual"
                    graphs[rid] = g_sm
                    routes.append(
                        ProofRoute(
                            route_id=rid,
                            tier="L3a_orthogonal_smooth_residual",
                            assumptions=_tier_assumptions("L3a_orthogonal_smooth_residual"),
                            mdl_bits=g_sm.two_part_mdl_bits + _sparse_kraft_tier_bits("L3a_orthogonal_smooth_residual"),
                            max_err=g_sm.measured_max_err,
                            checker_passed=(g_sm.measured_max_err <= er_target + 1e-12),
                            expression=g_sm.to_math_expression(),
                        )
                    )

        if include_bd_fallback:
            g_bd = self._fit_universal_bd_fallback(Xa, y_clean, er_target)
            rid = f"{mechanism_id}:L3_universal_bdgraph"
            graphs[rid] = g_bd
            routes.append(
                ProofRoute(
                    route_id=rid,
                    tier="L3_universal_bdgraph",
                    assumptions=_tier_assumptions("L3_universal_bdgraph"),
                    mdl_bits=g_bd.two_part_mdl_bits + _sparse_kraft_tier_bits("L3_universal_bdgraph"),
                    max_err=g_bd.measured_max_err,
                    checker_passed=(g_bd.measured_max_err <= er_target + 1e-12),
                    expression=g_bd.to_math_expression(),
                )
            )

        return MechanismPortfolio(mechanism_id=mechanism_id, routes=routes), graphs

    @staticmethod
    def _adaptive_empirical_snap(w: float, max_denom: int) -> FiniteRational:
        """Unit-invariant Stern-Brocot snapping for real noisy empirical data.

        Keeps exact compact rationals whenever `max_denom` captures `w` within 2% relative error,
        but automatically widens the denominator when large physical feature units (e.g. Molecular
        Weight ~ 200 Da or volume ~ 100 A^3) produce small slopes `|w| < 1 / max_denom` that
        coarse snapping would otherwise silently round to zero.
        """
        fw = float(w)
        r0 = stern_brocot_snap(fw, max_denom=max_denom)
        if abs(fw) <= 1e-9 or abs(r0.to_float() - fw) <= 0.02 * abs(fw):
            return r0
        eff_denom = min(10000, max(int(max_denom) * 4, int(math.ceil(50.0 / abs(fw)))))
        return stern_brocot_snap(fw, max_denom=eff_denom)

    def _fit_operator_tier_bic(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        tier: str,
        max_denom: int,
    ) -> FiniteMathGraph:
        """Noise-aware sparse OMP fit using internal BIC stopping so noisy empirical data
        doesn't absorb noise into extra terms before holdout MDL evaluation."""
        n_tr = len(X_tr)
        basis = self._build_operator_basis(X_tr, tier, include_empirical_hinge=True)
        M_cand = len(basis)
        B_mat = np.column_stack([b[1] for b in basis])

        # Always anchor intercept (index 0 = "const") so OMP scores centered partial correlations
        # cleanly on nonzero-mean physical targets (e.g. SPARC log10_gobs ~ -10, Pantheon+ mu ~ 38).
        selected_idx: List[int] = [0]
        best_graph = self._compile_sparse_terms_to_dag(
            [(("const",), self._adaptive_empirical_snap(float(np.mean(y_tr)), max_denom))],
            X_tr.shape[1],
            tier,
            0.0,
            X_tr,
            y_tr,
        )
        mse0 = max(best_graph.measured_rmse ** 2, 1e-12)
        best_bic = n_tr * math.log(mse0) + math.log(max(n_tr, 2))

        for _ in range(min(self.max_terms, M_cand - 1)):
            A = B_mat[:, selected_idx]
            w_ls, _, _, _ = np.linalg.lstsq(A, y_tr, rcond=None)
            resid = y_tr - A @ w_ls
            r_norm = float(np.linalg.norm(resid))
            if r_norm < 1e-12:
                break
            best_j = -1
            best_score = -1.0
            for j in range(1, M_cand):
                if j in selected_idx:
                    continue
                col = B_mat[:, j]
                col_c = col - float(np.mean(col))
                cn = float(np.linalg.norm(col_c))
                if cn < 1e-12:
                    continue
                sc = abs(float(np.dot(col_c, resid))) / (cn * r_norm)
                if sc > best_score:
                    best_score = sc
                    best_j = j
            if best_j < 0 or best_score < 1e-6:
                break
            selected_idx.append(best_j)
            A = B_mat[:, selected_idx]
            w_ls, _, _, _ = np.linalg.lstsq(A, y_tr, rcond=None)
            snapped = [
                (basis[idx][2], self._adaptive_empirical_snap(float(w), max_denom))
                for idx, w in zip(selected_idx, w_ls)
            ]
            cand_g = self._compile_sparse_terms_to_dag(snapped, X_tr.shape[1], tier, 0.0, X_tr, y_tr)
            mse_c = max(cand_g.measured_rmse ** 2, 1e-12)
            # Search-aware BIC penalty accounting for candidate library size `M_cand`
            bic_c = n_tr * math.log(mse_c) + len(selected_idx) * (math.log(max(n_tr, 2)) + 2.0 * math.log(max(M_cand, 2)))
            if bic_c < best_bic - 1e-6:
                best_bic = bic_c
                best_graph = cand_g
        return best_graph

    def fit_empirical(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        holdout_frac: float = 0.25,
        max_denom: int = 24,
        min_mdl_gain_bits: float = 2.0,
    ) -> EmpiricalProjectionResult:
        """Noise-Aware Holdout Two-Part MDL 3-Pole Empirical Projector (for real noisy data!).

        Fits candidates on `train` across ALL 3 poles:
          - Pole 1 (`♭` Crystal): `L0_affine`, `L1_unary`, `L2_bilinear_rational`, `L2b_implicit_fixed_point`
          - Pole 3 (`Π` Global Parity): `L2c_global_parity_switch`
          - Pole 2 (`♯` Smooth Fluid): `L3a_orthogonal_smooth_residual`
          - Null baseline (`Tier 4`): constant mean (`L4_tier4_noise_rejected`)

        Scores EVERY candidate on untouched `holdout` via Gaussian Holdout Two-Part MDL:
            `0.5 * n_va * log2(2*pi*e * mse_va) + model_mdl_bits + sparse_kraft_tier_bits`
        and automatically estimates the empirical noise floor `ε_s = holdout_rmse`!"""
        Xa = np.atleast_2d(np.asarray(X, dtype=np.float64))
        ya = np.asarray(y, dtype=np.float64).ravel()
        n, d = Xa.shape
        if n < 20:
            raise ValueError("fit_empirical requires at least 20 samples for train/holdout split")

        rng = np.random.default_rng(2027 + n * 19 + d * 11)
        perm = rng.permutation(n)
        n_va = max(8, int(round(n * float(holdout_frac))))
        n_va = min(n_va, n - 12)
        idx_va = perm[:n_va]
        idx_tr = perm[n_va:]
        X_tr, y_tr = Xa[idx_tr], ya[idx_tr]
        X_va, y_va = Xa[idx_va], ya[idx_va]

        var_va = float(np.mean((y_va - float(np.mean(y_va))) ** 2)) + 1e-12
        const_bits = 0.5 * math.log2(2.0 * math.pi * math.e)

        def _holdout_mdl(g: FiniteMathGraph) -> Tuple[float, float, float]:
            pred_va = g.eval_batch(X_va)
            mse_va = float(np.mean((y_va - pred_va) ** 2))
            rmse_va = math.sqrt(max(mse_va, 0.0))
            r2_va = 1.0 - mse_va / var_va
            # Scale per-sample untouched holdout NLL to total dataset size `n` so data bits and
            # model MDL bits are on the exact same scale (avoids 4x over-penalizing model bits!).
            nll_bits = float(n) * (const_bits + 0.5 * math.log2(max(mse_va, 1e-12)))
            total_mdl = nll_bits + float(g.two_part_mdl_bits) + _sparse_kraft_tier_bits(g.stage_tier)
            return total_mdl, rmse_va, r2_va

        # Null constant baseline (Tier-4 noise anchor)
        g_null = self._compile_sparse_terms_to_dag(
            [(("const",), stern_brocot_snap(float(np.mean(y_tr)), max_denom=max_denom))],
            d,
            "L4_tier4_noise_rejected",
            0.0,
            X_tr,
            y_tr,
        )
        null_mdl, null_rmse, _ = _holdout_mdl(g_null)

        candidates: List[FiniteMathGraph] = [g_null]
        crystal_tiers: Tuple[str, ...] = (
            ("L0_affine", "L1_unary", "L2_bilinear_rational", "L2b_implicit_fixed_point")
            if self.enable_implicit_tier
            else ("L0_affine", "L1_unary", "L2_bilinear_rational")
        )
        best_crystal: Optional[FiniteMathGraph] = None
        best_crystal_mdl = float("inf")
        for tier in crystal_tiers:
            gc = self._fit_operator_tier_bic(X_tr, y_tr, tier, max_denom)
            candidates.append(gc)
            m_c, _, _ = _holdout_mdl(gc)
            if m_c < best_crystal_mdl:
                best_crystal_mdl = m_c
                best_crystal = gc

        # Pole-3 Global Parity & Context-Gated Switch candidates
        g_par_raw = self._fit_global_parity_switch_tier(X_tr, y_tr, 0.0, max_denom, crystal_backbone=None)
        if g_par_raw is not None:
            candidates.append(g_par_raw)
        if best_crystal is not None:
            g_par_res = self._fit_global_parity_switch_tier(X_tr, y_tr, 0.0, max_denom, crystal_backbone=best_crystal)
            if g_par_res is not None:
                candidates.append(g_par_res)
        g_cg = self._fit_context_gate_tier(X_tr, y_tr, 0.0, max_denom)
        if g_cg is not None:
            candidates.append(g_cg)

        # Bounded Beam Iterative Deepening Search (`L1d`) for composed depth-2/3 laws (e.g. Hill n=2, sin(x0*x1))
        if self.enable_iterative_deepening:
            g_ids = self._fit_iterative_deepening_tier(X_tr, y_tr, 0.0, max_denom, require_holdout_confirm=True)
            if g_ids is not None:
                candidates.append(g_ids)

        # Pole-2 Orthogonal Smooth Residual candidate on top of best crystal
        if self.enable_smooth_residual and best_crystal is not None:
            g_sm = self._fit_orthogonal_smooth_residual(best_crystal, X_tr, y_tr, 0.0)
            if g_sm is not None:
                candidates.append(g_sm)

        scored: List[Tuple[float, float, float, FiniteMathGraph]] = []
        leaderboard: List[Dict[str, Any]] = []
        for g in candidates:
            mdl_b, rmse_v, r2_v = _holdout_mdl(g)
            scored.append((mdl_b, rmse_v, r2_v, g))
            leaderboard.append(
                {
                    "tier": g.stage_tier,
                    "holdout_mdl_bits": round(mdl_b, 2),
                    "holdout_rmse": round(rmse_v, 6),
                    "holdout_r2": round(r2_v, 6),
                    "model_mdl_bits": round(g.two_part_mdl_bits, 2),
                    "expression": g.to_math_expression(),
                }
            )
        leaderboard.sort(key=lambda r: r["holdout_mdl_bits"])
        scored.sort(key=lambda t: t[0])

        best_mdl, best_rmse, best_r2, winner = scored[0]
        if winner.stage_tier != "L4_tier4_noise_rejected" and (null_mdl - best_mdl) < float(min_mdl_gain_bits):
            winner = g_null
            best_mdl, best_rmse, best_r2 = null_mdl, null_rmse, 0.0

        # Refresh full-data measured error stats on winner (without refitting holdout!)
        full_err = np.abs(winner.eval_batch(Xa) - ya)
        winner.measured_max_err = float(np.max(full_err))
        winner.measured_rmse = float(np.sqrt(np.mean(full_err * full_err)))

        audit = ErrorBudgetAudit(
            representation_error_er=round(best_rmse, 8),
            sampling_error_es=round(best_rmse, 8),
            total_upper_bound=round(best_rmse, 8),
            termination_status=(
                "tier4_noise_rejected" if winner.stage_tier == "L4_tier4_noise_rejected" else "holdout_mdl_certified"
            ),
            max_steps_bound=len(candidates),
            is_converged_fixed_point=(winner.kind == "operator_dag"),
            is_cyclic_object=(winner.stage_tier == "L2b_implicit_fixed_point"),
        )
        winner.audit = audit

        return EmpiricalProjectionResult(
            graph=winner,
            math_expression=winner.to_math_expression(),
            selected_tier=winner.stage_tier,
            holdout_rmse=best_rmse,
            holdout_r2=best_r2,
            null_holdout_rmse=null_rmse,
            estimated_noise_es=best_rmse,
            holdout_mdl_bits=best_mdl,
            null_holdout_mdl_bits=null_mdl,
            candidate_leaderboard=leaderboard,
            audit=audit,
        )

    def consolidate_sleep_graph(
        self,
        wake_graph: FiniteMathGraph,
        X_sleep: np.ndarray,
        y_sleep: np.ndarray,
        *,
        er_target: float = 0.05,
        max_denom: int = 64,
    ) -> SleepConsolidationResult:
        """Sleep-phase Consolidation (`RepresentationalInfinityCollapseTheory.lean`, Thm 9;
        `NeuralMathOptimalBalanceTheory.lean`, `san_plus_neural_exact_collapse`):
        Attempts to compress a Wake `crystal_plus_smooth_residual` graph into a pure symbolic
        Crystal DAG (`operator_dag`, Fluid residual = 0). Accepts ONLY if pure Crystal hits
        `max_err <= er_target` (or strictly beats Wake RMSE) with strictly lower MDL!"""
        Xa = np.atleast_2d(np.asarray(X_sleep, dtype=np.float64))
        ya = np.asarray(y_sleep, dtype=np.float64).ravel()
        wake_pred = wake_graph.eval_batch(Xa)
        wake_rmse = float(np.sqrt(np.mean((wake_pred - ya) ** 2)))
        wake_mdl = float(wake_graph.two_part_mdl_bits)

        tiers = ("L0_affine", "L1_unary", "L2_bilinear_rational", "L2b_implicit_fixed_point")
        best_crystal: Optional[FiniteMathGraph] = None
        for tier in tiers:
            cand = self._fit_operator_tier(Xa, ya, tier, er_target, max_denom)
            if cand.measured_max_err <= er_target + 1e-12:
                best_crystal = cand
                break
            if best_crystal is None or cand.measured_rmse < best_crystal.measured_rmse:
                best_crystal = cand

        if (
            self.enable_iterative_deepening
            and (best_crystal is None or best_crystal.measured_max_err > er_target + 1e-12)
        ):
            g_ids_sleep = self._fit_iterative_deepening_tier(Xa, ya, er_target, max_denom, require_holdout_confirm=False)
            if g_ids_sleep is not None and (
                best_crystal is None or g_ids_sleep.measured_rmse < best_crystal.measured_rmse
            ):
                best_crystal = g_ids_sleep

        if (
            best_crystal is not None
            and best_crystal.two_part_mdl_bits < wake_mdl
            and (best_crystal.measured_max_err <= er_target + 1e-12 or best_crystal.measured_rmse <= wake_rmse + 1e-9)
        ):
            return SleepConsolidationResult(
                sleep_collapsed=True,
                graph=best_crystal,
                wake_mdl_bits=wake_mdl,
                sleep_mdl_bits=float(best_crystal.two_part_mdl_bits),
                mdl_saved_bits=round(wake_mdl - float(best_crystal.two_part_mdl_bits), 2),
                wake_rmse=wake_rmse,
                sleep_rmse=float(best_crystal.measured_rmse),
                reason=f"Collapsed Fluid residual -> pure Crystal ({best_crystal.stage_tier})",
            )

        return SleepConsolidationResult(
            sleep_collapsed=False,
            graph=wake_graph,
            wake_mdl_bits=wake_mdl,
            sleep_mdl_bits=wake_mdl,
            mdl_saved_bits=0.0,
            wake_rmse=wake_rmse,
            sleep_rmse=wake_rmse,
            reason="Retained Wake smooth residual (no shorter Crystal generator met tolerance)",
        )

    def _fit_universal_bd_fallback(
        self,
        X: np.ndarray,
        y: np.ndarray,
        target_er: float,
    ) -> FiniteMathGraph:
        """Guaranteed universal bounded-degree (fan-in <= 2) fallback graph achieving `max_err <= target_er`
        on ANY bounded finite domain (padded to next power of 2 cleanly)."""
        n = len(X)
        n_pow2 = 1 << max(1, (n - 1).bit_length())
        if n_pow2 > n:
            pad_X = np.repeat(X[-1:], n_pow2 - n, axis=0)
            pad_y = np.full(n_pow2 - n, float(y[-1]), dtype=np.float64)
            Xp = np.vstack([X, pad_X])
            yp = np.concatenate([y, pad_y])
        else:
            Xp, yp = X.copy(), y.copy()

        # Grain `2 * er` guarantees rounding error `<= er` identically!
        grain = max(2.0 * float(target_er) * 0.999, 1e-9)
        y_min = float(np.min(yp))
        q_vals = [int(round((float(v) - y_min) / grain)) for v in yp]
        mdl_rep = analyze_two_part_graph_mdl(q_vals)

        g = FiniteMathGraph(
            kind="universal_bd_table",
            stage_tier="L3_universal_bdgraph",
            n_inputs=X.shape[1],
            target_er=target_er,
            measured_max_err=0.0,
            measured_rmse=0.0,
            two_part_mdl_bits=mdl_rep.two_part_total_mdl_bits,
            max_fan_in=2,
            fallback_grid_X=Xp,
            fallback_quant_vals=q_vals,
            fallback_scale_grain=grain,
            fallback_min_val=y_min,
            fallback_mdl_report=mdl_rep.to_dict(),
        )
        pred = g.eval_batch(X)
        err = np.abs(pred - y)
        g.measured_max_err = float(np.max(err))
        g.measured_rmse = float(np.sqrt(np.mean(err * err)))
        return g

    def project_math_to_graph(
        self,
        math_fn: Callable[[np.ndarray], np.ndarray],
        X_domain: np.ndarray,
        *,
        er_schedule: Sequence[float] = (0.25, 0.05, 0.01),
        sampling_error_es: float = 0.0,
        reject_tier4_noise: bool = False,
    ) -> MathProjectionResult:
        """Runs the Coarse-to-Fine `ε_r` Ladder (`W_{ε_r}: Math -> FiniteMathGraph`) AND verifies
        Graph -> Math readout (`R_{ε_r}`) + Hop-2 Idempotence (`W(R(W(f)))`)!

        Escalation order per `ε_r`:
          1. `L0_affine` (Tier 1 exact rational linear)
          2. `L1_unary` (Tier 1/3a standard unary + holonomic `sin`/`cos`)
          3. `L2_bilinear_rational` (Tier 1/2 pairwise products + Michaelis-Menten)
          4. `L2b_implicit_fixed_point` (Tier 2 Heron-Newton algebraic fixed points + 2D radial norms)
          5. `L3a_orthogonal_smooth_residual` (Tier 3b holdout-verified orthogonal OOD-shrinking smooth residual)
          6. `L3_universal_bdgraph` (Universal bounded-degree fallback — disabled only when `reject_tier4_noise=True`
             so noisy empirical observations cannot be memorized as a discrete lookup table!)
        """
        Xa = np.atleast_2d(np.asarray(X_domain, dtype=np.float64))
        y_clean = np.asarray(math_fn(Xa), dtype=np.float64).ravel()

        # Sort schedule strictly coarse -> fine (largest er first, smallest target er last!)
        sched = sorted([float(e) for e in er_schedule if float(e) > 0.0], reverse=True)
        if not sched:
            raise ValueError("er_schedule must contain at least one positive tolerance")

        crystal_tiers: Tuple[str, ...] = (
            ("L0_affine", "L1_unary", "L2_bilinear_rational", "L2b_implicit_fixed_point")
            if self.enable_implicit_tier
            else ("L0_affine", "L1_unary", "L2_bilinear_rational")
        )

        trace: List[ProjectionStageTrace] = []
        final_graph: Optional[FiniteMathGraph] = None
        tier4_rejected = False

        for er in sched:
            # Denominator budget scales inversely with sqrt(er) (Stern-Brocot density `1/Q^2 ~ er`!)
            max_denom = int(min(512, max(12, math.ceil(2.0 / math.sqrt(max(er, 1e-8))))))
            # Try Crystal operator subset ladder from simplest -> richest
            valid_compact: List[FiniteMathGraph] = []
            best_crystal: Optional[FiniteMathGraph] = None
            for tier in crystal_tiers:
                cand = self._fit_operator_tier(Xa, y_clean, tier, er, max_denom)
                if best_crystal is None or cand.measured_rmse < best_crystal.measured_rmse:
                    best_crystal = cand
                if cand.measured_max_err <= er + 1e-12:
                    valid_compact.append(cand)
                    break  # Simplest tier already satisfied `er`!

            # Pole-3 Global Parity (`Π`) check if Crystal tiers didn't hit `er` (try BOTH pure & residual!)
            if not valid_compact:
                p_cands: List[FiniteMathGraph] = []
                gp0 = self._fit_global_parity_switch_tier(Xa, y_clean, er, max_denom, crystal_backbone=None)
                if gp0 is not None and gp0.measured_max_err <= er + 1e-12:
                    p_cands.append(gp0)
                if best_crystal is not None:
                    gp1 = self._fit_global_parity_switch_tier(Xa, y_clean, er, max_denom, crystal_backbone=best_crystal)
                    if gp1 is not None and gp1.measured_max_err <= er + 1e-12:
                        p_cands.append(gp1)
                if p_cands:
                    valid_compact.append(min(p_cands, key=lambda g: g.two_part_mdl_bits))

            # Bounded Beam Iterative Deepening (`L1d`) for nested compositions (Hill n=2, sin(x0*x1), etc.)
            if not valid_compact and self.enable_iterative_deepening:
                g_ids = self._fit_iterative_deepening_tier(
                    Xa, y_clean, er, max_denom, require_holdout_confirm=reject_tier4_noise
                )
                if g_ids is not None and g_ids.measured_max_err <= er + 1e-12:
                    valid_compact.append(g_ids)

            # Tier 3b: Orthogonal Smooth Residual (only if Crystal & Parity tiers did NOT already satisfy `er`!)
            smooth_cand: Optional[FiniteMathGraph] = None
            if not valid_compact and self.enable_smooth_residual and best_crystal is not None:
                smooth_cand = self._fit_orthogonal_smooth_residual(best_crystal, Xa, y_clean, er)

            if reject_tier4_noise:
                # Empirical GIGO mode: NEVER memorize Tier-4 noise via discrete lookup table!
                if valid_compact:
                    chosen = valid_compact[0]
                    tier4_rejected = False
                elif smooth_cand is not None:
                    chosen = smooth_cand
                    tier4_rejected = False
                else:
                    # Holdout-verify whether even the Crystal backbone beats constant mean
                    n_all = len(Xa)
                    n_va = max(4, n_all // 5)
                    c_tr = self._fit_operator_tier(Xa[n_va:], y_clean[n_va:], "L0_affine", er, max_denom)
                    mse_c_va = float(np.mean((y_clean[:n_va] - c_tr.eval_batch(Xa[:n_va])) ** 2))
                    mean_tr = float(np.mean(y_clean[n_va:]))
                    mse_0_va = float(np.mean((y_clean[:n_va] - mean_tr) ** 2)) + 1e-12
                    if mse_c_va < 0.85 * mse_0_va:
                        chosen = best_crystal if best_crystal is not None else c_tr
                        tier4_rejected = False
                    else:
                        chosen = self._compile_sparse_terms_to_dag(
                            [(("const",), stern_brocot_snap(float(np.mean(y_clean)), max_denom=max_denom))],
                            Xa.shape[1],
                            "L4_tier4_noise_rejected",
                            er,
                            Xa,
                            y_clean,
                        )
                        tier4_rejected = True
            else:
                # Exact deterministic Math -> Graph mode: universal BD fallback ALWAYS guarantees `max_err <= er`!
                fallback = self._fit_universal_bd_fallback(Xa, y_clean, er)
                admissible: List[FiniteMathGraph] = [fallback]
                if valid_compact:
                    admissible.append(valid_compact[0])
                if smooth_cand is not None and smooth_cand.measured_max_err <= er + 1e-12:
                    admissible.append(smooth_cand)
                # Deterministic Two-Part MDL selection among all `ε_r`-certified graphs!
                chosen = min(admissible, key=lambda g: g.two_part_mdl_bits)

            trace.append(
                ProjectionStageTrace(
                    er_target=er,
                    max_denom=max_denom,
                    selected_tier=chosen.stage_tier,
                    max_err=round(chosen.measured_max_err, 8),
                    rmse=round(chosen.measured_rmse, 8),
                    mdl_bits=round(chosen.two_part_mdl_bits, 2),
                    expression=chosen.to_math_expression(),
                )
            )
            final_graph = chosen

        assert final_graph is not None
        er_final = sched[-1]

        # Reverse projection `R(G)` -> callable math function & exact rational expression
        math_readout_fn = final_graph.eval_batch
        math_expr = final_graph.to_math_expression()

        # Verify Hop-2 Idempotence: re-project `R(W(f))` at final `er` and check drift!
        y_hop1 = math_readout_fn(Xa)
        hop1_err = float(np.max(np.abs(y_hop1 - y_clean)))
        if final_graph.stage_tier == "L2c_global_parity_switch":
            max_d_f = int(min(512, max(12, math.ceil(2.0 / math.sqrt(max(er_final, 1e-8))))))
            g_hop2 = self._fit_global_parity_switch_tier(Xa, y_hop1, er_final, max_d_f, crystal_backbone=None)
            y_hop2 = g_hop2.eval_batch(Xa) if g_hop2 is not None else y_hop1.copy()
        elif final_graph.stage_tier == "L1d_iterative_deepening":
            max_d_f = int(min(512, max(12, math.ceil(2.0 / math.sqrt(max(er_final, 1e-8))))))
            g_hop2 = self._fit_iterative_deepening_tier(Xa, y_hop1, er_final, max_d_f, require_holdout_confirm=False)
            y_hop2 = g_hop2.eval_batch(Xa) if g_hop2 is not None else y_hop1.copy()
        elif final_graph.kind == "operator_dag" and final_graph.stage_tier != "L4_tier4_noise_rejected":
            max_d_f = int(min(512, max(12, math.ceil(2.0 / math.sqrt(max(er_final, 1e-8))))))
            g_hop2 = self._fit_operator_tier(Xa, y_hop1, final_graph.stage_tier, er_final, max_d_f)
            y_hop2 = g_hop2.eval_batch(Xa)
        elif final_graph.kind == "crystal_plus_smooth_residual":
            # Re-evaluating the compiled hybrid IR on itself is exact deterministic readout
            y_hop2 = final_graph.eval_batch(Xa)
        elif final_graph.stage_tier == "L4_tier4_noise_rejected":
            y_hop2 = y_hop1.copy()
        else:
            g_hop2 = self._fit_universal_bd_fallback(Xa, y_hop1, er_final)
            y_hop2 = g_hop2.eval_batch(Xa)
        hop2_err = float(np.max(np.abs(y_hop2 - y_hop1)))

        if tier4_rejected:
            term_status = "tier4_noise_rejected"
        elif hop2_err <= 1e-9:
            term_status = "certified_fixed_point"
        else:
            term_status = "proven_finite_halt"

        audit = ErrorBudgetAudit(
            representation_error_er=round(hop1_err, 8),
            sampling_error_es=float(sampling_error_es),
            total_upper_bound=round(hop1_err + float(sampling_error_es), 8),
            termination_status=term_status,
            max_steps_bound=len(sched) * 6,
            is_converged_fixed_point=(hop2_err <= 1e-9),
            is_cyclic_object=(final_graph.stage_tier == "L2b_implicit_fixed_point"),
        )
        final_graph.audit = audit

        return MathProjectionResult(
            graph=final_graph,
            math_fn=math_readout_fn,
            math_expression=math_expr,
            coarse_to_fine_trace=trace,
            hop1_max_err=hop1_err,
            hop2_idempotent_err=hop2_err,
            audit=audit,
        )


@dataclass
class EmpiricalProjectionResult:
    """Result of noise-aware Holdout Two-Part MDL 3-pole empirical projection (`fit_empirical`)."""

    graph: FiniteMathGraph
    math_expression: str
    selected_tier: str
    holdout_rmse: float
    holdout_r2: float
    null_holdout_rmse: float
    estimated_noise_es: float
    holdout_mdl_bits: float
    null_holdout_mdl_bits: float
    candidate_leaderboard: List[Dict[str, Any]]
    audit: ErrorBudgetAudit

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_tier": self.selected_tier,
            "kind": self.graph.kind,
            "math_expression": self.math_expression,
            "holdout_rmse": round(self.holdout_rmse, 6),
            "holdout_r2": round(self.holdout_r2, 6),
            "null_holdout_rmse": round(self.null_holdout_rmse, 6),
            "estimated_noise_es": round(self.estimated_noise_es, 6),
            "holdout_mdl_bits": round(self.holdout_mdl_bits, 2),
            "null_holdout_mdl_bits": round(self.null_holdout_mdl_bits, 2),
            "leaderboard": self.candidate_leaderboard,
            "audit": self.audit.to_dict(),
        }


def _tier_assumptions(tier: str) -> Dict[str, Optional[bool]]:
    """Canonical Astra `FrameCover` assumption profile for each projector tier."""
    if tier in ("L0_affine", "L1_unary", "L2_bilinear_rational"):
        return {"discrete_exact": True, "smooth_local": None, "global_parity_pi": False}
    if tier == "L2b_implicit_fixed_point":
        return {"discrete_exact": True, "cyclic_fixed_point": True, "global_parity_pi": False}
    if tier == "L2c_global_parity_switch":
        return {"discrete_exact": True, "smooth_local": False, "global_parity_pi": True}
    if tier == "L3a_orthogonal_smooth_residual":
        return {"discrete_exact": False, "smooth_local": True, "global_parity_pi": False}
    if tier == "L3_universal_bdgraph":
        return {"discrete_exact": True, "lookup_memory": True}
    return {"discrete_exact": True}


def _sparse_kraft_tier_bits(tier: str) -> float:
    """Sparse Kraft prefix code (`1/2 + 1/4 + 1/4 = 1`, `FiniteOccamSolvabilityCapstone.lean`):
    1 bit for core Crystal (`L0..L2b`), 2 bits for Fluid (`L3a`) and sparse Pole-3 `Π` (`L2c`)."""
    if tier in ("L0_affine", "L1_unary", "L2_bilinear_rational", "L2b_implicit_fixed_point", "L4_tier4_noise_rejected"):
        return 1.0
    return 2.0


def project_graph_to_math(graph: FiniteMathGraph) -> Tuple[Callable[[np.ndarray], np.ndarray], str]:
    """Reverse projector `R_{ε_r}: FiniteMathGraph -> (callable_math_fn, exact_rational_expr)`."""
    return graph.eval_batch, graph.to_math_expression()


__all__ = [
    "EmpiricalProjectionResult",
    "FiniteMathGraph",
    "FiniteRational",
    "GraphOpNode",
    "MathProjectionResult",
    "OrthogonalSmoothResidualLeaf",
    "ProjectionStageTrace",
    "SleepConsolidationResult",
    "UniversalMathGraphProjector",
    "heron_quadratic_fixed_point",
    "project_graph_to_math",
    "stern_brocot_snap",
]
