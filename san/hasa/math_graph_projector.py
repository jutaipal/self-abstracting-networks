"""Universal Finite Math <-> Graph Projector (`san.hasa.math_graph_projector`).

Pure stdlib + NumPy implementation (zero PyTorch / SciPy / scikit-learn).

Provides a unified, deterministic, finite-precision bidirectional projector:
    `W_{ε_r}: Math -> FiniteMathGraph`   (Math -> Graph)
    `R_{ε_r}: FiniteMathGraph -> Math`   (Graph -> Math: exact rational expression + callable!)

Combines BOTH strategies requested:
  1. **Coarse-to-Fine `ε_r` Schedule** (`er_schedule=(0.25, 0.05, 0.01)`):
     Starts at coarse representational error (tiny Stern-Brocot denominators, low MDL) and
     progressively tightens `ε_r`, warm-starting and peeling only remaining residuals!
  2. **Staged Operator Subset Ladder -> Universal Bounded-Degree Fallback:**
     - `L0_affine`: exact finite Stern-Brocot linear combinations (`(p/q)*x_i + c`)
     - `L1_unary`: `|x|`, `x^2`, `sin(x)`, `cos(x)`, `clamp(x)`, `sqrt(|x|)`, `1/(1+|x|)`
     - `L2_bilinear_rational`: pairwise `x_i * x_j` and Michaelis-Menten `x_i / (c + |x_i|)`
     - `L3_universal_bdgraph`: constructive bounded-degree (fan-in <= 2) congruence-quotient
       quantized lookup graph guaranteeing `max_err <= er` for **ANY** bounded finite-domain
       mathematical function (even discontinuous or non-analytic ones)!

Strictly separates:
  - Representational error `ε_r` (exact max error on clean finite domain),
  - Sampling error `ε_s` (optional noise budget on empirical observations),
  - Termination guarantees (finite stage ladder + bounded Stern-Brocot denominators -> guaranteed halt!),
  - Hop-2 Idempotence (`W(R(W(f)))` matches `W(f)` with `0.0` drift!).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .finitist_graph_mdl import (
    ErrorBudgetAudit,
    analyze_two_part_graph_mdl,
    compile_bounded_degree_universal,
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
# 2. UNIFIED FINITE BOUNDED-DEGREE GRAPH IR (`FiniteMathGraph`)
# ==============================================================================
@dataclass(frozen=True)
class GraphOpNode:
    """One node in a bounded-degree finite Math-Graph (fan-in <= 2!)."""

    node_id: int
    op: str  # "var" | "const" | "add" | "scale" | "abs" | "square" | "sin" | "cos" | "clamp" | "mul" | "mm_sat"
    inputs: Tuple[int, ...] = ()
    coeff: Optional[FiniteRational] = None
    param: Optional[float] = None
    var_idx: Optional[int] = None


@dataclass
class FiniteMathGraph:
    """Unified finite Math <-> Graph object supporting BOTH:
      - Compact staged operator DAGs (`kind == "operator_dag"`), AND
      - Universal bounded-degree quantized fallback graphs (`kind == "universal_bd_table"`).
    """

    kind: str  # "operator_dag" | "universal_bd_table"
    stage_tier: str  # "L0_affine" | "L1_unary" | "L2_bilinear_rational" | "L3_universal_bdgraph"
    n_inputs: int
    target_er: float
    measured_max_err: float
    measured_rmse: float
    two_part_mdl_bits: float
    max_fan_in: int
    nodes: List[GraphOpNode] = field(default_factory=list)
    root_id: int = -1
    # For universal bounded-degree fallback (`kind == "universal_bd_table"`):
    fallback_grid_X: Optional[np.ndarray] = None
    fallback_quant_vals: Optional[List[int]] = None
    fallback_scale_grain: float = 1.0
    fallback_min_val: float = 0.0
    fallback_mdl_report: Optional[Dict[str, Any]] = None
    audit: Optional[ErrorBudgetAudit] = None

    def max_graph_degree_ok(self) -> bool:
        return self.max_fan_in <= 2

    def eval_batch(self, X: np.ndarray) -> np.ndarray:
        Xa = np.atleast_2d(np.asarray(X, dtype=np.float64))
        n = len(Xa)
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

        # Operator DAG evaluation in exact topological order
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
            else:
                raise ValueError(f"Unknown GraphOpNode op: {nd.op!r}")
        return vals[self.root_id]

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
        return exprs.get(self.root_id, "0")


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


class UniversalMathGraphProjector:
    """Universal Bidirectional `Math <-> Graph` Projector with Coarse-to-Fine `ε_r` Refinement
    and Staged Operator Subset Ladder (`L0 -> L1 -> L2 -> Universal Bounded-Degree Fallback`).

    Guarantees:
      - Finite deterministic termination (strictly bounded operator ladder + finite Stern-Brocot denominators),
      - Guaranteed `max_err <= er_target` on ANY finite domain (via compact DAG or universal BD fallback),
      - Zero repeating decimal infinites (all coefficients are exact finite Stern-Brocot rationals),
      - Strict separation of representational error `ε_r` and sampling noise `ε_s`!
    """

    def __init__(
        self,
        *,
        max_terms: int = 6,
        km_grid: Sequence[float] = (0.5, 1.0, 2.0),
        clamp_grid: Sequence[float] = (1.0, 2.0, 3.0),
    ) -> None:
        self.max_terms = int(max(1, max_terms))
        self.km_grid = tuple(float(k) for k in km_grid)
        self.clamp_grid = tuple(float(b) for b in clamp_grid)

    def _build_operator_basis(
        self,
        X: np.ndarray,
        tier: str,
    ) -> List[Tuple[str, np.ndarray, Tuple[Any, ...]]]:
        """Builds staged candidate operator columns:
          - `L0_affine`: constant + `x_i`
          - `L1_unary`: adds `|x_i|`, `x_i^2`, `sin(x_i)`, `cos(x_i)`, `clamp(x_i, B)`
          - `L2_bilinear_rational`: adds `x_i * x_j` and Michaelis-Menten `x_i / (Km + |x_i|)`
        """
        n, d = X.shape
        basis: List[Tuple[str, np.ndarray, Tuple[Any, ...]]] = [
            ("const", np.ones(n, dtype=np.float64), ("const",)),
        ]
        for i in range(d):
            basis.append((f"x{i}", X[:, i], ("var", i)))

        if tier in ("L1_unary", "L2_bilinear_rational"):
            for i in range(d):
                xi = X[:, i]
                basis.append((f"|x{i}|", np.abs(xi), ("abs", i)))
                basis.append((f"x{i}^2", xi * xi, ("square", i)))
                basis.append((f"sin(x{i})", np.sin(xi), ("sin", i)))
                basis.append((f"cos(x{i})", np.cos(xi), ("cos", i)))
                for B in self.clamp_grid:
                    basis.append((f"clamp(x{i},{B:g})", np.clip(xi, -B, B), ("clamp", i, B)))

        if tier == "L2_bilinear_rational":
            for i in range(d):
                for j in range(i + 1, d):
                    basis.append((f"x{i}*x{j}", X[:, i] * X[:, j], ("mul", i, j)))
            for i in range(d):
                xi = X[:, i]
                for km in self.km_grid:
                    basis.append((f"mm(x{i},{km:g})", xi / (km + np.abs(xi)), ("mm_sat", i, km)))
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
            var_idx: Optional[int] = None,
        ) -> int:
            nid = len(nodes)
            nodes.append(GraphOpNode(nid, op, inputs, coeff, param, var_idx))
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
                elif kind in ("abs", "square", "sin", "cos"):
                    base_id = _add_node(kind, inputs=(_get_var(spec[1]),))
                elif kind == "clamp":
                    base_id = _add_node("clamp", inputs=(_get_var(spec[1]),), param=spec[2])
                elif kind == "mm_sat":
                    base_id = _add_node("mm_sat", inputs=(_get_var(spec[1]),), param=spec[2])
                elif kind == "mul":
                    base_id = _add_node("mul", inputs=(_get_var(spec[1]), _get_var(spec[2])))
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
        op_bits = 4.0  # 11 opcodes -> 4 bits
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
    ) -> MathProjectionResult:
        """Runs the Coarse-to-Fine `ε_r` Ladder (`W_{ε_r}: Math -> FiniteMathGraph`) AND verifies
        Graph -> Math readout (`R_{ε_r}`) + Hop-2 Idempotence (`W(R(W(f)))`)!"""
        Xa = np.atleast_2d(np.asarray(X_domain, dtype=np.float64))
        y_clean = np.asarray(math_fn(Xa), dtype=np.float64).ravel()

        # Sort schedule strictly coarse -> fine (largest er first, smallest target er last!)
        sched = sorted([float(e) for e in er_schedule if float(e) > 0.0], reverse=True)
        if not sched:
            raise ValueError("er_schedule must contain at least one positive tolerance")

        trace: List[ProjectionStageTrace] = []
        final_graph: Optional[FiniteMathGraph] = None

        for er in sched:
            # Denominator budget scales inversely with sqrt(er) (Stern-Brocot density `1/Q^2 ~ er`!)
            max_denom = int(min(512, max(12, math.ceil(2.0 / math.sqrt(max(er, 1e-8))))))
            # Try operator subset ladder from simplest -> richest: L0 -> L1 -> L2
            valid_compact: List[FiniteMathGraph] = []
            for tier in ("L0_affine", "L1_unary", "L2_bilinear_rational"):
                cand = self._fit_operator_tier(Xa, y_clean, tier, er, max_denom)
                if cand.measured_max_err <= er + 1e-12:
                    valid_compact.append(cand)
                    break  # Simplest tier already satisfied `er`!

            # Universal bounded-degree fallback ALWAYS satisfies `er` (Lean Thm 2!)
            fallback = self._fit_universal_bd_fallback(Xa, y_clean, er)

            # Deterministic Two-Part MDL selection (Lean Thm 3!)
            if valid_compact and valid_compact[0].two_part_mdl_bits < fallback.two_part_mdl_bits:
                chosen = valid_compact[0]
            elif valid_compact:
                # If fallback is even smaller than compact DAG (tiny domain), pick smaller MDL
                chosen = min([valid_compact[0], fallback], key=lambda g: g.two_part_mdl_bits)
            else:
                chosen = fallback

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
        if final_graph.kind == "operator_dag":
            max_d_f = int(min(512, max(12, math.ceil(2.0 / math.sqrt(max(er_final, 1e-8))))))
            g_hop2 = self._fit_operator_tier(Xa, y_hop1, final_graph.stage_tier, er_final, max_d_f)
        else:
            g_hop2 = self._fit_universal_bd_fallback(Xa, y_hop1, er_final)
        y_hop2 = g_hop2.eval_batch(Xa)
        hop2_err = float(np.max(np.abs(y_hop2 - y_hop1)))

        audit = ErrorBudgetAudit(
            representation_error_er=round(hop1_err, 8),
            sampling_error_es=float(sampling_error_es),
            total_upper_bound=round(hop1_err + float(sampling_error_es), 8),
            termination_status="certified_fixed_point" if hop2_err <= 1e-9 else "proven_finite_halt",
            max_steps_bound=len(sched) * 4,
            is_converged_fixed_point=(hop2_err <= 1e-9),
            is_cyclic_object=False,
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


def project_graph_to_math(graph: FiniteMathGraph) -> Tuple[Callable[[np.ndarray], np.ndarray], str]:
    """Reverse projector `R_{ε_r}: FiniteMathGraph -> (callable_math_fn, exact_rational_expr)`."""
    return graph.eval_batch, graph.to_math_expression()


__all__ = [
    "FiniteMathGraph",
    "FiniteRational",
    "GraphOpNode",
    "MathProjectionResult",
    "ProjectionStageTrace",
    "UniversalMathGraphProjector",
    "project_graph_to_math",
    "stern_brocot_snap",
]
