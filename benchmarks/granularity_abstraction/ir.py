"""Elementary, zero-pre-bundled, tuple-capable computational graph IR & multi-granularity compressor.

Strict anti-shortcut invariant:
  - NO pre-bundled `expand`, `shell`, `bridge`, `parity`, `laplacian`, `bfs`, or `closure`.
  - Every compound operator must be constructed from individual 1-op atomic transitions:
      Single-hop local ops : nbr_any, nbr_mean, nbr_sum, nbr_max
      Elementwise local ops: mul, or, and_not, sub, not, damp_mix(src, prop; gamma)
      Generic 2-channel pair: pair(a, b), fst(p), snd(p)
      Scalar readouts       : sum, mean, max, at_seed
  - Generalized fixed-point certification supports BOTH scalar (`NodeField`) and
    coupled 2-channel tuple (`PairField`) Knaster-Tarski lattice & Banach contractions.
  - Multi-granularity MDL library compressor evaluates candidate subgraphs across all
    granularities `g = 1, 2, ..., whole-program` and supports reversible disaggregation
    (unpacking coarse macros into constituent subgraphs on unfamiliar target tasks).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from graph_rule_learner.graph_ir import (
    GraphBatch,
    GraphInstance,
    _nbr_max,
    _segment_max,
    _segment_sum,
)

# Value evaluated at a node expression: either 1D array (n_total,) or 2-channel tuple of arrays
FieldVal = Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]

ATOMIC_VOCAB_SIZE = 18
ATOMIC_OP_BITS = math.log2(ATOMIC_VOCAB_SIZE)


@dataclass(frozen=True)
class Expr:
    """Immutable computational graph AST node supporting NodeField, PairField, and GraphScalar."""
    op: str
    args: Tuple["Expr", ...] = ()
    val: Any = None

    def is_scalar(self) -> bool:
        return self.op in ("sum", "mean", "max", "at_seed", "s_mul")

    def is_pair(self) -> bool:
        if self.op == "pair":
            return True
        if self.op in ("macro_call", "fixpoint") and isinstance(self.val, str) and self.val.startswith("P"):
            return True
        return False

    def pretty(self) -> str:
        if self.op in ("seed", "ones", "zeros", "eq_seed", "neq_seed"):
            return self.op
        if self.op == "eq_state":
            return f"eq({self.val})"
        if self.op == "node_feat":
            return f"feat({self.val})"
        if self.op == "slot":
            return f"${self.val}"
        if self.op == "damp_mix":
            return f"damp_mix({self.args[0].pretty()}, {self.args[1].pretty()}; {self.val})"
        if self.op == "macro_call":
            return f"{self.val}({', '.join(a.pretty() for a in self.args)})"
        if self.op == "fixpoint":
            return f"Fix[{self.val}]({', '.join(a.pretty() for a in self.args)})"
        return f"{self.op}({', '.join(a.pretty() for a in self.args)})"

    def to_dict(self) -> Dict[str, Any]:
        return {"op": self.op, "args": [a.to_dict() for a in self.args], "val": self.val}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Expr":
        return cls(str(d["op"]), tuple(cls.from_dict(a) for a in d.get("args", ())), d.get("val", None))


@dataclass
class GranularMacro:
    """A self-abstracted reusable subgraph with explicit granularity & dark-valley metadata."""
    macro_id: str
    body: Expr
    n_slots: int
    granularity: int                 # number of elementary atomic ops encapsulated
    hop_span: int                    # sequential hop depth inside body
    is_endomorphism: bool = False    # True if slot 0 has same type as output
    is_pair_endo: bool = False       # True if body operates on 2-channel PairField
    is_fixpoint_admissible: bool = False
    convergence_mode: str = "none"   # 'tarski_lattice', 'tarski_tuple', 'banach_contraction', 'none'
    uses_param: Optional[str] = None
    dark_intermediates: int = 0      # how many dark-intermediate nodes this macro bridges
    usage_count: int = 1
    origin: str = "repetition"       # 'repetition', 'cross_problem_mdl', 'dark_bridge', 'whole_program'
    sub_fragments: Tuple[Expr, ...] = ()  # constituent subgraphs for reversible disaggregation!

    def instantiate(self, args: Sequence[Expr]) -> Expr:
        if len(args) != self.n_slots:
            raise ValueError(f"Macro {self.macro_id} expects {self.n_slots} args, got {len(args)}")
        return substitute_slots(self.body, args)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "macro_id": self.macro_id,
            "body": self.body.to_dict(),
            "n_slots": self.n_slots,
            "granularity": self.granularity,
            "hop_span": self.hop_span,
            "is_endomorphism": self.is_endomorphism,
            "is_pair_endo": self.is_pair_endo,
            "is_fixpoint_admissible": self.is_fixpoint_admissible,
            "convergence_mode": self.convergence_mode,
            "uses_param": self.uses_param,
            "dark_intermediates": self.dark_intermediates,
            "usage_count": self.usage_count,
            "origin": self.origin,
            "sub_fragments": [e.to_dict() for e in self.sub_fragments],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GranularMacro":
        return cls(
            macro_id=str(d["macro_id"]),
            body=Expr.from_dict(d["body"]),
            n_slots=int(d["n_slots"]),
            granularity=int(d["granularity"]),
            hop_span=int(d["hop_span"]),
            is_endomorphism=bool(d.get("is_endomorphism", False)),
            is_pair_endo=bool(d.get("is_pair_endo", False)),
            is_fixpoint_admissible=bool(d.get("is_fixpoint_admissible", False)),
            convergence_mode=str(d.get("convergence_mode", "none")),
            uses_param=d.get("uses_param", None),
            dark_intermediates=int(d.get("dark_intermediates", 0)),
            usage_count=int(d.get("usage_count", 1)),
            origin=str(d.get("origin", "repetition")),
            sub_fragments=tuple(Expr.from_dict(x) for x in d.get("sub_fragments", ())),
        )


@dataclass
class GranularLibrary:
    """Multi-granularity library of self-abstracted subgraphs (supports reversible unpack/split)."""
    macros: Dict[str, GranularMacro] = field(default_factory=dict)

    def add(self, m: GranularMacro) -> str:
        for mid, ex in self.macros.items():
            if ex.body == m.body and ex.n_slots == m.n_slots:
                ex.usage_count += max(1, m.usage_count)
                ex.dark_intermediates = max(ex.dark_intermediates, m.dark_intermediates)
                if m.is_fixpoint_admissible and not ex.is_fixpoint_admissible:
                    ex.is_fixpoint_admissible = True
                    ex.convergence_mode = m.convergence_mode
                return mid
        # Ensure we NEVER overwrite an existing macro ID when subsetting libraries!
        mid_new = m.macro_id
        prefix = "P" if m.is_pair_endo else "M"
        k = len(self.macros) + 1
        while mid_new in self.macros:
            mid_new = f"{prefix}{k}"
            k += 1
        m.macro_id = mid_new
        self.macros[mid_new] = m
        return mid_new

    def clone(self) -> "GranularLibrary":
        return GranularLibrary({k: GranularMacro.from_dict(v.to_dict()) for k, v in self.macros.items()})

    def library_mdl_bits(self) -> float:
        return float(sum(expr_atomic_bits(m.body) for m in self.macros.values()))

    def disaggregate_macro(self, macro_id: str) -> List[Expr]:
        """Reversibly unpack a coarse macro into its non-trivial constituent sub-expressions."""
        if macro_id not in self.macros:
            return []
        m = self.macros[macro_id]
        if m.sub_fragments:
            return list(m.sub_fragments)
        frags: List[Expr] = []
        seen: set = set()

        def _walk(e: Expr) -> None:
            if e in seen:
                return
            seen.add(e)
            if e != m.body and expr_atomic_ops(e) >= 2 and contains_slot(e, 0):
                frags.append(e)
            for a in e.args:
                _walk(a)

        _walk(m.body)
        return frags

    def to_dict(self) -> Dict[str, Any]:
        return {k: v.to_dict() for k, v in self.macros.items()}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GranularLibrary":
        return cls({k: GranularMacro.from_dict(v) for k, v in d.items()})


# ---------------------------------------------------------------------------
# AST Helpers & Two-Part MDL Accounting
# ---------------------------------------------------------------------------

def substitute_slots(expr: Expr, slot_args: Sequence[Expr]) -> Expr:
    if expr.op == "slot":
        return slot_args[int(expr.val)]
    if not expr.args:
        return expr
    return Expr(expr.op, tuple(substitute_slots(a, slot_args) for a in expr.args), expr.val)


def replace_subexpr(expr: Expr, target: Expr, replacement: Expr) -> Expr:
    if expr == target:
        return replacement
    if not expr.args:
        return expr
    return Expr(expr.op, tuple(replace_subexpr(a, target, replacement) for a in expr.args), expr.val)


def contains_subexpr(expr: Expr, target: Expr) -> bool:
    if expr == target:
        return True
    return any(contains_subexpr(a, target) for a in expr.args)


def contains_slot(expr: Expr, slot_idx: int) -> bool:
    if expr.op == "slot" and int(expr.val) == slot_idx:
        return True
    return any(contains_slot(a, slot_idx) for a in expr.args)


def expand_macros(expr: Expr, lib: Optional[GranularLibrary]) -> Expr:
    if lib is None:
        return expr
    if expr.op == "macro_call" and str(expr.val) in lib.macros:
        m = lib.macros[str(expr.val)]
        ea = tuple(expand_macros(a, lib) for a in expr.args)
        return expand_macros(m.instantiate(ea), lib)
    if not expr.args:
        return expr
    return Expr(expr.op, tuple(expand_macros(a, lib) for a in expr.args), expr.val)


def expr_param_names(expr: Expr, lib: Optional[GranularLibrary] = None) -> List[str]:
    found: set = set()

    def _walk(e: Expr) -> None:
        if e.op == "damp_mix" and e.val is not None:
            found.add(str(e.val))
        elif e.op in ("macro_call", "fixpoint") and lib is not None and str(e.val) in lib.macros:
            _walk(lib.macros[str(e.val)].body)
        for a in e.args:
            _walk(a)

    _walk(expr)
    return sorted(found)


def expr_atomic_ops(expr: Expr, lib: Optional[GranularLibrary] = None) -> int:
    """Count non-leaf elementary operations (granularity `g`) in DAG `expr`."""
    seen: set = set()
    ops = 0

    def _walk(e: Expr) -> None:
        nonlocal ops
        if e in seen:
            return
        seen.add(e)
        if e.op == "macro_call" and lib is not None and str(e.val) in lib.macros:
            _walk(lib.macros[str(e.val)].instantiate(e.args))
            return
        if e.op == "fixpoint" and lib is not None and str(e.val) in lib.macros:
            ops += 1 + expr_atomic_ops(lib.macros[str(e.val)].body, lib)
            for a in e.args:
                _walk(a)
            return
        if e.args:
            ops += 1
        for a in e.args:
            _walk(a)

    _walk(expr)
    return ops


def expr_atomic_size(expr: Expr, lib: Optional[GranularLibrary] = None) -> int:
    """DAG-deduplicated total atomic AST nodes (leaves + ops), expanding macros/fixpoints."""
    seen: set = set()
    extra = 0

    def _walk(e: Expr) -> None:
        nonlocal extra
        if e in seen:
            return
        seen.add(e)
        if e.op == "macro_call" and lib is not None and str(e.val) in lib.macros:
            _walk(lib.macros[str(e.val)].instantiate(e.args))
            return
        if e.op == "fixpoint" and lib is not None and str(e.val) in lib.macros:
            extra += 1 + expr_atomic_size(lib.macros[str(e.val)].body, lib)
            for a in e.args:
                _walk(a)
            return
        for a in e.args:
            _walk(a)

    _walk(expr)
    return len(seen) + extra


def expr_atomic_bits(expr: Expr, lib: Optional[GranularLibrary] = None) -> float:
    return ATOMIC_OP_BITS * float(expr_atomic_size(expr, lib))


def expr_compressed_bits(expr: Expr, lib: Optional[GranularLibrary] = None) -> float:
    total_uses = float(ATOMIC_VOCAB_SIZE)
    if lib is not None and lib.macros:
        total_uses += float(sum(max(1, m.usage_count) for m in lib.macros.values()))
    seen: set = set()
    bits = 0.0

    def _walk(e: Expr) -> None:
        nonlocal bits
        if e in seen:
            return
        seen.add(e)
        if e.op == "macro_call" and lib is not None and str(e.val) in lib.macros:
            p = float(max(1, lib.macros[str(e.val)].usage_count)) / total_uses
            bits += -math.log2(max(p, 1e-6))
            for a in e.args:
                _walk(a)
            return
        if e.op == "fixpoint" and lib is not None and str(e.val) in lib.macros:
            p = float(max(1, lib.macros[str(e.val)].usage_count)) / total_uses
            bits += -math.log2(max(p, 1e-6)) + 1.0
            for a in e.args:
                _walk(a)
            return
        bits += ATOMIC_OP_BITS
        for a in e.args:
            _walk(a)

    _walk(expr)
    return float(bits)


def expr_hop_depth(expr: Expr, lib: Optional[GranularLibrary] = None) -> int:
    if expr.op == "fixpoint":
        return 999
    if expr.op == "macro_call" and lib is not None and str(expr.val) in lib.macros:
        return expr_hop_depth(lib.macros[str(expr.val)].instantiate(expr.args), lib)
    cd = max((expr_hop_depth(a, lib) for a in expr.args), default=0)
    if expr.op in ("nbr_any", "nbr_sum", "nbr_mean", "nbr_max"):
        return cd + 1 if cd < 999 else 999
    return cd


def expr_uses_recursion(expr: Expr) -> bool:
    if expr.op == "fixpoint":
        return True
    return any(expr_uses_recursion(a) for a in expr.args)


# ---------------------------------------------------------------------------
# Fast Vectorized Executor (Scalar & 2-Channel Tuple Fields)
# ---------------------------------------------------------------------------

def _as_array(v: FieldVal) -> np.ndarray:
    if isinstance(v, tuple):
        return v[0]
    return v


def _field_max_diff(a: FieldVal, b: FieldVal) -> float:
    if isinstance(a, tuple) and isinstance(b, tuple):
        return max(
            float(np.max(np.abs(a[0] - b[0]))) if a[0].size else 0.0,
            float(np.max(np.abs(a[1] - b[1]))) if a[1].size else 0.0,
        )
    aa, bb = _as_array(a), _as_array(b)
    return float(np.max(np.abs(aa - bb))) if aa.size else 0.0


def _field_is_finite(a: FieldVal) -> bool:
    if isinstance(a, tuple):
        return bool(np.all(np.isfinite(a[0])) and np.all(np.isfinite(a[1])))
    return bool(np.all(np.isfinite(a)))


def _field_copy(a: FieldVal) -> FieldVal:
    if isinstance(a, tuple):
        return (a[0].copy(), a[1].copy())
    return a.copy()


def evaluate_expr(
    expr: Expr,
    batch: GraphBatch,
    *,
    lib: Optional[GranularLibrary] = None,
    params: Optional[Dict[str, float]] = None,
    cache: Optional[Dict[Expr, FieldVal]] = None,
    max_fix_steps: Optional[int] = None,
) -> FieldVal:
    if cache is None:
        cache = {}
    if expr in cache:
        return cache[expr]

    p_map = params or {}
    op = expr.op

    if op == "seed":
        res: FieldVal = batch.seed_mask
    elif op == "ones":
        res = np.ones(batch.n_total, dtype=np.float64)
    elif op == "zeros":
        res = np.zeros(batch.n_total, dtype=np.float64)
    elif op == "eq_seed":
        res = batch.eq_seed
    elif op == "neq_seed":
        res = 1.0 - batch.eq_seed
    elif op == "eq_state":
        res = (batch.node_states == int(expr.val)).astype(np.float64)
    elif op == "node_feat":
        j = int(expr.val)
        res = np.zeros(batch.n_total, dtype=np.float64) if (batch.node_feats is None or j >= batch.node_feats.shape[1]) else batch.node_feats[:, j]
    elif op == "pair":
        a = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        b = _as_array(evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = (a, b)
    elif op == "fst":
        v = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = v[0] if isinstance(v, tuple) else v
    elif op == "snd":
        v = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = v[1] if isinstance(v, tuple) else v
    elif op == "nbr_any":
        u = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = (batch.adj @ u > 1e-12).astype(np.float64)
    elif op == "nbr_sum":
        u = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = np.asarray(batch.adj @ u, dtype=np.float64)
    elif op == "nbr_mean":
        u = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = np.asarray(batch.adj_norm @ u, dtype=np.float64)
    elif op == "nbr_max":
        u = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = _nbr_max(batch.adj, u)
    elif op == "not":
        u = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = 1.0 - u
    elif op == "mul":
        a = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        b = _as_array(evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = a * b
    elif op == "or":
        a = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        b = _as_array(evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = np.maximum(a, b)
    elif op == "and_not":
        a = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        b = _as_array(evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = np.maximum(a - b, 0.0)
    elif op == "sub":
        a = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        b = _as_array(evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = a - b
    elif op == "damp_mix":
        src = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        prop = _as_array(evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        gamma = float(np.clip(p_map.get(str(expr.val), 0.5), 0.02, 0.96))
        res = (1.0 - gamma) * src + gamma * prop
    elif op == "sum":
        u = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = _segment_sum(u, batch.graph_offsets)
    elif op == "mean":
        u = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = _segment_sum(u, batch.graph_offsets) / np.maximum(batch.n_nodes_per_graph.astype(np.float64), 1.0)
    elif op == "max":
        u = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = _segment_max(u, batch.graph_offsets)
    elif op == "at_seed":
        u = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        valid = batch.seed_indices >= 0
        out = np.zeros(batch.n_graphs, dtype=np.float64)
        out[valid] = u[batch.seed_indices[valid]]
        res = out
    elif op == "s_mul":
        a = _as_array(evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        b = _as_array(evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps))
        res = a * b
    elif op == "macro_call":
        if lib is None or str(expr.val) not in lib.macros:
            raise KeyError(f"Unknown macro {expr.val}")
        m = lib.macros[str(expr.val)]
        arg_vals = [evaluate_expr(a, batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps) for a in expr.args]
        res = _eval_body_with_slots(m.body, arg_vals, batch, lib=lib, params=p_map, max_fix_steps=max_fix_steps)
    elif op == "fixpoint":
        if lib is None or str(expr.val) not in lib.macros:
            raise KeyError(f"Unknown fixpoint macro {expr.val}")
        m = lib.macros[str(expr.val)]
        init_val = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        ctx_vals = [evaluate_expr(a, batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps) for a in expr.args[1:]]
        step_cap = max_fix_steps if max_fix_steps is not None else max(batch.max_graph_nodes + 4, 96)
        h = _field_copy(init_val)
        for _ in range(step_cap):
            h_next = _eval_body_with_slots(m.body, [h] + ctx_vals, batch, lib=lib, params=p_map, max_fix_steps=max_fix_steps)
            if not _field_is_finite(h_next):
                break
            diff = _field_max_diff(h_next, h)
            h = h_next
            if diff < 1e-7:
                break
        res = h
    else:
        raise ValueError(f"Unknown Expr op: {op}")

    cache[expr] = res
    return res


def _eval_body_with_slots(
    body: Expr,
    slot_vals: Sequence[FieldVal],
    batch: GraphBatch,
    *,
    lib: Optional[GranularLibrary],
    params: Dict[str, float],
    max_fix_steps: Optional[int],
) -> FieldVal:
    local_cache: Dict[Expr, FieldVal] = {Expr("slot", (), idx): v for idx, v in enumerate(slot_vals)}
    return evaluate_expr(body, batch, lib=lib, params=params, cache=local_cache, max_fix_steps=max_fix_steps)


# ---------------------------------------------------------------------------
# Generalized Fixed-Point Certification (Scalar & 2-Channel Product Lattice + Banach)
# ---------------------------------------------------------------------------

def certify_fixpoint_admissibility(
    macro: GranularMacro,
    init_expr: Expr,
    ctx_exprs: Sequence[Expr],
    batch: GraphBatch,
    *,
    lib: Optional[GranularLibrary] = None,
    params: Optional[Dict[str, float]] = None,
) -> Tuple[bool, str, float]:
    """Certify convergence soundness of iterating ANY compound block `macro` of granularity `g`.

    Supports:
      - 'tarski_lattice': scalar monotone inflationary on [0, 1]^|V|
      - 'tarski_tuple': 2-channel coupled monotone inflationary on [0, 1]^|V| x [0, 1]^|V|
        (product-lattice Knaster-Tarski theorem -> exact finite convergence in <= 2|V| steps!)
      - 'banach_contraction': empirical contraction ratio < 0.97 with bounded norm
      - 'none': non-convergent / divergent / collapsing-to-trivial (INADMISSIBLE)
    """
    p_map = params or {}
    h0 = evaluate_expr(init_expr, batch, lib=lib, params=p_map)
    ctx_vals = [evaluate_expr(a, batch, lib=lib, params=p_map) for a in ctx_exprs]

    def _to_channels(v: FieldVal) -> List[np.ndarray]:
        return [v[0], v[1]] if isinstance(v, tuple) else [v]

    h = _field_copy(h0)
    ch0 = _to_channels(h)
    is_tuple = isinstance(h, tuple)
    is_01 = all(bool(np.all((c >= -1e-9) & (c <= 1.0 + 1e-9))) for c in ch0)
    is_mono_inc = True
    max_norm = max(float(np.max(np.abs(c))) if c.size else 1.0 for c in ch0)
    diffs: List[float] = []

    for _ in range(12):
        h_next = _eval_body_with_slots(macro.body, [h] + ctx_vals, batch, lib=lib, params=p_map, max_fix_steps=None)
        if not _field_is_finite(h_next):
            return False, "none", float("inf")
        ch_cur = _to_channels(h)
        ch_nxt = _to_channels(h_next)
        if len(ch_cur) != len(ch_nxt):
            return False, "none", float("inf")
        if any(float(np.max(np.abs(c))) > max(1e4, 1e3 * max_norm + 10.0) for c in ch_nxt):
            return False, "none", float("inf")
        if not all(bool(np.all((c >= -1e-9) & (c <= 1.0 + 1e-9))) for c in ch_nxt):
            is_01 = False
        if not all(bool(np.all(cn >= cc - 1e-9)) for cc, cn in zip(ch_cur, ch_nxt)):
            is_mono_inc = False
        d = _field_max_diff(h_next, h)
        diffs.append(d)
        h = h_next
        if d < 1e-9:
            break

    if is_01 and is_mono_inc:
        return True, ("tarski_tuple" if is_tuple else "tarski_lattice"), (diffs[-1] if diffs else 0.0)

    ratios = [diffs[k] / diffs[k - 1] for k in range(1, len(diffs)) if diffs[k - 1] > 1e-10]
    if diffs and diffs[-1] < 1e-7:
        # Reject collapsing-to-zero fixed points (e.g. un-damped Laplacian L^k -> 0!)
        final_std = max(float(np.std(c)) for c in _to_channels(h))
        if final_std < 1e-7:
            return False, "none", 0.0
        return True, "banach_contraction", 0.0
    if len(ratios) >= 2 and max(ratios[-2:]) < 0.97 and diffs[-1] < diffs[0]:
        final_std = max(float(np.std(c)) for c in _to_channels(h))
        if final_std < 1e-7:
            return False, "none", float(max(ratios[-2:]))
        return True, "banach_contraction", float(max(ratios[-2:]))

    return False, "none", float(ratios[-1]) if ratios else float("inf")


# ---------------------------------------------------------------------------
# Arbitrary-Granularity DAG Repetition Detector & Anti-Unification Compressor
# ---------------------------------------------------------------------------

def _extract_template_and_ctx(outer: Expr, inner: Expr) -> Optional[Tuple[Expr, Tuple[Expr, ...]]]:
    if outer == inner or not contains_subexpr(outer, inner):
        return None
    ctx_list: List[Expr] = []
    ctx_map: Dict[Expr, int] = {}

    def _abs(e: Expr) -> Expr:
        if e == inner:
            return Expr("slot", (), 0)
        if e.op in ("eq_seed", "neq_seed", "eq_state", "seed", "node_feat") and not e.args:
            if e not in ctx_map:
                ctx_map[e] = len(ctx_list) + 1
                ctx_list.append(e)
            return Expr("slot", (), ctx_map[e])
        if not e.args:
            return e
        return Expr(e.op, tuple(_abs(a) for a in e.args), e.val)

    return _abs(outer), tuple(ctx_list)


def detect_arbitrary_granularity_repetitions(
    expr: Expr,
    lib: Optional[GranularLibrary] = None,
) -> List[Tuple[Expr, Expr, Expr, Tuple[Expr, ...], int, int]]:
    """Detect repeated compound subgraphs `B(B(...(h0)...))` of ANY granularity `g >= 1`!

    Works uniformly for single-hop (`g=1..3`), multi-hop bridges (`g=4..5`), Laplacian (`g=2`),
    and 2-channel coupled state pairs (`g=6..10`).
    Returns `(outer_chain, body, base_init, ctx_args, repeat_count, granularity)`.
    """
    expanded = expand_macros(expr, lib)
    found: List[Tuple[Expr, Expr, Expr, Tuple[Expr, ...], int, int]] = []
    seen_keys: set = set()

    def _collect(e: Expr, out: List[Expr]) -> None:
        if not e.is_scalar():
            out.append(e)
        for a in e.args:
            _collect(a, out)

    all_nodes: List[Expr] = []
    _collect(expanded, all_nodes)

    for node in all_nodes:
        sub_nodes: List[Expr] = []
        for a in node.args:
            _collect(a, sub_nodes)
        for mid in sub_nodes:
            if mid == node or expr_atomic_ops(mid) < 1:
                continue
            ext = _extract_template_and_ctx(node, mid)
            if ext is None:
                continue
            body, ctx = ext
            if expr_hop_depth(body) == 0:
                continue
            mid_subs: List[Expr] = []
            for a in mid.args:
                _collect(a, mid_subs)
            for base in mid_subs:
                if base == mid:
                    continue
                if substitute_slots(body, (base,) + ctx) == mid:
                    cur = base
                    k = 2
                    while True:
                        csubs: List[Expr] = []
                        for a in cur.args:
                            _collect(a, csubs)
                        mp = None
                        for prev in csubs:
                            if prev != cur and substitute_slots(body, (prev,) + ctx) == cur:
                                mp = prev
                                break
                        if mp is None:
                            break
                        cur = mp
                        k += 1
                    g = expr_atomic_ops(body)
                    key = (node, body, cur, ctx)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        found.append((node, body, cur, ctx, k, g))
                    break

    # Prefer deepest repeat count, then highest compression (most ops captured per repeat)
    found.sort(key=lambda t: (-t[4], -t[5]))
    return found


def anti_unify(e1: Expr, e2: Expr) -> Tuple[Expr, List[Tuple[Expr, Expr]]]:
    """Plotkin anti-unification (least general generalization) of two AST fragments."""
    pairs: List[Tuple[Expr, Expr]] = []
    p2s: Dict[Tuple[Expr, Expr], int] = {}

    def _au(a: Expr, b: Expr) -> Expr:
        if a == b:
            return a
        if a.op == b.op and a.val == b.val and len(a.args) == len(b.args) and len(a.args) > 0:
            return Expr(a.op, tuple(_au(x, y) for x, y in zip(a.args, b.args)), a.val)
        key = (a, b)
        if key not in p2s:
            p2s[key] = len(pairs)
            pairs.append(key)
        return Expr("slot", (), p2s[key])

    return _au(e1, e2), pairs


# ---------------------------------------------------------------------------
# Executable Parameterized Computational Graph (Parameters on a Leash!)
# ---------------------------------------------------------------------------

@dataclass
class ComputationalGraph:
    branches: Tuple[Expr, ...]
    weights: np.ndarray
    bias: np.ndarray
    internal_params: Dict[str, float] = field(default_factory=dict)
    lib: GranularLibrary = field(default_factory=GranularLibrary)
    l2_readout: float = 1e-4
    l2_internal: float = 0.02
    name: str = ""

    def design_matrix(self, batch: GraphBatch, params_override: Optional[Dict[str, float]] = None) -> np.ndarray:
        p = self.internal_params if params_override is None else params_override
        cache: Dict[Expr, FieldVal] = {}
        if not self.branches:
            return np.zeros((batch.n_graphs, 0), dtype=np.float64)
        cols = [_as_array(evaluate_expr(b, batch, lib=self.lib, params=p, cache=cache)) for b in self.branches]
        return np.column_stack(cols)

    def predict(self, batch: GraphBatch) -> np.ndarray:
        X = self.design_matrix(batch)
        if X.shape[1] == 0:
            return np.full(batch.n_graphs, float(self.bias[0]), dtype=np.float64)
        return X @ self.weights + float(self.bias[0])

    def uses_recursion(self) -> bool:
        return any(expr_uses_recursion(b) for b in self.branches)

    def max_hop_depth(self) -> int:
        return max((expr_hop_depth(b, self.lib) for b in self.branches), default=0)

    def atomic_bits(self) -> float:
        return float(sum(expr_atomic_bits(b, self.lib) for b in self.branches))

    def compressed_bits(self) -> float:
        return float(sum(expr_compressed_bits(b, self.lib) for b in self.branches))

    def describe(self) -> str:
        if not self.branches:
            return f"const({float(self.bias[0]):+.4f})"
        parts = [f"{float(w):+.4f}*{b.pretty()}" for b, w in zip(self.branches, self.weights)]
        if abs(float(self.bias[0])) > 1e-4:
            parts.append(f"{float(self.bias[0]):+.4f}")
        p_str = (" {" + ", ".join(f"{k}={v:.4f}" for k, v in sorted(self.internal_params.items())) + "}") if self.internal_params else ""
        return " ".join(parts) + p_str


def fit_leashed_graph(
    branches: Sequence[Expr],
    batch: GraphBatch,
    y: np.ndarray,
    *,
    lib: Optional[GranularLibrary] = None,
    l2_readout: float = 1e-4,
    l2_internal: float = 0.02,
) -> ComputationalGraph:
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    lib_ref = lib if lib is not None else GranularLibrary()
    br_tuple = tuple(branches)

    param_keys: List[str] = []
    for b in br_tuple:
        for k in expr_param_names(b, lib_ref):
            if k not in param_keys:
                param_keys.append(k)

    def _solve_lin(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        n, k = X.shape
        if k == 0:
            b0 = float(np.mean(y_arr))
            return np.zeros(0), np.array([b0]), float(np.mean((y_arr - b0) ** 2))
        xm = np.mean(X, axis=0)
        ym = float(np.mean(y_arr))
        Xc = X - xm
        yc = y_arr - ym
        A = Xc.T @ Xc + float(l2_readout) * np.eye(k)
        try:
            w = np.linalg.solve(A, Xc.T @ yc)
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(A, Xc.T @ yc, rcond=None)[0]
        b0 = ym - float(xm @ w)
        mse = float(np.mean((y_arr - (X @ w + b0)) ** 2))
        if mse < 1e-4 and n > k + 2:
            Xa = np.column_stack([X, np.ones(n)])
            wb, *_ = np.linalg.lstsq(Xa, y_arr, rcond=None)
            m_ols = float(np.mean((y_arr - Xa @ wb) ** 2))
            if m_ols < mse:
                w, b0, mse = wb[:-1], float(wb[-1]), m_ols
                if abs(b0) < 1e-7:
                    b0 = 0.0
        return w, np.array([b0]), mse + float(l2_readout) * float(np.sum(w ** 2)) / max(n, 1)

    best_params = {k: 0.5 for k in param_keys}

    def _eval(pd: Dict[str, float]) -> Tuple[float, np.ndarray, np.ndarray]:
        cache: Dict[Expr, FieldVal] = {}
        X = np.column_stack([_as_array(evaluate_expr(b, batch, lib=lib_ref, params=pd, cache=cache)) for b in br_tuple]) if br_tuple else np.zeros((batch.n_graphs, 0))
        if not np.all(np.isfinite(X)):
            return 1e18, np.zeros(len(br_tuple)), np.zeros(1)
        w, b0, loss = _solve_lin(X)
        pen = float(l2_internal) * sum((pd[k] - 0.5) ** 2 for k in param_keys) / max(len(y_arr), 1)
        return loss + pen, w, b0

    best_obj, best_w, best_b = _eval(best_params)
    if param_keys:
        for k in param_keys:
            for val in np.linspace(0.08, 0.92, 11):
                cand = dict(best_params); cand[k] = float(val)
                obj, w, b0 = _eval(cand)
                if obj < best_obj:
                    best_obj, best_w, best_b, best_params = obj, w, b0, cand
            lo, hi = max(0.02, best_params[k] - 0.09), min(0.96, best_params[k] + 0.09)
            for _ in range(10):
                m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
                c1, c2 = dict(best_params), dict(best_params)
                c1[k], c2[k] = float(m1), float(m2)
                o1, w1, b1 = _eval(c1)
                o2, w2, b2 = _eval(c2)
                if o1 < o2:
                    hi = m2
                    if o1 < best_obj:
                        best_obj, best_w, best_b, best_params = o1, w1, b1, c1
                else:
                    lo = m1
                    if o2 < best_obj:
                        best_obj, best_w, best_b, best_params = o2, w2, b2, c2

    return ComputationalGraph(br_tuple, best_w, best_b, best_params, lib_ref, l2_readout, l2_internal)
