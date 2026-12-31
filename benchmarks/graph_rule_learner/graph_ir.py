"""Domain-independent computational graph IR, executor, and DAG motif compressor.

Strict anti-shortcut invariant:
  The atomic instruction set contains ONLY single-hop local graph propagation
  (NbrAny, NbrSum, NbrMean, NbrMax), local node algebra (Mul, Or, AndNot, Not,
  Sub, DampMix), atomic leaves (Seed, Ones, EqSeed, NeqSeed, EqState, NodeFeat),
  and scalar graph reductions (ReduceSum, ReduceMean, ReduceMax, AtSeed).

  NO BFS, NO connected-component flood-fill, NO multi-hop walk, and NO closure
  primitive is supplied in the initial basis. Reusable subgraphs (MacroDef /
  MacroCall) and recursion (FixPoint) are synthesized ONLY when SAN detects
  repeated isomorphic computational subgraphs in discovered DAGs and certifies
  fixed-point convergence (Knaster-Tarski inflationary lattice or Banach
  contraction).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
from scipy import sparse


# ---------------------------------------------------------------------------
# Generic attributed graph batch (arbitrary sizes & topologies)
# ---------------------------------------------------------------------------

@dataclass
class GraphInstance:
    """A single attributed undirected/directed graph."""
    n_nodes: int
    edges: List[Tuple[int, int]]  # undirected pairs (u, v) or directed edges
    node_states: np.ndarray       # shape (n_nodes,), int64 discrete states (or zeros)
    seed: int = -1                # seed node index, or -1 if whole-graph problem
    node_feats: Optional[np.ndarray] = None  # shape (n_nodes, d_cont), float64
    context: int = 0              # optional regime/context id (0 or 1)
    undirected: bool = True
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphBatch:
    """Vectorized block-diagonal representation of a batch of variable-size graphs."""
    n_graphs: int
    n_total: int
    adj: sparse.csr_matrix          # (n_total, n_total), float64
    adj_norm: sparse.csr_matrix     # D^{-1} A, (n_total, n_total), float64
    graph_id: np.ndarray            # (n_total,), int64 in [0, n_graphs)
    graph_offsets: np.ndarray       # (n_graphs + 1,), int64
    n_nodes_per_graph: np.ndarray   # (n_graphs,), int64
    node_states: np.ndarray         # (n_total,), int64
    seed_mask: np.ndarray           # (n_total,), float64 in {0, 1}
    seed_indices: np.ndarray        # (n_graphs,), int64 global node index (-1 if none)
    eq_seed: np.ndarray             # (n_total,), float64 in {0, 1}
    has_seed: bool
    observed_states: Tuple[int, ...]
    node_feats: Optional[np.ndarray]  # (n_total, d_cont), float64 or None
    context: np.ndarray             # (n_graphs,), int64
    max_graph_nodes: int
    instances: Optional[List[GraphInstance]] = None

    @classmethod
    def from_instances(
        cls,
        instances: Sequence[GraphInstance],
        *,
        observed_states: Optional[Sequence[int]] = None,
        keep_instances: bool = False,
    ) -> "GraphBatch":
        n_graphs = len(instances)
        if n_graphs == 0:
            raise ValueError("GraphBatch requires at least one GraphInstance")
        offsets = np.zeros(n_graphs + 1, dtype=np.int64)
        n_nodes_arr = np.empty(n_graphs, dtype=np.int64)
        for idx, g in enumerate(instances):
            n_nodes_arr[idx] = int(g.n_nodes)
            offsets[idx + 1] = offsets[idx] + int(g.n_nodes)
        n_total = int(offsets[-1])

        rows: List[int] = []
        cols: List[int] = []
        graph_id = np.empty(n_total, dtype=np.int64)
        node_states = np.empty(n_total, dtype=np.int64)
        seed_mask = np.zeros(n_total, dtype=np.float64)
        seed_indices = np.full(n_graphs, -1, dtype=np.int64)
        eq_seed = np.zeros(n_total, dtype=np.float64)
        context = np.zeros(n_graphs, dtype=np.int64)
        has_seed = any(g.seed >= 0 for g in instances)

        d_cont = 0
        for g in instances:
            if g.node_feats is not None:
                d_cont = int(np.atleast_2d(g.node_feats).shape[1])
                break
        node_feats = np.zeros((n_total, d_cont), dtype=np.float64) if d_cont > 0 else None

        for idx, g in enumerate(instances):
            off = int(offsets[idx])
            n = int(g.n_nodes)
            graph_id[off : off + n] = idx
            st = np.asarray(g.node_states, dtype=np.int64).ravel()
            node_states[off : off + n] = st
            context[idx] = int(g.context)
            if g.seed >= 0:
                s_glob = off + int(g.seed)
                seed_mask[s_glob] = 1.0
                seed_indices[idx] = s_glob
                eq_seed[off : off + n] = (st == st[int(g.seed)]).astype(np.float64)
            if node_feats is not None and g.node_feats is not None:
                nf = np.asarray(g.node_feats, dtype=np.float64)
                if nf.ndim == 1:
                    nf = nf[:, None]
                node_feats[off : off + n, : nf.shape[1]] = nf
            for u, v in g.edges:
                rows.append(off + int(u))
                cols.append(off + int(v))
                if g.undirected and u != v:
                    rows.append(off + int(v))
                    cols.append(off + int(u))

        if rows:
            data = np.ones(len(rows), dtype=np.float64)
            adj = sparse.coo_matrix((data, (rows, cols)), shape=(n_total, n_total)).tocsr()
            adj.data[:] = 1.0  # simple graph (deduplicate parallel edges)
        else:
            adj = sparse.csr_matrix((n_total, n_total), dtype=np.float64)

        deg = np.asarray(adj.sum(axis=1)).ravel()
        inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)
        adj_norm = sparse.diags(inv_deg) @ adj

        if observed_states is None:
            obs_st = tuple(sorted(int(s) for s in np.unique(node_states)))
        else:
            obs_st = tuple(int(s) for s in observed_states)

        return cls(
            n_graphs=n_graphs,
            n_total=n_total,
            adj=adj,
            adj_norm=adj_norm.tocsr(),
            graph_id=graph_id,
            graph_offsets=offsets,
            n_nodes_per_graph=n_nodes_arr,
            node_states=node_states,
            seed_mask=seed_mask,
            seed_indices=seed_indices,
            eq_seed=eq_seed,
            has_seed=has_seed,
            observed_states=obs_st,
            node_feats=node_feats,
            context=context,
            max_graph_nodes=int(np.max(n_nodes_arr)),
            instances=list(instances) if keep_instances else None,
        )

    def subset(self, indices: Sequence[int]) -> "GraphBatch":
        if self.instances is not None:
            return GraphBatch.from_instances(
                [self.instances[int(i)] for i in indices],
                observed_states=self.observed_states,
                keep_instances=True,
            )
        # Reconstruct from packed arrays if instances not kept
        insts: List[GraphInstance] = []
        coo = self.adj.tocoo()
        # Group edges by graph_id
        edge_map: Dict[int, List[Tuple[int, int]]] = {int(i): [] for i in indices}
        idx_set = set(int(i) for i in indices)
        for u, v in zip(coo.row, coo.col):
            gid = int(self.graph_id[u])
            if gid in idx_set and u <= v:
                off = int(self.graph_offsets[gid])
                edge_map[gid].append((int(u) - off, int(v) - off))
        for i in indices:
            gid = int(i)
            off = int(self.graph_offsets[gid])
            n = int(self.n_nodes_per_graph[gid])
            s_glob = int(self.seed_indices[gid])
            nf = None if self.node_feats is None else self.node_feats[off : off + n].copy()
            insts.append(GraphInstance(
                n_nodes=n,
                edges=edge_map[gid],
                node_states=self.node_states[off : off + n].copy(),
                seed=(s_glob - off) if s_glob >= 0 else -1,
                node_feats=nf,
                context=int(self.context[gid]),
                undirected=True,
            ))
        return GraphBatch.from_instances(insts, observed_states=self.observed_states, keep_instances=False)


# ---------------------------------------------------------------------------
# Typed Computational Graph AST (Immutable, Hashable, Canonical)
# ---------------------------------------------------------------------------

# Base atomic operator vocabulary size for MDL bit accounting
ATOMIC_VOCAB_SIZE = 16
ATOMIC_OP_BITS = math.log2(ATOMIC_VOCAB_SIZE)


@dataclass(frozen=True)
class Expr:
    """Immutable node in a computational graph DAG.

    `op` identifies the operation:
      Leaves (NodeField):
        - 'seed', 'ones', 'eq_seed', 'neq_seed', 'eq_state' (val=int), 'node_feat' (val=int)
      Single-hop local graph ops (NodeField -> NodeField):
        - 'nbr_any', 'nbr_sum', 'nbr_mean', 'nbr_max'
      Local elementwise ops (NodeField -> NodeField):
        - 'not' (1 arg)
        - 'mul', 'or', 'and_not', 'sub' (2 args)
        - 'damp_mix' (2 args: src, prop; val=param_key str, default gamma in (0, 1))
      Scalar readout reductions (NodeField -> GraphScalar):
        - 'sum', 'mean', 'max', 'at_seed'
      Scalar binary combinations (GraphScalar -> GraphScalar):
        - 's_mul'
      Macro / Abstraction / Recursion nodes (ONLY synthesized by self-abstraction):
        - 'slot' (val=int slot index inside a MacroDef body)
        - 'macro_call' (val=macro_id str, args=tuple of Expr arguments)
        - 'fixpoint' (val=macro_id str, args=(init_expr, *ctx_args))
    """
    op: str
    args: Tuple["Expr", ...] = ()
    val: Any = None

    def is_scalar(self) -> bool:
        return self.op in ("sum", "mean", "max", "at_seed", "s_mul")

    def pretty(self) -> str:
        if self.op in ("seed", "ones", "eq_seed", "neq_seed"):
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
            a = ", ".join(x.pretty() for x in self.args)
            return f"{self.val}({a})"
        if self.op == "fixpoint":
            a = ", ".join(x.pretty() for x in self.args)
            return f"Fix[{self.val}]({a})"
        a = ", ".join(x.pretty() for x in self.args)
        return f"{self.op}({a})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op": self.op,
            "args": [a.to_dict() for a in self.args],
            "val": self.val,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Expr":
        return cls(
            op=str(d["op"]),
            args=tuple(cls.from_dict(a) for a in d.get("args", ())),
            val=d.get("val", None),
        )


@dataclass
class MacroDef:
    """A self-abstracted reusable computational subgraph discovered from repetition or anti-unification.

    Slot 0 (`Expr('slot', (), 0)`) is the primary state argument `H` when `is_endomorphism=True`.
    Additional slots `$1, $2, ...` are context arguments (e.g., node masks or source fields).
    """
    macro_id: str
    body: Expr
    n_slots: int
    is_endomorphism: bool = True
    is_fixpoint_admissible: bool = False
    convergence_mode: str = "none"  # 'tarski_lattice', 'banach_contraction', or 'none'
    uses_param: Optional[str] = None
    usage_count: int = 1
    origin: str = "repetition"  # 'repetition' or 'anti_unification'

    def instantiate(self, args: Sequence[Expr]) -> Expr:
        if len(args) != self.n_slots:
            raise ValueError(f"Macro {self.macro_id} expects {self.n_slots} args, got {len(args)}")
        return substitute_slots(self.body, args)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "macro_id": self.macro_id,
            "body": self.body.to_dict(),
            "n_slots": self.n_slots,
            "is_endomorphism": self.is_endomorphism,
            "is_fixpoint_admissible": self.is_fixpoint_admissible,
            "convergence_mode": self.convergence_mode,
            "uses_param": self.uses_param,
            "usage_count": self.usage_count,
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MacroDef":
        return cls(
            macro_id=str(d["macro_id"]),
            body=Expr.from_dict(d["body"]),
            n_slots=int(d["n_slots"]),
            is_endomorphism=bool(d.get("is_endomorphism", True)),
            is_fixpoint_admissible=bool(d.get("is_fixpoint_admissible", False)),
            convergence_mode=str(d.get("convergence_mode", "none")),
            uses_param=d.get("uses_param", None),
            usage_count=int(d.get("usage_count", 1)),
            origin=str(d.get("origin", "repetition")),
        )


@dataclass
class MacroLibrary:
    """Mutable or frozen library of self-abstracted computational subgraphs."""
    macros: Dict[str, MacroDef] = field(default_factory=dict)

    def add(self, m: MacroDef) -> str:
        # Deduplicate by canonical body
        for mid, existing in self.macros.items():
            if existing.body == m.body and existing.n_slots == m.n_slots:
                existing.usage_count += max(1, m.usage_count)
                if m.is_fixpoint_admissible:
                    existing.is_fixpoint_admissible = True
                    existing.convergence_mode = m.convergence_mode
                return mid
        self.macros[m.macro_id] = m
        return m.macro_id

    def clone(self) -> "MacroLibrary":
        return MacroLibrary({k: MacroDef.from_dict(v.to_dict()) for k, v in self.macros.items()})

    def library_mdl_bits(self) -> float:
        """Description length in bits of all macro definitions in the library."""
        return float(sum(expr_atomic_bits(m.body) for m in self.macros.values()))

    def to_dict(self) -> Dict[str, Any]:
        return {k: v.to_dict() for k, v in self.macros.items()}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MacroLibrary":
        return cls({k: MacroDef.from_dict(v) for k, v in d.items()})


# ---------------------------------------------------------------------------
# AST Manipulation, Description Length, and Subgraph Expansion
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


def expand_macros(expr: Expr, lib: Optional[MacroLibrary]) -> Expr:
    """Expand all non-recursive MacroCall nodes into atomic expressions (leaves FixPoint intact)."""
    if lib is None:
        return expr
    if expr.op == "macro_call":
        m = lib.macros[str(expr.val)]
        expanded_args = tuple(expand_macros(a, lib) for a in expr.args)
        return expand_macros(m.instantiate(expanded_args), lib)
    if not expr.args:
        return expr
    return Expr(expr.op, tuple(expand_macros(a, lib) for a in expr.args), expr.val)


def expr_param_names(expr: Expr, lib: Optional[MacroLibrary] = None) -> List[str]:
    """Return sorted list of distinct internal trainable parameter keys inside `expr`."""
    found: set = set()

    def _walk(e: Expr) -> None:
        if e.op == "damp_mix" and e.val is not None:
            found.add(str(e.val))
        elif e.op in ("macro_call", "fixpoint") and lib is not None and str(e.val) in lib.macros:
            m = lib.macros[str(e.val)]
            _walk(m.body)
        for a in e.args:
            _walk(a)

    _walk(expr)
    return sorted(found)


def expr_atomic_size(expr: Expr, lib: Optional[MacroLibrary] = None) -> int:
    """Count atomic AST nodes (DAG-deduplicated per expression).

    If `expr` contains `MacroCall` or `FixPoint`, uncompressed atomic accounting
    expands each macro body (plus 1 recursion operator node for `FixPoint`) so
    two-part MDL (`L_lib + L_compressed` vs `L_atomic`) is exact.
    """
    seen: set = set()
    extra_nodes = 0

    def _walk(e: Expr) -> None:
        nonlocal extra_nodes
        if e in seen:
            return
        seen.add(e)
        if e.op == "macro_call" and lib is not None and str(e.val) in lib.macros:
            _walk(lib.macros[str(e.val)].instantiate(e.args))
            return
        if e.op == "fixpoint" and lib is not None and str(e.val) in lib.macros:
            # Uncompressed fixpoint must inline the macro body + 1 fixpoint binder
            extra_nodes += 1 + expr_atomic_size(lib.macros[str(e.val)].body, lib)
            for a in e.args:
                _walk(a)
            return
        for a in e.args:
            _walk(a)

    _walk(expr)
    return len(seen) + extra_nodes


def expr_atomic_bits(expr: Expr, lib: Optional[MacroLibrary] = None) -> float:
    """Raw atomic description length in bits (without shared cross-problem library)."""
    return ATOMIC_OP_BITS * float(expr_atomic_size(expr, lib))


def expr_compressed_bits(expr: Expr, lib: Optional[MacroLibrary] = None) -> float:
    """Two-part MDL code length in bits of `expr` GIVEN library `lib`."""
    total_uses = 1.0
    if lib is not None and lib.macros:
        total_uses = float(sum(max(1, m.usage_count) for m in lib.macros.values())) + float(ATOMIC_VOCAB_SIZE)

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
            bits += -math.log2(max(p, 1e-6)) + 1.0  # 1 bit for recursion wrapper
            for a in e.args:
                _walk(a)
            return
        bits += ATOMIC_OP_BITS
        for a in e.args:
            _walk(a)

    _walk(expr)
    return float(bits)


def expr_hop_depth(expr: Expr, lib: Optional[MacroLibrary] = None) -> int:
    """Maximum number of sequential single-hop neighbor propagations (returns 999 for FixPoint)."""
    if expr.op == "fixpoint":
        return 999
    if expr.op == "macro_call" and lib is not None and str(expr.val) in lib.macros:
        return expr_hop_depth(lib.macros[str(expr.val)].instantiate(expr.args), lib)
    child_d = max((expr_hop_depth(a, lib) for a in expr.args), default=0)
    if expr.op in ("nbr_any", "nbr_sum", "nbr_mean", "nbr_max"):
        return child_d + 1 if child_d < 999 else 999
    return child_d


def expr_uses_recursion(expr: Expr) -> bool:
    if expr.op == "fixpoint":
        return True
    return any(expr_uses_recursion(a) for a in expr.args)


# ---------------------------------------------------------------------------
# Fast Vectorized Executor (with DAG memoization & convergence certification)
# ---------------------------------------------------------------------------

def _nbr_max(adj: sparse.csr_matrix, h: np.ndarray) -> np.ndarray:
    """Exact 1-hop neighbor max over CSR adjacency (0.0 for isolated nodes)."""
    n = adj.shape[0]
    out = np.zeros(n, dtype=np.float64)
    indptr = adj.indptr
    indices = adj.indices
    # Fast vectorized segment max using np.maximum.reduceat on non-empty rows
    deg = np.diff(indptr)
    nonempty = np.where(deg > 0)[0]
    if len(nonempty) == 0:
        return out
    starts = indptr[nonempty]
    # Note: reduceat operates on contiguous slices in `indices`
    # If all rows are nonempty, starts is exact; if some rows are empty, indptr[nonempty]
    # still starts each nonempty row's slice, and since empty rows have length 0,
    # indptr[nonempty[k+1]] == indptr[nonempty[k]] + deg[nonempty[k]]!
    vals = h[indices]
    out[nonempty] = np.maximum.reduceat(vals, starts)
    return out


def _segment_sum(vals: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    return np.add.reduceat(vals, offsets[:-1])


def _segment_max(vals: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    return np.maximum.reduceat(vals, offsets[:-1])


def evaluate_expr(
    expr: Expr,
    batch: GraphBatch,
    *,
    lib: Optional[MacroLibrary] = None,
    params: Optional[Dict[str, float]] = None,
    cache: Optional[Dict[Expr, np.ndarray]] = None,
    max_fix_steps: Optional[int] = None,
) -> np.ndarray:
    """Execute a computational graph expression on `batch` with DAG subexpression caching."""
    if cache is None:
        cache = {}
    if expr in cache:
        return cache[expr]

    p_map = params or {}
    op = expr.op

    if op == "seed":
        res = batch.seed_mask
    elif op == "ones":
        res = np.ones(batch.n_total, dtype=np.float64)
    elif op == "eq_seed":
        res = batch.eq_seed
    elif op == "neq_seed":
        res = 1.0 - batch.eq_seed
    elif op == "eq_state":
        res = (batch.node_states == int(expr.val)).astype(np.float64)
    elif op == "node_feat":
        j = int(expr.val)
        if batch.node_feats is None or j >= batch.node_feats.shape[1]:
            res = np.zeros(batch.n_total, dtype=np.float64)
        else:
            res = batch.node_feats[:, j]
    elif op == "nbr_any":
        u = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = (batch.adj @ u > 1e-12).astype(np.float64)
    elif op == "nbr_sum":
        u = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = np.asarray(batch.adj @ u, dtype=np.float64)
    elif op == "nbr_mean":
        u = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = np.asarray(batch.adj_norm @ u, dtype=np.float64)
    elif op == "nbr_max":
        u = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = _nbr_max(batch.adj, u)
    elif op == "not":
        u = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = 1.0 - u
    elif op == "mul":
        a = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        b = evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = a * b
    elif op == "or":
        a = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        b = evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = np.maximum(a, b)
    elif op == "and_not":
        a = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        b = evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = np.maximum(a - b, 0.0)
    elif op == "sub":
        a = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        b = evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = a - b
    elif op == "damp_mix":
        src = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        prop = evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        gamma = float(np.clip(p_map.get(str(expr.val), 0.5), 0.02, 0.96))
        res = (1.0 - gamma) * src + gamma * prop
    elif op == "sum":
        u = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = _segment_sum(u, batch.graph_offsets)
    elif op == "mean":
        u = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = _segment_sum(u, batch.graph_offsets) / np.maximum(batch.n_nodes_per_graph.astype(np.float64), 1.0)
    elif op == "max":
        u = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        res = _segment_max(u, batch.graph_offsets)
    elif op == "at_seed":
        u = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        valid = batch.seed_indices >= 0
        res = np.zeros(batch.n_graphs, dtype=np.float64)
        res[valid] = u[batch.seed_indices[valid]]
    elif op == "s_mul":
        a = evaluate_expr(expr.args[0], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
        b = evaluate_expr(expr.args[1], batch, lib=lib, params=p_map, cache=cache, max_fix_steps=max_fix_steps)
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
        step_cap = max_fix_steps if max_fix_steps is not None else max(batch.max_graph_nodes + 2, 96)
        h = init_val.copy()
        for _ in range(step_cap):
            h_next = _eval_body_with_slots(m.body, [h] + ctx_vals, batch, lib=lib, params=p_map, max_fix_steps=max_fix_steps)
            if not np.all(np.isfinite(h_next)):
                h = np.zeros_like(h)
                break
            diff = float(np.max(np.abs(h_next - h))) if h.size else 0.0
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
    slot_vals: Sequence[np.ndarray],
    batch: GraphBatch,
    *,
    lib: Optional[MacroLibrary],
    params: Dict[str, float],
    max_fix_steps: Optional[int],
) -> np.ndarray:
    """Evaluate a macro body with pre-computed slot arrays."""
    local_cache: Dict[Expr, np.ndarray] = {}
    for idx, arr in enumerate(slot_vals):
        local_cache[Expr("slot", (), idx)] = arr
    return evaluate_expr(body, batch, lib=lib, params=params, cache=local_cache, max_fix_steps=max_fix_steps)


# ---------------------------------------------------------------------------
# Autonomous DAG Self-Abstraction: Repetition Detection & Anti-Unification
# ---------------------------------------------------------------------------

def certify_fixpoint_admissibility(
    macro: MacroDef,
    init_expr: Expr,
    ctx_exprs: Sequence[Expr],
    batch: GraphBatch,
    *,
    lib: Optional[MacroLibrary] = None,
    params: Optional[Dict[str, float]] = None,
) -> Tuple[bool, str, float]:
    """Certify mathematically & empirically whether iterating `macro` converges safely.

    Returns `(admissible, mode, max_step_diff_or_ratio)`:
      - 'tarski_lattice': monotone inflationary (`h_{k+1} >= h_k`) on bounded `[0, 1]`
        (Knaster-Tarski theorem guarantees exact finite convergence in <= |V| steps).
      - 'banach_contraction': empirical Lipschitz ratio `||dh_{k+1}|| / ||dh_k|| <= 0.97`
        with bounded norm (Banach fixed-point theorem guarantees geometric convergence).
      - 'none': non-convergent / divergent (e.g. raw `nbr_sum`), recursion INADMISSIBLE.
    """
    p_map = params or {}
    h0 = evaluate_expr(init_expr, batch, lib=lib, params=p_map)
    ctx_vals = [evaluate_expr(a, batch, lib=lib, params=p_map) for a in ctx_exprs]

    h = h0.copy()
    is_bounded_01 = bool(np.all((h >= -1e-9) & (h <= 1.0 + 1e-9)))
    is_monotone_inc = True
    diffs: List[float] = []
    max_norm = float(np.max(np.abs(h))) if h.size else 1.0

    for _ in range(10):
        h_next = _eval_body_with_slots(macro.body, [h] + ctx_vals, batch, lib=lib, params=p_map, max_fix_steps=None)
        if not np.all(np.isfinite(h_next)):
            return False, "none", float("inf")
        if float(np.max(np.abs(h_next))) > max(1e4, 1e3 * max_norm + 10.0):
            return False, "none", float("inf")
        if not np.all((h_next >= -1e-9) & (h_next <= 1.0 + 1e-9)):
            is_bounded_01 = False
        if not np.all(h_next >= h - 1e-9):
            is_monotone_inc = False
        d = float(np.max(np.abs(h_next - h))) if h.size else 0.0
        diffs.append(d)
        h = h_next
        if d < 1e-9:
            break

    # 1. Knaster-Tarski lattice check (inflationary on [0, 1])
    if is_bounded_01 and is_monotone_inc:
        return True, "tarski_lattice", diffs[-1] if diffs else 0.0

    # 2. Banach contraction check (strictly shrinking step differences)
    ratios = [diffs[k] / diffs[k - 1] for k in range(1, len(diffs)) if diffs[k - 1] > 1e-10]
    if diffs and diffs[-1] < 1e-7:
        return True, "banach_contraction", 0.0
    if len(ratios) >= 2 and max(ratios[-2:]) < 0.97 and diffs[-1] < diffs[0]:
        return True, "banach_contraction", float(max(ratios[-2:]))

    return False, "none", float(ratios[-1]) if ratios else float("inf")


def _extract_template_and_ctx(outer: Expr, inner: Expr) -> Optional[Tuple[Expr, Tuple[Expr, ...]]]:
    """Express `outer` as `body(slot0=inner, slot1=c1, ...)` if `inner` appears in `outer`.

    We parameterize leaf masks/sources that sit alongside `inner` as context slots `$1, $2, ...`
    so the resulting MacroDef transfers cleanly across different masks, states, and problems!
    """
    if outer == inner or not contains_subexpr(outer, inner):
        return None
    # Replace `inner` with slot 0; collect non-trivial leaf arguments (eq_seed, eq_state, seed, node_feat) as context slots
    ctx_list: List[Expr] = []
    ctx_map: Dict[Expr, int] = {}

    def _abstract(e: Expr) -> Expr:
        if e == inner:
            return Expr("slot", (), 0)
        if e.op in ("eq_seed", "neq_seed", "eq_state", "seed", "node_feat") and not e.args:
            if e not in ctx_map:
                ctx_map[e] = len(ctx_list) + 1
                ctx_list.append(e)
            return Expr("slot", (), ctx_map[e])
        if not e.args:
            return e
        return Expr(e.op, tuple(_abstract(a) for a in e.args), e.val)

    body = _abstract(outer)
    return body, tuple(ctx_list)


def detect_repeated_endomorphisms(
    expr: Expr,
    lib: Optional[MacroLibrary] = None,
) -> List[Tuple[Expr, Expr, Expr, Tuple[Expr, ...], int]]:
    """Autonomously detect repeated isomorphic subgraphs `F(F(...(h0)...))` inside ANY DAG `expr`.

    Returns list of `(outer_chain_node, macro_body, base_init_expr, ctx_args, repeat_count)`
    where `outer_chain_node == F^{(k)}(base_init_expr; ctx_args)` with `k >= 2`.
    """
    expanded = expand_macros(expr, lib)
    found: List[Tuple[Expr, Expr, Expr, Tuple[Expr, ...], int]] = []
    seen_keys: set = set()

    def _collect_nodes(e: Expr, out: List[Expr]) -> None:
        if not e.is_scalar():
            out.append(e)
        for a in e.args:
            _collect_nodes(a, out)

    all_nodes: List[Expr] = []
    _collect_nodes(expanded, all_nodes)

    for node in all_nodes:
        # Try every strict sub-node `mid` of `node` (at depth 1..4 below `node`) as candidate F^{k-1}(h0)
        sub_nodes: List[Expr] = []
        for a in node.args:
            _collect_nodes(a, sub_nodes)
        for mid in sub_nodes:
            if mid == node or expr_atomic_size(mid) < 2:
                continue
            ext1 = _extract_template_and_ctx(node, mid)
            if ext1 is None:
                continue
            body1, ctx1 = ext1
            # Require body1 to contain at least one graph propagation op (so we don't abstract trivial identity)
            if expr_hop_depth(body1) == 0:
                continue
            # Check if `mid` itself was produced by the EXACT same template `body1` on some `base`!
            mid_subs: List[Expr] = []
            for a in mid.args:
                _collect_nodes(a, mid_subs)
            for base in mid_subs:
                if base == mid:
                    continue
                if substitute_slots(body1, (base,) + ctx1) == mid:
                    # Trace further down if k > 2
                    cur = base
                    k = 2
                    while True:
                        cur_subs: List[Expr] = []
                        for a in cur.args:
                            _collect_nodes(a, cur_subs)
                        matched_prev = None
                        for prev in cur_subs:
                            if prev != cur and substitute_slots(body1, (prev,) + ctx1) == cur:
                                matched_prev = prev
                                break
                        if matched_prev is None:
                            break
                        cur = matched_prev
                        k += 1
                    key = (node, body1, cur, ctx1)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        found.append((node, body1, cur, ctx1, k))
                    break

    # Prefer deepest repeat count, then smallest body (most compressed macro)
    found.sort(key=lambda t: (-t[4], expr_atomic_size(t[1])))
    return found


def anti_unify(e1: Expr, e2: Expr) -> Tuple[Expr, List[Tuple[Expr, Expr]]]:
    """Plotkin anti-unification (least general generalization) of two computational subgraphs.

    Shared structure is preserved verbatim; differing subexpressions become numbered slots `$0, $1, ...`
    with consistent variable binding whenever the same `(a, b)` pair recurs.
    """
    subst_pairs: List[Tuple[Expr, Expr]] = []
    pair_to_slot: Dict[Tuple[Expr, Expr], int] = {}

    def _au(a: Expr, b: Expr) -> Expr:
        if a == b:
            return a
        if a.op == b.op and a.val == b.val and len(a.args) == len(b.args) and len(a.args) > 0:
            return Expr(a.op, tuple(_au(x, y) for x, y in zip(a.args, b.args)), a.val)
        key = (a, b)
        if key not in pair_to_slot:
            pair_to_slot[key] = len(subst_pairs)
            subst_pairs.append(key)
        return Expr("slot", (), pair_to_slot[key])

    gen = _au(e1, e2)
    return gen, subst_pairs


# ---------------------------------------------------------------------------
# Executable Parameterized Computational Graph (Parameters on a Leash!)
# ---------------------------------------------------------------------------

@dataclass
class ComputationalGraph:
    """An executable predictor compiled from a set of scalar graph readout expressions,
    with continuous parameters strictly regularized on a leash.

    Supports:
      - Shared readout weights `w` + intercept `b` (Ridge / Gaussian leash `l2_readout`)
      - Optional context-split readout `(w_ctx, b_ctx)` (Reversible Kantorovich-Novozhilov split)
      - Optional internal continuous parameters `internal_params` (e.g. damping `gamma` in
        `DampMix` / `FixPoint`, constrained to `[0.02, 0.96]` with Gaussian leash to `0.5`)
    """
    branches: Tuple[Expr, ...]
    weights: np.ndarray                         # shape (K,) or (n_ctx, K)
    bias: np.ndarray                            # shape (1,) or (n_ctx,)
    internal_params: Dict[str, float] = field(default_factory=dict)
    context_split: bool = False
    lib: MacroLibrary = field(default_factory=MacroLibrary)
    l2_readout: float = 1e-4
    l2_internal: float = 0.05
    name: str = ""

    def design_matrix(self, batch: GraphBatch, params_override: Optional[Dict[str, float]] = None) -> np.ndarray:
        p = self.internal_params if params_override is None else params_override
        cache: Dict[Expr, np.ndarray] = {}
        if not self.branches:
            return np.zeros((batch.n_graphs, 0), dtype=np.float64)
        cols = [evaluate_expr(b, batch, lib=self.lib, params=p, cache=cache) for b in self.branches]
        return np.column_stack(cols)

    def predict(self, batch: GraphBatch) -> np.ndarray:
        X = self.design_matrix(batch)
        if not self.context_split:
            if X.shape[1] == 0:
                return np.full(batch.n_graphs, float(self.bias[0]), dtype=np.float64)
            return X @ self.weights + float(self.bias[0])
        out = np.zeros(batch.n_graphs, dtype=np.float64)
        for c in (0, 1):
            m = batch.context == c
            if np.any(m):
                out[m] = (X[m] @ self.weights[c] if X.shape[1] > 0 else 0.0) + float(self.bias[c])
        return out

    def uses_recursion(self) -> bool:
        return any(expr_uses_recursion(b) for b in self.branches)

    def max_hop_depth(self) -> int:
        return max((expr_hop_depth(b, self.lib) for b in self.branches), default=0)

    def atomic_bits(self) -> float:
        return float(sum(expr_atomic_bits(b, self.lib) for b in self.branches))

    def compressed_bits(self) -> float:
        extra_ctx = 4.0 if self.context_split else 0.0
        return float(sum(expr_compressed_bits(b, self.lib) for b in self.branches)) + extra_ctx

    def describe(self) -> str:
        if not self.branches:
            return f"const({float(self.bias[0]):+.4f})"
        parts = []
        if not self.context_split:
            for b, w in zip(self.branches, self.weights):
                parts.append(f"{float(w):+.4f}*{b.pretty()}")
            if abs(float(self.bias[0])) > 1e-4:
                parts.append(f"{float(self.bias[0]):+.4f}")
        else:
            for c in (0, 1):
                sub = [f"{float(w):+.4f}*{b.pretty()}" for b, w in zip(self.branches, self.weights[c])]
                parts.append(f"[ctx={c}: {' '.join(sub)} {float(self.bias[c]):+.4f}]")
        p_str = ""
        if self.internal_params:
            p_str = " {" + ", ".join(f"{k}={v:.4f}" for k, v in sorted(self.internal_params.items())) + "}"
        return " ".join(parts) + p_str


def fit_leashed_graph(
    branches: Sequence[Expr],
    batch: GraphBatch,
    y: np.ndarray,
    *,
    lib: Optional[MacroLibrary] = None,
    context_split: bool = False,
    l2_readout: float = 1e-4,
    l2_internal: float = 0.02,
    snap_exact_tol: float = 1e-7,
) -> ComputationalGraph:
    """Fit leashed readout weights and internal continuous parameters (e.g. damping `gamma`)
    for a candidate computational graph strictly on training data `(batch, y)`.

    Uses exact closed-form Ridge for linear readout parameters (with zero-bias intercept)
    and 1D/coordinate golden-section / grid refinement for internal leashed parameters.
    """
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    lib_ref = lib if lib is not None else MacroLibrary()
    br_tuple = tuple(branches)

    param_keys: List[str] = []
    for b in br_tuple:
        for k in expr_param_names(b, lib_ref):
            if k not in param_keys:
                param_keys.append(k)

    def _solve_linear(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        n, k = X.shape
        if not context_split:
            if k == 0:
                b0 = float(np.mean(y_arr))
                loss = float(np.mean((y_arr - b0) ** 2))
                return np.zeros(0, dtype=np.float64), np.array([b0]), loss
            # Center for intercept, solve ridge on centered X, y (exact zero-penalty on intercept)
            xm = np.mean(X, axis=0)
            ym = float(np.mean(y_arr))
            Xc = X - xm
            yc = y_arr - ym
            # Also try exact zero-intercept fit if X is uncentered and exact
            A_mat = Xc.T @ Xc + float(l2_readout) * np.eye(k)
            rhs = Xc.T @ yc
            try:
                w = np.linalg.solve(A_mat, rhs)
            except np.linalg.LinAlgError:
                w = np.linalg.lstsq(A_mat, rhs, rcond=None)[0]
            b0 = ym - float(xm @ w)
            pred = X @ w + b0
            mse = float(np.mean((y_arr - pred) ** 2))
            # If near-exact fit on noiseless task, refit unregularized OLS for machine precision
            if mse < 1e-4 and n > k + 2:
                Xa = np.column_stack([X, np.ones(n)])
                wb, *_ = np.linalg.lstsq(Xa, y_arr, rcond=None)
                mse_ols = float(np.mean((y_arr - Xa @ wb) ** 2))
                if mse_ols < mse:
                    w = wb[:-1]
                    b0 = float(wb[-1])
                    mse = mse_ols
                    if abs(b0) < snap_exact_tol:
                        b0 = 0.0
            reg_pen = float(l2_readout) * float(np.sum(w ** 2)) / max(n, 1)
            return w, np.array([b0]), mse + reg_pen

        # Context-split fit (c in {0, 1})
        W_ctx = np.zeros((2, k), dtype=np.float64)
        B_ctx = np.zeros(2, dtype=np.float64)
        tot_sq = 0.0
        for c in (0, 1):
            m = batch.context == c
            if not np.any(m):
                B_ctx[c] = float(np.mean(y_arr))
                continue
            Xc_sub = X[m]
            yc_sub = y_arr[m]
            if k == 0:
                B_ctx[c] = float(np.mean(yc_sub))
                tot_sq += float(np.sum((yc_sub - B_ctx[c]) ** 2))
                continue
            xm = np.mean(Xc_sub, axis=0)
            ym = float(np.mean(yc_sub))
            A_mat = (Xc_sub - xm).T @ (Xc_sub - xm) + float(l2_readout) * np.eye(k)
            rhs = (Xc_sub - xm).T @ (yc_sub - ym)
            try:
                wc = np.linalg.solve(A_mat, rhs)
            except np.linalg.LinAlgError:
                wc = np.linalg.lstsq(A_mat, rhs, rcond=None)[0]
            bc = ym - float(xm @ wc)
            pred_c = Xc_sub @ wc + bc
            mse_c = float(np.mean((yc_sub - pred_c) ** 2))
            if mse_c < 1e-4 and len(yc_sub) > k + 2:
                Xa = np.column_stack([Xc_sub, np.ones(len(yc_sub))])
                wb, *_ = np.linalg.lstsq(Xa, yc_sub, rcond=None)
                if float(np.mean((yc_sub - Xa @ wb) ** 2)) < mse_c:
                    wc, bc = wb[:-1], float(wb[-1])
            W_ctx[c] = wc
            B_ctx[c] = bc
            tot_sq += float(np.sum((yc_sub - (Xc_sub @ wc + bc)) ** 2))
        mse = tot_sq / max(len(y_arr), 1)
        reg_pen = float(l2_readout) * float(np.sum(W_ctx ** 2)) / max(len(y_arr), 1)
        return W_ctx, B_ctx, mse + reg_pen

    best_params: Dict[str, float] = {k: 0.5 for k in param_keys}

    def _eval_obj(p_dict: Dict[str, float]) -> Tuple[float, np.ndarray, np.ndarray]:
        cache: Dict[Expr, np.ndarray] = {}
        X = np.column_stack([evaluate_expr(b, batch, lib=lib_ref, params=p_dict, cache=cache) for b in br_tuple]) if br_tuple else np.zeros((batch.n_graphs, 0))
        if not np.all(np.isfinite(X)):
            return 1e18, np.zeros((2, len(br_tuple)) if context_split else len(br_tuple)), np.zeros(2 if context_split else 1)
        w, b0, loss = _solve_linear(X)
        # Gaussian leash toward neutral prior 0.5 for internal damping parameters
        leash_pen = float(l2_internal) * sum((p_dict[k] - 0.5) ** 2 for k in param_keys) / max(len(y_arr), 1)
        return loss + leash_pen, w, b0

    best_obj, best_w, best_b = _eval_obj(best_params)

    # Coordinate grid + local refinement for internal leashed continuous parameters (fast & derivative-free)
    if param_keys:
        grid = np.linspace(0.08, 0.92, 11)
        for k in param_keys:
            for val in grid:
                cand = dict(best_params)
                cand[k] = float(val)
                obj, w, b0 = _eval_obj(cand)
                if obj < best_obj:
                    best_obj, best_w, best_b, best_params = obj, w, b0, cand
            # Fine golden-section refinement around best grid point
            lo = max(0.02, best_params[k] - 0.09)
            hi = min(0.96, best_params[k] + 0.09)
            for _ in range(10):
                m1 = lo + 0.382 * (hi - lo)
                m2 = lo + 0.618 * (hi - lo)
                c1, c2 = dict(best_params), dict(best_params)
                c1[k], c2[k] = float(m1), float(m2)
                o1, w1, b1 = _eval_obj(c1)
                o2, w2, b2 = _eval_obj(c2)
                if o1 < o2:
                    hi = m2
                    if o1 < best_obj:
                        best_obj, best_w, best_b, best_params = o1, w1, b1, c1
                else:
                    lo = m1
                    if o2 < best_obj:
                        best_obj, best_w, best_b, best_params = o2, w2, b2, c2

    return ComputationalGraph(
        branches=br_tuple,
        weights=best_w,
        bias=best_b,
        internal_params=best_params,
        context_split=context_split,
        lib=lib_ref,
        l2_readout=l2_readout,
        l2_internal=l2_internal,
    )
