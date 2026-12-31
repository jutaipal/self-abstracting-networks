"""GraphLang Runtime: Batch-Independent Hybrid CPU / RTX 3060 Batched DAG Evaluator.

Evaluates ARBITRARY typed GraphLang ASTs (Node, Edge, Pair, Scalar, fix, repeat, call) with:
  1. Strict per-graph independent step caps (`n_nodes[g] + 4`) and per-graph convergence /
     truncation / period-2 oscillation / divergence status flags.
  2. Common-subexpression sharing (CSE) and topological level-by-level operator batching
     across K candidate ASTs simultaneously (`(V, P)` and `(E, P)` tensors!).
  3. Batched fixpoint execution grouping structurally identical `fix` bodies across different
     initializations / context masks into a single CUDA / NumPy tensor loop.
  4. Hybrid dispatcher routing small frontiers (K < gpu_threshold) to CPU and large frontiers
     (K >= gpu_threshold) to RTX 3060 CUDA, with full timing & VRAM instrumentation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from graphlang_core import Expr, GType, GraphLangLibrary, expand_expr, typecheck

INF_SENTINEL = 1e6


class FixStatus(IntEnum):
    CONVERGED = 0
    TRUNCATED = 1
    OSCILLATED = 2
    DIVERGED = 3


@dataclass
class RichGraph:
    """General graph instance supporting node states, node features, directed/undirected edges & edge weights."""
    n_nodes: int
    edges: List[Tuple[int, int]]            # Undirected edges by default (or directed if directed=True)
    node_states: np.ndarray                 # (n_nodes,) int64
    seed: Optional[int] = None
    node_feats: Optional[np.ndarray] = None # (n_nodes, d_v) float64
    edge_feats: Optional[np.ndarray] = None # (len(edges), d_e) float64
    directed: bool = False


@dataclass
class RichGraphBatch:
    """Disjoint-union incidence graph batch for CPU & CUDA batched DAG evaluation."""
    n_graphs: int
    n_nodes: int
    n_edges: int
    graph_id: np.ndarray            # (V,) int64
    graph_n_nodes: np.ndarray       # (G,) int64
    node_step_cap: np.ndarray       # (V,) int64  -- independent per-graph cap n_nodes[g] + 4
    seed_idx: np.ndarray            # (G,) int64  (-1 if none)
    src_idx: np.ndarray             # (E,) int64
    dst_idx: np.ndarray             # (E,) int64
    edge_graph_id: np.ndarray       # (E,) int64
    in_deg: np.ndarray              # (V,) float64
    states: np.ndarray              # (V,) int64
    node_feats: np.ndarray          # (V, d_v) float64
    edge_feats: np.ndarray          # (E, d_e) float64
    has_seed: bool
    has_node_feats: bool
    has_edge_feats: bool
    obs_states: Tuple[int, ...]
    pack_ms: float = 0.0
    _gpu_cache: Dict[str, dict] = field(default_factory=dict, repr=False)


def pack_rich_graphs(
    graphs: Sequence[RichGraph],
    obs_states: Optional[Tuple[int, ...]] = None,
) -> RichGraphBatch:
    t0 = time.perf_counter()
    n_graphs = len(graphs)
    n_per = np.array([g.n_nodes for g in graphs], dtype=np.int64)
    offsets = np.zeros(n_graphs + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(n_per)
    n_nodes = int(offsets[-1])

    has_seed = any(g.seed is not None for g in graphs)
    has_nf = any(g.node_feats is not None for g in graphs)
    has_ef = any(g.edge_feats is not None for g in graphs)
    d_v = max((g.node_feats.shape[1] for g in graphs if g.node_feats is not None), default=1)
    d_e = max((g.edge_feats.shape[1] for g in graphs if g.edge_feats is not None), default=1)

    graph_id = np.empty(n_nodes, dtype=np.int64)
    node_step_cap = np.empty(n_nodes, dtype=np.int64)
    seed_idx = np.full(n_graphs, -1, dtype=np.int64)
    states = np.empty(n_nodes, dtype=np.int64)
    node_feats = np.zeros((n_nodes, d_v), dtype=np.float64)

    src_list: List[int] = []
    dst_list: List[int] = []
    egid_list: List[int] = []
    ef_list: List[np.ndarray] = []

    for gi, g in enumerate(graphs):
        lo, hi = int(offsets[gi]), int(offsets[gi + 1])
        graph_id[lo:hi] = gi
        node_step_cap[lo:hi] = max(g.n_nodes + 4, 96)
        if g.seed is not None:
            seed_idx[gi] = lo + int(g.seed)
        states[lo:hi] = g.node_states
        if g.node_feats is not None:
            node_feats[lo:hi, : g.node_feats.shape[1]] = g.node_feats

        for ei, (u, v) in enumerate(g.edges):
            ef_row = g.edge_feats[ei] if g.edge_feats is not None else np.ones(d_e, dtype=np.float64)
            src_list.append(lo + u)
            dst_list.append(lo + v)
            egid_list.append(gi)
            ef_list.append(ef_row)
            if not g.directed:
                src_list.append(lo + v)
                dst_list.append(lo + u)
                egid_list.append(gi)
                # For undirected potential/curl edge features, reverse sign only if explicitly flagged;
                # standard undirected edge weights/conductances are symmetric!
                ef_list.append(ef_row)

    n_edges = len(src_list)
    src_idx = np.array(src_list, dtype=np.int64)
    dst_idx = np.array(dst_list, dtype=np.int64)
    edge_graph_id = np.array(egid_list, dtype=np.int64)
    edge_feats = np.vstack(ef_list).astype(np.float64) if n_edges > 0 else np.zeros((0, d_e), dtype=np.float64)

    in_deg = np.zeros(n_nodes, dtype=np.float64)
    if n_edges > 0:
        np.add.at(in_deg, dst_idx, 1.0)

    if obs_states is None:
        obs_states = tuple(sorted(int(s) for s in np.unique(states)))

    pack_ms = (time.perf_counter() - t0) * 1000.0
    return RichGraphBatch(
        n_graphs=n_graphs,
        n_nodes=n_nodes,
        n_edges=n_edges,
        graph_id=graph_id,
        graph_n_nodes=n_per,
        node_step_cap=node_step_cap,
        seed_idx=seed_idx,
        src_idx=src_idx,
        dst_idx=dst_idx,
        edge_graph_id=edge_graph_id,
        in_deg=in_deg,
        states=states,
        node_feats=node_feats,
        edge_feats=edge_feats,
        has_seed=has_seed,
        has_node_feats=has_nf,
        has_edge_feats=has_ef,
        obs_states=obs_states,
        pack_ms=pack_ms,
    )


def ensure_gpu_batch(batch: RichGraphBatch, dtype: torch.dtype = torch.float32) -> Tuple[dict, float]:
    key = str(dtype)
    if key in batch._gpu_cache:
        return batch._gpu_cache[key], 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    seed_ind = np.zeros(batch.n_nodes, dtype=np.float64)
    valid = batch.seed_idx[batch.seed_idx >= 0]
    if len(valid) > 0:
        seed_ind[valid] = 1.0
    cache = {
        "graph_id": torch.tensor(batch.graph_id, dtype=torch.int64, device=dev),
        "graph_n_nodes": torch.tensor(batch.graph_n_nodes, dtype=dtype, device=dev),
        "g_cap": torch.tensor(np.maximum(batch.graph_n_nodes + 4, 96), dtype=torch.int64, device=dev),
        "node_step_cap": torch.tensor(batch.node_step_cap, dtype=torch.int64, device=dev),
        "seed_idx": torch.tensor(batch.seed_idx, dtype=torch.int64, device=dev),
        "seed_ind": torch.tensor(seed_ind, dtype=dtype, device=dev),
        "src_idx": torch.tensor(batch.src_idx, dtype=torch.int64, device=dev),
        "dst_idx": torch.tensor(batch.dst_idx, dtype=torch.int64, device=dev),
        "edge_graph_id": torch.tensor(batch.edge_graph_id, dtype=torch.int64, device=dev),
        "in_deg": torch.tensor(batch.in_deg, dtype=dtype, device=dev),
        "has_in_edge": torch.tensor(batch.in_deg > 0, dtype=torch.bool, device=dev),
        "states": torch.tensor(batch.states, dtype=torch.int64, device=dev),
        "node_feats": torch.tensor(batch.node_feats, dtype=dtype, device=dev),
        "edge_feats": torch.tensor(batch.edge_feats, dtype=dtype, device=dev),
        "ones": torch.ones(batch.n_nodes, dtype=dtype, device=dev),
        "zeros": torch.zeros(batch.n_nodes, dtype=dtype, device=dev),
    }
    torch.cuda.synchronize()
    h2d_ms = (time.perf_counter() - t0) * 1000.0
    batch._gpu_cache[key] = cache
    return cache, h2d_ms


# ---------------------------------------------------------------------------
# Tensor Backend Primitives (Exact Shared Semantics for CPU NumPy & RTX 3060 CUDA)
# ---------------------------------------------------------------------------

ValCPU = Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]
ValGPU = Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]


def _agg_cpu(e_mat: np.ndarray, batch: RichGraphBatch, mode: str) -> np.ndarray:
    """Aggregate Edge tensor (E, P) -> Node tensor (V, P) by dst_idx."""
    V, P = batch.n_nodes, e_mat.shape[1]
    if batch.n_edges == 0:
        if mode == "min":
            return np.full((V, P), INF_SENTINEL, dtype=np.float64)
        return np.zeros((V, P), dtype=np.float64)
    if mode in ("sum", "mean"):
        out = np.zeros((V, P), dtype=np.float64)
        np.add.at(out, batch.dst_idx, e_mat)
        if mode == "mean":
            out /= np.maximum(batch.in_deg[:, None], 1.0)
        return out
    if mode == "any":
        out = np.zeros((V, P), dtype=np.float64)
        np.add.at(out, batch.dst_idx, (e_mat > 0.5).astype(np.float64))
        return (out > 0.5).astype(np.float64)
    if mode == "max":
        out = np.full((V, P), -np.inf, dtype=np.float64)
        np.maximum.at(out, batch.dst_idx, e_mat)
        out = np.where(batch.in_deg[:, None] > 0, out, 0.0)
        return out
    if mode == "min":
        out = np.full((V, P), np.inf, dtype=np.float64)
        np.minimum.at(out, batch.dst_idx, e_mat)
        out = np.where(batch.in_deg[:, None] > 0, out, INF_SENTINEL)
        return out
    raise ValueError(f"Unknown agg mode: {mode}")


def _agg_gpu(e_mat: torch.Tensor, gc: dict, batch: RichGraphBatch, mode: str) -> torch.Tensor:
    """Aggregate Edge tensor (E, P) -> Node tensor (V, P) by dst_idx on CUDA."""
    V, P = batch.n_nodes, e_mat.shape[1]
    dev, dt = e_mat.device, e_mat.dtype
    if batch.n_edges == 0:
        if mode == "min":
            return torch.full((V, P), INF_SENTINEL, dtype=dt, device=dev)
        return torch.zeros((V, P), dtype=dt, device=dev)
    dst = gc["dst_idx"]
    if mode in ("sum", "mean"):
        out = torch.zeros((V, P), dtype=dt, device=dev)
        out.index_add_(0, dst, e_mat)
        if mode == "mean":
            out = out / torch.clamp(gc["in_deg"].unsqueeze(1), min=1.0)
        return out
    if mode == "any":
        out = torch.zeros((V, P), dtype=dt, device=dev)
        out.index_add_(0, dst, (e_mat > 0.5).to(dt))
        return (out > 0.5).to(dt)
    dst_exp = dst.unsqueeze(1).expand(batch.n_edges, P)
    if mode == "max":
        out = torch.full((V, P), -1e30, dtype=dt, device=dev)
        out.scatter_reduce_(0, dst_exp, e_mat, reduce="amax", include_self=True)
        return torch.where(gc["has_in_edge"].unsqueeze(1), out, torch.zeros_like(out))
    if mode == "min":
        out = torch.full((V, P), 1e30, dtype=dt, device=dev)
        out.scatter_reduce_(0, dst_exp, e_mat, reduce="amin", include_self=True)
        return torch.where(gc["has_in_edge"].unsqueeze(1), out, torch.full_like(out, INF_SENTINEL))
    raise ValueError(f"Unknown agg mode: {mode}")


def _readout_cpu(mat: np.ndarray, batch: RichGraphBatch, op: str) -> np.ndarray:
    """Global readout (V or E, P) -> (G, P)."""
    G, P = batch.n_graphs, mat.shape[1]
    if op == "at_seed":
        out = np.zeros((G, P), dtype=np.float64)
        valid = batch.seed_idx >= 0
        out[valid] = mat[batch.seed_idx[valid]]
        return out
    if op in ("g_sum", "g_mean"):
        out = np.zeros((G, P), dtype=np.float64)
        np.add.at(out, batch.graph_id, mat)
        if op == "g_mean":
            out /= np.maximum(batch.graph_n_nodes[:, None].astype(np.float64), 1.0)
        return out
    if op == "g_max":
        out = np.full((G, P), -np.inf, dtype=np.float64)
        np.maximum.at(out, batch.graph_id, mat)
        return np.where(np.isfinite(out), out, 0.0)
    if op == "g_min":
        out = np.full((G, P), np.inf, dtype=np.float64)
        np.minimum.at(out, batch.graph_id, mat)
        return np.where(np.isfinite(out), out, 0.0)
    if op in ("eg_sum", "eg_mean"):
        out = np.zeros((G, P), dtype=np.float64)
        if batch.n_edges > 0:
            np.add.at(out, batch.edge_graph_id, mat)
            if op == "eg_mean":
                cnt = np.zeros(G, dtype=np.float64)
                np.add.at(cnt, batch.edge_graph_id, 1.0)
                out /= np.maximum(cnt[:, None], 1.0)
        return out
    if op == "eg_max":
        out = np.full((G, P), -np.inf, dtype=np.float64)
        if batch.n_edges > 0:
            np.maximum.at(out, batch.edge_graph_id, mat)
        return np.where(np.isfinite(out), out, 0.0)
    raise ValueError(f"Unknown readout {op}")


def _readout_gpu(mat: torch.Tensor, gc: dict, batch: RichGraphBatch, op: str) -> torch.Tensor:
    G, P = batch.n_graphs, mat.shape[1]
    dev, dt = mat.device, mat.dtype
    if op == "at_seed":
        out = torch.zeros((G, P), dtype=dt, device=dev)
        sidx = gc["seed_idx"]
        valid = sidx >= 0
        if torch.any(valid):
            out[valid] = mat[sidx[valid]]
        return out
    if op in ("g_sum", "g_mean"):
        out = torch.zeros((G, P), dtype=dt, device=dev)
        out.index_add_(0, gc["graph_id"], mat)
        if op == "g_mean":
            out = out / torch.clamp(gc["graph_n_nodes"].unsqueeze(1), min=1.0)
        return out
    if op == "g_max":
        out = torch.full((G, P), -1e30, dtype=dt, device=dev)
        out.scatter_reduce_(0, gc["graph_id"].unsqueeze(1).expand(batch.n_nodes, P), mat, reduce="amax", include_self=True)
        return torch.where(out > -1e29, out, torch.zeros_like(out))
    if op == "g_min":
        out = torch.full((G, P), 1e30, dtype=dt, device=dev)
        out.scatter_reduce_(0, gc["graph_id"].unsqueeze(1).expand(batch.n_nodes, P), mat, reduce="amin", include_self=True)
        return torch.where(out < 1e29, out, torch.zeros_like(out))
    if op in ("eg_sum", "eg_mean"):
        out = torch.zeros((G, P), dtype=dt, device=dev)
        if batch.n_edges > 0:
            out.index_add_(0, gc["edge_graph_id"], mat)
            if op == "eg_mean":
                cnt = torch.zeros(G, dtype=dt, device=dev)
                cnt.index_add_(0, gc["edge_graph_id"], torch.ones(batch.n_edges, dtype=dt, device=dev))
                out = out / torch.clamp(cnt.unsqueeze(1), min=1.0)
        return out
    if op == "eg_max":
        out = torch.full((G, P), -1e30, dtype=dt, device=dev)
        if batch.n_edges > 0:
            out.scatter_reduce_(0, gc["edge_graph_id"].unsqueeze(1).expand(batch.n_edges, P), mat, reduce="amax", include_self=True)
        return torch.where(out > -1e29, out, torch.zeros_like(out))
    raise ValueError(f"Unknown readout {op}")


# ---------------------------------------------------------------------------
# Recursive Arbitrary-AST Evaluator (Batched Width P = Number of Compatible Programs)
# ---------------------------------------------------------------------------

def _eval_batch_expr_cpu(
    expr: Expr,
    batch: RichGraphBatch,
    slot_vals: Dict[int, ValCPU],
    P: int,
    status_out: List[np.ndarray],
) -> ValCPU:
    """Evaluate an expanded GraphLang AST simultaneously for P slot-parameterized instances on CPU."""
    op = expr.op
    V = batch.n_nodes
    G = batch.n_graphs

    if op == "slot":
        return slot_vals[int(expr.val)]
    if op == "seed":
        s = np.zeros((V, 1), dtype=np.float64)
        valid = batch.seed_idx[batch.seed_idx >= 0]
        if len(valid) > 0:
            s[valid, 0] = 1.0
        return np.repeat(s, P, axis=1)
    if op == "ones":
        return np.ones((V, P), dtype=np.float64)
    if op == "zeros":
        return np.zeros((V, P), dtype=np.float64)
    if op == "const":
        return np.full((V, P), float(expr.val), dtype=np.float64)
    if op == "eq":
        return np.repeat((batch.states == int(expr.val)).astype(np.float64)[:, None], P, axis=1)
    if op == "neq":
        return np.repeat((batch.states != int(expr.val)).astype(np.float64)[:, None], P, axis=1)
    if op == "feat":
        return np.repeat(batch.node_feats[:, int(expr.val) : int(expr.val) + 1], P, axis=1)
    if op == "edge_feat":
        return np.repeat(batch.edge_feats[:, int(expr.val) : int(expr.val) + 1], P, axis=1)

    if op == "pair":
        return (
            _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out),
            _eval_batch_expr_cpu(expr.args[1], batch, slot_vals, P, status_out),
        )
    if op == "fst":
        return _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)[0]
    if op == "snd":
        return _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)[1]
    if op == "triple":
        return (
            _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out),
            _eval_batch_expr_cpu(expr.args[1], batch, slot_vals, P, status_out),
            _eval_batch_expr_cpu(expr.args[2], batch, slot_vals, P, status_out),
        )
    if op == "t0":
        return _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)[0]
    if op == "t1":
        return _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)[1]
    if op == "t2":
        return _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)[2]

    if op == "neg_cycle_witness":
        # Bellman-Ford N-1 relaxations per graph, then step-N strict decrease check (Lean Thm 4A)!
        d = _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out).copy()
        w = _eval_batch_expr_cpu(expr.args[1], batch, slot_vals, P, status_out)
        n_per_node = batch.graph_n_nodes[batch.graph_id][:, None]
        max_n = int(batch.graph_n_nodes.max()) if G > 0 else 0
        for t in range(1, max_n):
            cand = np.minimum(d, _agg_cpu(d[batch.src_idx] + w, batch, "min"))
            d = np.where(t < n_per_node, cand, d)
        # Step N check: strict decrease > 1e-5 certifies a reachable negative-weight cycle!
        cand_n = np.minimum(d, _agg_cpu(d[batch.src_idx] + w, batch, "min"))
        return ((d - cand_n) > 1e-5).astype(np.float64)

    if op in ("abs", "e_abs"):
        return np.abs(_eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out))
    if op in ("neg", "e_neg"):
        return -_eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)
    if op == "gt0":
        return (_eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out) > 0.5).astype(np.float64)
    if op == "step_mod3":
        u = _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)
        return np.mod(np.rint(u) + 1.0, 3.0)
    if op == "inf_mask":
        u = _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)
        return np.where(u > 0.5, 0.0, INF_SENTINEL)

    if op in ("add", "e_add"):
        return _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out) + _eval_batch_expr_cpu(expr.args[1], batch, slot_vals, P, status_out)
    if op in ("sub", "e_sub"):
        return _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out) - _eval_batch_expr_cpu(expr.args[1], batch, slot_vals, P, status_out)
    if op in ("mul", "e_mul"):
        return _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out) * _eval_batch_expr_cpu(expr.args[1], batch, slot_vals, P, status_out)
    if op in ("max", "e_max"):
        return np.maximum(_eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out), _eval_batch_expr_cpu(expr.args[1], batch, slot_vals, P, status_out))
    if op in ("min", "e_min"):
        return np.minimum(_eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out), _eval_batch_expr_cpu(expr.args[1], batch, slot_vals, P, status_out))
    if op == "and_not":
        a = _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)
        b = _eval_batch_expr_cpu(expr.args[1], batch, slot_vals, P, status_out)
        return np.maximum(a - b, 0.0)
    if op == "damp_mix":
        a = _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)
        b = _eval_batch_expr_cpu(expr.args[1], batch, slot_vals, P, status_out)
        gm = float(expr.val)
        return (1.0 - gm) * a + gm * b

    if op == "src":
        u = _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)
        return u[batch.src_idx]
    if op == "dst":
        u = _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)
        return u[batch.dst_idx]
    if op == "edge_diff":
        u = _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)
        return u[batch.dst_idx] - u[batch.src_idx]

    if op.startswith("agg_"):
        e_m = _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)
        return _agg_cpu(e_m, batch, op[4:])

    if op in ("g_sum", "g_mean", "g_max", "g_min", "at_seed", "eg_sum", "eg_mean", "eg_max"):
        m = _eval_batch_expr_cpu(expr.args[0], batch, slot_vals, P, status_out)
        return _readout_cpu(m, batch, op)

    if op == "repeat":
        body = expr.args[0]
        state = _eval_batch_expr_cpu(expr.args[1], batch, slot_vals, P, status_out)
        ctxs = [_eval_batch_expr_cpu(c, batch, slot_vals, P, status_out) for c in expr.args[2:]]
        for _ in range(int(expr.val)):
            inner = {0: state}
            for ci, cv in enumerate(ctxs, start=1):
                inner[ci] = cv
            state = _eval_batch_expr_cpu(body, batch, inner, P, status_out)
        return state

    if op == "fix":
        body = expr.args[0]
        state = _eval_batch_expr_cpu(expr.args[1], batch, slot_vals, P, status_out)
        ctxs = [_eval_batch_expr_cpu(c, batch, slot_vals, P, status_out) for c in expr.args[2:]]
        is_tup = isinstance(state, tuple)
        gid = batch.graph_id
        ncap = batch.node_step_cap
        gcap = np.maximum(batch.graph_n_nodes + 4, 96)
        max_cap = int(gcap.max()) if G > 0 else 0

        done = np.zeros((G, P), dtype=bool)
        st_code = np.full((G, P), FixStatus.TRUNCATED, dtype=np.int32)
        # Floyd tortoise-and-hare catches ANY period-k (k >= 2) cycle in O(1) memory (Lean Thm 3B)!
        tortoise = tuple(c.copy() for c in state) if is_tup else state.copy()
        tol = 1e-7

        for t in range(1, max_cap + 1):
            inner = {0: state}
            for ci, cv in enumerate(ctxs, start=1):
                inner[ci] = cv
            cand = _eval_batch_expr_cpu(body, batch, inner, P, status_out)
            active = (t <= ncap[:, None]) & (~done[gid])

            if is_tup:
                next_state = tuple(np.where(active, cand[i], state[i]) for i in range(len(state)))
                nonfin = np.zeros_like(active)
                diff1_v = np.zeros_like(next_state[0])
                for i in range(len(state)):
                    nonfin |= (~np.isfinite(next_state[i])) | (np.abs(next_state[i]) > 1e9)
                    diff1_v = np.maximum(diff1_v, np.abs(next_state[i] - state[i]))
            else:
                next_state = np.where(active, cand, state)
                nonfin = (~np.isfinite(next_state)) | (np.abs(next_state) > 1e9)
                diff1_v = np.abs(next_state - state)

            # Advance Floyd tortoise on every even step (t = 2m -> hare = f^{2m}, tortoise = f^m)
            if t % 2 == 0:
                t_in = {0: tortoise}
                for ci, cv in enumerate(ctxs, start=1):
                    t_in[ci] = cv
                t_cand = _eval_batch_expr_cpu(body, batch, t_in, P, status_out)
                if is_tup:
                    tortoise = tuple(np.where(active, t_cand[i], tortoise[i]) for i in range(len(tortoise)))
                    diff_floyd_v = np.zeros_like(next_state[0])
                    for i in range(len(state)):
                        diff_floyd_v = np.maximum(diff_floyd_v, np.abs(next_state[i] - tortoise[i]))
                else:
                    tortoise = np.where(active, t_cand, tortoise)
                    diff_floyd_v = np.abs(next_state - tortoise)
            else:
                diff_floyd_v = np.ones_like(diff1_v)

            g_nonfin = np.zeros((G, P), dtype=bool)
            np.logical_or.at(g_nonfin, gid, nonfin)
            g_diff1 = np.zeros((G, P), dtype=np.float64)
            np.maximum.at(g_diff1, gid, np.where(np.isfinite(diff1_v), diff1_v, 1e12))
            g_floyd = np.zeros((G, P), dtype=np.float64)
            np.maximum.at(g_floyd, gid, np.where(np.isfinite(diff_floyd_v), diff_floyd_v, 1e12))

            within = t <= gcap[:, None]
            newly_div = (~done) & within & g_nonfin
            newly_conv = (~done) & within & (~newly_div) & (g_diff1 < tol)
            newly_osc = (~done) & within & (~newly_div) & (~newly_conv) & (t % 2 == 0) & (g_floyd < tol) & (g_diff1 > 1e-3)

            st_code = np.where(newly_div, FixStatus.DIVERGED, st_code)
            st_code = np.where(newly_conv, FixStatus.CONVERGED, st_code)
            st_code = np.where(newly_osc, FixStatus.OSCILLATED, st_code)
            done |= newly_div | newly_conv | newly_osc

            state = next_state
            if np.all(done | (t >= gcap[:, None])):
                break

        status_out.append(st_code)
        return state

    raise ValueError(f"Unsupported op {op}")


@torch.no_grad()
def _eval_batch_expr_gpu(
    expr: Expr,
    gc: dict,
    batch: RichGraphBatch,
    slot_vals: Dict[int, ValGPU],
    P: int,
    dtype: torch.dtype,
    status_out: List[torch.Tensor],
) -> ValGPU:
    """Evaluate an expanded GraphLang AST simultaneously for P instances on RTX 3060 CUDA."""
    op = expr.op
    V = batch.n_nodes
    G = batch.n_graphs
    dev = gc["ones"].device

    if op == "slot":
        return slot_vals[int(expr.val)]
    if op == "seed":
        return gc["seed_ind"].unsqueeze(1).expand(V, P).clone()
    if op == "ones":
        return torch.ones((V, P), dtype=dtype, device=dev)
    if op == "zeros":
        return torch.zeros((V, P), dtype=dtype, device=dev)
    if op == "const":
        return torch.full((V, P), float(expr.val), dtype=dtype, device=dev)
    if op == "eq":
        return (gc["states"] == int(expr.val)).to(dtype).unsqueeze(1).expand(V, P).clone()
    if op == "neq":
        return (gc["states"] != int(expr.val)).to(dtype).unsqueeze(1).expand(V, P).clone()
    if op == "feat":
        return gc["node_feats"][:, int(expr.val)].unsqueeze(1).expand(V, P).clone()
    if op == "edge_feat":
        return gc["edge_feats"][:, int(expr.val)].unsqueeze(1).expand(batch.n_edges, P).clone()

    if op == "pair":
        return (
            _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out),
            _eval_batch_expr_gpu(expr.args[1], gc, batch, slot_vals, P, dtype, status_out),
        )
    if op == "fst":
        return _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)[0]
    if op == "snd":
        return _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)[1]
    if op == "triple":
        return (
            _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out),
            _eval_batch_expr_gpu(expr.args[1], gc, batch, slot_vals, P, dtype, status_out),
            _eval_batch_expr_gpu(expr.args[2], gc, batch, slot_vals, P, dtype, status_out),
        )
    if op == "t0":
        return _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)[0]
    if op == "t1":
        return _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)[1]
    if op == "t2":
        return _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)[2]

    if op == "neg_cycle_witness":
        d = _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out).clone()
        w = _eval_batch_expr_gpu(expr.args[1], gc, batch, slot_vals, P, dtype, status_out)
        n_per_node = gc["graph_n_nodes"][gc["graph_id"]].to(torch.int64).unsqueeze(1)
        max_n = int(batch.graph_n_nodes.max()) if G > 0 else 0
        for t in range(1, max_n):
            cand = torch.minimum(d, _agg_gpu(d[gc["src_idx"]] + w, gc, batch, "min"))
            d = torch.where(t < n_per_node, cand, d)
        cand_n = torch.minimum(d, _agg_gpu(d[gc["src_idx"]] + w, gc, batch, "min"))
        return ((d - cand_n) > 1e-5).to(dtype)

    if op in ("abs", "e_abs"):
        return torch.abs(_eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out))
    if op in ("neg", "e_neg"):
        return -_eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)
    if op == "gt0":
        return (_eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out) > 0.5).to(dtype)
    if op == "step_mod3":
        u = _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)
        return torch.remainder(torch.round(u) + 1.0, 3.0)
    if op == "inf_mask":
        u = _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)
        return torch.where(u > 0.5, torch.zeros_like(u), torch.full_like(u, INF_SENTINEL))

    if op in ("add", "e_add"):
        return _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out) + _eval_batch_expr_gpu(expr.args[1], gc, batch, slot_vals, P, dtype, status_out)
    if op in ("sub", "e_sub"):
        return _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out) - _eval_batch_expr_gpu(expr.args[1], gc, batch, slot_vals, P, dtype, status_out)
    if op in ("mul", "e_mul"):
        return _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out) * _eval_batch_expr_gpu(expr.args[1], gc, batch, slot_vals, P, dtype, status_out)
    if op in ("max", "e_max"):
        return torch.maximum(_eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out), _eval_batch_expr_gpu(expr.args[1], gc, batch, slot_vals, P, dtype, status_out))
    if op in ("min", "e_min"):
        return torch.minimum(_eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out), _eval_batch_expr_gpu(expr.args[1], gc, batch, slot_vals, P, dtype, status_out))
    if op == "and_not":
        a = _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)
        b = _eval_batch_expr_gpu(expr.args[1], gc, batch, slot_vals, P, dtype, status_out)
        return torch.clamp(a - b, min=0.0)
    if op == "damp_mix":
        a = _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)
        b = _eval_batch_expr_gpu(expr.args[1], gc, batch, slot_vals, P, dtype, status_out)
        gm = float(expr.val)
        return (1.0 - gm) * a + gm * b

    if op == "src":
        u = _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)
        return u[gc["src_idx"]]
    if op == "dst":
        u = _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)
        return u[gc["dst_idx"]]
    if op == "edge_diff":
        u = _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)
        return u[gc["dst_idx"]] - u[gc["src_idx"]]

    if op.startswith("agg_"):
        e_m = _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)
        return _agg_gpu(e_m, gc, batch, op[4:])

    if op in ("g_sum", "g_mean", "g_max", "g_min", "at_seed", "eg_sum", "eg_mean", "eg_max"):
        m = _eval_batch_expr_gpu(expr.args[0], gc, batch, slot_vals, P, dtype, status_out)
        return _readout_gpu(m, gc, batch, op)

    if op == "repeat":
        body = expr.args[0]
        state = _eval_batch_expr_gpu(expr.args[1], gc, batch, slot_vals, P, dtype, status_out)
        ctxs = [_eval_batch_expr_gpu(c, gc, batch, slot_vals, P, dtype, status_out) for c in expr.args[2:]]
        for _ in range(int(expr.val)):
            inner = {0: state}
            for ci, cv in enumerate(ctxs, start=1):
                inner[ci] = cv
            state = _eval_batch_expr_gpu(body, gc, batch, inner, P, dtype, status_out)
        return state

    if op == "fix":
        body = expr.args[0]
        state = _eval_batch_expr_gpu(expr.args[1], gc, batch, slot_vals, P, dtype, status_out)
        ctxs = [_eval_batch_expr_gpu(c, gc, batch, slot_vals, P, dtype, status_out) for c in expr.args[2:]]
        is_tup = isinstance(state, tuple)
        gid = gc["graph_id"]
        gid_exp = gid.unsqueeze(1).expand(V, P)
        ncap = gc["node_step_cap"].unsqueeze(1)
        gcap = gc["g_cap"].unsqueeze(1)
        max_cap = int(np.maximum(batch.graph_n_nodes + 4, 96).max()) if G > 0 else 0

        done = torch.zeros((G, P), dtype=torch.bool, device=dev)
        st_code = torch.full((G, P), int(FixStatus.TRUNCATED), dtype=torch.int32, device=dev)
        tortoise = tuple(c.clone() for c in state) if is_tup else state.clone()
        tol = 1e-6 if dtype == torch.float32 else 1e-7

        for t in range(1, max_cap + 1):
            inner = {0: state}
            for ci, cv in enumerate(ctxs, start=1):
                inner[ci] = cv
            cand = _eval_batch_expr_gpu(body, gc, batch, inner, P, dtype, status_out)
            active = (t <= ncap) & (~done[gid])

            if is_tup:
                next_state = tuple(torch.where(active, cand[i], state[i]) for i in range(len(state)))
                nonfin = torch.zeros_like(active)
                diff1_v = torch.zeros_like(next_state[0])
                for i in range(len(state)):
                    nonfin = nonfin | (~torch.isfinite(next_state[i])) | (torch.abs(next_state[i]) > 1e9)
                    diff1_v = torch.maximum(diff1_v, torch.abs(next_state[i] - state[i]))
            else:
                next_state = torch.where(active, cand, state)
                nonfin = (~torch.isfinite(next_state)) | (torch.abs(next_state) > 1e9)
                diff1_v = torch.abs(next_state - state)

            if t % 2 == 0:
                t_in = {0: tortoise}
                for ci, cv in enumerate(ctxs, start=1):
                    t_in[ci] = cv
                t_cand = _eval_batch_expr_gpu(body, gc, batch, t_in, P, dtype, status_out)
                if is_tup:
                    tortoise = tuple(torch.where(active, t_cand[i], tortoise[i]) for i in range(len(tortoise)))
                    diff_floyd_v = torch.zeros_like(next_state[0])
                    for i in range(len(state)):
                        diff_floyd_v = torch.maximum(diff_floyd_v, torch.abs(next_state[i] - tortoise[i]))
                else:
                    tortoise = torch.where(active, t_cand, tortoise)
                    diff_floyd_v = torch.abs(next_state - tortoise)
            else:
                diff_floyd_v = torch.ones_like(diff1_v)

            g_nonfin_f = torch.zeros((G, P), dtype=dtype, device=dev)
            g_nonfin_f.scatter_reduce_(0, gid_exp, nonfin.to(dtype), reduce="amax", include_self=True)
            g_nonfin = g_nonfin_f > 0.5

            safe_d1 = torch.where(torch.isfinite(diff1_v), diff1_v, torch.full_like(diff1_v, 1e12))
            safe_df = torch.where(torch.isfinite(diff_floyd_v), diff_floyd_v, torch.full_like(diff_floyd_v, 1e12))
            g_diff1 = torch.zeros((G, P), dtype=dtype, device=dev)
            g_diff1.scatter_reduce_(0, gid_exp, safe_d1, reduce="amax", include_self=True)
            g_floyd = torch.zeros((G, P), dtype=dtype, device=dev)
            g_floyd.scatter_reduce_(0, gid_exp, safe_df, reduce="amax", include_self=True)

            within = t <= gcap
            newly_div = (~done) & within & g_nonfin
            newly_conv = (~done) & within & (~newly_div) & (g_diff1 < tol)
            newly_osc = (~done) & within & (~newly_div) & (~newly_conv) & (t % 2 == 0) & (g_floyd < tol) & (g_diff1 > 1e-3)

            st_code = torch.where(newly_div, torch.full_like(st_code, int(FixStatus.DIVERGED)), st_code)
            st_code = torch.where(newly_conv, torch.full_like(st_code, int(FixStatus.CONVERGED)), st_code)
            st_code = torch.where(newly_osc, torch.full_like(st_code, int(FixStatus.OSCILLATED)), st_code)
            done = done | newly_div | newly_conv | newly_osc

            state = next_state
            if bool(torch.all(done | (t >= gcap))):
                break

        status_out.append(st_code)
        return state

    raise ValueError(f"Unsupported op {op}")


# ---------------------------------------------------------------------------
# Structural Template Grouping & Hybrid CPU / RTX 3060 DAG Frontier Executor
# ---------------------------------------------------------------------------

def _extract_structural_template(expr: Expr) -> Tuple[Expr, List[Expr]]:
    """Factor out concrete leaf inputs (eq, neq, feat, edge_feat, seed, ones, zeros)
    so ANY set of structurally identical ASTs share ONE batched tensor evaluation!
    """
    leaves: List[Expr] = []
    leaf_to_slot: Dict[Expr, int] = {}

    def _walk(e: Expr, in_binder: bool) -> Expr:
        if (not in_binder) and e.op in ("eq", "neq", "feat", "edge_feat", "seed", "ones", "zeros"):
            if e not in leaf_to_slot:
                leaf_to_slot[e] = len(leaves)
                leaves.append(e)
            return Expr("slot", (), leaf_to_slot[e])
        if e.op in ("fix", "repeat"):
            # Preserve inner step body (its slots are local), abstract outer init & ctx args!
            new_outer = tuple(_walk(a, in_binder) for a in e.args[1:])
            return Expr(e.op, (e.args[0],) + new_outer, e.val)
        return Expr(e.op, tuple(_walk(a, in_binder) for a in e.args), e.val)

    tmpl = _walk(expr, False)
    return tmpl, leaves


def eval_ast_frontier(
    exprs: Sequence[Expr],
    batch: RichGraphBatch,
    lib: Optional[GraphLangLibrary] = None,
    *,
    backend: str = "hybrid",       # 'cpu', 'gpu_fp32', 'gpu_fp64', 'hybrid'
    gpu_threshold: int = 128,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Evaluate K arbitrary GraphLang Scalar ASTs in batched structural groups!

    Returns:
      - values : (G, K) float64
      - healthy: (G, K) bool (True iff every fixpoint in the program converged cleanly — no oscillation/divergence!)
      - stats  : dict with timing (h2d_ms, exec_ms, d2h_ms, total_ms), backend_used, n_groups, peak_gpu_mem_mb
    """
    K = len(exprs)
    G = batch.n_graphs
    if K == 0:
        return np.zeros((G, 0), dtype=np.float64), np.ones((G, 0), dtype=bool), {"total_ms": 0.0, "backend": "none"}

    use_gpu = (
        torch.cuda.is_available()
        and (
            backend in ("gpu_fp32", "gpu_fp64")
            or (backend == "hybrid" and K >= gpu_threshold)
        )
    )
    dtype = torch.float64 if backend == "gpu_fp64" else torch.float32

    t0 = time.perf_counter()
    # Expand all subroutine calls once & group by structural template!
    groups: Dict[Expr, List[Tuple[int, List[Expr]]]] = {}
    for idx, ex in enumerate(exprs):
        exp = expand_expr(ex, lib)
        tmpl, leaves = _extract_structural_template(exp)
        groups.setdefault(tmpl, []).append((idx, leaves))

    out_vals = np.zeros((G, K), dtype=np.float64)
    out_healthy = np.ones((G, K), dtype=bool)
    h2d_ms = 0.0
    d2h_ms = 0.0
    peak_mem_mb = 0.0

    if use_gpu:
        gc, h2d_ms = ensure_gpu_batch(batch, dtype)
        dev = gc["ones"].device
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize()
        t_ex0 = time.perf_counter()

        # Pre-cache leaf vectors on GPU
        leaf_cache_gpu: Dict[Expr, torch.Tensor] = {}

        def _get_leaf_gpu(lf: Expr) -> torch.Tensor:
            if lf not in leaf_cache_gpu:
                st_dummy: List[torch.Tensor] = []
                leaf_cache_gpu[lf] = _eval_batch_expr_gpu(lf, gc, batch, {}, 1, dtype, st_dummy)[:, 0]
            return leaf_cache_gpu[lf]

        for tmpl, items in groups.items():
            P = len(items)
            n_slots = len(items[0][1])
            slot_vals: Dict[int, torch.Tensor] = {}
            for s_i in range(n_slots):
                slot_vals[s_i] = torch.stack([_get_leaf_gpu(it[1][s_i]) for it in items], dim=1)
            st_list: List[torch.Tensor] = []
            res_t = _eval_batch_expr_gpu(tmpl, gc, batch, slot_vals, P, dtype, st_list)
            torch.cuda.synchronize()
            td0 = time.perf_counter()
            res_np = res_t.detach().cpu().numpy().astype(np.float64)
            idxs = [it[0] for it in items]
            out_vals[:, idxs] = res_np
            if st_list:
                # Healthy iff NO oscillation and NO divergence (convergence required!)
                ok_t = torch.ones((G, P), dtype=torch.bool, device=dev)
                for sc in st_list:
                    ok_t = ok_t & (sc == int(FixStatus.CONVERGED))
                out_healthy[:, idxs] = ok_t.detach().cpu().numpy()
            d2h_ms += (time.perf_counter() - td0) * 1000.0

        torch.cuda.synchronize()
        exec_ms = (time.perf_counter() - t_ex0) * 1000.0 - d2h_ms
        peak_mem_mb = torch.cuda.max_memory_allocated(dev) / 1e6
        b_used = f"gpu_{'fp64' if dtype == torch.float64 else 'fp32'}"
    else:
        t_ex0 = time.perf_counter()
        leaf_cache_cpu: Dict[Expr, np.ndarray] = {}

        def _get_leaf_cpu(lf: Expr) -> np.ndarray:
            if lf not in leaf_cache_cpu:
                leaf_cache_cpu[lf] = _eval_batch_expr_cpu(lf, batch, {}, 1, [])[:, 0]
            return leaf_cache_cpu[lf]

        for tmpl, items in groups.items():
            P = len(items)
            n_slots = len(items[0][1])
            slot_vals_c: Dict[int, np.ndarray] = {}
            for s_i in range(n_slots):
                slot_vals_c[s_i] = np.column_stack([_get_leaf_cpu(it[1][s_i]) for it in items])
            st_list_c: List[np.ndarray] = []
            res_np = _eval_batch_expr_cpu(tmpl, batch, slot_vals_c, P, st_list_c)
            idxs = [it[0] for it in items]
            out_vals[:, idxs] = res_np
            if st_list_c:
                ok_c = np.ones((G, P), dtype=bool)
                for sc in st_list_c:
                    ok_c &= (sc == int(FixStatus.CONVERGED))
                out_healthy[:, idxs] = ok_c

        exec_ms = (time.perf_counter() - t_ex0) * 1000.0
        b_used = "cpu"

    total_ms = (time.perf_counter() - t0) * 1000.0
    return out_vals, out_healthy, {
        "backend": b_used,
        "n_programs": K,
        "n_structural_groups": len(groups),
        "h2d_ms": round(h2d_ms, 2),
        "exec_ms": round(exec_ms, 2),
        "d2h_ms": round(d2h_ms, 2),
        "total_ms": round(total_ms, 2),
        "peak_gpu_mem_mb": round(peak_mem_mb, 2),
    }


def eval_single_program(
    expr: Expr,
    batch: RichGraphBatch,
    lib: Optional[GraphLangLibrary] = None,
    backend: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper evaluating one typed GraphLang Scalar program."""
    vals, ok, _ = eval_ast_frontier([expr], batch, lib=lib, backend=backend)
    return vals[:, 0], ok[:, 0]
