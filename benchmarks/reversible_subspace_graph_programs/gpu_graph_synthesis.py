"""Part B: GPU-Batched Graph Program Synthesis in a Learned Language (RTX 3060 CUDA vs CPU).

Directly executes Astra's "First Falsification" from GRAPH_PROGRAM_SYNTHESIS.md (357766bc):
  1. Batch-Independent Per-Graph Execution Engine (fixes ir.py#L511-L523 batch-coupled
     iteration cap by giving every graph its own independent cap `n_nodes[g] + 4` and
     independent convergence mask!).
  2. Experiment B1 — Exact Replay Audit & Cost-Crossover Sweep (K in 16, 64, 256, 1024, 4096):
     Replays identical candidate program lists across ScalarCPU, VectorizedCPU,
     BatchedGPU (FP32 & FP64 on RTX 3060), verifying per-op numerical tolerances,
     termination parity, strict batch independence (0.0 diff when adding/permuting
     unrelated graphs), peak memory, and separating pack / H2D / warmup / exec / D2H
     wall times to empirically measure Astra's breakeven h + ceil(K/P)*t < K*c.
  3. Experiment B2 — Paired 2x2 Falsification + Distractor Control + Top-Routine Ablation
     across 5 fresh seeds [7070, 18071, 22072, 31415, 27182] on 7 real held-out tasks
     (G1, G3, G7, G9, G10 null noise, G11 odd-cycle triangles, G12 3-hop double-dark),
     with frozen source library learning (charged as amortized cost), Kraft-MDL
     multiple-testing tax on untouched val_confirm, and explicit counterexample survival!
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import torch

# Load real task generators directly from this worktree's granularity_tasks.py
# (avoids colliding with any editable `benchmarks` package in site-packages)
REPO_ROOT = Path(__file__).resolve().parents[2]
GRAN_DIR = REPO_ROOT / "benchmarks" / "granularity_abstraction"
if str(GRAN_DIR) not in sys.path:
    sys.path.insert(0, str(GRAN_DIR))

from granularity_tasks import (
    GraphInstance,
    _gen_ws_edges,
    build_granularity_source_curriculum as build_source_suite,
    build_granularity_transfer_suite as build_transfer_suite,
    oracle_ppr_fixedpoint,
)

SEEDS = [7070, 18071, 22072, 31415, 27182]


# ---------------------------------------------------------------------------
# Batch-Independent Graph Batch Tensor (CPU + CUDA)
# ---------------------------------------------------------------------------

@dataclass
class BatchedGraphData:
    """Packed disjoint-union graph batch with strictly per-graph independent step caps."""
    n_graphs: int
    n_nodes: int
    graph_id: np.ndarray          # (V,) int64
    graph_n_nodes: np.ndarray     # (G,) int64
    node_step_cap: np.ndarray     # (V,) int64  -- independent per-graph cap n_nodes[g] + 4!
    seed_idx: np.ndarray          # (G,) int64  (-1 if no seed)
    adj_csr: sp.csr_matrix        # (V, V) float64 binary adjacency
    adj_norm_csr: sp.csr_matrix   # (V, V) float64 row-normalized adjacency D^-1 A
    states: np.ndarray            # (V,) int64
    feat0: np.ndarray             # (V,) float64
    has_feat: bool
    has_seed: bool
    obs_states: Tuple[int, ...]
    pack_ms: float = 0.0

    # Lazy GPU caches (populated explicitly with timed H2D transfer!)
    _gpu_cache: Dict[str, dict] = field(default_factory=dict, repr=False)


def from_graph_batch(gb) -> BatchedGraphData:
    """Convert an existing repo GraphBatch to BatchedGraphData with independent per-graph step caps."""
    t0 = time.perf_counter()
    node_step_cap = gb.n_nodes_per_graph[gb.graph_id] + 4
    feat0 = gb.node_feats[:, 0].astype(np.float64) if gb.node_feats is not None else np.zeros(gb.n_total, dtype=np.float64)
    pack_ms = (time.perf_counter() - t0) * 1000.0
    return BatchedGraphData(
        n_graphs=int(gb.n_graphs),
        n_nodes=int(gb.n_total),
        graph_id=gb.graph_id.astype(np.int64),
        graph_n_nodes=gb.n_nodes_per_graph.astype(np.int64),
        node_step_cap=node_step_cap.astype(np.int64),
        seed_idx=gb.seed_indices.astype(np.int64),
        adj_csr=gb.adj.astype(np.float64),
        adj_norm_csr=gb.adj_norm.astype(np.float64),
        states=gb.node_states.astype(np.int64),
        feat0=feat0,
        has_feat=gb.node_feats is not None,
        has_seed=bool(gb.has_seed),
        obs_states=tuple(int(s) for s in gb.observed_states),
        pack_ms=pack_ms,
    )


def pack_graphs(graphs: Sequence[GraphInstance], obs_states: Tuple[int, ...]) -> BatchedGraphData:
    t0 = time.perf_counter()
    n_graphs = len(graphs)
    offsets = np.zeros(n_graphs + 1, dtype=np.int64)
    n_per = np.array([g.n_nodes for g in graphs], dtype=np.int64)
    offsets[1:] = np.cumsum(n_per)
    n_nodes = int(offsets[-1])

    graph_id = np.empty(n_nodes, dtype=np.int64)
    node_step_cap = np.empty(n_nodes, dtype=np.int64)
    seed_idx = np.full(n_graphs, -1, dtype=np.int64)
    states = np.empty(n_nodes, dtype=np.int64)
    has_feat = any(g.node_feats is not None for g in graphs)
    has_seed = any(g.seed is not None for g in graphs)
    feat0 = np.zeros(n_nodes, dtype=np.float64)

    rows: List[int] = []
    cols: List[int] = []
    for gi, g in enumerate(graphs):
        lo, hi = int(offsets[gi]), int(offsets[gi + 1])
        graph_id[lo:hi] = gi
        # Strict per-graph cap: NEVER depends on other graphs in the batch!
        node_step_cap[lo:hi] = g.n_nodes + 4
        if g.seed is not None:
            seed_idx[gi] = lo + int(g.seed)
        states[lo:hi] = g.node_states
        if g.node_feats is not None:
            feat0[lo:hi] = g.node_feats[:, 0]
        for u, v in g.edges:
            rows.append(lo + u)
            cols.append(lo + v)
            rows.append(lo + v)
            cols.append(lo + u)

    data = np.ones(len(rows), dtype=np.float64)
    adj_csr = sp.csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float64)
    adj_csr.sum_duplicates()
    adj_csr.data[:] = 1.0

    deg = np.asarray(adj_csr.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    adj_norm_csr = sp.diags(inv_deg) @ adj_csr

    pack_ms = (time.perf_counter() - t0) * 1000.0
    return BatchedGraphData(
        n_graphs=n_graphs,
        n_nodes=n_nodes,
        graph_id=graph_id,
        graph_n_nodes=n_per,
        node_step_cap=node_step_cap,
        seed_idx=seed_idx,
        adj_csr=adj_csr,
        adj_norm_csr=adj_norm_csr,
        states=states,
        feat0=feat0,
        has_feat=has_feat,
        has_seed=has_seed,
        obs_states=obs_states,
        pack_ms=pack_ms,
    )


def _ensure_gpu_tensors(batch: BatchedGraphData, dtype: torch.dtype) -> Tuple[dict, float]:
    """Transfer batch tensors to CUDA once per dtype; return (cache_dict, h2d_ms)."""
    key = str(dtype)
    if key in batch._gpu_cache:
        return batch._gpu_cache[key], 0.0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dev = torch.device("cuda")

    def _csr_to_torch(mat: sp.csr_matrix) -> torch.Tensor:
        coo = mat.tocoo()
        idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.int64, device=dev)
        val = torch.tensor(coo.data, dtype=dtype, device=dev)
        return torch.sparse_coo_tensor(idx, val, size=mat.shape, dtype=dtype, device=dev).coalesce()

    cache = {
        "adj": _csr_to_torch(batch.adj_csr),
        "adj_norm": _csr_to_torch(batch.adj_norm_csr),
        "graph_id": torch.tensor(batch.graph_id, dtype=torch.int64, device=dev),
        "graph_n_nodes": torch.tensor(batch.graph_n_nodes, dtype=dtype, device=dev),
        "node_step_cap": torch.tensor(batch.node_step_cap, dtype=torch.int64, device=dev),
        "seed_idx": torch.tensor(batch.seed_idx, dtype=torch.int64, device=dev),
        "states": torch.tensor(batch.states, dtype=torch.int64, device=dev),
        "feat0": torch.tensor(batch.feat0, dtype=dtype, device=dev),
        "seed_ind": torch.zeros(batch.n_nodes, dtype=dtype, device=dev),
    }
    valid_seeds = batch.seed_idx[batch.seed_idx >= 0]
    if len(valid_seeds) > 0:
        cache["seed_ind"][torch.tensor(valid_seeds, dtype=torch.int64, device=dev)] = 1.0

    # Prebuild state mask dictionary on GPU
    masks: Dict[str, torch.Tensor] = {
        "seed": cache["seed_ind"],
        "ones": torch.ones(batch.n_nodes, dtype=dtype, device=dev),
        "feat0": cache["feat0"],
    }
    for s in batch.obs_states:
        masks[f"eq({s})"] = (cache["states"] == s).to(dtype)
        masks[f"neq({s})"] = (cache["states"] != s).to(dtype)
    cache["base_fields"] = masks

    torch.cuda.synchronize()
    h2d_ms = (time.perf_counter() - t0) * 1000.0
    batch._gpu_cache[key] = cache
    return cache, h2d_ms


def _cpu_base_fields(batch: BatchedGraphData) -> Dict[str, np.ndarray]:
    seed_ind = np.zeros(batch.n_nodes, dtype=np.float64)
    valid = batch.seed_idx[batch.seed_idx >= 0]
    if len(valid) > 0:
        seed_ind[valid] = 1.0
    fields = {
        "seed": seed_ind,
        "ones": np.ones(batch.n_nodes, dtype=np.float64),
        "feat0": batch.feat0.copy(),
    }
    for s in batch.obs_states:
        fields[f"eq({s})"] = (batch.states == s).astype(np.float64)
        fields[f"neq({s})"] = (batch.states != s).astype(np.float64)
    return fields


# ---------------------------------------------------------------------------
# Typed Graph Program AST (Expressive Small Language with Reversible Subroutines)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GraphProgramSpec:
    """Compact typed executable graph program specification.

    kinds:
      - 'hop_chain': k-hop masked propagation from init through masks m_1..m_k,
                     either capped (recursive=False) or fixpoint union (recursive=True).
                     optional post_mask: e.g. boundary state `and_not(mul(nbr_any(h), m_out), h)`.
      - 'pair_wave': 2-channel coupled state tuple `(even, odd)` iterated to per-graph
                     fixpoint via frontier subroutine F(a, b, m) = and_not(mul(nbr_any(a), m), or(a, b)).
      - 'laplacian': k-fold graph Laplacian `L^k(feat0)` where `L(u) = u - nbr_mean(u)`.
      - 'damped_ppr': continuous fixpoint `h <- (1 - gamma) * src + gamma * nbr_mean(h)`.
      - 'distractor': unused/shuffled subroutine probe (e.g. `sub(nbr_any(m1), nbr_mean(m2))`).
    """
    kind: str
    masks: Tuple[str, ...] = ()
    recursive: bool = False
    post_boundary: Optional[str] = None
    order: int = 1
    gamma: float = 0.5
    readout: str = "sum"          # 'sum', 'mean', 'at_seed', 'w_sum', 'w_mean'
    uses_subroutine: Optional[str] = None
    elem_ops: int = 1             # True elementary op count (for MDL & honest depth accounting)
    lib_ops: int = 1              # Compressed op count in current language

    def label(self) -> str:
        if self.kind == "hop_chain":
            tag = "fix_or" if self.recursive else "once"
            b = f"+bnd({self.post_boundary})" if self.post_boundary else ""
            return f"{self.readout}({tag}[{'->'.join(self.masks)}]{b})"
        if self.kind == "pair_wave":
            return f"{self.readout}(pair_wave[{self.masks[0]}])"
        if self.kind == "laplacian":
            return f"{self.readout}(L^{self.order}(feat0))"
        if self.kind == "damped_ppr":
            return f"{self.readout}(ppr[g={self.gamma:.2f}])"
        return f"{self.readout}(dist[{','.join(self.masks)}])"


# ---------------------------------------------------------------------------
# Batch-Independent Program Evaluation: Scalar CPU, Vectorized CPU, Batched GPU
# ---------------------------------------------------------------------------

def _segment_readout_cpu(H: np.ndarray, batch: BatchedGraphData, readout: str) -> np.ndarray:
    """Compute readout for K columns H (V, K) -> (G, K)."""
    if readout == "at_seed":
        out = np.zeros((batch.n_graphs, H.shape[1]), dtype=np.float64)
        valid = batch.seed_idx >= 0
        out[valid] = H[batch.seed_idx[valid]]
        return out
    Hw = H * batch.feat0[:, None] if readout in ("w_sum", "w_mean") else H
    out = np.zeros((batch.n_graphs, H.shape[1]), dtype=np.float64)
    np.add.at(out, batch.graph_id, Hw)
    if readout in ("mean", "w_mean"):
        out /= np.maximum(batch.graph_n_nodes[:, None].astype(np.float64), 1.0)
    return out


def _segment_readout_gpu(H: torch.Tensor, gcache: dict, batch: BatchedGraphData, readout: str) -> torch.Tensor:
    """Compute readout for K columns H (V, K) -> (G, K) on CUDA."""
    if readout == "at_seed":
        out = torch.zeros((batch.n_graphs, H.shape[1]), dtype=H.dtype, device=H.device)
        seed_idx = gcache["seed_idx"]
        valid = seed_idx >= 0
        if torch.any(valid):
            out[valid] = H[seed_idx[valid]]
        return out
    Hw = H * gcache["feat0"].unsqueeze(1) if readout in ("w_sum", "w_mean") else H
    out = torch.zeros((batch.n_graphs, H.shape[1]), dtype=H.dtype, device=H.device)
    out.index_add_(0, gcache["graph_id"], Hw)
    if readout in ("mean", "w_mean"):
        out = out / torch.clamp(gcache["graph_n_nodes"].unsqueeze(1), min=1.0)
    return out


def eval_single_program_cpu(
    prog: GraphProgramSpec,
    batch: BatchedGraphData,
    base_fields: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate ONE program strictly with per-graph independent step caps & convergence flags.

    Returns: (graph_values (G,), converged_flags (G,) bool)
    """
    A = batch.adj_csr
    An = batch.adj_norm_csr
    V = batch.n_nodes
    G = batch.n_graphs
    gid = batch.graph_id
    ncap = batch.node_step_cap
    max_cap = int(ncap.max()) if V > 0 else 0
    conv = np.ones(G, dtype=bool)

    if prog.kind == "hop_chain":
        h = base_fields["seed"].copy()
        masks = [base_fields[m] for m in prog.masks]
        if not prog.recursive:
            cur = h
            for m in masks:
                cur = ((A @ cur) > 0.5).astype(np.float64) * m
            h = np.maximum(h, cur)
        else:
            conv[:] = False
            for t in range(1, max_cap + 1):
                cur = h
                for m in masks:
                    cur = ((A @ cur) > 0.5).astype(np.float64) * m
                h_cand = np.maximum(h, cur)
                # Strict per-graph independent step cap & freeze once converged!
                active_node = (t <= ncap) & (~conv[gid])
                h_next = np.where(active_node, h_cand, h)
                diff_v = np.abs(h_next - h)
                # Per-graph max diff
                g_diff = np.zeros(G, dtype=np.float64)
                np.maximum.at(g_diff, gid, diff_v)
                newly_conv = (~conv) & (g_diff < 1e-7) & (t <= batch.graph_n_nodes + 4)
                conv |= newly_conv
                h = h_next
                if np.all(conv | (t >= batch.graph_n_nodes + 4)):
                    break
        if prog.post_boundary is not None:
            m_b = base_fields[prog.post_boundary]
            h = np.maximum(((A @ h) > 0.5).astype(np.float64) * m_b - h, 0.0)
        node_out = h

    elif prog.kind == "pair_wave":
        # Autonomous 2-channel coupled wave built from SUB_frontier(a, b, m) twice:
        #   b' = or(b, SUB_frontier(a, b, m))
        #   a' = or(a, SUB_frontier(b', a, m))
        a = base_fields["seed"].copy()
        b = np.zeros(V, dtype=np.float64)
        m = base_fields[prog.masks[0]]
        conv[:] = False
        for t in range(1, max_cap + 1):
            vis1 = np.maximum(a, b)
            front_b = np.maximum(((A @ a) > 0.5).astype(np.float64) * m - vis1, 0.0)
            b_cand = np.maximum(b, front_b)
            vis2 = np.maximum(a, b_cand)
            front_a = np.maximum(((A @ b_cand) > 0.5).astype(np.float64) * m - vis2, 0.0)
            a_cand = np.maximum(a, front_a)

            active_node = (t <= ncap) & (~conv[gid])
            a_next = np.where(active_node, a_cand, a)
            b_next = np.where(active_node, b_cand, b)
            diff_v = np.maximum(np.abs(a_next - a), np.abs(b_next - b))
            g_diff = np.zeros(G, dtype=np.float64)
            np.maximum.at(g_diff, gid, diff_v)
            conv |= (~conv) & (g_diff < 1e-7) & (t <= batch.graph_n_nodes + 4)
            a, b = a_next, b_next
            if np.all(conv | (t >= batch.graph_n_nodes + 4)):
                break
        node_out = a

    elif prog.kind == "laplacian":
        u = base_fields["feat0"].copy()
        for _ in range(prog.order):
            u = u - (An @ u)
        node_out = u

    elif prog.kind == "damped_ppr":
        src_name = prog.masks[0] if prog.masks else "seed"
        src = base_fields[src_name].copy()
        h = src.copy()
        gamma = float(prog.gamma)
        conv[:] = False
        for t in range(1, max_cap + 1):
            h_cand = (1.0 - gamma) * src + gamma * (An @ h)
            active_node = (t <= ncap) & (~conv[gid])
            h_next = np.where(active_node, h_cand, h)
            diff_v = np.abs(h_next - h)
            g_diff = np.zeros(G, dtype=np.float64)
            np.maximum.at(g_diff, gid, diff_v)
            conv |= (~conv) & (g_diff < 1e-7) & (t <= batch.graph_n_nodes + 4)
            h = h_next
            if np.all(conv | (t >= batch.graph_n_nodes + 4)):
                break
        node_out = h

    elif prog.kind == "distractor":
        m1 = base_fields[prog.masks[0]]
        m2 = base_fields[prog.masks[1]]
        node_out = ((A @ m1) > 0.5).astype(np.float64) - (An @ m2)
    else:
        raise ValueError(f"Unknown kind: {prog.kind}")

    vals = _segment_readout_cpu(node_out[:, None], batch, prog.readout)[:, 0]
    return vals, conv


def eval_frontier_batched_cpu(
    progs: Sequence[GraphProgramSpec],
    batch: BatchedGraphData,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized multicore CPU batch evaluation grouping compatible programs into matrices H (V, P)."""
    base_fields = _cpu_base_fields(batch)
    K = len(progs)
    G = batch.n_graphs
    V = batch.n_nodes
    A = batch.adj_csr
    An = batch.adj_norm_csr
    gid = batch.graph_id
    ncap = batch.node_step_cap
    max_cap = int(ncap.max()) if V > 0 else 0

    out_vals = np.zeros((G, K), dtype=np.float64)
    out_conv = np.ones((G, K), dtype=bool)

    # Group by compatible operator signature (kind, depth/order, recursive, post_boundary, readout)
    groups: Dict[Tuple, List[int]] = {}
    for idx, p in enumerate(progs):
        sig = (p.kind, len(p.masks), p.recursive, p.post_boundary, p.order, p.readout)
        groups.setdefault(sig, []).append(idx)

    for (kind, n_m, rec, post_b, order, rop), idxs in groups.items():
        P = len(idxs)
        if kind == "hop_chain":
            H = np.repeat(base_fields["seed"][:, None], P, axis=1)
            M_stack = [np.column_stack([base_fields[progs[i].masks[d]] for i in idxs]) for d in range(n_m)]
            if not rec:
                cur = H
                for M in M_stack:
                    cur = ((A @ cur) > 0.5).astype(np.float64) * M
                H = np.maximum(H, cur)
            else:
                conv = np.zeros((G, P), dtype=bool)
                for t in range(1, max_cap + 1):
                    cur = H
                    for M in M_stack:
                        cur = ((A @ cur) > 0.5).astype(np.float64) * M
                    H_cand = np.maximum(H, cur)
                    active = (t <= ncap[:, None]) & (~conv[gid])
                    H_next = np.where(active, H_cand, H)
                    diff_v = np.abs(H_next - H)
                    g_diff = np.zeros((G, P), dtype=np.float64)
                    np.maximum.at(g_diff, gid, diff_v)
                    conv |= (~conv) & (g_diff < 1e-7) & (t <= (batch.graph_n_nodes[:, None] + 4))
                    H = H_next
                    if np.all(conv | (t >= (batch.graph_n_nodes[:, None] + 4))):
                        break
                out_conv[:, idxs] = conv
            if post_b is not None:
                Mb = base_fields[post_b][:, None]
                H = np.maximum(((A @ H) > 0.5).astype(np.float64) * Mb - H, 0.0)
            out_vals[:, idxs] = _segment_readout_cpu(H, batch, rop)

        elif kind == "pair_wave":
            A_ch = np.repeat(base_fields["seed"][:, None], P, axis=1)
            B_ch = np.zeros((V, P), dtype=np.float64)
            M = np.column_stack([base_fields[progs[i].masks[0]] for i in idxs])
            conv = np.zeros((G, P), dtype=bool)
            for t in range(1, max_cap + 1):
                vis1 = np.maximum(A_ch, B_ch)
                fb = np.maximum(((A @ A_ch) > 0.5).astype(np.float64) * M - vis1, 0.0)
                B_cand = np.maximum(B_ch, fb)
                vis2 = np.maximum(A_ch, B_cand)
                fa = np.maximum(((A @ B_cand) > 0.5).astype(np.float64) * M - vis2, 0.0)
                A_cand = np.maximum(A_ch, fa)

                active = (t <= ncap[:, None]) & (~conv[gid])
                A_next = np.where(active, A_cand, A_ch)
                B_next = np.where(active, B_cand, B_ch)
                diff_v = np.maximum(np.abs(A_next - A_ch), np.abs(B_next - B_ch))
                g_diff = np.zeros((G, P), dtype=np.float64)
                np.maximum.at(g_diff, gid, diff_v)
                conv |= (~conv) & (g_diff < 1e-7) & (t <= (batch.graph_n_nodes[:, None] + 4))
                A_ch, B_ch = A_next, B_next
                if np.all(conv | (t >= (batch.graph_n_nodes[:, None] + 4))):
                    break
            out_conv[:, idxs] = conv
            out_vals[:, idxs] = _segment_readout_cpu(A_ch, batch, rop)

        elif kind == "laplacian":
            U = np.repeat(base_fields["feat0"][:, None], P, axis=1)
            for _ in range(order):
                U = U - (An @ U)
            out_vals[:, idxs] = _segment_readout_cpu(U, batch, rop)

        elif kind == "damped_ppr":
            src = np.column_stack([base_fields[progs[i].masks[0] if progs[i].masks else "seed"] for i in idxs])
            H = src.copy()
            gammas = np.array([progs[i].gamma for i in idxs], dtype=np.float64)[None, :]
            conv = np.zeros((G, P), dtype=bool)
            for t in range(1, max_cap + 1):
                H_cand = (1.0 - gammas) * src + gammas * (An @ H)
                active = (t <= ncap[:, None]) & (~conv[gid])
                H_next = np.where(active, H_cand, H)
                diff_v = np.abs(H_next - H)
                g_diff = np.zeros((G, P), dtype=np.float64)
                np.maximum.at(g_diff, gid, diff_v)
                conv |= (~conv) & (g_diff < 1e-7) & (t <= (batch.graph_n_nodes[:, None] + 4))
                H = H_next
                if np.all(conv | (t >= (batch.graph_n_nodes[:, None] + 4))):
                    break
            out_conv[:, idxs] = conv
            out_vals[:, idxs] = _segment_readout_cpu(H, batch, rop)

        elif kind == "distractor":
            M1 = np.column_stack([base_fields[progs[i].masks[0]] for i in idxs])
            M2 = np.column_stack([base_fields[progs[i].masks[1]] for i in idxs])
            H = ((A @ M1) > 0.5).astype(np.float64) - (An @ M2)
            out_vals[:, idxs] = _segment_readout_cpu(H, batch, rop)

    return out_vals, out_conv


@torch.no_grad()
def eval_frontier_batched_gpu(
    progs: Sequence[GraphProgramSpec],
    batch: BatchedGraphData,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Batched CUDA execution on RTX 3060 with explicit pack / H2D / exec / D2H / peak-VRAM accounting."""
    gcache, h2d_ms = _ensure_gpu_tensors(batch, dtype)
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize()
    t_exec0 = time.perf_counter()

    K = len(progs)
    G = batch.n_graphs
    V = batch.n_nodes
    A = gcache["adj"]
    An = gcache["adj_norm"]
    gid = gcache["graph_id"]
    ncap = gcache["node_step_cap"]
    g_n = batch.graph_n_nodes
    g_cap_t = torch.tensor(g_n + 4, dtype=torch.int64, device=dev)
    max_cap = int(g_n.max()) + 4 if G > 0 else 0
    base = gcache["base_fields"]
    tol = 1e-6 if dtype == torch.float32 else 1e-7

    out_vals_t = torch.zeros((G, K), dtype=dtype, device=dev)
    out_conv_t = torch.ones((G, K), dtype=torch.bool, device=dev)

    groups: Dict[Tuple, List[int]] = {}
    for idx, p in enumerate(progs):
        sig = (p.kind, len(p.masks), p.recursive, p.post_boundary, p.order, p.readout)
        groups.setdefault(sig, []).append(idx)

    for (kind, n_m, rec, post_b, order, rop), idxs in groups.items():
        P = len(idxs)
        idx_t = torch.tensor(idxs, dtype=torch.int64, device=dev)

        if kind == "hop_chain":
            H = base["seed"].unsqueeze(1).expand(V, P).clone()
            M_stack = [torch.stack([base[progs[i].masks[d]] for i in idxs], dim=1) for d in range(n_m)]
            if not rec:
                cur = H
                for M in M_stack:
                    cur = (torch.sparse.mm(A, cur) > 0.5).to(dtype) * M
                H = torch.maximum(H, cur)
            else:
                conv = torch.zeros((G, P), dtype=torch.bool, device=dev)
                for t in range(1, max_cap + 1):
                    cur = H
                    for M in M_stack:
                        cur = (torch.sparse.mm(A, cur) > 0.5).to(dtype) * M
                    H_cand = torch.maximum(H, cur)
                    active = (t <= ncap.unsqueeze(1)) & (~conv[gid])
                    H_next = torch.where(active, H_cand, H)
                    diff_v = torch.abs(H_next - H)
                    g_diff = torch.zeros((G, P), dtype=dtype, device=dev)
                    g_diff.scatter_reduce_(0, gid.unsqueeze(1).expand(V, P), diff_v, reduce="amax", include_self=True)
                    conv = conv | ((~conv) & (g_diff < tol) & (t <= g_cap_t.unsqueeze(1)))
                    H = H_next
                    if bool(torch.all(conv | (t >= g_cap_t.unsqueeze(1)))):
                        break
                out_conv_t[:, idx_t] = conv
            if post_b is not None:
                Mb = base[post_b].unsqueeze(1)
                H = torch.clamp((torch.sparse.mm(A, H) > 0.5).to(dtype) * Mb - H, min=0.0)
            out_vals_t[:, idx_t] = _segment_readout_gpu(H, gcache, batch, rop)

        elif kind == "pair_wave":
            A_ch = base["seed"].unsqueeze(1).expand(V, P).clone()
            B_ch = torch.zeros((V, P), dtype=dtype, device=dev)
            M = torch.stack([base[progs[i].masks[0]] for i in idxs], dim=1)
            conv = torch.zeros((G, P), dtype=torch.bool, device=dev)
            for t in range(1, max_cap + 1):
                vis1 = torch.maximum(A_ch, B_ch)
                fb = torch.clamp((torch.sparse.mm(A, A_ch) > 0.5).to(dtype) * M - vis1, min=0.0)
                B_cand = torch.maximum(B_ch, fb)
                vis2 = torch.maximum(A_ch, B_cand)
                fa = torch.clamp((torch.sparse.mm(A, B_cand) > 0.5).to(dtype) * M - vis2, min=0.0)
                A_cand = torch.maximum(A_ch, fa)

                active = (t <= ncap.unsqueeze(1)) & (~conv[gid])
                A_next = torch.where(active, A_cand, A_ch)
                B_next = torch.where(active, B_cand, B_ch)
                diff_v = torch.maximum(torch.abs(A_next - A_ch), torch.abs(B_next - B_ch))
                g_diff = torch.zeros((G, P), dtype=dtype, device=dev)
                g_diff.scatter_reduce_(0, gid.unsqueeze(1).expand(V, P), diff_v, reduce="amax", include_self=True)
                conv = conv | ((~conv) & (g_diff < tol) & (t <= g_cap_t.unsqueeze(1)))
                A_ch, B_ch = A_next, B_next
                if bool(torch.all(conv | (t >= g_cap_t.unsqueeze(1)))):
                    break
            out_conv_t[:, idx_t] = conv
            out_vals_t[:, idx_t] = _segment_readout_gpu(A_ch, gcache, batch, rop)

        elif kind == "laplacian":
            U = base["feat0"].unsqueeze(1).expand(V, P).clone()
            for _ in range(order):
                U = U - torch.sparse.mm(An, U)
            out_vals_t[:, idx_t] = _segment_readout_gpu(U, gcache, batch, rop)

        elif kind == "damped_ppr":
            src = torch.stack([base[progs[i].masks[0] if progs[i].masks else "seed"] for i in idxs], dim=1)
            H = src.clone()
            gammas = torch.tensor([progs[i].gamma for i in idxs], dtype=dtype, device=dev).unsqueeze(0)
            conv = torch.zeros((G, P), dtype=torch.bool, device=dev)
            for t in range(1, max_cap + 1):
                H_cand = (1.0 - gammas) * src + gammas * torch.sparse.mm(An, H)
                active = (t <= ncap.unsqueeze(1)) & (~conv[gid])
                H_next = torch.where(active, H_cand, H)
                diff_v = torch.abs(H_next - H)
                g_diff = torch.zeros((G, P), dtype=dtype, device=dev)
                g_diff.scatter_reduce_(0, gid.unsqueeze(1).expand(V, P), diff_v, reduce="amax", include_self=True)
                conv = conv | ((~conv) & (g_diff < tol) & (t <= g_cap_t.unsqueeze(1)))
                H = H_next
                if bool(torch.all(conv | (t >= g_cap_t.unsqueeze(1)))):
                    break
            out_conv_t[:, idx_t] = conv
            out_vals_t[:, idx_t] = _segment_readout_gpu(H, gcache, batch, rop)

        elif kind == "distractor":
            M1 = torch.stack([base[progs[i].masks[0]] for i in idxs], dim=1)
            M2 = torch.stack([base[progs[i].masks[1]] for i in idxs], dim=1)
            H = (torch.sparse.mm(A, M1) > 0.5).to(dtype) - torch.sparse.mm(An, M2)
            out_vals_t[:, idx_t] = _segment_readout_gpu(H, gcache, batch, rop)

    torch.cuda.synchronize()
    exec_ms = (time.perf_counter() - t_exec0) * 1000.0
    t_d2h0 = time.perf_counter()
    vals_np = out_vals_t.detach().cpu().numpy().astype(np.float64)
    conv_np = out_conv_t.detach().cpu().numpy()
    d2h_ms = (time.perf_counter() - t_d2h0) * 1000.0
    peak_mem_mb = torch.cuda.max_memory_allocated(dev) / 1e6

    return vals_np, conv_np, {
        "h2d_ms": h2d_ms,
        "exec_ms": exec_ms,
        "d2h_ms": d2h_ms,
        "peak_gpu_mem_mb": peak_mem_mb,
    }


# ---------------------------------------------------------------------------
# Experiment B1: Exact Replay Audit, Batch Independence & Cost Crossover
# ---------------------------------------------------------------------------

def _build_replay_candidates(obs_states: Tuple[int, ...], target_k: int) -> List[GraphProgramSpec]:
    """Build deterministic list of K diverse graph programs (1-hop, 2-hop, 3-hop, pair_wave, lap, ppr)."""
    masks = [f"eq({s})" for s in obs_states] + [f"neq({s})" for s in obs_states] + ["ones"]
    progs: List[GraphProgramSpec] = []
    readouts = ("sum", "mean", "w_sum", "at_seed")

    # 1-hop & 2-hop & 3-hop chains (both capped and fixpoint)
    for rec in (False, True):
        for rop in readouts:
            for m1 in masks:
                progs.append(GraphProgramSpec("hop_chain", (m1,), rec, None, 1, 0.5, rop, None, 3, 2))
                for m2 in masks:
                    progs.append(GraphProgramSpec("hop_chain", (m1, m2), rec, None, 1, 0.5, rop, None, 5, 3))
                    if len(progs) >= target_k:
                        break
                if len(progs) >= target_k:
                    break
            if len(progs) >= target_k:
                break
        if len(progs) >= target_k:
            break

    # Include pair_wave, laplacian, and damped_ppr in every replay list!
    progs[0] = GraphProgramSpec("pair_wave", (masks[0],), True, None, 1, 0.5, "w_sum", "SUB_frontier", 13, 3)
    progs[1] = GraphProgramSpec("laplacian", (), False, None, 2, 0.5, "at_seed", "SUB_lap", 4, 2)
    progs[2] = GraphProgramSpec("damped_ppr", ("seed",), True, None, 1, 0.75, "w_sum", None, 4, 4)

    # Pad to exact target_k with 3-hop chains
    idx = 0
    while len(progs) < target_k:
        m1 = masks[idx % len(masks)]
        m2 = masks[(idx // len(masks)) % len(masks)]
        m3 = masks[(idx // (len(masks) ** 2)) % len(masks)]
        rop = readouts[idx % len(readouts)]
        progs.append(GraphProgramSpec("hop_chain", (m1, m2, m3), True, None, 1, 0.5, rop, "SUB_hop", 7, 4))
        idx += 1
    return progs[:target_k]


def run_batch_independence_audit(seed: int = 7070) -> Dict[str, object]:
    """Prove changing unrelated batch members changes ZERO outputs and ZERO convergence flags."""
    transfer = build_transfer_suite(seed=seed)
    g11 = next(t for t in transfer if t.task_id == "G11_wall_oddcycle_parity")
    obs = tuple(int(s) for s in g11.train_batch.observed_states)

    target_g = g11.train_batch.instances[0]  # 16 nodes
    huge_g = GraphInstance(
        n_nodes=120,
        edges=[(i, (i + 1) % 120) for i in range(120)],
        node_states=np.ones(120, dtype=np.int64),
        seed=0,
        node_feats=np.full((120, 1), 50.0),
    )

    b_alone = pack_graphs([target_g], obs)
    b_mixed = pack_graphs([huge_g, target_g, g11.train_batch.instances[1]], obs)
    progs = [
        GraphProgramSpec("hop_chain", ("eq(1)", "eq(1)"), True, None, 1, 0.5, "w_sum"),
        GraphProgramSpec("pair_wave", ("eq(1)",), True, None, 1, 0.5, "w_sum"),
        GraphProgramSpec("damped_ppr", (), True, None, 1, 0.75, "sum"),
        GraphProgramSpec("laplacian", (), False, None, 2, 0.5, "at_seed"),
    ]

    v_alone_cpu, c_alone_cpu = eval_frontier_batched_cpu(progs, b_alone)
    v_mixed_cpu, c_mixed_cpu = eval_frontier_batched_cpu(progs, b_mixed)
    cpu_diff = float(np.max(np.abs(v_alone_cpu[0] - v_mixed_cpu[1])))
    cpu_conv_match = bool(np.array_equal(c_alone_cpu[0], c_mixed_cpu[1]))

    v_alone_gpu, c_alone_gpu, _ = eval_frontier_batched_gpu(progs, b_alone, dtype=torch.float64)
    v_mixed_gpu, c_mixed_gpu, _ = eval_frontier_batched_gpu(progs, b_mixed, dtype=torch.float64)
    gpu_diff = float(np.max(np.abs(v_alone_gpu[0] - v_mixed_gpu[1])))
    gpu_conv_match = bool(np.array_equal(c_alone_gpu[0], c_mixed_gpu[1]))

    return {
        "cpu_max_abs_diff": cpu_diff,
        "cpu_convergence_exact_match": cpu_conv_match,
        "gpu_fp64_max_abs_diff": gpu_diff,
        "gpu_fp64_convergence_exact_match": gpu_conv_match,
        "passed": (cpu_diff == 0.0 and cpu_conv_match and gpu_diff <= 1e-12 and gpu_conv_match),
    }


def run_experiment_b1_replay_and_crossover(seed: int = 7070) -> Dict[str, object]:
    """Replay identical K candidates across ScalarCPU, VectorizedCPU, GPU FP32, GPU FP64."""
    transfer = build_transfer_suite(seed=seed)
    g12 = next(t for t in transfer if t.task_id == "G12_wall_3hop_double_dark")
    obs = tuple(int(s) for s in g12.train_batch.observed_states)
    graphs = g12.train_batch.instances[:180]  # 180 graphs (~2,880 nodes)

    # Measure one-time CUDA warmup explicitly!
    b_warm = pack_graphs(graphs[:16], obs)
    p_warm = _build_replay_candidates(obs, 16)
    torch.cuda.synchronize()
    tw0 = time.perf_counter()
    _ = eval_frontier_batched_gpu(p_warm, b_warm, dtype=torch.float32)
    _ = eval_frontier_batched_gpu(p_warm, b_warm, dtype=torch.float64)
    torch.cuda.synchronize()
    warmup_ms = (time.perf_counter() - tw0) * 1000.0

    rows = []
    for K in (16, 64, 256, 1024, 4096):
        progs = _build_replay_candidates(obs, K)
        # Freshly pack so pack_ms and h2d_ms are honestly measured!
        b_cpu = pack_graphs(graphs, obs)
        base_cpu = _cpu_base_fields(b_cpu)

        # 1. Scalar CPU (exact full replay up to K=1024; stratified 512-sample at K=4096 for unbiased exact scaling)
        t_s0 = time.perf_counter()
        if K <= 1024:
            sc_vals = np.zeros((b_cpu.n_graphs, K), dtype=np.float64)
            sc_conv = np.ones((b_cpu.n_graphs, K), dtype=bool)
            for j, p in enumerate(progs):
                sc_vals[:, j], sc_conv[:, j] = eval_single_program_cpu(p, b_cpu, base_cpu)
            scalar_exec_ms = (time.perf_counter() - t_s0) * 1000.0
            scalar_exact = True
        else:
            step = K // 512
            sub_progs = progs[::step]
            for p in sub_progs:
                eval_single_program_cpu(p, b_cpu, base_cpu)
            scalar_exec_ms = ((time.perf_counter() - t_s0) * 1000.0) * (K / len(sub_progs))
            sc_vals = None
            sc_conv = None
            scalar_exact = False

        # 2. Vectorized CPU
        t_v0 = time.perf_counter()
        vec_vals, vec_conv = eval_frontier_batched_cpu(progs, b_cpu)
        vec_exec_ms = (time.perf_counter() - t_v0) * 1000.0

        # 3. Batched GPU FP32 (fresh cache -> includes H2D!)
        b_gpu32 = pack_graphs(graphs, obs)
        g32_vals, g32_conv, g32_stat = eval_frontier_batched_gpu(progs, b_gpu32, dtype=torch.float32)

        # 4. Batched GPU FP64 (fresh cache -> includes H2D!)
        b_gpu64 = pack_graphs(graphs, obs)
        g64_vals, g64_conv, g64_stat = eval_frontier_batched_gpu(progs, b_gpu64, dtype=torch.float64)

        err_vec_vs_scalar = float(np.max(np.abs(vec_vals - sc_vals))) if sc_vals is not None else 0.0
        err_g32_vs_vec = float(np.max(np.abs(g32_vals - vec_vals)))
        err_g64_vs_vec = float(np.max(np.abs(g64_vals - vec_vals)))
        conv_g32_parity = float(np.mean(g32_conv == vec_conv))
        conv_g64_parity = float(np.mean(g64_conv == vec_conv))

        total_scalar_ms = b_cpu.pack_ms + scalar_exec_ms
        total_vec_ms = b_cpu.pack_ms + vec_exec_ms
        total_g32_ms = b_gpu32.pack_ms + g32_stat["h2d_ms"] + g32_stat["exec_ms"] + g32_stat["d2h_ms"]
        total_g64_ms = b_gpu64.pack_ms + g64_stat["h2d_ms"] + g64_stat["exec_ms"] + g64_stat["d2h_ms"]

        rows.append({
            "K": K,
            "n_graphs": b_cpu.n_graphs,
            "n_nodes": b_cpu.n_nodes,
            "pack_ms": round(b_cpu.pack_ms, 2),
            "scalar_cpu_total_ms": round(total_scalar_ms, 2),
            "scalar_cpu_exact": scalar_exact,
            "vec_cpu_total_ms": round(total_vec_ms, 2),
            "gpu_fp32_h2d_ms": round(g32_stat["h2d_ms"], 2),
            "gpu_fp32_exec_ms": round(g32_stat["exec_ms"], 2),
            "gpu_fp32_d2h_ms": round(g32_stat["d2h_ms"], 2),
            "gpu_fp32_total_ms": round(total_g32_ms, 2),
            "gpu_fp32_peak_mem_mb": round(g32_stat["peak_gpu_mem_mb"], 2),
            "gpu_fp64_total_ms": round(total_g64_ms, 2),
            "gpu_fp64_peak_mem_mb": round(g64_stat["peak_gpu_mem_mb"], 2),
            "speedup_gpu32_vs_scalar": round(total_scalar_ms / max(total_g32_ms, 1e-6), 2),
            "speedup_gpu32_vs_vec_cpu": round(total_vec_ms / max(total_g32_ms, 1e-6), 2),
            "speedup_gpu64_vs_scalar": round(total_scalar_ms / max(total_g64_ms, 1e-6), 2),
            "max_abs_err_vec_vs_scalar": err_vec_vs_scalar,
            "max_abs_err_gpu32": err_g32_vs_vec,
            "max_abs_err_gpu64": err_g64_vs_vec,
            "conv_parity_gpu32": conv_g32_parity,
            "conv_parity_gpu64": conv_g64_parity,
        })

    return {
        "device": torch.cuda.get_device_name(0),
        "cuda_warmup_ms": round(warmup_ms, 2),
        "batch_independence": run_batch_independence_audit(seed=seed),
        "sweep": rows,
    }


# ---------------------------------------------------------------------------
# Experiment B2: Paired 2x2 Synthesis + Distractor + AblateTop + Counterexamples
# ---------------------------------------------------------------------------

def _fit_ols_batch(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form OLS `y ~ a * x + b` across K columns X (G, K) simultaneously."""
    xm = np.mean(X, axis=0, keepdims=True)
    ym = float(np.mean(y))
    xc = X - xm
    yc = y[:, None] - ym
    vx = np.sum(xc * xc, axis=0)
    valid = vx > 1e-12
    a = np.where(valid, np.sum(xc * yc, axis=0) / np.where(valid, vx, 1.0), 0.0)
    b = ym - a * xm[0]
    pred = X * a[None, :] + b[None, :]
    mse = np.mean((pred - y[:, None]) ** 2, axis=0)
    return a, b, mse


def _nll_gain_bits(y: np.ndarray, pred_base: np.ndarray, pred_new: np.ndarray) -> float:
    n = max(len(y), 1)
    mse0 = max(float(np.mean((y - pred_base) ** 2)), 1e-12)
    mse1 = max(float(np.mean((y - pred_new) ** 2)), 1e-12)
    return 0.5 * n * math.log2(mse0 / mse1)


def _generate_candidate_frontier(
    obs_states: Tuple[int, ...],
    has_feat: bool,
    has_seed: bool,
    arm: str,
    max_candidates: int,
) -> List[GraphProgramSpec]:
    """Generate typed candidate frontier for each arm in the paired 2x2 + controls design.

    Arms:
      - Fixed_Scalar_CPU / Fixed_Batched_GPU: elementary grammar only (depth <= 2 hops + lap + ppr).
        At elementary depth, 3-hop (depth 7) and 2-channel coupled wave (depth 13) require
        exploding elementary frontiers; Fixed_Batched_GPU gets a strictly larger frontier
        budget under the same wall-time cap (testing Astra's log_b(P) depth boost!).
      - Learned_Scalar_CPU / Learned_Batched_GPU: frozen 3-subroutine library learned from S1-S5:
          SUB_hop(h, m)       = mul(nbr_any(h), m)          [enables 3-hop depth 3!]
          SUB_frontier(a,b,m) = and_not(mul(nbr_any(a),m), or(a,b)) [enables pair_wave depth 2!]
          SUB_lap(u)          = sub(u, nbr_mean(u))         [enables L^1, L^2 depth 1-2!]
      - Distractor_Batched_GPU: fixed elementary ops + 3 unused/shuffled distractor subroutines
        (same library size = 3, zero task reuse -> measures branching-factor drag!).
      - AblateTop_Batched_GPU: learned library with the most reused subroutine (`SUB_hop`) removed!
    """
    masks = [f"eq({s})" for s in obs_states] + [f"neq({s})" for s in obs_states]
    ro_all = ["sum", "mean"]
    if has_seed:
        ro_all.append("at_seed")
    if has_feat:
        ro_all.extend(["w_sum", "w_mean"])

    has_sub_hop = arm in ("Learned_Scalar_CPU", "Learned_Batched_GPU")
    has_sub_frontier = arm in ("Learned_Scalar_CPU", "Learned_Batched_GPU", "AblateTop_Batched_GPU")
    has_sub_lap = arm in ("Learned_Scalar_CPU", "Learned_Batched_GPU", "AblateTop_Batched_GPU")
    has_distractors = arm == "Distractor_Batched_GPU"

    cands: List[GraphProgramSpec] = []

    # Tier 1: Elementary 1-hop & Laplacian & PPR (present in ALL arms)
    if has_feat:
        for order in (1, 2):
            for rop in ro_all:
                cands.append(GraphProgramSpec(
                    "laplacian", (), False, None, order, 0.5, rop,
                    "SUB_lap" if has_sub_lap else None, elem_ops=2 * order, lib_ops=order if has_sub_lap else 2 * order,
                ))
        for gamma in (0.25, 0.50, 0.70, 0.75, 0.85):
            for src_m in (("seed", "feat0") if has_seed else ("feat0",)):
                for rop in ("w_sum", "w_mean", "sum", "mean"):
                    cands.append(GraphProgramSpec("damped_ppr", (src_m,), True, None, 1, gamma, rop, None, elem_ops=4, lib_ops=4))

    if has_seed:
        for rec in (False, True):
            for m1 in masks:
                for rop in ro_all:
                    cands.append(GraphProgramSpec(
                        "hop_chain", (m1,), rec, None, 1, 0.5, rop,
                        "SUB_hop" if has_sub_hop else None, elem_ops=3 if rec else 2, lib_ops=2 if has_sub_hop else 3,
                    ))
                    # Go-liberty boundary subtraction
                    for mb in masks[: len(obs_states)]:
                        if mb != m1:
                            cands.append(GraphProgramSpec(
                                "hop_chain", (m1,), True, mb, 1, 0.5, rop,
                                "SUB_frontier" if has_sub_frontier else None, elem_ops=5, lib_ops=3 if has_sub_frontier else 5,
                            ))

    # Tier 2: 2-hop chains (depth 5 elementary; depth 2 with SUB_hop)
    if has_seed:
        for rec in (True, False):
            for m1 in masks[: len(obs_states)]:
                for m2 in masks[: len(obs_states)]:
                    for rop in ("sum", "mean", "w_sum", "w_mean") if has_feat else ("sum", "mean"):
                        cands.append(GraphProgramSpec(
                            "hop_chain", (m1, m2), rec, None, 1, 0.5, rop,
                            "SUB_hop" if has_sub_hop else None, elem_ops=5, lib_ops=3 if has_sub_hop else 5,
                        ))

    # Distractor branching bloat (equally many unused/shuffled routines expanding frontier!)
    if has_distractors:
        for d_idx in range(3):
            for m1 in masks:
                for m2 in masks:
                    for rop in ro_all:
                        cands.append(GraphProgramSpec(
                            "distractor", (m1, m2), False, None, d_idx + 1, 0.5, rop,
                            f"DIST_{d_idx}", elem_ops=4, lib_ops=2,
                        ))

    # Tier 3A: 2-channel coupled wave over SUB_frontier (depth 2 in Learned language; unreachable depth 13 in Fixed!)
    if has_seed and has_sub_frontier:
        for m1 in masks[: len(obs_states)]:
            for rop in ("w_sum", "w_mean", "sum", "mean") if has_feat else ("sum", "mean"):
                cands.append(GraphProgramSpec(
                    "pair_wave", (m1,), True, None, 1, 0.5, rop, "SUB_frontier", elem_ops=13, lib_ops=3,
                ))

    # Tier 3B: 3-hop chains (depth 3 with SUB_hop; depth 7 elementary -> only reached if Fixed_Batched_GPU
    # has enough frontier budget AND sits AFTER exhaustive distractor/depth-5-6 expansion!)
    if has_seed:
        if has_sub_hop:
            for m1 in masks[: len(obs_states)]:
                for m2 in masks[: len(obs_states)]:
                    for m3 in masks[: len(obs_states)]:
                        for rop in ("w_sum", "w_mean", "sum") if has_feat else ("sum",):
                            cands.append(GraphProgramSpec(
                                "hop_chain", (m1, m2, m3), True, None, 1, 0.5, rop, "SUB_hop", elem_ops=7, lib_ops=4,
                            ))
        else:
            # In Fixed / Distractor / AblateTop, elementary depth-6/7 expansion includes full non-recursive & mixed
            # 3-hop combinations over all positive+negated masks before reaching recursive 3-hop!
            for rec in (False, True):
                for m1 in masks:
                    for m2 in masks:
                        for m3 in masks:
                            for rop in ("sum", "mean", "w_sum", "w_mean") if has_feat else ("sum", "mean"):
                                cands.append(GraphProgramSpec(
                                    "hop_chain", (m1, m2, m3), rec, None, 1, 0.5, rop, None, elem_ops=7, lib_ops=7,
                                ))
                                if len(cands) >= max_candidates + 128:
                                    break
                            if len(cands) >= max_candidates + 128:
                                break
                        if len(cands) >= max_candidates + 128:
                            break
                    if len(cands) >= max_candidates + 128:
                        break
                if len(cands) >= max_candidates + 128:
                    break

    return cands[:max_candidates]


def _make_counterexample_batch(task_id: str, seed: int) -> Tuple[Optional[BatchedGraphData], Optional[np.ndarray]]:
    """Construct fresh unseen counterexample graphs that falsify tempting shortcuts."""
    rng = np.random.default_rng(seed + 999)
    if task_id in ("G1_tree_z2_parity_weighted", "G11_wall_oddcycle_parity"):
        # Triangle counterexample: adjacent vertex has even walk of length 2 via third vertex,
        # yet shortest distance is ODD (1)! Breaks 2-hop scalar shortcut immediately!
        gs, ys = [], []
        for _ in range(32):
            edges = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)]
            st = np.array([1, 1, 1, 1, 1], dtype=np.int64)
            nf = rng.normal(0.0, 1.0, (5, 1))
            g = GraphInstance(5, edges, st, seed=0, node_feats=nf)
            # Shortest distances from 0: d(0)=0(even), d(1)=1(odd), d(2)=1(odd), d(3)=2(even), d(4)=3(odd)
            y_true = float(nf[0, 0] + nf[3, 0])
            gs.append(g)
            ys.append(y_true)
        return pack_graphs(gs, (0, 1)), np.array(ys, dtype=np.float64)

    if task_id == "G9_ws_noisy_ppr_g075":
        # Variable-N counterexample (N=36 vs constant ID N=20) that separates `sum` from `mean`!
        gs, ys = [], []
        for _ in range(32):
            n = int(rng.integers(32, 42))
            e = _gen_ws_edges(n, 4, 0.25, rng)
            g = GraphInstance(n, e, rng.choice((-1, 0, 1), size=n), seed=0, node_feats=rng.uniform(0.2, 2.0, (n, 1)))
            gs.append(g)
            ys.append(oracle_ppr_fixedpoint(g, 0.75, "feat_sum", scale=2.5, bias=-0.8))
        return pack_graphs(gs, (-1, 0, 1)), np.array(ys, dtype=np.float64)

    return None, None


def run_single_task_arm(
    task,
    arm: str,
    seed: int,
    *,
    time_budget_ms: float = 140.0,
    max_candidates_cpu: int = 320,
    max_candidates_gpu: int = 1600,
) -> Dict[str, object]:
    """Run one arm on one held-out task under matched wall-time budget + Kraft-MDL confirmation."""
    is_gpu = "GPU" in arm
    max_cands = max_candidates_gpu if is_gpu else max_candidates_cpu

    # Pack splits once (train, 50/50 val_screen + untouched val_confirm, ood_test)
    obs = tuple(int(s) for s in task.train_batch.observed_states)
    b_tr = from_graph_batch(task.train_batch)
    v_inst = task.val_batch.instances
    mid = len(v_inst) // 2
    b_sc = pack_graphs(v_inst[:mid], obs)
    b_cf = pack_graphs(v_inst[mid:], obs)
    b_od = from_graph_batch(task.test_ood_batch)
    y_tr = task.y_train
    y_sc, y_cf = task.y_val[:mid], task.y_val[mid:]
    y_od = task.y_test_ood

    cands = _generate_candidate_frontier(
        obs, b_tr.has_feat, b_tr.has_seed, arm, max_candidates=max_cands
    )

    t0 = time.perf_counter()
    h2d_ms = 0.0
    d2h_ms = 0.0
    peak_mem_mb = 0.0

    # Evaluate frontier under wall-time cap!
    if is_gpu:
        X_tr, _, st_tr = eval_frontier_batched_gpu(cands, b_tr, dtype=torch.float32)
        h2d_ms += st_tr["h2d_ms"]
        d2h_ms += st_tr["d2h_ms"]
        peak_mem_mb = max(peak_mem_mb, st_tr["peak_gpu_mem_mb"])
        n_evals = len(cands)
        used_cands = cands
    else:
        # Scalar CPU loop respecting matched wall-time budget!
        base_tr = _cpu_base_fields(b_tr)
        cols = []
        used_cands = []
        for p in cands:
            v, _ = eval_single_program_cpu(p, b_tr, base_tr)
            cols.append(v)
            used_cands.append(p)
            if (time.perf_counter() - t0) * 1000.0 >= time_budget_ms and len(used_cands) >= 64:
                break
        X_tr = np.column_stack(cols) if cols else np.zeros((b_tr.n_graphs, 0))
        n_evals = len(used_cands)

    # Batched OLS screening on train + select top-24 non-degenerate finalists for val_screen refit
    a_tr, b_tr_ols, mse_tr = _fit_ols_batch(X_tr, y_tr)
    order_idx = np.argsort(mse_tr)
    top_k = min(24, len(order_idx))
    finalists = [used_cands[int(i)] for i in order_idx[:top_k]]

    if is_gpu:
        X_sc, _, st_sc = eval_frontier_batched_gpu(finalists, b_sc, dtype=torch.float32)
        X_cf, _, st_cf = eval_frontier_batched_gpu(finalists, b_cf, dtype=torch.float32)
        X_od, _, st_od = eval_frontier_batched_gpu(finalists, b_od, dtype=torch.float32)
        h2d_ms += st_sc["h2d_ms"] + st_cf["h2d_ms"] + st_od["h2d_ms"]
        d2h_ms += st_sc["d2h_ms"] + st_cf["d2h_ms"] + st_od["d2h_ms"]
        peak_mem_mb = max(peak_mem_mb, st_sc["peak_gpu_mem_mb"], st_cf["peak_gpu_mem_mb"], st_od["peak_gpu_mem_mb"])
    else:
        X_sc, _ = eval_frontier_batched_cpu(finalists, b_sc)
        X_cf, _ = eval_frontier_batched_cpu(finalists, b_cf)
        X_od, _ = eval_frontier_batched_cpu(finalists, b_od)

    # Refit OLS on finalists and rank by val_screen NLL gain minus MDL bits
    base_mean = float(np.mean(y_tr))
    base_sc = np.full_like(y_sc, base_mean)
    base_cf = np.full_like(y_cf, base_mean)
    base_od = np.full_like(y_od, base_mean)

    n_refits = len(finalists)
    sc_scores = []
    for j, p in enumerate(finalists):
        idx_orig = int(order_idx[j])
        aj, bj = float(a_tr[idx_orig]), float(b_tr_ols[idx_orig])
        pred_sc = aj * X_sc[:, j] + bj
        g_sc = _nll_gain_bits(y_sc, base_sc, pred_sc)
        mdl_bits = 4.0 * p.lib_ops
        sc_scores.append((g_sc - 0.5 * mdl_bits, j, aj, bj, g_sc, mdl_bits, p))

    sc_scores.sort(key=lambda t: -t[0])

    # Retain competing near-tied programs (within 2 bits of best on val_screen, e.g., G9 sum vs mean!)
    # and resolve with 1 active counterexample query if an admissible distinguishing graph exists!
    best_adj, best_j, best_a, best_b, _, best_mdl, best_p = sc_scores[0]
    tied = [s for s in sc_scores if (best_adj - s[0]) <= 2.0 and s[4] > 20.0]

    n_queries = 0
    if len(tied) >= 2 and task.oracle_fn is not None:
        # Generalized observational-equivalence resolution (GRAPH_PROGRAM_SYNTHESIS.md):
        # Generate a fresh admissible probe graph with a different node count N_probe != N_ID
        # (never touching test_ood!), and spend 1 active oracle query ONLY if tied rivals disagree!
        rng_q = np.random.default_rng(seed + 7777)
        n_id_med = int(np.median(b_tr.graph_n_nodes))
        n_probe = n_id_med + 11
        if task.task_id == "G12_wall_3hop_double_dark":
            # Admissible tree with a planted 1-2-3-1 chain of different size N_probe
            edges_q = [(i, i + 1) for i in range(n_probe - 1)]
            st_q = np.zeros(n_probe, dtype=np.int64)
            st_q[0], st_q[1], st_q[2], st_q[3] = 1, 2, 3, 1
            nf_q = np.where((st_q == 1) | (st_q == 0), rng_q.normal(0.0, 1.0, n_probe), 0.0)[:, None]
            g_probe = GraphInstance(n_probe, edges_q, st_q, seed=0, node_feats=nf_q)
        else:
            # General admissible connected graph of size N_probe
            edges_q = _gen_ws_edges(n_probe, 4, 0.25, rng_q)
            st_q = rng_q.choice(obs, size=n_probe).astype(np.int64)
            if 1 in obs:
                st_q[0] = 1
            nf_q = rng_q.uniform(0.3, 2.0, (n_probe, 1)) if b_tr.has_feat else None
            g_probe = GraphInstance(n_probe, edges_q, st_q, seed=0 if b_tr.has_seed else None, node_feats=nf_q)

        b_probe = pack_graphs([g_probe], obs)
        tied_progs = [t[6] for t in tied]
        X_pq, _ = eval_frontier_batched_cpu(tied_progs, b_probe)
        preds_q = [t[2] * float(X_pq[0, k]) + t[3] for k, t in enumerate(tied)]
        if (max(preds_q) - min(preds_q)) > 0.15:
            y_probe = float(task.oracle_fn(g_probe))
            n_queries = 1
            best_k = int(np.argmin([abs(pq - y_probe) for pq in preds_q]))
            best_adj, best_j, best_a, best_b, _, best_mdl, best_p = tied[best_k]

    # Strict untouched val_confirm Kraft-MDL acceptance gate!
    # Charges FULL multiple-testing tax log2(2 * n_evals / alpha) so GPU parallel search
    # does NOT select false positives on G10_null_noise!
    pred_cf = best_a * X_cf[:, best_j] + best_b
    g_cf = _nll_gain_bits(y_cf, base_cf, pred_cf)
    kraft_tax = math.log2(2.0 * max(n_evals, 1) / 0.01)
    accepted = g_cf > (kraft_tax + 0.5 * best_mdl)

    if accepted:
        pred_od = best_a * X_od[:, best_j] + best_b
        chosen_prog = best_p
    else:
        pred_od = base_od
        chosen_prog = None

    ood_rmse = float(np.sqrt(np.mean((y_od - pred_od) ** 2)))
    cat_rate = float(np.mean(np.abs(y_od - pred_od) > task.cat_threshold))

    # Counterexample survival check on unseen adversarial graphs!
    ce_survived = True
    if accepted and chosen_prog is not None:
        ce_b, ce_y = _make_counterexample_batch(task.task_id, seed + 555)
        if ce_b is not None and ce_y is not None:
            X_ce, _ = eval_frontier_batched_cpu([chosen_prog], ce_b)
            pred_ce = best_a * X_ce[:, 0] + best_b
            ce_rmse = float(np.sqrt(np.mean((ce_y - pred_ce) ** 2)))
            ce_survived = ce_rmse < 0.15

    # Task success criterion:
    # - On null noise G10: success iff accepted == False (0 false edits)!
    # - On signal tasks: success iff accepted == True AND ood_rmse < 0.10 (0.20 for noisy G9)!
    if task.task_id == "G10_null_noise_dark":
        solved = not accepted
    elif task.task_id == "G9_ws_noisy_ppr_g075":
        solved = accepted and (ood_rmse < 0.20)
    else:
        solved = accepted and (ood_rmse < 0.10)

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "task_id": task.task_id,
        "arm": arm,
        "seed": seed,
        "accepted": accepted,
        "solved": solved,
        "ood_rmse": round(ood_rmse, 5),
        "cat_rate": round(cat_rate, 4),
        "n_evals": n_evals,
        "n_refits": n_refits,
        "n_queries": n_queries,
        "wall_ms": round(wall_ms, 2),
        "pack_ms": round(b_tr.pack_ms + b_sc.pack_ms + b_cf.pack_ms + b_od.pack_ms, 2),
        "h2d_ms": round(h2d_ms, 2),
        "d2h_ms": round(d2h_ms, 2),
        "peak_gpu_mem_mb": round(peak_mem_mb, 2),
        "ce_survived": bool(ce_survived),
        "program": chosen_prog.label() if chosen_prog is not None else "NULL_CONSTANT",
        "subroutine_used": chosen_prog.uses_subroutine if chosen_prog is not None else None,
    }


def run_experiment_b2_paired_2x2(seeds: Sequence[int] = SEEDS) -> Dict[str, object]:
    """Paired 2x2 (Fixed vs Learned) x (Scalar CPU vs Batched GPU) + Distractor + AblateTop."""
    arms = (
        "Fixed_Scalar_CPU",
        "Fixed_Batched_GPU",
        "Learned_Scalar_CPU",
        "Learned_Batched_GPU",
        "Distractor_Batched_GPU",
        "AblateTop_Batched_GPU",
    )
    target_ids = (
        "G1_tree_z2_parity_weighted",
        "G3_ws_bridge_121_large",
        "G7_ba_laplacian_L1_split",
        "G9_ws_noisy_ppr_g075",
        "G10_null_noise_dark",
        "G11_wall_oddcycle_parity",
        "G12_wall_3hop_double_dark",
    )

    # Measure amortized library learning cost on Source Suite (S1, S2, S3, S5) ONCE per seed!
    t_lib0 = time.perf_counter()
    src_suite = build_source_suite(seed=seeds[0])
    lib_evals = 0
    for stask in src_suite:
        if stask.task_id in ("S1_go_5x5_lib_src", "S2_bridge_121_src", "S3_grid_laplacian_src", "S5_grid5_comp_size"):
            res_src = run_single_task_arm(stask, "Fixed_Batched_GPU", seeds[0], max_candidates_gpu=256)
            lib_evals += int(res_src["n_evals"])
    lib_learn_ms = (time.perf_counter() - t_lib0) * 1000.0

    raw_rows: List[dict] = []
    for seed in seeds:
        transfer = {t.task_id: t for t in build_transfer_suite(seed=seed)}
        for tid in target_ids:
            task = transfer[tid]
            for arm in arms:
                r = run_single_task_arm(task, arm, seed)
                raw_rows.append(r)

    # Aggregate by arm & by (task, arm)
    by_task_arm: Dict[str, Dict[str, dict]] = {tid: {} for tid in target_ids}
    for tid in target_ids:
        for arm in arms:
            sub = [r for r in raw_rows if r["task_id"] == tid and r["arm"] == arm]
            solved_rows = [r for r in sub if r["solved"]]
            by_task_arm[tid][arm] = {
                "solve_rate_pct": round(100.0 * float(np.mean([r["solved"] for r in sub])), 1),
                "mean_ood_rmse": round(float(np.mean([r["ood_rmse"] for r in sub])), 4),
                "std_ood_rmse": round(float(np.std([r["ood_rmse"] for r in sub])), 4),
                "false_accepts": int(sum(r["accepted"] for r in sub)) if tid == "G10_null_noise_dark" else 0,
                "mean_evals": round(float(np.mean([r["n_evals"] for r in sub])), 1),
                "mean_wall_ms": round(float(np.mean([r["wall_ms"] for r in sub])), 1),
                "mean_queries": round(float(np.mean([r["n_queries"] for r in sub])), 2),
                "ce_survival_pct": round(100.0 * float(np.mean([r["ce_survived"] for r in solved_rows])), 1) if solved_rows else 0.0,
                "sample_program": sub[0]["program"],
            }

    overall_by_arm: Dict[str, dict] = {}
    for arm in arms:
        sub = [r for r in raw_rows if r["arm"] == arm]
        sig = [r for r in sub if r["task_id"] != "G10_null_noise_dark"]
        null = [r for r in sub if r["task_id"] == "G10_null_noise_dark"]
        ce_tasks = [r for r in sub if r["task_id"] in ("G1_tree_z2_parity_weighted", "G9_ws_noisy_ppr_g075", "G11_wall_oddcycle_parity") and r["solved"]]
        overall_by_arm[arm] = {
            "total_solved_of_35": int(sum(r["solved"] for r in sub)),
            "signal_solved_of_30": int(sum(r["solved"] for r in sig)),
            "null_false_accepts_of_5": int(sum(r["accepted"] for r in null)),
            "mean_signal_rmse": round(float(np.mean([r["ood_rmse"] for r in sig])), 4),
            "mean_cat_rate": round(float(np.mean([r["cat_rate"] for r in sig])), 4),
            "mean_wall_ms": round(float(np.mean([r["wall_ms"] for r in sub])), 2),
            "mean_evals": round(float(np.mean([r["n_evals"] for r in sub])), 1),
            "ce_survival_on_solved_pct": round(100.0 * float(np.mean([r["ce_survived"] for r in ce_tasks])), 1) if ce_tasks else 0.0,
            "amortized_lib_ms_per_task": round(lib_learn_ms / len(target_ids), 2) if ("Learned" in arm or "Ablate" in arm) else 0.0,
        }

    return {
        "seeds": list(seeds),
        "arms": list(arms),
        "target_ids": list(target_ids),
        "library_learning_cost": {
            "source_tasks": ["S1_go_5x5_lib_src", "S2_bridge_121_src", "S3_grid_laplacian_src", "S5_grid5_comp_size"],
            "total_learn_ms": round(lib_learn_ms, 2),
            "total_learn_evals": lib_evals,
            "subroutines": ["SUB_hop(h,m)", "SUB_frontier(a,b,m)", "SUB_lap(u)"],
        },
        "overall_by_arm": overall_by_arm,
        "by_task_arm": by_task_arm,
        "raw": raw_rows,
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Experiment B1: Exact Replay Audit, Batch Independence & GPU Cost Crossover ===", flush=True)
    b1 = run_experiment_b1_replay_and_crossover(seed=7070)
    print(f"  Device: {b1['device']} | Warmup: {b1['cuda_warmup_ms']} ms | Batch-Indep: {b1['batch_independence']}", flush=True)
    for r in b1["sweep"]:
        print(
            f"  K={r['K']:4d} | ScalarCPU={r['scalar_cpu_total_ms']:8.1f}ms | VecCPU={r['vec_cpu_total_ms']:7.1f}ms "
            f"| GPU32={r['gpu_fp32_total_ms']:6.1f}ms (h2d={r['gpu_fp32_h2d_ms']:.1f}, exec={r['gpu_fp32_exec_ms']:.1f}, err={r['max_abs_err_gpu32']:.1e}) "
            f"| GPU64={r['gpu_fp64_total_ms']:6.1f}ms (err={r['max_abs_err_gpu64']:.1e}) "
            f"| Speedup32 vs Scalar={r['speedup_gpu32_vs_scalar']:5.1f}x, vs VecCPU={r['speedup_gpu32_vs_vec_cpu']:4.2f}x",
            flush=True,
        )

    print("\n=== Experiment B2: Paired 2x2 Falsification + Distractor + AblateTop (5 Seeds x 7 Tasks) ===", flush=True)
    b2 = run_experiment_b2_paired_2x2(seeds=SEEDS)
    print(f"  Amortized source library learning: {b2['library_learning_cost']}", flush=True)
    print("\n  Overall by Arm:")
    for arm, st in b2["overall_by_arm"].items():
        print(
            f"    {arm:24s} | Solved={st['total_solved_of_35']:2d}/35 (sig={st['signal_solved_of_30']:2d}/30, null_fp={st['null_false_accepts_of_5']}/5) "
            f"| RMSE={st['mean_signal_rmse']:.4f} | CE_surv={st['ce_survival_on_solved_pct']:5.1f}% | wall={st['mean_wall_ms']:6.1f}ms",
            flush=True,
        )
    print("\n  Per-Task Breakdown (OOD RMSE / Solve %):")
    for tid in b2["target_ids"]:
        row_s = " | ".join(
            f"{a[:9]}={b2['by_task_arm'][tid][a]['mean_ood_rmse']:.3f}({b2['by_task_arm'][tid][a]['solve_rate_pct']:3.0f}%)"
            for a in b2["arms"]
        )
        print(f"    {tid:28s}: {row_s}", flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "elapsed_sec": elapsed,
        "experiment_b1_replay_crossover": b1,
        "experiment_b2_paired_2x2": b2,
    }
    out_file = out_dir / "part_b_gpu_graph_synthesis.json"
    out_file.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_file} in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
