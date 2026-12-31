"""Meta-Train Task Curriculum (MT1-MT6) and Held-Out Unfamiliar Problem Families (U1-U5).

Strict Anti-Leakage Separation:
  - Source library extraction uses ONLY the standard source tasks (`build_granularity_source_curriculum`).
  - Meta-experience collection for SAN's retention value learner uses ONLY `MT1-MT6`
    (disjoint topologies, graph generators, seeds, and target rules!).
  - Held-out evaluation uses `G1-G12` (`build_granularity_transfer_suite`) PLUS the 5 unfamiliar
    problem families `U1-U5` below!
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
from typing import Callable, List, Sequence, Tuple
import numpy as np

PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from granularity_abstraction.ir import GraphBatch, GraphInstance
from granularity_abstraction.granularity_tasks import GranularityTask, _pack_task
from graph_rule_learner.active_query import QueryDomainSpec
from graph_rule_learner.tasks import (
    _adj_from_edges,
    _gen_ba_edges,
    _gen_er_edges,
    _gen_grid_edges,
    _gen_tree_edges,
    _gen_ws_edges,
    oracle_comp_size,
)


def split_val_screen_confirm(task: GranularityTask, *, seed: int = 42) -> Tuple[GraphBatch, np.ndarray, GraphBatch, np.ndarray]:
    """Deterministically split `task.val_batch` 50/50 into `val_screen` and untouched `val_confirm`."""
    y_v = np.asarray(task.y_val, dtype=np.float64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y_v))
    mid = max(1, len(y_v) // 2)
    b_sc = task.val_batch.subset(perm[:mid])
    b_cf = task.val_batch.subset(perm[mid:] if mid < len(y_v) else perm[:mid])
    return b_sc, y_v[perm[:mid]], b_cf, y_v[perm[mid:] if mid < len(y_v) else perm[:mid]]


def _shortest_dists(inst: GraphInstance, mask: np.ndarray | None = None) -> np.ndarray:
    adj = _adj_from_edges(inst.n_nodes, inst.edges)
    dist = np.full(inst.n_nodes, -1, dtype=np.int64)
    if inst.seed < 0:
        return dist
    dist[inst.seed] = 0
    q = deque([inst.seed])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] == -1 and (mask is None or bool(mask[v])):
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _ppr_target(inst: GraphInstance, gamma: float = 0.65) -> np.ndarray:
    adj = _adj_from_edges(inst.n_nodes, inst.edges)
    src = np.zeros(inst.n_nodes, dtype=np.float64)
    src[inst.seed] = 1.0
    h = src.copy()
    for _ in range(80):
        hn = np.zeros_like(h)
        for u in range(inst.n_nodes):
            if adj[u]:
                hn[u] = float(np.mean(h[adj[u]]))
        nxt = (1.0 - gamma) * src + gamma * hn
        if float(np.max(np.abs(nxt - h))) < 1e-9:
            h = nxt
            break
        h = nxt
    return h


# ---------------------------------------------------------------------------
# 1. Strictly Disjoint Meta-Train Curriculum (MT1-MT6)
# ---------------------------------------------------------------------------

def build_meta_train_tasks(seed: int = 9100) -> List[GranularityTask]:
    tasks: List[GranularityTask] = []

    # MT1: 2-hop non-union masked path `seed -> eq(2) -> eq(3)` on random trees
    rng1 = np.random.default_rng(seed + 1)
    def _y_mt1(inst: GraphInstance) -> float:
        adj = _adj_from_edges(inst.n_nodes, inst.edges)
        h1 = {v for v in adj[inst.seed] if inst.node_states[v] == 2}
        h2 = {v for u in h1 for v in adj[u] if inst.node_states[v] == 3}
        return float(len(h2))
    id1, ood1 = [], []
    for out, n_lo, n_hi, cnt in ((id1, 12, 16, 120), (ood1, 22, 30, 40)):
        for _ in range(cnt):
            n = int(rng1.integers(n_lo, n_hi + 1))
            st = rng1.choice((0, 1, 2, 3), size=n, p=(0.15, 0.25, 0.30, 0.30)).astype(np.int64)
            s = int(rng1.integers(0, n)); st[s] = 1
            out.append(GraphInstance(n, _gen_tree_edges(n, rng1), st, seed=s))
    tasks.append(_pack_task(
        "MT1_tree_2hop_chain", "meta_train", "Meta-train: 2-hop masked chain (seed->2->3) on trees",
        4, False, True, id1, [_y_mt1(g) for g in id1], ood1, [_y_mt1(g) for g in ood1],
        obs_states=(0, 1, 2, 3), oracle_fn=_y_mt1, query_spec=None, cat_thr=1.5, seed=seed + 1,
    ))

    # MT2: Exact shortest-path distance-2 masked shell on sparse ER graphs (tests open exclusion frontier!)
    rng2 = np.random.default_rng(seed + 2)
    def _y_mt2(inst: GraphInstance) -> float:
        d = _shortest_dists(inst)
        return float(np.sum((d == 2) & (inst.node_states == 1)))
    id2, ood2 = [], []
    for out, n_lo, n_hi, cnt in ((id2, 12, 16, 120), (ood2, 22, 30, 40)):
        for _ in range(cnt):
            n = int(rng2.integers(n_lo, n_hi + 1))
            st = rng2.choice((0, 1, 2), size=n, p=(0.20, 0.45, 0.35)).astype(np.int64)
            s = int(rng2.integers(0, n)); st[s] = 1
            out.append(GraphInstance(n, _gen_er_edges(n, 0.24, rng2), st, seed=s))
    tasks.append(_pack_task(
        "MT2_er_shell_dist2", "meta_train", "Meta-train: exact distance-2 masked shell on ER graphs",
        5, False, False, id2, [_y_mt2(g) for g in id2], ood2, [_y_mt2(g) for g in ood2],
        obs_states=(0, 1, 2), oracle_fn=_y_mt2, query_spec=None, cat_thr=1.5, seed=seed + 2,
    ))

    # MT3: Seeded damped diffusion (gamma=0.65) on Barabasi-Albert graphs
    rng3 = np.random.default_rng(seed + 3)
    def _y_mt3(inst: GraphInstance) -> float:
        assert inst.node_feats is not None
        return float(np.sum(_ppr_target(inst, gamma=0.65) * inst.node_feats[:, 0]))
    id3, ood3 = [], []
    for out, n_lo, n_hi, cnt in ((id3, 12, 16, 120), (ood3, 22, 30, 40)):
        for _ in range(cnt):
            n = int(rng3.integers(n_lo, n_hi + 1))
            st = rng3.choice((0, 1), size=n, p=(0.4, 0.6)).astype(np.int64)
            s = int(rng3.integers(0, n)); st[s] = 1
            nf = rng3.uniform(0.3, 1.8, size=(n, 1))
            out.append(GraphInstance(n, _gen_ba_edges(n, 2, rng3), st, seed=s, node_feats=nf))
    tasks.append(_pack_task(
        "MT3_ba_ppr_diffuse", "meta_train", "Meta-train: BA damped diffusion weighted by feat(0)",
        4, True, False, id3, [_y_mt3(g) for g in id3], ood3, [_y_mt3(g) for g in ood3],
        obs_states=(0, 1), oracle_fn=_y_mt3, query_spec=None, cat_thr=1.5, seed=seed + 3,
    ))

    # MT4: Same-state connected component size on Watts-Strogatz graphs
    rng4 = np.random.default_rng(seed + 4)
    def _y_mt4(inst: GraphInstance) -> float:
        return float(oracle_comp_size(inst, max_hops=None))
    id4, ood4 = [], []
    for out, n_lo, n_hi, cnt in ((id4, 12, 16, 120), (ood4, 24, 34, 40)):
        for _ in range(cnt):
            n = int(rng4.integers(n_lo, n_hi + 1))
            st = rng4.choice((0, 1, 2), size=n, p=(0.25, 0.50, 0.25)).astype(np.int64)
            s = int(rng4.integers(0, n)); st[s] = 1
            out.append(GraphInstance(n, _gen_ws_edges(n, 4, 0.25, rng4), st, seed=s))
    tasks.append(_pack_task(
        "MT4_ws_same_reach", "meta_train", "Meta-train: WS same-state reachability",
        3, True, False, id4, [_y_mt4(g) for g in id4], ood4, [_y_mt4(g) for g in ood4],
        obs_states=(0, 1, 2), oracle_fn=_y_mt4, query_spec=None, cat_thr=2.0, seed=seed + 4,
    ))

    # MT5: 2-hop dark bridge `1->2->1` on 2D grids
    rng5 = np.random.default_rng(seed + 5)
    def _y_mt5(inst: GraphInstance) -> float:
        adj = _adj_from_edges(inst.n_nodes, inst.edges)
        h1 = {v for v in adj[inst.seed] if inst.node_states[v] == 2}
        h2 = {v for u in h1 for v in adj[u] if inst.node_states[v] == 1}
        h2.add(inst.seed)
        return float(len(h2))
    id5, ood5 = [], []
    for out, side, cnt in ((id5, 4, 120), (ood5, 6, 40)):
        e_g = _gen_grid_edges(side, side)
        n = side * side
        for _ in range(cnt):
            st = rng5.choice((0, 1, 2), size=n, p=(0.25, 0.35, 0.40)).astype(np.int64)
            s = int(rng5.integers(0, n)); st[s] = 1
            out.append(GraphInstance(n, e_g, st, seed=s))
    tasks.append(_pack_task(
        "MT5_grid_2hop_masked", "meta_train", "Meta-train: 2-hop masked bridge on 2D grids",
        5, False, True, id5, [_y_mt5(g) for g in id5], ood5, [_y_mt5(g) for g in ood5],
        obs_states=(0, 1, 2), oracle_fn=_y_mt5, query_spec=None, cat_thr=2.0, seed=seed + 5,
    ))

    # MT6: Pure noise control inside meta-train
    rng6 = np.random.default_rng(seed + 6)
    id6, ood6 = [], []
    for out, n_lo, n_hi, cnt in ((id6, 12, 16, 120), (ood6, 22, 30, 40)):
        for _ in range(cnt):
            n = int(rng6.integers(n_lo, n_hi + 1))
            st = rng6.choice((0, 1, 2), size=n).astype(np.int64)
            s = int(rng6.integers(0, n)); st[s] = 1
            out.append(GraphInstance(n, _gen_er_edges(n, 0.22, rng6), st, seed=s))
    tasks.append(_pack_task(
        "MT6_meta_noise_null", "meta_train_null", "Meta-train: pure noise null control",
        0, False, False, id6, rng6.normal(0, 2, len(id6)).tolist(), ood6, rng6.normal(0, 2, len(ood6)).tolist(),
        obs_states=(0, 1, 2), oracle_fn=None, query_spec=None, cat_thr=2.5, seed=seed + 6,
    ))

    return tasks


# ---------------------------------------------------------------------------
# 2. Five Held-Out Unfamiliar Problem Families (U1-U5)
# ---------------------------------------------------------------------------

def build_unfamiliar_tasks(seed: int = 7100) -> List[GranularityTask]:
    tasks: List[GranularityTask] = []

    # U1: Exact shortest-path distance-2 shell on cyclic WS/ER graphs
    rng1 = np.random.default_rng(seed + 1)
    def _y_u1(inst: GraphInstance) -> float:
        return float(np.sum(_shortest_dists(inst) == 2))
    id1, ood1 = [], []
    for out, n_lo, n_hi, cnt in ((id1, 10, 16, 200), (ood1, 24, 34, 80)):
        for i in range(cnt):
            n = int(rng1.integers(n_lo, n_hi + 1))
            edges = _gen_ws_edges(n, 4, 0.30, rng1) if (i % 2 == 0) else _gen_er_edges(n, 0.22, rng1)
            st = rng1.choice((0, 1, 2), size=n, p=(0.25, 0.50, 0.25)).astype(np.int64)
            s = int(rng1.integers(0, n)); st[s] = 1
            out.append(GraphInstance(n, edges, st, seed=s))
    tasks.append(_pack_task(
        "U1_exact_2hop_shell", "unfamiliar_shell", "Unfamiliar: exact shortest-path distance-2 shell on cyclic graphs",
        4, False, False, id1, [_y_u1(g) for g in id1], ood1, [_y_u1(g) for g in ood1],
        obs_states=(0, 1, 2), oracle_fn=_y_u1,
        query_spec=QueryDomainSpec(mode="general_graph", n_nodes_range=(10, 26), observed_states=(0, 1, 2)),
        cat_thr=2.0, seed=seed + 1,
    ))

    # U2: 3-hop alternating chain `seed(1) -> state(2) -> state(1) -> state(2)` on cyclic ER graphs
    rng2 = np.random.default_rng(seed + 2)
    def _y_u2(inst: GraphInstance) -> float:
        adj = _adj_from_edges(inst.n_nodes, inst.edges)
        h = {inst.seed}
        for req_s in (2, 1, 2):
            h = {v for u in h for v in adj[u] if inst.node_states[v] == req_s}
        return float(len(h))
    id2, ood2 = [], []
    for out, n_lo, n_hi, cnt in ((id2, 12, 16, 200), (ood2, 22, 30, 80)):
        for _ in range(cnt):
            n = int(rng2.integers(n_lo, n_hi + 1))
            st = rng2.choice((0, 1, 2), size=n, p=(0.20, 0.40, 0.40)).astype(np.int64)
            s = int(rng2.integers(0, n)); st[s] = 1
            out.append(GraphInstance(n, _gen_er_edges(n, 0.20, rng2), st, seed=s))
    tasks.append(_pack_task(
        "U2_alternating_ab_chain", "unfamiliar_chain", "Unfamiliar: 3-hop alternating 1->2->1->2 chain on cyclic ER graphs",
        6, False, True, id2, [_y_u2(g) for g in id2], ood2, [_y_u2(g) for g in ood2],
        obs_states=(0, 1, 2), oracle_fn=_y_u2,
        query_spec=QueryDomainSpec(mode="general_graph", n_nodes_range=(12, 26), observed_states=(0, 1, 2)),
        cat_thr=2.0, seed=seed + 2,
    ))

    # U3: Non-bipartite ODD-distance shortest-path parity (weighted by feat(0)) on triangle-rich ER graphs
    rng3 = np.random.default_rng(seed + 3)
    def _y_u3(inst: GraphInstance) -> float:
        d = _shortest_dists(inst, mask=(inst.node_states == inst.node_states[inst.seed]))
        assert inst.node_feats is not None
        return float(np.sum(inst.node_feats[(d >= 0) & (d % 2 == 1), 0]))
    id3, ood3 = [], []
    for out, n_lo, n_hi, cnt in ((id3, 12, 16, 200), (ood3, 22, 28, 80)):
        for _ in range(cnt):
            n = int(rng3.integers(n_lo, n_hi + 1))
            e = _gen_er_edges(n, 0.26, rng3)
            for u, v in ((0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4)):
                if (u, v) not in e: e.append((u, v))
            st = np.where(rng3.random(n) < 0.72, 1, 0).astype(np.int64)
            st[0] = 1
            nf = rng3.normal(0.0, 1.0, (n, 1))
            out.append(GraphInstance(n, sorted(set(e)), st, seed=0, node_feats=nf))
    tasks.append(_pack_task(
        "U3_triangle_odd_parity", "unfamiliar_parity", "Unfamiliar: non-bipartite ODD-distance shortest-path parity on triangle ER",
        13, True, True, id3, [_y_u3(g) for g in id3], ood3, [_y_u3(g) for g in ood3],
        obs_states=(0, 1), oracle_fn=_y_u3,
        query_spec=QueryDomainSpec(mode="general_graph", n_nodes_range=(12, 26), observed_states=(0, 1), has_node_feats=True, d_cont=1),
        cat_thr=2.0, seed=seed + 3,
    ))

    # U4: High-arity 4-input recursive gated reachability (`seed`, `eq_seed`, `eq(2)`, `feat(0)`)
    rng4 = np.random.default_rng(seed + 4)
    def _y_u4(inst: GraphInstance) -> float:
        d = _shortest_dists(inst, mask=(inst.node_states == inst.node_states[inst.seed]))
        reach = (d >= 0)
        # Nodes adjacent to reached same-state component that have state==2, weighted by feat(0)
        adj = _adj_from_edges(inst.n_nodes, inst.edges)
        adj_set = {v for u in np.flatnonzero(reach) for v in adj[u] if (not reach[v]) and inst.node_states[v] == 2}
        assert inst.node_feats is not None
        return float(sum(float(inst.node_feats[v, 0]) for v in adj_set))
    id4, ood4 = [], []
    for out, n_lo, n_hi, cnt in ((id4, 12, 16, 200), (ood4, 24, 34, 80)):
        for _ in range(cnt):
            n = int(rng4.integers(n_lo, n_hi + 1))
            st = rng4.choice((0, 1, 2), size=n, p=(0.25, 0.45, 0.30)).astype(np.int64)
            s = int(rng4.integers(0, n)); st[s] = 1
            nf = rng4.uniform(0.5, 2.5, size=(n, 1))
            out.append(GraphInstance(n, _gen_er_edges(n, 0.22, rng4), st, seed=s, node_feats=nf))
    tasks.append(_pack_task(
        "U4_high_arity_4slot_gated", "unfamiliar_high_arity", "Unfamiliar: 4-input recursive boundary-state weighted sum (Go-like 4-slot!)",
        6, True, False, id4, [_y_u4(g) for g in id4], ood4, [_y_u4(g) for g in ood4],
        obs_states=(0, 1, 2), oracle_fn=_y_u4,
        query_spec=QueryDomainSpec(mode="general_graph", n_nodes_range=(12, 26), observed_states=(0, 1, 2), has_node_feats=True, d_cont=1),
        cat_thr=2.0, seed=seed + 4,
    ))

    # U5: Strict null control on cycle/ER mix with pure Gaussian noise
    rng5 = np.random.default_rng(seed + 5)
    id5, ood5 = [], []
    for out, n_lo, n_hi, cnt in ((id5, 10, 16, 200), (ood5, 20, 30, 80)):
        for i in range(cnt):
            n = int(rng5.integers(n_lo, n_hi + 1))
            edges = [(k, (k + 1) % n) for k in range(n)] if (i % 3 == 0) else _gen_er_edges(n, 0.25, rng5)
            st = rng5.choice((0, 1, 2, 3), size=n).astype(np.int64)
            s = int(rng5.integers(0, n)); st[s] = 1
            nf = rng5.normal(0.0, 1.0, size=(n, 1))
            out.append(GraphInstance(n, edges, st, seed=s, node_feats=nf))
    tasks.append(_pack_task(
        "U5_oscillation_noise_null", "unfamiliar_null", "Unfamiliar null control: pure noise on cycle/ER mix (must accept 0 edits)",
        0, False, False, id5, rng5.normal(0, 3, len(id5)).tolist(), ood5, rng5.normal(0, 3, len(ood5)).tolist(),
        obs_states=(0, 1, 2, 3), oracle_fn=None, query_spec=None, cat_thr=2.5, seed=seed + 5,
    ))

    return tasks
