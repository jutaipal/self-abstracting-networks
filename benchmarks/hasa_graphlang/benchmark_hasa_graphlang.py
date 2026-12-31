"""Multi-Domain Benchmark Suite for HASA-Built SAN-GraphLang (L0 -> L1 -> L2 Recursion).

Evaluates:
  - Curriculum Construction: L0 (5 elementary tasks) -> L1 Crystal -> L1 (3 intermediate tasks)
    -> L2 Fluid -> Tier-3 Red Plenty Pruning -> Frozen L2 Crystal Library.
  - Held-Out Evaluation (5 fresh seeds [7070, 18071, 22072, 31415, 27182] x 12 tasks = 60 runs/arm):
      * 6 Classic Transfer & Hard Walls: G1, G3, G7, G9, G11 (odd-cycle triangles), G12 (3-hop dark)
      * 5 Brand-New Unfamiliar Graph Algorithms:
          - U1_weighted_bellman_ford     (Weighted shortest paths via EdgeField + fix)
          - U2_odd_cycle_bipartiteness   (Non-bipartiteness detector reusing L2 wave2 + L1 hop!)
          - U3_edge_potential_curl       (FiniteHASA potential-inconsistency witness in GraphLang!)
          - U4_4hop_triple_dark_chain    (4-hop 1-2-3-4-1 triple-dark chain via L2 chain2 x chain2!)
          - U5_weighted_flux_divergence  (Weighted Kirchoff conductance diffusion via EdgeField!)
      * 1 Pure Noise Honesty Control: N1_null_noise_control (0/5 false accepts required!)
      * + N2_oscillation_rejection_audit (explicit verification of fixpoint oscillation/divergence safety!)
  - 5 Matched-Budget Arms:
      1. HASA_L0_Flat (no recursion)
      2. HASA_L1_SingleLevel (1-level HASA recursion)
      3. HASA_L2_Recursive_Full (full 2-level HASA recursion + Adversarial Critics + Red Plenty Pruning)
      4. Ablate_NoAdversarialCritic (L2 without multi-probe counterexample critic)
      5. Ablate_NoRedPlentyPrune (L2 with 4 unpruned distractor subroutines)
  - Plus Experiment C: Arbitrary-AST Batched DAG Scaling Benchmark on RTX 3060 vs CPU!
"""
from __future__ import annotations

import heapq
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
GRAN_DIR = REPO_ROOT / "benchmarks" / "granularity_abstraction"
for p in (str(THIS_DIR), str(GRAN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from granularity_tasks import (
    _gen_ba_edges,
    _gen_er_edges,
    _gen_grid_edges,
    _gen_tree_edges,
    _gen_ws_edges,
    build_granularity_source_curriculum,
    build_granularity_transfer_suite,
    oracle_ppr_fixedpoint,
)
from graphlang_core import Expr, GraphLangLibrary, parse_expr
from graphlang_runtime import RichGraph, eval_ast_frontier, pack_rich_graphs
from hasa_recursive_synthesizer import (
    GraphLangTask,
    build_hasa_recursive_tower,
    generate_typed_ast_frontier,
    inject_distractor_subroutines,
    solve_task_hasa,
)

SEEDS = [7070, 18071, 22072, 31415, 27182]


# ---------------------------------------------------------------------------
# Helpers & Independent Ground-Truth Oracles for U1-U5 & Curriculum Tasks
# ---------------------------------------------------------------------------

def _to_rich_list(gb) -> List[RichGraph]:
    """Convert repo GraphBatch (with instances or CSR) to List[RichGraph]."""
    if getattr(gb, "instances", None) is not None:
        return [
            RichGraph(
                n_nodes=g.n_nodes,
                edges=list(g.edges),
                node_states=g.node_states.astype(np.int64),
                seed=g.seed,
                node_feats=g.node_feats.astype(np.float64) if g.node_feats is not None else None,
            )
            for g in gb.instances
        ]
    # Reconstruct instances cleanly from CSR offsets
    out: List[RichGraph] = []
    coo = gb.adj.tocoo()
    edge_buckets: List[set] = [set() for _ in range(gb.n_graphs)]
    for u, v in zip(coo.row, coo.col):
        if u < v:
            gi = int(gb.graph_id[u])
            lo = int(gb.graph_offsets[gi])
            edge_buckets[gi].add((int(u - lo), int(v - lo)))
    for gi in range(gb.n_graphs):
        lo, hi = int(gb.graph_offsets[gi]), int(gb.graph_offsets[gi + 1])
        s = int(gb.seed_indices[gi] - lo) if gb.seed_indices[gi] >= 0 else None
        nf = gb.node_feats[lo:hi].astype(np.float64) if gb.node_feats is not None else None
        out.append(RichGraph(hi - lo, sorted(edge_buckets[gi]), gb.node_states[lo:hi].astype(np.int64), seed=s, node_feats=nf))
    return out


def _adj_w(g: RichGraph) -> List[List[Tuple[int, float]]]:
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(g.n_nodes)]
    for i, (u, v) in enumerate(g.edges):
        w = float(g.edge_feats[i, 0]) if g.edge_feats is not None else 1.0
        adj[u].append((v, w))
        if not g.directed:
            adj[v].append((u, w))
    return adj


def oracle_dijkstra_sum(g: RichGraph) -> float:
    """Exact ground-truth sum of weighted shortest-path distances from seed (connected graphs)."""
    adj = _adj_w(g)
    dist = [1e6] * g.n_nodes
    s = int(g.seed)
    dist[s] = 0.0
    pq = [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u] + 1e-12:
            continue
        for v, w in adj[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(pq, (dist[v], v))
    return float(sum(dist))


def oracle_weighted_1hop_min_sum(g: RichGraph) -> float:
    """Exact ground-truth 1-hop minimum edge weight from seed (unconnected nodes stay 1e6 -> clip or sum over neighbors)."""
    adj = _adj_w(g)
    s = int(g.seed)
    d = [1e6] * g.n_nodes
    d[s] = 0.0
    for v, w in adj[s]:
        d[v] = min(d[v], w)
    return float(sum(d))


def oracle_has_odd_cycle(g: RichGraph) -> float:
    """Exact ground-truth bipartiteness test on seed's connected component (1.0 = odd cycle, 0.0 = bipartite)."""
    adj = _adj_w(g)
    s = int(g.seed)
    color = {s: 0}
    q = deque([s])
    while q:
        u = q.popleft()
        for v, _ in adj[u]:
            if v not in color:
                color[v] = 1 - color[u]
                q.append(v)
            elif color[v] == color[u]:
                return 1.0
    return 0.0


def oracle_edge_potential_curl(g: RichGraph) -> float:
    """Exact max edge potential inconsistency max_{(u,v)} |(f[v] - f[u]) - w_{uv}|."""
    f = g.node_feats[:, 0]
    best = 0.0
    for i, (u, v) in enumerate(g.edges):
        w = float(g.edge_feats[i, 0])
        best = max(best, abs((f[v] - f[u]) - w))
        if not g.directed:
            best = max(best, abs((f[u] - f[v]) - w))
    return float(best)


def oracle_weighted_flux_at_seed(g: RichGraph) -> float:
    """Exact weighted Kirchoff conductance divergence at seed: sum_{u in N(s)} w_{us} * (f[s] - f[u])."""
    f = g.node_feats[:, 0]
    s = int(g.seed)
    adj = _adj_w(g)
    return float(sum(w * (f[s] - f[u]) for u, w in adj[s]))


def oracle_4hop_chain_12341(g: RichGraph) -> float:
    """Exact recursive 4-hop mediated reach 1 -> 2 -> 3 -> 4 -> 1 weighted by node_feats[:, 0]."""
    adj = [[] for _ in range(g.n_nodes)]
    for u, v in g.edges:
        adj[u].append(v)
        adj[v].append(u)
    s = int(g.seed)
    st = g.node_states
    reached = {s}
    changed = True
    while changed:
        changed = False
        nxt = set()
        for u in reached:
            for v1 in adj[u]:
                if st[v1] != 2:
                    continue
                for v2 in adj[v1]:
                    if st[v2] != 3:
                        continue
                    for v3 in adj[v2]:
                        if st[v3] != 4:
                            continue
                        for v4 in adj[v3]:
                            if st[v4] == 1 and v4 not in reached:
                                nxt.add(v4)
        if nxt:
            reached |= nxt
            changed = True
    return float(sum(g.node_feats[v, 0] for v in reached))


def _ensure_connected_edges(n: int, edges: List[Tuple[int, int]], rng: np.random.Generator) -> List[Tuple[int, int]]:
    """Ensure graph is connected by adding spanning tree edges if needed."""
    es = set((min(u, v), max(u, v)) for u, v in edges if u != v)
    for i in range(1, n):
        p = int(rng.integers(0, i))
        es.add((p, i))
    return sorted(es)


def _split_pack(
    task_id: str,
    family: str,
    title: str,
    id_g: List[RichGraph],
    id_y: List[float],
    ood_g: List[RichGraph],
    ood_y: List[float],
    obs_states: Tuple[int, ...],
    *,
    oracle_fn: Optional[Callable[[RichGraph], float]] = None,
    probe_pool_fn: Optional[Callable[[int], List[RichGraph]]] = None,
    counterexample_fn: Optional[Callable[[int], Tuple[List[RichGraph], np.ndarray]]] = None,
    cat_thr: float = 1.5,
    solve_thr: float = 0.10,
    is_null: bool = False,
) -> GraphLangTask:
    n = len(id_g)
    n_tr = int(0.60 * n)
    n_sc = int(0.20 * n)
    return GraphLangTask(
        task_id=task_id,
        family=family,
        title=title,
        train_graphs=id_g[:n_tr],
        y_train=np.array(id_y[:n_tr], dtype=np.float64),
        val_screen_graphs=id_g[n_tr : n_tr + n_sc],
        y_val_screen=np.array(id_y[n_tr : n_tr + n_sc], dtype=np.float64),
        val_confirm_graphs=id_g[n_tr + n_sc :],
        y_val_confirm=np.array(id_y[n_tr + n_sc :], dtype=np.float64),
        ood_graphs=ood_g,
        y_ood=np.array(ood_y, dtype=np.float64),
        obs_states=obs_states,
        oracle_fn=oracle_fn,
        probe_pool_fn=probe_pool_fn,
        counterexample_fn=counterexample_fn,
        cat_threshold=cat_thr,
        solve_rmse_threshold=solve_thr,
        is_null_control=is_null,
    )


# ---------------------------------------------------------------------------
# Builders: Curriculum L0, Curriculum L1, and 12 Held-Out Evaluation Tasks
# ---------------------------------------------------------------------------

def _wrap_repo_task(rt, family: str, *, probe_pool_fn=None, counterexample_fn=None, solve_thr: float = 0.10, is_null: bool = False) -> GraphLangTask:
    tr_g = _to_rich_list(rt.train_batch)
    va_g = _to_rich_list(rt.val_batch)
    od_g = _to_rich_list(rt.test_ood_batch)
    mid = len(va_g) // 2
    obs = tuple(int(s) for s in rt.train_batch.observed_states)

    def _rich_oracle(rg: RichGraph) -> float:
        from granularity_tasks import GraphInstance
        gi = GraphInstance(rg.n_nodes, rg.edges, rg.node_states, seed=rg.seed, node_feats=rg.node_feats)
        return float(rt.oracle_fn(gi))

    return GraphLangTask(
        task_id=rt.task_id,
        family=family,
        title=rt.title,
        train_graphs=tr_g,
        y_train=rt.y_train.astype(np.float64),
        val_screen_graphs=va_g[:mid],
        y_val_screen=rt.y_val[:mid].astype(np.float64),
        val_confirm_graphs=va_g[mid:],
        y_val_confirm=rt.y_val[mid:].astype(np.float64),
        ood_graphs=od_g,
        y_ood=rt.y_test_ood.astype(np.float64),
        obs_states=obs,
        oracle_fn=_rich_oracle if rt.oracle_fn is not None else None,
        probe_pool_fn=probe_pool_fn,
        counterexample_fn=counterexample_fn,
        cat_threshold=float(rt.cat_threshold),
        solve_rmse_threshold=solve_thr,
        is_null_control=is_null,
    )


def _make_weighted_graphs(n_graphs: int, n_range: Tuple[int, int], rng: np.random.Generator) -> List[RichGraph]:
    gs = []
    for _ in range(n_graphs):
        n = int(rng.integers(n_range[0], n_range[1] + 1))
        edges = _ensure_connected_edges(n, _gen_ws_edges(n, 4, 0.25, rng), rng)
        ef = rng.uniform(0.5, 5.0, (len(edges), 1))
        st = np.ones(n, dtype=np.int64)
        gs.append(RichGraph(n, edges, st, seed=0, edge_feats=ef))
    return gs


def build_curriculum_suites(seed: int = 2026) -> Tuple[List[GraphLangTask], List[GraphLangTask]]:
    """Build strictly separate L0 (elementary) and L1 (intermediate) curriculum suites."""
    src_repo = {t.task_id: t for t in build_granularity_source_curriculum(seed=seed)}

    # L0 Curriculum: S1 (liberties -> frontier), S2 (bridge -> hop), S3 (L^2 -> lap), S5 (comp -> hop), S6 (1-hop weighted relax)
    l0_tasks = [
        _wrap_repo_task(src_repo["S1_go_5x5_raw"], "curriculum_L0"),
        _wrap_repo_task(src_repo["S2_bridge_121_src"], "curriculum_L0"),
        _wrap_repo_task(src_repo["S3_laplacian_L2_src"], "curriculum_L0"),
        _wrap_repo_task(src_repo["S5_grid5_comp_size"], "curriculum_L0"),
    ]
    # S6: 1-hop weighted relaxation from seed (teaches L1 `relax(Node, Edge) -> Node`!)
    rng6 = np.random.default_rng(seed + 60)
    id6 = _make_weighted_graphs(160, (10, 14), rng6)
    od6 = _make_weighted_graphs(64, (16, 20), rng6)
    l0_tasks.append(_split_pack(
        "S6_weighted_1hop_min_src", "curriculum_L0", "Weighted 1-Hop Relaxation Source",
        id6, [oracle_weighted_1hop_min_sum(g) for g in id6],
        od6, [oracle_weighted_1hop_min_sum(g) for g in od6],
        (1,), oracle_fn=oracle_weighted_1hop_min_sum, solve_thr=0.5,
    ))

    # L1 Curriculum: M1 (small triangle parity -> wave2), M2 (2-hop bridge -> chain2), M3 (small weighted BF -> shortest_dist)
    l1_tasks: List[GraphLangTask] = []

    # M1: small non-bipartite ER graphs with triangles (distinct seed & sizes from held-out G11!)
    rng_m1 = np.random.default_rng(seed + 101)
    def _gen_m1(cnt: int, n_lo: int, n_hi: int):
        gs, ys = [], []
        for _ in range(cnt):
            n = int(rng_m1.integers(n_lo, n_hi + 1))
            e = _ensure_connected_edges(n, _gen_er_edges(n, 0.28, rng_m1), rng_m1)
            for u, v in ((0, 1), (1, 2), (0, 2)):
                if (u, v) not in e:
                    e.append((u, v))
            st = np.where(rng_m1.random(n) < 0.75, 1, 0).astype(np.int64)
            st[0] = 1
            nf = rng_m1.normal(0.0, 1.0, (n, 1))
            g = RichGraph(n, sorted(set(e)), st, seed=0, node_feats=nf)
            # Shortest-path even-distance weighted sum
            adj = _adj_w(g)
            dist = {0: 0}
            q = deque([0])
            while q:
                u = q.popleft()
                for v, _ in adj[u]:
                    if st[v] == 1 and v not in dist:
                        dist[v] = dist[u] + 1
                        q.append(v)
            ys.append(float(sum(nf[v, 0] for v, d in dist.items() if d % 2 == 0)))
            gs.append(g)
        return gs, ys

    id_m1, y_m1 = _gen_m1(180, 10, 14)
    od_m1, yo_m1 = _gen_m1(64, 15, 18)
    l1_tasks.append(_split_pack(
        "M1_oddcycle_parity_src", "curriculum_L1", "Small Triangle Parity Source (teaches L2 wave2)",
        id_m1, y_m1, od_m1, yo_m1, (0, 1),
    ))

    # M2: 2-hop mediated bridge source (teaches L2 chain2!)
    l1_tasks.append(_wrap_repo_task(src_repo["S2_bridge_121_src"], "curriculum_L1"))
    l1_tasks[-1].task_id = "M2_2hop_chain_src"

    # M3: Small weighted Bellman-Ford source (teaches L2 shortest_dist!)
    rng_m3 = np.random.default_rng(seed + 103)
    id_m3 = _make_weighted_graphs(160, (8, 12), rng_m3)
    od_m3 = _make_weighted_graphs(64, (14, 18), rng_m3)
    l1_tasks.append(_split_pack(
        "M3_weighted_bf_src", "curriculum_L1", "Small Weighted Shortest-Path Source (teaches L2 shortest_dist)",
        id_m3, [oracle_dijkstra_sum(g) for g in id_m3],
        od_m3, [oracle_dijkstra_sum(g) for g in od_m3],
        (1,), oracle_fn=oracle_dijkstra_sum, solve_thr=0.25,
    ))

    return l0_tasks, l1_tasks


def build_heldout_12_tasks(seed: int) -> List[GraphLangTask]:
    """Build 12 unseen held-out tasks (6 classic + 5 brand-new unfamiliar U1-U5 + 1 null noise)."""
    tr_repo = {t.task_id: t for t in build_granularity_transfer_suite(seed=seed)}
    tasks: List[GraphLangTask] = []

    # ---- Classic 6 Tasks (with clean multi-probe pools & unseen counterexamples!) ----
    def _triangle_ce(s: int) -> Tuple[List[RichGraph], np.ndarray]:
        rng = np.random.default_rng(s)
        gs, ys = [], []
        for _ in range(24):
            edges = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)]
            st = np.ones(5, dtype=np.int64)
            nf = rng.normal(0.0, 1.0, (5, 1))
            gs.append(RichGraph(5, edges, st, seed=0, node_feats=nf))
            ys.append(float(nf[0, 0] + nf[3, 0]))
        return gs, np.array(ys, dtype=np.float64)

    def _varN_probes(obs: Tuple[int, ...], has_f: bool, s: int, n_vals=(11, 15, 23, 29, 35)) -> List[RichGraph]:
        rng = np.random.default_rng(s)
        out = []
        for n in n_vals:
            e = _ensure_connected_edges(n, _gen_ws_edges(n, 4, 0.25, rng), rng)
            st = rng.choice(obs, size=n).astype(np.int64)
            if 1 in obs:
                st[0] = 1
            nf = rng.uniform(0.5, 2.0, (n, 1)) if has_f else None
            out.append(RichGraph(n, e, st, seed=0, node_feats=nf))
        return out

    def _g11_probes(s: int) -> List[RichGraph]:
        rng = np.random.default_rng(s)
        out = []
        for n in (11, 21, 27, 31):
            e = _ensure_connected_edges(n, _gen_er_edges(n, 0.25, rng), rng)
            for u, v in ((0, 1), (1, 2), (0, 2)):
                if (u, v) not in e:
                    e.append((u, v))
            st = np.where(rng.random(n) < 0.78, 1, 0).astype(np.int64)
            st[0] = 1
            nf = rng.uniform(0.4, 2.0, (n, 1))
            out.append(RichGraph(n, sorted(set(e)), st, seed=0, node_feats=nf))
        return out

    def _g12_probes(s: int) -> List[RichGraph]:
        rng = np.random.default_rng(s)
        out = []
        for n in (10, 22, 28, 34):
            # Plant TWO 1-2-3-1 chains with strong positive features so w_sum vs w_mean spread is HUGE!
            edges = [(i, i + 1) for i in range(n - 1)]
            st = np.zeros(n, dtype=np.int64)
            st[0], st[1], st[2], st[3], st[4], st[5], st[6] = 1, 2, 3, 1, 2, 3, 1
            nf = np.where((st == 1) | (st == 0), rng.uniform(1.0, 2.5, n), 0.0)[:, None]
            out.append(RichGraph(n, edges, st, seed=0, node_feats=nf))
        return out

    def _g9_ce(s: int) -> Tuple[List[RichGraph], np.ndarray]:
        from granularity_tasks import GraphInstance
        rng = np.random.default_rng(s)
        gs, ys = [], []
        for _ in range(24):
            n = int(rng.integers(32, 42))
            e = _gen_ws_edges(n, 4, 0.25, rng)
            st = rng.choice((-1, 0, 1), size=n).astype(np.int64)
            nf = rng.uniform(0.2, 2.0, (n, 1))
            gs.append(RichGraph(n, e, st, seed=0, node_feats=nf))
            ys.append(oracle_ppr_fixedpoint(GraphInstance(n, e, st, seed=0, node_feats=nf), 0.75, "feat_sum", scale=2.5, bias=-0.8))
        return gs, np.array(ys, dtype=np.float64)

    tasks.append(_wrap_repo_task(tr_repo["G1_tree_z2_parity_weighted"], "classic_transfer", counterexample_fn=_triangle_ce))
    tasks.append(_wrap_repo_task(tr_repo["G3_ws_bridge_121_large"], "classic_transfer"))
    tasks.append(_wrap_repo_task(tr_repo["G7_ba_laplacian_L1_split"], "classic_transfer"))
    tasks.append(_wrap_repo_task(
        tr_repo["G9_ws_noisy_ppr_g075"], "classic_transfer",
        probe_pool_fn=lambda s: _varN_probes((-1, 0, 1), True, s),
        counterexample_fn=_g9_ce, solve_thr=0.20,
    ))
    tasks.append(_wrap_repo_task(
        tr_repo["G11_wall_oddcycle_parity"], "classic_transfer",
        probe_pool_fn=_g11_probes, counterexample_fn=_triangle_ce,
    ))
    tasks.append(_wrap_repo_task(
        tr_repo["G12_wall_3hop_double_dark"], "classic_transfer",
        probe_pool_fn=_g12_probes,
    ))

    # ---- Brand-New Unfamiliar Graph Algorithm Families (U1 - U5!) ----
    # U1: Weighted Bellman-Ford Shortest-Path Sum on larger BA/WS graphs (N=12 -> 26, constant ID N=14 -> tests probe!)
    rng_u1 = np.random.default_rng(seed + 201)
    id_u1 = _make_weighted_graphs(200, (14, 14), rng_u1)
    od_u1 = _make_weighted_graphs(100, (22, 26), rng_u1)
    tasks.append(_split_pack(
        "U1_weighted_bellman_ford", "unfamiliar", "Unfamiliar: Weighted Bellman-Ford Shortest-Path Sum (N=14->26)",
        id_u1, [oracle_dijkstra_sum(g) for g in id_u1],
        od_u1, [oracle_dijkstra_sum(g) for g in od_u1],
        (1,), oracle_fn=oracle_dijkstra_sum,
        probe_pool_fn=lambda s: _make_weighted_graphs(6, (22, 28), np.random.default_rng(s)),
        solve_thr=0.20,
    ))

    # U2: Odd-Cycle / Non-Bipartiteness Detector (reuses L2 wave2 + L1 hop!)
    rng_u2 = np.random.default_rng(seed + 202)
    def _gen_u2(cnt: int, n_lo: int, n_hi: int):
        gs, ys = [], []
        for idx in range(cnt):
            n = int(rng_u2.integers(n_lo, n_hi + 1))
            if idx % 2 == 0:
                # Bipartite connected graph (tree + random even-parity chords)
                e = _gen_tree_edges(n, rng_u2)
                # 2-color tree
                adj = [[] for _ in range(n)]
                for u, v in e:
                    adj[u].append(v); adj[v].append(u)
                col = {0: 0}; q = deque([0])
                while q:
                    u = q.popleft()
                    for v in adj[u]:
                        if v not in col:
                            col[v] = 1 - col[u]; q.append(v)
                es = set((min(u, v), max(u, v)) for u, v in e)
                for _ in range(n // 2):
                    u, v = int(rng_u2.integers(0, n)), int(rng_u2.integers(0, n))
                    if col[u] != col[v]:
                        es.add((min(u, v), max(u, v)))
                edges = sorted(es)
            else:
                # Non-bipartite connected graph (plant an odd cycle of length 3 or 5!)
                e = _gen_tree_edges(n, rng_u2)
                adj = [[] for _ in range(n)]
                for u, v in e:
                    adj[u].append(v); adj[v].append(u)
                col = {0: 0}; q = deque([0])
                while q:
                    u = q.popleft()
                    for v in adj[u]:
                        if v not in col:
                            col[v] = 1 - col[u]; q.append(v)
                es = set((min(u, v), max(u, v)) for u, v in e)
                same0 = [u for u in range(n) if col[u] == 0]
                if len(same0) >= 2:
                    u, v = int(same0[0]), int(same0[1])
                    es.add((min(u, v), max(u, v)))
                edges = sorted(es)
            g = RichGraph(n, edges, np.ones(n, dtype=np.int64), seed=0)
            gs.append(g)
            ys.append(oracle_has_odd_cycle(g))
        return gs, ys

    id_u2, y_u2 = _gen_u2(220, 12, 16)
    od_u2, yo_u2 = _gen_u2(120, 20, 28)
    def _u2_ce(s: int) -> Tuple[List[RichGraph], np.ndarray]:
        rng = np.random.default_rng(s)
        gs, ys = [], []
        # 5-cycle (odd, non-triangle!) vs 6-cycle (even, bipartite!)
        for k in range(12):
            c5 = [(i, (i + 1) % 5) for i in range(5)]
            g5 = RichGraph(5, c5, np.ones(5, dtype=np.int64), seed=0)
            gs.append(g5); ys.append(1.0)
            c6 = [(i, (i + 1) % 6) for i in range(6)]
            g6 = RichGraph(6, c6, np.ones(6, dtype=np.int64), seed=0)
            gs.append(g6); ys.append(0.0)
        return gs, np.array(ys, dtype=np.float64)

    tasks.append(_split_pack(
        "U2_odd_cycle_bipartiteness", "unfamiliar", "Unfamiliar: Odd-Cycle / Bipartiteness Witness (reuses L2 wave2!)",
        id_u2, y_u2, od_u2, yo_u2, (1,),
        oracle_fn=oracle_has_odd_cycle,
        probe_pool_fn=lambda s: _u2_ce(s)[0][:6],
        counterexample_fn=_u2_ce,
        cat_thr=0.5, solve_thr=0.05,
    ))

    # U3: Edge Potential Curl Witness (writing FiniteHASA potential inconsistency inside GraphLang!)
    rng_u3 = np.random.default_rng(seed + 203)
    def _gen_u3(cnt: int, n_lo: int, n_hi: int):
        gs, ys = [], []
        for idx in range(cnt):
            n = int(rng_u3.integers(n_lo, n_hi + 1))
            edges = _ensure_connected_edges(n, _gen_ws_edges(n, 4, 0.25, rng_u3), rng_u3)
            f = rng_u3.normal(0.0, 2.0, (n, 1))
            # Directed edges with exact potential differences + optional curl perturbation!
            ef = np.array([[f[v, 0] - f[u, 0]] for u, v in edges], dtype=np.float64)
            if idx % 2 == 1:
                bad_e = int(rng_u3.integers(0, len(edges)))
                ef[bad_e, 0] += float(rng_u3.uniform(0.5, 4.0) * rng_u3.choice([-1.0, 1.0]))
            g = RichGraph(n, edges, np.ones(n, dtype=np.int64), seed=0, node_feats=f, edge_feats=ef, directed=True)
            gs.append(g)
            ys.append(oracle_edge_potential_curl(g))
        return gs, ys

    id_u3, y_u3 = _gen_u3(200, 12, 16)
    od_u3, yo_u3 = _gen_u3(100, 22, 28)
    tasks.append(_split_pack(
        "U3_edge_potential_curl", "unfamiliar", "Unfamiliar: Edge Potential Curl / Cycle-Witness Detector",
        id_u3, y_u3, od_u3, yo_u3, (1,), oracle_fn=oracle_edge_potential_curl, solve_thr=0.05,
    ))

    # U4: 4-Hop Triple-Dark Mediated Chain `1 -- 2 -- 3 -- 4 -- 1` (Elementary Depth 9 -> L2 chain2 x chain2!)
    rng_u4 = np.random.default_rng(seed + 204)
    def _gen_u4(cnt: int, n_nodes: int, n_chains: int):
        gs, ys = [], []
        while len(gs) < cnt:
            e = _gen_tree_edges(n_nodes, rng_u4)
            adj = [[] for _ in range(n_nodes)]
            for u, v in e:
                adj[u].append(v); adj[v].append(u)
            st = rng_u4.choice((0, 1, 2, 3, 4), size=n_nodes).astype(np.int64)
            st[0] = 1
            cur = 0; vis = {0}; ok = True
            for _ in range(n_chains):
                for target_st in (2, 3, 4, 1):
                    cands = [v for v in adj[cur] if v not in vis]
                    if not cands:
                        ok = False
                        break
                    nxt = cands[int(rng_u4.integers(0, len(cands)))]
                    st[nxt] = target_st; vis.add(nxt); cur = nxt
                if not ok:
                    break
            if not ok:
                continue
            # ALL THREE mediators (states 2, 3, 4) have EXACT ZERO features -> TRIPLE DARK VALLEY!
            nf = np.where((st == 1) | (st == 0), rng_u4.normal(0.0, 1.0, n_nodes), 0.0)[:, None]
            g = RichGraph(n_nodes, e, st, seed=0, node_feats=nf)
            gs.append(g)
            ys.append(oracle_4hop_chain_12341(g))
        return gs, ys

    id_u4, y_u4 = _gen_u4(220, 18, 1)
    od_u4, yo_u4 = _gen_u4(100, 26, 2)
    def _u4_probes(s: int) -> List[RichGraph]:
        rng = np.random.default_rng(s)
        out = []
        for n in (12, 24, 30):
            edges = [(i, i + 1) for i in range(n - 1)]
            st = np.zeros(n, dtype=np.int64)
            for idx, val in enumerate((1, 2, 3, 4, 1, 2, 3, 4, 1)):
                st[idx] = val
            nf = np.where((st == 1) | (st == 0), rng.uniform(1.0, 2.5, n), 0.0)[:, None]
            out.append(RichGraph(n, edges, st, seed=0, node_feats=nf))
        return out

    tasks.append(_split_pack(
        "U4_4hop_triple_dark_chain", "unfamiliar", "Unfamiliar: 4-Hop Triple-Dark Chain 1-2-3-4-1 (Elem Depth 9!)",
        id_u4, y_u4, od_u4, yo_u4, (0, 1, 2, 3, 4),
        oracle_fn=oracle_4hop_chain_12341, probe_pool_fn=_u4_probes,
    ))

    # U5: Weighted Kirchoff Conductance Flux Divergence at Seed (EdgeField generalization!)
    rng_u5 = np.random.default_rng(seed + 205)
    def _gen_u5(cnt: int, n_lo: int, n_hi: int):
        gs, ys = [], []
        for _ in range(cnt):
            n = int(rng_u5.integers(n_lo, n_hi + 1))
            edges = _ensure_connected_edges(n, _gen_ba_edges(n, 2, rng_u5), rng_u5)
            f = rng_u5.normal(0.0, 2.0, (n, 1))
            ef = rng_u5.uniform(0.5, 4.0, (len(edges), 1))
            g = RichGraph(n, edges, np.ones(n, dtype=np.int64), seed=0, node_feats=f, edge_feats=ef)
            gs.append(g)
            ys.append(oracle_weighted_flux_at_seed(g))
        return gs, ys

    id_u5, y_u5 = _gen_u5(200, 14, 18)
    od_u5, yo_u5 = _gen_u5(100, 24, 30)
    tasks.append(_split_pack(
        "U5_weighted_flux_divergence", "unfamiliar", "Unfamiliar: Weighted Kirchoff Flux Divergence at Seed",
        id_u5, y_u5, od_u5, yo_u5, (1,), oracle_fn=oracle_weighted_flux_at_seed, solve_thr=0.05,
    ))

    # ---- Honesty Control N1: Pure Gaussian Noise ----
    tasks.append(_wrap_repo_task(tr_repo["G10_null_noise_dark"], "control", is_null=True))
    tasks[-1].task_id = "N1_null_noise_control"

    return tasks


# ---------------------------------------------------------------------------
# Experiment C: Arbitrary-AST Batched DAG Scaling (CPU vs RTX 3060) & N2 Oscillation Audit
# ---------------------------------------------------------------------------

def run_oscillation_and_dag_scaling(lib_L2: GraphLangLibrary, seed: int = 7070) -> Dict[str, object]:
    """Verify N2 oscillation/divergence rejection AND measure arbitrary-AST batched DAG scaling on RTX 3060."""
    rng = np.random.default_rng(seed)
    graphs = _make_weighted_graphs(160, (14, 18), rng)
    for g in graphs:
        g.node_states = rng.choice((0, 1, 2, 3, 4), size=g.n_nodes).astype(np.int64)
        g.node_states[0] = 1
        g.node_feats = rng.normal(0.0, 1.0, (g.n_nodes, 1))
    batch = pack_rich_graphs(graphs, (0, 1, 2, 3, 4))

    # N2 Oscillation & Divergence Safety Audit (CPU + RTX 3060)
    traps = [
        ("period2_toggle", parse_expr("g_sum(fix(seed => sub(ones, $0)))")),
        ("period2_negate", parse_expr("g_sum(fix(feat(0) => neg($0)))")),
        ("diverging_double", parse_expr("g_sum(fix(ones => add($0, $0)))")),
        ("convergent_ppr", parse_expr("g_sum(fix(seed; seed => damp_mix($1, agg_mean(src($0)), 0.75)))")),
    ]
    trap_exprs = [e for _, e in traps]
    _, ok_c, _ = eval_ast_frontier(trap_exprs, batch, lib_L2, backend="cpu")
    _, ok_g, _ = eval_ast_frontier(trap_exprs, batch, lib_L2, backend="gpu_fp64")
    n2_audit = {
        name: {
            "cpu_all_healthy": bool(np.all(ok_c[:, i])),
            "gpu_all_healthy": bool(np.all(ok_g[:, i])),
            "expected_healthy": (name == "convergent_ppr"),
        }
        for i, (name, _) in enumerate(traps)
    }
    n2_passed = all(
        v["cpu_all_healthy"] == v["expected_healthy"] and v["gpu_all_healthy"] == v["expected_healthy"]
        for v in n2_audit.values()
    )

    # Arbitrary-AST DAG Frontier Scaling Sweep (mixed Node, Edge, Pair, fix ASTs!)
    full_cands = generate_typed_ast_frontier((0, 1, 2, 3, 4), True, True, True, lib_L2, max_candidates=2400)
    # Warmup GPU once
    _ = eval_ast_frontier(full_cands[:16], batch, lib_L2, backend="gpu_fp32")
    _ = eval_ast_frontier(full_cands[:16], batch, lib_L2, backend="gpu_fp64")

    sweep = []
    for K in (32, 128, 512, min(2048, len(full_cands))):
        sub = full_cands[:K]
        vc, okc, stc = eval_ast_frontier(sub, batch, lib_L2, backend="cpu")
        vg32, okg32, stg32 = eval_ast_frontier(sub, batch, lib_L2, backend="gpu_fp32")
        vg64, okg64, stg64 = eval_ast_frontier(sub, batch, lib_L2, backend="gpu_fp64")
        # Compare finite entries
        fin = np.isfinite(vc) & np.isfinite(vg32) & (np.abs(vc) < 1e5)
        err32 = float(np.max(np.abs(vc[fin] - vg32[fin]))) if np.any(fin) else 0.0
        err64 = float(np.max(np.abs(vc[fin] - vg64[fin]))) if np.any(fin) else 0.0
        sweep.append({
            "K": K,
            "n_structural_groups": stc["n_structural_groups"],
            "cpu_ms": stc["total_ms"],
            "gpu_fp32_ms": stg32["total_ms"],
            "gpu_fp64_ms": stg64["total_ms"],
            "speedup_gpu32_vs_cpu": round(stc["total_ms"] / max(stg32["total_ms"], 1e-6), 2),
            "max_abs_err_fp32": err32,
            "max_abs_err_fp64": err64,
            "health_parity_fp64": float(np.mean(okc == okg64)),
            "peak_gpu_mem_mb": stg32["peak_gpu_mem_mb"],
        })

    return {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "n2_oscillation_audit": n2_audit,
        "n2_passed": n2_passed,
        "arbitrary_ast_dag_sweep": sweep,
    }


# ---------------------------------------------------------------------------
# Main End-to-End Benchmark Runner
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.perf_counter()
    out_dir = THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Stage 1: Building 3-Level HASA Recursive GraphLang Tower (L0 -> L1 -> L2 + Red Plenty Pruning) ===", flush=True)
    curr_L0, curr_L1 = build_curriculum_suites(seed=2026)
    tower = build_hasa_recursive_tower(
        curr_L0, curr_L1, seed=2026, backend="hybrid",
        inject_distractors_before_prune=True, enable_red_plenty_prune=True,
    )
    print(f"  L0 solved: {sum(r.solved for r in tower['l0_results'])}/{len(curr_L0)} | L1 build: {tower['l1_build_ms']} ms", flush=True)
    for d in tower["l1_promoted"]:
        print("    [L1 Crystallized]", d, flush=True)
    print(f"  L1 solved: {sum(r.solved for r in tower['l1_results'])}/{len(curr_L1)} | L2 build: {tower['l2_build_ms']} ms", flush=True)
    for d in tower["l2_promoted"]:
        print("    [L2 Crystallized]", d, flush=True)
    print(f"  Red Plenty Pruned (of 4 injected distractors + fluid): {tower['pruned_names']}", flush=True)
    print(f"  Frozen L2 Crystal Library ({len(tower['crystal_defs'])} subroutines):", flush=True)
    for d in tower["crystal_defs"]:
        print("    [Crystal]", d, flush=True)

    lib_L0: GraphLangLibrary = tower["lib_L0"]
    lib_L1: GraphLangLibrary = tower["lib_L1"]
    lib_L2_crystal: GraphLangLibrary = tower["lib_L2_crystal"]
    lib_L2_noprune: GraphLangLibrary = inject_distractor_subroutines(lib_L2_crystal, n_distractors=4)

    print("\n=== Stage 2: Oscillation Safety Audit (N2) & Arbitrary-AST Batched DAG Scaling (RTX 3060 vs CPU) ===", flush=True)
    exp_c = run_oscillation_and_dag_scaling(lib_L2_crystal, seed=7070)
    print(f"  N2 Oscillation Audit Passed: {exp_c['n2_passed']} | Details: {exp_c['n2_oscillation_audit']}", flush=True)
    for row in exp_c["arbitrary_ast_dag_sweep"]:
        print(
            f"  K={row['K']:4d} (groups={row['n_structural_groups']:3d}) | CPU={row['cpu_ms']:7.1f}ms "
            f"| GPU32={row['gpu_fp32_ms']:6.1f}ms ({row['speedup_gpu32_vs_cpu']:4.2f}x, err={row['max_abs_err_fp32']:.1e}) "
            f"| GPU64={row['gpu_fp64_ms']:6.1f}ms (err={row['max_abs_err_fp64']:.1e}, parity={row['health_parity_fp64']:.2f})",
            flush=True,
        )

    print("\n=== Stage 3: Locked 5-Arm Matched-Budget Evaluation (12 Held-Out Tasks x 5 Fresh Seeds = 60 runs/arm) ===", flush=True)
    arm_configs = [
        ("HASA_L0_Flat", lib_L0, True, 2400),
        ("HASA_L1_SingleLevel", lib_L1, True, 2400),
        ("HASA_L2_Recursive_Full", lib_L2_crystal, True, 2400),
        ("Ablate_NoAdversarialCritic", lib_L2_crystal, False, 2400),
        ("Ablate_NoRedPlentyPrune", lib_L2_noprune, True, 2400),
    ]

    raw_rows: List[dict] = []
    task_order: List[str] = []
    for seed in SEEDS:
        heldout = build_heldout_12_tasks(seed=seed)
        if not task_order:
            task_order = [t.task_id for t in heldout]
        for task in heldout:
            for arm_name, arm_lib, use_critic, max_c in arm_configs:
                res = solve_task_hasa(
                    task, arm_lib, seed,
                    backend="hybrid", gpu_threshold=1024, max_candidates=max_c,
                    enable_adversarial_critic=use_critic, enable_disaggregation=True,
                )
                raw_rows.append({
                    "seed": seed,
                    "task_id": task.task_id,
                    "family": task.family,
                    "arm": arm_name,
                    "accepted": res.accepted,
                    "solved": res.solved,
                    "ood_rmse": res.ood_rmse,
                    "cat_rate": res.cat_rate,
                    "n_evals": res.n_evals,
                    "n_unhealthy_rejected": res.n_unhealthy_rejected,
                    "n_queries": res.n_queries,
                    "ce_survived": res.ce_survived,
                    "wall_ms": res.wall_ms,
                    "backend": res.backend_used,
                    "expanded_size": res.expanded_size,
                    "program": res.expr_pretty,
                })
        print(f"  Completed fresh seed {seed} ({len(heldout)} tasks x {len(arm_configs)} arms)", flush=True)

    # Aggregate results
    arm_names = [a[0] for a in arm_configs]
    by_task_arm: Dict[str, Dict[str, dict]] = {tid: {} for tid in task_order}
    for tid in task_order:
        for arm in arm_names:
            sub = [r for r in raw_rows if r["task_id"] == tid and r["arm"] == arm]
            sol = [r for r in sub if r["solved"]]
            by_task_arm[tid][arm] = {
                "solve_pct": round(100.0 * float(np.mean([r["solved"] for r in sub])), 1),
                "mean_ood_rmse": round(float(np.mean([r["ood_rmse"] for r in sub])), 4),
                "std_ood_rmse": round(float(np.std([r["ood_rmse"] for r in sub])), 4),
                "mean_evals": round(float(np.mean([r["n_evals"] for r in sub])), 1),
                "mean_queries": round(float(np.mean([r["n_queries"] for r in sub])), 2),
                "mean_wall_ms": round(float(np.mean([r["wall_ms"] for r in sub])), 1),
                "ce_survival_pct": round(100.0 * float(np.mean([r["ce_survived"] for r in sol])), 1) if sol else 0.0,
                "sample_program": sub[0]["program"],
            }

    overall_by_arm: Dict[str, dict] = {}
    for arm in arm_names:
        sub = [r for r in raw_rows if r["arm"] == arm]
        classic = [r for r in sub if r["family"] == "classic_transfer"]
        unfam = [r for r in sub if r["family"] == "unfamiliar"]
        nulls = [r for r in sub if r["family"] == "control"]
        sig = classic + unfam
        overall_by_arm[arm] = {
            "total_solved_of_60": int(sum(r["solved"] for r in sub)),
            "classic_solved_of_30": int(sum(r["solved"] for r in classic)),
            "unfamiliar_solved_of_25": int(sum(r["solved"] for r in unfam)),
            "null_false_accepts_of_5": int(sum(r["accepted"] for r in nulls)),
            "mean_signal_rmse": round(float(np.mean([r["ood_rmse"] for r in sig])), 4),
            "mean_cat_rate": round(float(np.mean([r["cat_rate"] for r in sig])), 4),
            "mean_evals": round(float(np.mean([r["n_evals"] for r in sub])), 1),
            "mean_wall_ms": round(float(np.mean([r["wall_ms"] for r in sub])), 1),
            "mean_queries": round(float(np.mean([r["n_queries"] for r in sig])), 2),
        }

    print("\n=== OVERALL SUMMARY BY ARM (60 Held-Out Episodes Each) ===")
    for arm, st in overall_by_arm.items():
        print(
            f"  {arm:28s} | Total={st['total_solved_of_60']:2d}/60 "
            f"(Classic={st['classic_solved_of_30']:2d}/30, Unfamiliar={st['unfamiliar_solved_of_25']:2d}/25, NullFP={st['null_false_accepts_of_5']}/5) "
            f"| RMSE={st['mean_signal_rmse']:.4f} | Evals={st['mean_evals']:6.1f} | Wall={st['mean_wall_ms']:6.1f}ms",
            flush=True,
        )

    print("\n=== PER-TASK BREAKDOWN (Solve % / Mean OOD RMSE) ===")
    for tid in task_order:
        row_s = " | ".join(
            f"{a[:9]}={by_task_arm[tid][a]['solve_pct']:3.0f}%({by_task_arm[tid][a]['mean_ood_rmse']:.3f})"
            for a in arm_names
        )
        print(f"  {tid:28s}: {row_s}", flush=True)

    # Save JSON + LEADERBOARD.tsv
    elapsed = round(time.perf_counter() - t_start, 2)
    payload = {
        "elapsed_sec": elapsed,
        "seeds": SEEDS,
        "tower_summary": {
            "l1_promoted": tower["l1_promoted"],
            "l2_promoted": tower["l2_promoted"],
            "pruned_names": tower["pruned_names"],
            "crystal_defs": tower["crystal_defs"],
            "l1_build_ms": tower["l1_build_ms"],
            "l2_build_ms": tower["l2_build_ms"],
            "total_build_ms": tower["total_build_ms"],
            "total_curriculum_evals": tower["total_curriculum_evals"],
        },
        "experiment_c_oscillation_and_dag": exp_c,
        "overall_by_arm": overall_by_arm,
        "by_task_arm": by_task_arm,
        "raw": raw_rows,
    }
    out_json = out_dir / "hasa_graphlang_results.json"
    out_json.write_text(json.dumps(payload, indent=2))

    # Write LEADERBOARD.tsv
    lb_lines = ["arm\ttotal_solved_60\tclassic_30\tunfamiliar_25\tnull_fp_5\tmean_signal_rmse\tmean_cat_rate\tmean_evals\tmean_wall_ms"]
    for arm, st in overall_by_arm.items():
        lb_lines.append(
            f"{arm}\t{st['total_solved_of_60']}\t{st['classic_solved_of_30']}\t{st['unfamiliar_solved_of_25']}\t"
            f"{st['null_false_accepts_of_5']}\t{st['mean_signal_rmse']}\t{st['mean_cat_rate']}\t{st['mean_evals']}\t{st['mean_wall_ms']}"
        )
    (THIS_DIR / "LEADERBOARD.tsv").write_text("\n".join(lb_lines) + "\n")
    print(f"\nSaved {out_json} and LEADERBOARD.tsv in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
