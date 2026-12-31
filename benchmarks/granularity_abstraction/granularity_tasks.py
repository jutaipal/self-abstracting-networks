"""Multi-Granularity & Dark-Valley Benchmark Suite (6 Source + 12 Held-Out Transfer Tasks).

Strictly decouples terrain from solver. Tests:
  - Granularity spectrum: g=2 (Laplacian, damped diffusion), g=3 (1-hop Go/component),
    g=5 (2-hop mediated 1-2-1 bridge & bipartite/tree Z_2 parity), and g=7 (3-hop double-dark wall!)
  - Cross-family transfer of dark-valley abstractions (ER 1-2-1 Bridge -> Tree/Bipartite Z_2 Parity!)
  - Granularity mismatch (too-fine g=1 stalls in dark valleys; too-coarse whole-program fails G7 & G8!)
  - Counterexamples where recursion is wrong (G4 capped-1 bridge, G6/G7 Laplacian L^2/L^1)
  - Pure-noise false discovery control under dark-valley search (G10)
  - Two mathematically crisp hard walls: non-bipartite triangle parity (G11) & 3-hop double-dark bridge (G12)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from granularity_abstraction.ir import GraphBatch, GraphInstance
from graph_rule_learner.active_query import QueryDomainSpec
from graph_rule_learner.go_pilot import (
    board_to_graph_instance,
    exact_go_capped_liberties,
    exact_go_liberties,
    load_exact_go_5a,
    matrix_to_batch,
)
from graph_rule_learner.tasks import (
    _adj_from_edges,
    _gen_ba_edges,
    _gen_er_edges,
    _gen_grid_edges,
    _gen_tree_edges,
    _gen_ws_edges,
    oracle_boundary_state,
    oracle_comp_size,
    oracle_comp_stats,
    oracle_ppr_fixedpoint,
    oracle_weighted_comp,
)


@dataclass
class GranularityTask:
    task_id: str
    split_group: str  # 'source', 'transfer_dark_cross', 'transfer_granularity', 'transfer_no_rec', 'transfer_null', 'transfer_hard_wall'
    title: str
    true_granularity: int
    true_needs_recursion: bool
    has_dark_intermediates: bool
    train_batch: GraphBatch
    y_train: np.ndarray
    val_batch: GraphBatch
    y_val: np.ndarray
    test_id_batch: GraphBatch
    y_test_id: np.ndarray
    test_ood_batch: GraphBatch
    y_test_ood: np.ndarray
    oracle_fn: Optional[Callable[[GraphInstance], float]]
    query_spec: Optional[QueryDomainSpec]
    cat_threshold: float
    noise_std: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Independent Ground-Truth Oracles
# ---------------------------------------------------------------------------

def oracle_bridge_121(g: GraphInstance, max_steps: Optional[int] = None) -> float:
    adj = _adj_from_edges(g.n_nodes, g.edges)
    s = int(g.seed)
    sc = int(g.node_states[s])
    reached = {s}
    frontier = {s}
    step = 0
    while frontier and (max_steps is None or step < max_steps):
        step += 1
        mids = {v for u in frontier for v in adj[u] if int(g.node_states[v]) == 2}
        nxt = {v for m in mids for v in adj[m] if int(g.node_states[v]) == sc and v not in reached}
        reached |= nxt
        frontier = nxt
    assert g.node_feats is not None
    return float(sum(float(g.node_feats[v, 0]) for v in reached))


def oracle_bridge_3hop_1231(g: GraphInstance, max_steps: Optional[int] = None) -> float:
    """Hard Wall #2: 3-hop double-dark mediated reachability `1 -- 2 -- 3 -- 1`."""
    adj = _adj_from_edges(g.n_nodes, g.edges)
    s = int(g.seed)
    sc = int(g.node_states[s])
    reached = {s}
    frontier = {s}
    step = 0
    while frontier and (max_steps is None or step < max_steps):
        step += 1
        m1 = {v for u in frontier for v in adj[u] if int(g.node_states[v]) == 2}
        m2 = {v for u in m1 for v in adj[u] if int(g.node_states[v]) == 3}
        nxt = {v for u in m2 for v in adj[u] if int(g.node_states[v]) == sc and v not in reached}
        reached |= nxt
        frontier = nxt
    assert g.node_feats is not None
    return float(sum(float(g.node_feats[v, 0]) for v in reached))


def oracle_even_parity(g: GraphInstance, weighted: bool = True) -> float:
    _, _, dist = oracle_comp_stats(g, max_hops=None, mask_same=True)
    if not weighted:
        return float(sum(1 for d in dist.values() if d % 2 == 0))
    assert g.node_feats is not None
    return float(sum(float(g.node_feats[v, 0]) for v, d in dist.items() if d % 2 == 0))


def oracle_laplacian_at_seed(g: GraphInstance, order: int = 2) -> float:
    n = g.n_nodes
    A = np.zeros((n, n), dtype=np.float64)
    for u, v in g.edges:
        A[u, v] = 1.0
        A[v, u] = 1.0
    P = A / np.maximum(A.sum(axis=1), 1.0)[:, None]
    assert g.node_feats is not None
    h = g.node_feats[:, 0].copy()
    for _ in range(order):
        h = h - P @ h
    return float(h[g.seed])


def _gen_bipartite_edges(n: int, p: float, rng: np.random.Generator) -> List[Tuple[int, int]]:
    left = list(range(n // 2))
    right = list(range(n // 2, n))
    edges = set()
    # Connected bipartite tree backbone
    for i in range(1, len(left)):
        edges.add((left[i], right[int(rng.integers(0, len(right)))]))
    for j in range(len(right)):
        edges.add((left[int(rng.integers(0, len(left)))], right[j]))
    for u in left:
        for v in right:
            if rng.random() < p:
                edges.add((u, v))
    return sorted((min(u, v), max(u, v)) for u, v in edges)


def _pack_task(
    task_id: str,
    split_group: str,
    title: str,
    true_gran: int,
    true_rec: bool,
    has_dark: bool,
    id_g: List[GraphInstance],
    id_y: List[float],
    ood_g: List[GraphInstance],
    ood_y: List[float],
    *,
    obs_states: Tuple[int, ...],
    oracle_fn: Optional[Callable[[GraphInstance], float]],
    query_spec: Optional[QueryDomainSpec],
    cat_thr: float,
    noise_std: float = 0.0,
    seed: int = 42,
) -> GranularityTask:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(id_g))
    id_g = [id_g[int(i)] for i in perm]
    yc = np.asarray([id_y[int(i)] for i in perm], dtype=np.float64)
    yo = np.asarray(ood_y, dtype=np.float64)
    n1, n2 = int(0.50 * len(id_g)), int(0.75 * len(id_g))
    ytr = yc[:n1] + (rng.normal(0.0, noise_std, n1) if noise_std > 0 else 0.0)
    yva = yc[n1:n2] + (rng.normal(0.0, noise_std, n2 - n1) if noise_std > 0 else 0.0)

    n_oracle = oracle_fn
    if oracle_fn is not None and noise_std > 0:
        orng = np.random.default_rng(seed + 909)
        def _no(g: GraphInstance, _f=oracle_fn, _s=noise_std, _r=orng) -> float:
            return float(_f(g) + _r.normal(0.0, _s))
        n_oracle = _no

    return GranularityTask(
        task_id=task_id, split_group=split_group, title=title,
        true_granularity=true_gran, true_needs_recursion=true_rec, has_dark_intermediates=has_dark,
        train_batch=GraphBatch.from_instances(id_g[:n1], observed_states=obs_states, keep_instances=True),
        y_train=ytr,
        val_batch=GraphBatch.from_instances(id_g[n1:n2], observed_states=obs_states, keep_instances=True),
        y_val=yva,
        test_id_batch=GraphBatch.from_instances(id_g[n2:], observed_states=obs_states),
        y_test_id=yc[n2:],
        test_ood_batch=GraphBatch.from_instances(ood_g, observed_states=obs_states),
        y_test_ood=yo,
        oracle_fn=n_oracle, query_spec=query_spec,
        cat_threshold=cat_thr, noise_std=noise_std,
    )


def _sample_bridge_dataset(
    topo_fn: Callable[[np.random.Generator, bool], Tuple[int, List[Tuple[int, int]]]],
    *,
    max_bridges: Optional[int],
    n_id: int = 360,
    n_ood: int = 180,
    seed: int = 100,
) -> Tuple[List[GraphInstance], List[float], List[GraphInstance], List[float]]:
    rng = np.random.default_rng(seed)
    id_g, id_y, ood_g, ood_y = [], [], [], []
    for is_ood, target_n in ((False, n_id), (True, n_ood)):
        og, oy = (ood_g, ood_y) if is_ood else (id_g, id_y)
        attempts = 0
        while len(og) < target_n and attempts < target_n * 30:
            attempts += 1
            n, edges = topo_fn(rng, is_ood)
            s = int(rng.integers(0, n))
            adj = _adj_from_edges(n, edges)
            st = rng.choice((0, 1, 2), size=n, p=(0.35, 0.30, 0.35)).astype(np.int64)
            st[s] = 1
            depth_t = int(rng.integers(3, 6)) if is_ood else int(rng.integers(0, 3))
            cur = s; vis = {s}
            for _ in range(depth_t):
                nbs1 = [v for v in adj[cur] if v not in vis]
                if not nbs1: break
                m = nbs1[int(rng.integers(0, len(nbs1)))]
                st[m] = 2; vis.add(m)
                nbs2 = [v for v in adj[m] if v not in vis]
                if not nbs2: break
                t = nbs2[int(rng.integers(0, len(nbs2)))]
                st[t] = 1; vis.add(t); cur = t
            # Mediators (state==2) have ZERO feature -> dark intermediate!
            nf = np.where(st != 2, rng.normal(0.0, 1.0, size=n), 0.0)[:, None]
            g = GraphInstance(n, edges, st, seed=s, node_feats=nf)
            y_all = oracle_bridge_121(g, None)
            y_cap = oracle_bridge_121(g, 2 if max_bridges is None else max_bridges)
            # For capped-1 counterexample, ID has depth <= 1 (ties with closure!), OOD has depth >= 2!
            if max_bridges == 1:
                y_c1 = oracle_bridge_121(g, 1)
                if (not is_ood and abs(y_all - y_c1) < 1e-9) or (is_ood and abs(y_all - y_c1) > 0.25):
                    og.append(g); oy.append(y_c1)
            else:
                if (not is_ood and abs(y_all - y_cap) < 1e-9) or (is_ood and abs(y_all - y_cap) > 0.25):
                    og.append(g); oy.append(y_all)
    return id_g, id_y, ood_g, ood_y


def build_granularity_source_curriculum(seed: int = 2026) -> List[GranularityTask]:
    """6 small-graph source tasks covering natural granularities g=2, 3, 5 (NO parity in source!)."""
    tasks: List[GranularityTask] = []
    grid5_e = _gen_grid_edges(5, 5)
    spec_g5 = QueryDomainSpec(mode="grid_free_seed", grid_shape=(5, 5), observed_states=(-1, 0, 1))
    spec_br = QueryDomainSpec(mode="general_graph", n_nodes_range=(12, 20), observed_states=(0, 1, 2), has_node_feats=True, d_cont=1)
    spec_er_f = QueryDomainSpec(mode="general_graph", n_nodes_range=(12, 20), observed_states=(-1, 0, 1), has_node_feats=True, d_cont=1, noise_std=0.02)

    # S1: Exact pinned Go 5A (g=3, Tarski recursion, dark 0-hop center degree!)
    go_task, _ = load_exact_go_5a()
    tasks.append(GranularityTask(
        task_id="S1_go_5x5_raw", split_group="source",
        title="Go 5A Liberties (Raw 1-Op Atoms, k<=3 -> k>=4)",
        true_granularity=3, true_needs_recursion=True, has_dark_intermediates=True,
        train_batch=matrix_to_batch(go_task.X_train[:800], keep=True), y_train=go_task.y_train[:800],
        val_batch=matrix_to_batch(go_task.X_val[:400], keep=True), y_val=go_task.y_val[:400],
        test_id_batch=matrix_to_batch(go_task.X_test_id[:400]), y_test_id=go_task.y_test_id[:400],
        test_ood_batch=matrix_to_batch(go_task.X_test_ood), y_test_ood=go_task.y_test_ood,
        oracle_fn=exact_go_liberties,
        query_spec=QueryDomainSpec(mode="grid_free_seed", grid_shape=(5, 5), observed_states=(-1, 0, 1), valid_fn=lambda g: int(g.node_states[g.seed]) == 1 and exact_go_liberties(g) > 0),
        cat_threshold=2.0,
    ))

    # S2: Mediated 1-2-1 Bridge on ER/Tree graphs (g=5, 2-hop dark mediator!)
    def _s2_topo(r, is_ood):
        n = int(r.integers(18, 24)) if is_ood else int(r.integers(11, 17))
        e = _gen_tree_edges(n, r)
        for _ in range(3):
            u, v = sorted(r.choice(n, 2, replace=False).tolist())
            if (u, v) not in e: e.append((u, v))
        return n, e
    ig, iy, og, oy = _sample_bridge_dataset(_s2_topo, max_bridges=None, n_id=360, n_ood=160, seed=seed + 2)
    tasks.append(_pack_task(
        "S2_bridge_121_src", "source", "Mediated 1-2-1 Bridge Reach (Zero-Mean Dark Mediators, g=5)",
        5, True, True, ig, iy, og, oy,
        obs_states=(0, 1, 2), oracle_fn=lambda g: oracle_bridge_121(g, None), query_spec=spec_br, cat_thr=2.0, seed=seed + 2,
    ))

    # S3: Confounded Common-Mode Biharmonic Laplacian L^2 (g=2, giant shift c_g ~ N(0, 20^2), non-recursive!)
    rng3 = np.random.default_rng(seed + 3)
    ig3, iy3, og3, oy3 = [], [], [], []
    for is_ood, tn in ((False, 360), (True, 160)):
        out_g, out_y = (og3, oy3) if is_ood else (ig3, iy3)
        for _ in range(tn):
            n = 24 if is_ood else int(rng3.integers(12, 17))
            e = _gen_er_edges(n, 0.22, rng3)
            c_g = float(rng3.normal(0.0, 20.0))
            g = GraphInstance(n, e, rng3.choice((0, 1), size=n), seed=int(rng3.integers(0, n)), node_feats=(c_g + rng3.normal(0, 1, n))[:, None])
            out_g.append(g); out_y.append(oracle_laplacian_at_seed(g, order=2))
    tasks.append(_pack_task(
        "S3_laplacian_L2_src", "source", "Confounded Common-Mode Biharmonic L^2 (c_g ~ N(0,20^2), g=2)",
        2, False, True, ig3, iy3, og3, oy3,
        obs_states=(0, 1), oracle_fn=lambda g: oracle_laplacian_at_seed(g, 2), query_spec=None, cat_thr=1.5, seed=seed + 3,
    ))

    # S4: Continuous Noisy Damped PPR (g=2, Banach contraction, gamma=0.60)
    rng4 = np.random.default_rng(seed + 4)
    ig4, iy4, og4, oy4 = [], [], [], []
    for is_ood, tn in ((False, 360), (True, 160)):
        out_g, out_y = (og4, oy4) if is_ood else (ig4, iy4)
        for _ in range(tn):
            n = 22 if is_ood else int(rng4.integers(12, 16))
            e = _gen_er_edges(n, 0.20, rng4)
            g = GraphInstance(n, e, rng4.choice((-1, 0, 1), size=n), seed=int(rng4.integers(0, n)), node_feats=rng4.uniform(0.2, 2.0, (n, 1)))
            out_g.append(g); out_y.append(oracle_ppr_fixedpoint(g, 0.60, "feat_sum", scale=2.0))
    tasks.append(_pack_task(
        "S4_ppr_fp_src", "source", "ER Noisy Damped PPR Equilibrium (gamma=0.60, g=2)",
        2, True, False, ig4, iy4, og4, oy4,
        obs_states=(-1, 0, 1), oracle_fn=lambda g: oracle_ppr_fixedpoint(g, 0.60, "feat_sum", scale=2.0),
        query_spec=spec_er_f, cat_thr=0.25, noise_std=0.02, seed=seed + 4,
    ))

    # S5: 5x5 Component Size (g=3, Tarski recursion, interior sum readout)
    rng5 = np.random.default_rng(seed + 5)
    ig5, iy5, og5, oy5 = [], [], [], []
    while len(ig5) < 360 or len(og5) < 160:
        p_s = float(rng5.uniform(0.10, 0.28) if len(ig5) < 360 and (len(og5) >= 160 or rng5.random() < 0.5) else rng5.uniform(0.34, 0.62))
        u = rng5.random(25)
        st = np.where(u < p_s, 1, np.where(u < p_s + 0.35, 0, -1)).astype(np.int64)
        s = int(rng5.integers(0, 25)); st[s] = 1
        g = GraphInstance(25, grid5_e, st, seed=s)
        k = int(oracle_comp_size(g, None, True))
        if k <= 3 and len(ig5) < 360: ig5.append(g); iy5.append(float(k))
        elif k >= 4 and len(og5) < 160: og5.append(g); oy5.append(float(k))
    tasks.append(_pack_task(
        "S5_grid5_comp_size", "source", "5x5 Grid Connected Component Size (g=3)",
        3, True, False, ig5, iy5, og5, oy5,
        obs_states=(-1, 0, 1), oracle_fn=lambda g: oracle_comp_size(g, None, True), query_spec=spec_g5, cat_thr=2.0, seed=seed + 5,
    ))

    # S6: 5x5 Go-Capped-2 Counterexample (g=3, Recursion WRONG!)
    y_tr_c2 = np.array([exact_go_capped_liberties(g, 2) for g in matrix_to_batch(go_task.X_train[:800], keep=True).instances])
    y_va_c2 = np.array([exact_go_capped_liberties(g, 2) for g in matrix_to_batch(go_task.X_val[:400], keep=True).instances])
    y_id_c2 = np.array([exact_go_capped_liberties(board_to_graph_instance(r.reshape(5, 5)), 2) for r in go_task.X_test_id[:400]])
    y_oo_c2 = np.array([exact_go_capped_liberties(board_to_graph_instance(r.reshape(5, 5)), 2) for r in go_task.X_test_ood])
    tasks.append(GranularityTask(
        task_id="S6_go_5x5_capped2", split_group="source",
        title="Go 5A Capped-2 Counterexample (Recursion WRONG, g=3)",
        true_granularity=3, true_needs_recursion=False, has_dark_intermediates=True,
        train_batch=matrix_to_batch(go_task.X_train[:800], keep=True), y_train=y_tr_c2,
        val_batch=matrix_to_batch(go_task.X_val[:400], keep=True), y_val=y_va_c2,
        test_id_batch=matrix_to_batch(go_task.X_test_id[:400]), y_test_id=y_id_c2,
        test_ood_batch=matrix_to_batch(go_task.X_test_ood), y_test_ood=y_oo_c2,
        oracle_fn=lambda g: exact_go_capped_liberties(g, 2),
        query_spec=QueryDomainSpec(mode="grid_free_seed", grid_shape=(5, 5), observed_states=(-1, 0, 1), valid_fn=lambda g: int(g.node_states[g.seed]) == 1 and exact_go_liberties(g) > 0),
        cat_threshold=2.0,
    ))

    return tasks


def build_granularity_transfer_suite(seed: int = 7070) -> List[GranularityTask]:
    """12 held-out transfer tasks testing cross-family dark-valley transfer, granularity mismatch,
    counterexamples where recursion is wrong, pure-noise honesty, and two crisp hard walls."""
    tasks: List[GranularityTask] = []
    grid7_e = _gen_grid_edges(7, 7)
    hex6_e = _gen_grid_edges(6, 6, hex6=True)

    spec_par = QueryDomainSpec(mode="general_graph", n_nodes_range=(12, 22), observed_states=(0, 1), has_node_feats=True, d_cont=1)
    spec_par_cnt = QueryDomainSpec(mode="general_graph", n_nodes_range=(12, 22), observed_states=(0, 1))
    spec_br = QueryDomainSpec(mode="general_graph", n_nodes_range=(14, 24), observed_states=(0, 1, 2), has_node_feats=True, d_cont=1)
    spec_g7 = QueryDomainSpec(mode="grid_free_seed", grid_shape=(7, 7), observed_states=(-1, 0, 1))
    spec_gen_f = QueryDomainSpec(mode="general_graph", n_nodes_range=(16, 26), observed_states=(-1, 0, 1), has_node_feats=True, d_cont=1)

    # G1: CROSS-FAMILY DARK-VALLEY TRANSFER -> Even-Hop Z_2 Parity on Deep Trees (weighted, zero-mean!)
    # (Source saw ER 1-2-1 Bridge, ZERO parity tasks -> transfers g=5 macro across families!)
    rng1 = np.random.default_rng(seed + 1)
    ig1, iy1, og1, oy1 = [], [], [], []
    for is_ood, tn in ((False, 360), (True, 180)):
        og, oy = (og1, oy1) if is_ood else (ig1, iy1)
        while len(og) < tn:
            n = int(rng1.integers(22, 30)) if is_ood else int(rng1.integers(12, 18))
            e = _gen_tree_edges(n, rng1)
            s = int(rng1.integers(0, n))
            st = np.where(rng1.random(n) < (0.74 if is_ood else 0.52), 1, 0).astype(np.int64)
            st[s] = 1
            nf = rng1.normal(0.0, 1.0, (n, 1))
            g = GraphInstance(n, e, st, seed=s, node_feats=nf)
            _, _, dist = oracle_comp_stats(g, None, True)
            md = max(dist.values())
            if (not is_ood and md <= 4) or (is_ood and md >= 6):
                og.append(g); oy.append(oracle_even_parity(g, weighted=True))
    tasks.append(_pack_task(
        "G1_tree_z2_parity_weighted", "transfer_dark_cross", "Cross-Family: Tree Z2 Even-Hop Weighted Parity (N=12->30)",
        5, True, True, ig1, iy1, og1, oy1,
        obs_states=(0, 1), oracle_fn=lambda g: oracle_even_parity(g, True), query_spec=spec_par, cat_thr=2.0, seed=seed + 1,
    ))

    # G2: CROSS-FAMILY + TOPOLOGY -> Bipartite Even-Hop Z_2 Parity Count (N=16 -> 32)
    rng2 = np.random.default_rng(seed + 2)
    ig2, iy2, og2, oy2 = [], [], [], []
    for is_ood, tn in ((False, 360), (True, 180)):
        og, oy = (og2, oy2) if is_ood else (ig2, iy2)
        while len(og) < tn:
            n = int(rng2.integers(24, 34)) if is_ood else int(rng2.integers(14, 20))
            e = _gen_bipartite_edges(n, 0.12 if is_ood else 0.16, rng2)
            s = int(rng2.integers(0, n))
            st = np.where(rng2.random(n) < (0.65 if is_ood else 0.42), 1, 0).astype(np.int64)
            st[s] = 1
            g = GraphInstance(n, e, st, seed=s)
            _, _, dist = oracle_comp_stats(g, None, True)
            md = max(dist.values())
            if (not is_ood and md <= 4) or (is_ood and md >= 5):
                og.append(g); oy.append(oracle_even_parity(g, weighted=False))
    tasks.append(_pack_task(
        "G2_bipartite_z2_parity_cnt", "transfer_dark_cross", "Cross-Family: Bipartite Graph Z2 Parity Count (N=14->34)",
        5, True, True, ig2, iy2, og2, oy2,
        obs_states=(0, 1), oracle_fn=lambda g: oracle_even_parity(g, False), query_spec=spec_par_cnt, cat_thr=2.0, seed=seed + 2,
    ))

    # G3: TOPOLOGY + SIZE -> Watts-Strogatz Small-World 1-2-1 Bridge (N=16 -> 32)
    def _ws_br(r, is_ood):
        n = int(r.integers(26, 34)) if is_ood else int(r.integers(14, 20))
        return n, _gen_ws_edges(n, 4, 0.20, r)
    ig3, iy3, og3, oy3 = _sample_bridge_dataset(_ws_br, max_bridges=None, n_id=360, n_ood=180, seed=seed + 3)
    tasks.append(_pack_task(
        "G3_ws_bridge_121_large", "transfer_dark_cross", "Watts-Strogatz Small-World 1-2-1 Bridge (N=14->34)",
        5, True, True, ig3, iy3, og3, oy3,
        obs_states=(0, 1, 2), oracle_fn=lambda g: oracle_bridge_121(g, None), query_spec=spec_br, cat_thr=2.0, seed=seed + 3,
    ))

    # G4: COUNTEREXAMPLE (RECURSION WRONG!) -> BA Scale-Free Capped-1 Bridge Reach!
    def _ba_br(r, is_ood):
        n = int(r.integers(22, 30)) if is_ood else int(r.integers(14, 20))
        return n, _gen_ba_edges(n, 2, r)
    ig4, iy4, og4, oy4 = _sample_bridge_dataset(_ba_br, max_bridges=1, n_id=360, n_ood=180, seed=seed + 4)
    tasks.append(_pack_task(
        "G4_ba_bridge_capped1", "transfer_no_rec", "BA Scale-Free Capped-1 Bridge (Recursion WRONG, g=5!)",
        5, False, True, ig4, iy4, og4, oy4,
        obs_states=(0, 1, 2), oracle_fn=lambda g: oracle_bridge_121(g, 1), query_spec=spec_br, cat_thr=2.0, seed=seed + 4,
    ))

    # G5: SIZE TRANSFER -> 7x7 Go Free-Seed Liberties (g=3)
    rng5 = np.random.default_rng(seed + 5)
    ig5, iy5, og5, oy5 = [], [], [], []
    while len(ig5) < 320 or len(og5) < 180:
        p_s = float(rng5.uniform(0.08, 0.25) if len(ig5) < 320 and (len(og5) >= 180 or rng5.random() < 0.5) else rng5.uniform(0.32, 0.58))
        u = rng5.random(49)
        st = np.where(u < p_s, 1, np.where(u < p_s + 0.38, 0, -1)).astype(np.int64)
        s = int(rng5.integers(0, 49)); st[s] = 1
        g = GraphInstance(49, grid7_e, st, seed=s)
        comp, _, _ = oracle_comp_stats(g, None, True)
        if len(comp) <= 3 and len(ig5) < 320: ig5.append(g); iy5.append(oracle_boundary_state(g, 0, None))
        elif len(comp) >= 5 and len(og5) < 180: og5.append(g); oy5.append(oracle_boundary_state(g, 0, None))
    tasks.append(_pack_task(
        "G5_go_7x7_free_raw", "transfer_granularity", "7x7 Go Liberties (Arbitrary Seeds, k<=3 -> k>=5, g=3)",
        3, True, True, ig5, iy5, og5, oy5,
        obs_states=(-1, 0, 1), oracle_fn=lambda g: oracle_boundary_state(g, 0, None), query_spec=spec_g7, cat_thr=2.0, seed=seed + 5,
    ))

    # G6: TOPOLOGY + STRONGER CONFOUNDER -> 6-Neighbor Hex Lattice Biharmonic L^2 (c_g ~ N(0, 30^2)!)
    rng6 = np.random.default_rng(seed + 6)
    ig6, iy6, og6, oy6 = [], [], [], []
    for is_ood, tn in ((False, 320), (True, 180)):
        og, oy = (og6, oy6) if is_ood else (ig6, iy6)
        for _ in range(tn):
            e = _gen_grid_edges(8, 8, hex6=True) if is_ood else hex6_e
            n = 64 if is_ood else 36
            c_g = float(rng6.normal(0.0, 30.0))
            g = GraphInstance(n, e, rng6.choice((0, 1), size=n), seed=int(rng6.integers(0, n)), node_feats=(c_g + rng6.normal(0, 1, n))[:, None])
            og.append(g); oy.append(oracle_laplacian_at_seed(g, order=2))
    tasks.append(_pack_task(
        "G6_hex_laplacian_L2", "transfer_no_rec", "6-Neighbor Hex Lattice Confounded Biharmonic L^2 (c_g~N(0,30^2))",
        2, False, True, ig6, iy6, og6, oy6,
        obs_states=(0, 1), oracle_fn=lambda g: oracle_laplacian_at_seed(g, 2), query_spec=None, cat_thr=1.5, seed=seed + 6,
    ))

    # G7: GRANULARITY-MISMATCH / DISAGGREGATION TEST #1 -> BA Scale-Free Single-Order Laplacian L^1!
    # Whole-program memorization of S3 (L^2) FAILS here; learned g=2 `M_lap` nails it in 1 step!
    rng7 = np.random.default_rng(seed + 7)
    ig7, iy7, og7, oy7 = [], [], [], []
    for is_ood, tn in ((False, 320), (True, 180)):
        og, oy = (og7, oy7) if is_ood else (ig7, iy7)
        for _ in range(tn):
            n = 34 if is_ood else 20
            e = _gen_ba_edges(n, 2, rng7)
            c_g = float(rng7.normal(0.0, 25.0))
            g = GraphInstance(n, e, rng7.choice((0, 1), size=n), seed=int(rng7.integers(0, n)), node_feats=(c_g + rng7.normal(0, 1, n))[:, None])
            og.append(g); oy.append(oracle_laplacian_at_seed(g, order=1))
    tasks.append(_pack_task(
        "G7_ba_laplacian_L1_split", "transfer_granularity", "Granularity Split Test: BA Single-Order Laplacian L^1 (breaks coarse L^2!)",
        2, False, True, ig7, iy7, og7, oy7,
        obs_states=(0, 1), oracle_fn=lambda g: oracle_laplacian_at_seed(g, 1), query_spec=None, cat_thr=1.5, seed=seed + 7,
    ))

    # G8: GRANULARITY-MISMATCH / DISAGGREGATION TEST #2 -> Random Tree Weighted Subtree Sum!
    # Whole-program memorization of S1/S5 FAILS; g=3 expansion macro recombines cleanly with feat(0)!
    rng8 = np.random.default_rng(seed + 8)
    ig8, iy8, og8, oy8 = [], [], [], []
    while len(ig8) < 320 or len(og8) < 180:
        is_o = len(ig8) >= 320 or (len(og8) < 180 and rng8.random() < 0.45)
        n = int(rng8.integers(24, 34)) if is_o else int(rng8.integers(14, 22))
        e = _gen_tree_edges(n, rng8)
        s = int(rng8.integers(0, n))
        p_s = float(rng8.uniform(0.38, 0.65) if is_o else rng8.uniform(0.10, 0.30))
        st = np.where(rng8.random(n) < p_s, 1, np.where(rng8.random(n) < 0.5, 0, -1)).astype(np.int64)
        st[s] = 1
        nf = rng8.uniform(0.2, 2.0, (n, 1))
        g = GraphInstance(n, e, st, seed=s, node_feats=nf)
        comp, _, _ = oracle_comp_stats(g, None, True)
        if not is_o and len(comp) <= 3 and len(ig8) < 320: ig8.append(g); iy8.append(oracle_weighted_comp(g, None))
        elif is_o and len(comp) >= 5 and len(og8) < 180: og8.append(g); oy8.append(oracle_weighted_comp(g, None))
    tasks.append(_pack_task(
        "G8_tree_weighted_subtree", "transfer_granularity", "Granularity Split Test: Tree Weighted Subtree Sum (breaks coarse S1/S5!)",
        3, True, False, ig8, iy8, og8, oy8,
        obs_states=(-1, 0, 1), oracle_fn=lambda g: oracle_weighted_comp(g, None), query_spec=spec_gen_f, cat_thr=2.0, seed=seed + 8,
    ))

    # G9: CONTINUOUS NOISY FIXED-POINT -> Watts-Strogatz Unseen gamma=0.75 (N=20 -> 36)
    rng9 = np.random.default_rng(seed + 9)
    ig9, iy9, og9, oy9 = [], [], [], []
    for is_ood, tn in ((False, 360), (True, 180)):
        og, oy = (og9, oy9) if is_ood else (ig9, iy9)
        for _ in range(tn):
            n = 36 if is_ood else 20
            e = _gen_ws_edges(n, 4, 0.25, rng9)
            g = GraphInstance(n, e, rng9.choice((-1, 0, 1), size=n), seed=int(rng9.integers(0, n)), node_feats=rng9.uniform(0.2, 2.0, (n, 1)))
            og.append(g); oy.append(oracle_ppr_fixedpoint(g, 0.75, "feat_sum", scale=2.5, bias=-0.8))
    spec_ppr = QueryDomainSpec(mode="general_graph", n_nodes_range=(16, 28), observed_states=(-1, 0, 1), has_node_feats=True, d_cont=1, noise_std=0.03)
    tasks.append(_pack_task(
        "G9_ws_noisy_ppr_g075", "transfer_granularity", "WS Noisy Damped PPR (Unseen gamma=0.75, N=20->36, g=2)",
        2, True, False, ig9, iy9, og9, oy9,
        obs_states=(-1, 0, 1), oracle_fn=lambda g: oracle_ppr_fixedpoint(g, 0.75, "feat_sum", scale=2.5, bias=-0.8),
        query_spec=spec_ppr, cat_thr=0.25, noise_std=0.03, seed=seed + 9,
    ))

    # G10: PURE NOISE HONESTY CONTROL UNDER DARK-VALLEY SEARCH!
    rng10 = np.random.default_rng(seed + 10)
    ig10 = [GraphInstance(22, _gen_er_edges(22, 0.16, rng10), rng10.choice((0, 1, 2), size=22), seed=int(rng10.integers(0, 22)), node_feats=rng10.normal(0, 1, (22, 1))) for _ in range(320)]
    og10 = [GraphInstance(32, _gen_er_edges(32, 0.14, rng10), rng10.choice((0, 1, 2), size=32), seed=int(rng10.integers(0, 32)), node_feats=rng10.normal(0, 1, (32, 1))) for _ in range(160)]
    tasks.append(_pack_task(
        "G10_null_noise_dark", "transfer_null", "Pure Gaussian Noise Control (Must Accept 0 Edits under Dark Search!)",
        0, False, False, ig10, rng10.normal(0, 1, len(ig10)).tolist(), og10, rng10.normal(0, 1, len(og10)).tolist(),
        obs_states=(0, 1, 2), oracle_fn=None, query_spec=None, cat_thr=2.5, seed=seed + 10,
    ))

    # G11: HARD WALL #1 -> Non-Bipartite ER Graphs WITH TRIANGLES (Odd Cycles!) Shortest-Path Even Parity!
    # Scalar g=5 leaks across triangles; only coupled 2-channel Tuple-Tarski (`pair`) can track shortest-path parity!
    rng11 = np.random.default_rng(seed + 11)
    ig11, iy11, og11, oy11 = [], [], [], []
    for is_ood, tn in ((False, 360), (True, 180)):
        og, oy = (og11, oy11) if is_ood else (ig11, iy11)
        for _ in range(tn):
            n = 24 if is_ood else 16
            e = _gen_er_edges(n, 0.24 if is_ood else 0.26, rng11)
            # Guarantee triangles near seed
            s = 0
            for u, v in ((0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4)):
                if (u, v) not in e: e.append((u, v))
            st = np.where(rng11.random(n) < 0.72, 1, 0).astype(np.int64)
            st[s] = 1
            nf = rng11.normal(0.0, 1.0, (n, 1))
            g = GraphInstance(n, sorted(set(e)), st, seed=s, node_feats=nf)
            og.append(g); oy.append(oracle_even_parity(g, weighted=True))
    tasks.append(_pack_task(
        "G11_wall_oddcycle_parity", "transfer_hard_wall", "Hard Wall #1: Non-Bipartite Triangle Shortest-Path Parity (breaks scalar g=5!)",
        13, True, True, ig11, iy11, og11, oy11,
        obs_states=(0, 1), oracle_fn=lambda g: oracle_even_parity(g, True), query_spec=spec_par, cat_thr=2.0, seed=seed + 11,
    ))

    # G12: HARD WALL #2 -> 3-Hop Double-Dark Mediated Chain `1 -- 2 -- 3 -- 1` (True Granularity g=7!)
    rng12 = np.random.default_rng(seed + 12)
    ig12, iy12, og12, oy12 = [], [], [], []
    for is_ood, tn in ((False, 360), (True, 180)):
        og, oy = (og12, oy12) if is_ood else (ig12, iy12)
        while len(og) < tn:
            n = 24 if is_ood else 16
            e = _gen_tree_edges(n, rng12)
            adj = _adj_from_edges(n, e)
            s = 0
            st = rng12.choice((0, 1, 2, 3), size=n).astype(np.int64)
            st[s] = 1
            # Plant 1-2-3-1 chains (1 step on ID, 2 steps on OOD)
            steps_t = 2 if is_ood else 1
            cur = s; vis = {s}
            for _ in range(steps_t):
                c1 = [v for v in adj[cur] if v not in vis]
                if not c1: break
                v1 = c1[int(rng12.integers(0, len(c1)))]; st[v1] = 2; vis.add(v1)
                c2 = [v for v in adj[v1] if v not in vis]
                if not c2: break
                v2 = c2[int(rng12.integers(0, len(c2)))]; st[v2] = 3; vis.add(v2)
                c3 = [v for v in adj[v2] if v not in vis]
                if not c3: break
                v3 = c3[int(rng12.integers(0, len(c3)))]; st[v3] = 1; vis.add(v3); cur = v3
            # BOTH state==2 and state==3 mediators have EXACT ZERO feature -> DOUBLE DARK VALLEY!
            nf = np.where((st == 1) | (st == 0), rng12.normal(0.0, 1.0, size=n), 0.0)[:, None]
            g = GraphInstance(n, e, st, seed=s, node_feats=nf)
            y_all = oracle_bridge_3hop_1231(g, None)
            y_c1 = oracle_bridge_3hop_1231(g, 1)
            if (not is_ood and abs(y_all - y_c1) < 1e-9) or (is_ood and abs(y_all - y_c1) > 0.25):
                og.append(g); oy.append(y_all)
    spec_3h = QueryDomainSpec(mode="general_graph", n_nodes_range=(14, 24), observed_states=(0, 1, 2, 3), has_node_feats=True, d_cont=1)
    tasks.append(_pack_task(
        "G12_wall_3hop_double_dark", "transfer_hard_wall", "Hard Wall #2: 3-Hop Double-Dark Bridge 1-2-3-1 (True Granularity g=7!)",
        7, True, True, ig12, iy12, og12, oy12,
        obs_states=(0, 1, 2, 3), oracle_fn=lambda g: oracle_bridge_3hop_1231(g, None), query_spec=spec_3h, cat_thr=2.0, seed=seed + 12,
    ))

    return tasks
