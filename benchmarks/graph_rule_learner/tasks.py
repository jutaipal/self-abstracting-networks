"""Decoupled Multi-Family Graph Benchmark Suite (Terrain Strictly Separate from Solver).

Provides:
  - Source Curriculum (6 train tasks + 3 dev tasks on small graphs N <= 25)
    for Level-3 cross-problem self-abstraction and Layer Cake meta-policy learning.
  - 14 Held-Out Unfamiliar Transfer Tasks spanning:
      * Graph sizes (5x5 -> 7x7, 9x9; N=12 -> N=40)
      * Unfamiliar topologies (Barabasi-Albert scale-free, Watts-Strogatz small-world,
        random trees, 6-neighbor triangular/hexagonal lattices, real ESOL molecules)
      * Counterexamples where recursion is WRONG (2-hop BA hub influence, 1-hop local
        enemy count, 3-step divergent additive linear walk)
      * Continuous noisy fixed points with unseen leashed parameters (damped PPR gamma=0.72)
      * Context-switched two-regime graphs (local vs recursive per context)
      * Pure noise false-discovery null control
      * Two genuine hard adversarial wall probes (even-hop Z_2 parity & real ESOL solubility)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .active_query import QueryDomainSpec
from .graph_ir import GraphBatch, GraphInstance


@dataclass
class GraphTask:
    task_id: str
    split_group: str  # 'source_train', 'source_dev', 'transfer_size', 'transfer_topology',
                      # 'transfer_no_recursion', 'transfer_continuous', 'transfer_regime',
                      # 'transfer_null', 'transfer_hard_wall'
    title: str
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
    true_needs_recursion: bool
    cat_threshold: float
    noise_std: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Generic Graph Topology Generators
# ---------------------------------------------------------------------------

def _adj_from_edges(n: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    return adj


def _gen_grid_edges(h: int, w: int, hex6: bool = False) -> List[Tuple[int, int]]:
    edges: List[Tuple[int, int]] = []
    for r in range(h):
        for c in range(w):
            u = r * w + c
            if r + 1 < h:
                edges.append((u, (r + 1) * w + c))
            if c + 1 < w:
                edges.append((u, r * w + (c + 1)))
            if hex6 and r + 1 < h and c + 1 < w:
                edges.append((u, (r + 1) * w + (c + 1)))
    return edges


def _gen_er_edges(n: int, p: float, rng: np.random.Generator) -> List[Tuple[int, int]]:
    # Connected backbone + ER edges so graph isn't trivially fragmented
    edges = set()
    for i in range(1, n):
        u = int(rng.integers(0, i))
        edges.add((min(u, i), max(u, i)))
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p:
                edges.add((u, v))
    return sorted(edges)


def _gen_ba_edges(n: int, m: int, rng: np.random.Generator) -> List[Tuple[int, int]]:
    """Barabasi-Albert preferential attachment scale-free graph."""
    m0 = max(m + 1, 3)
    edges = set()
    deg = np.zeros(n, dtype=np.float64)
    for u in range(m0):
        for v in range(u + 1, m0):
            edges.add((u, v))
            deg[u] += 1
            deg[v] += 1
    for new_u in range(m0, n):
        probs = deg[:new_u] / max(float(np.sum(deg[:new_u])), 1.0)
        targets = rng.choice(new_u, size=min(m, new_u), replace=False, p=probs)
        for v in targets:
            edges.add((int(v), new_u))
            deg[new_u] += 1
            deg[int(v)] += 1
    return sorted(edges)


def _gen_ws_edges(n: int, k: int, beta: float, rng: np.random.Generator) -> List[Tuple[int, int]]:
    """Watts-Strogatz small-world ring lattice with shortcut rewiring."""
    edges = set()
    for u in range(n):
        for d in range(1, k // 2 + 1):
            v = (u + d) % n
            if rng.random() < beta:
                cand = int(rng.integers(0, n))
                if cand != u:
                    v = cand
            if u != v:
                edges.add((min(u, v), max(u, v)))
    return sorted(edges)


def _gen_tree_edges(n: int, rng: np.random.Generator) -> List[Tuple[int, int]]:
    return [(int(rng.integers(0, i)), i) for i in range(1, n)]


# ---------------------------------------------------------------------------
# Exact Ground-Truth Oracles (Independent of Graph IR!)
# ---------------------------------------------------------------------------

def oracle_comp_stats(g: GraphInstance, max_hops: Optional[int] = None, mask_same: bool = True) -> Tuple[set, set, Dict[int, int]]:
    adj = _adj_from_edges(g.n_nodes, g.edges)
    s = int(g.seed)
    sc = int(g.node_states[s])
    dist = {s: 0}
    q = deque([s])
    while q:
        u = q.popleft()
        du = dist[u]
        if max_hops is not None and du >= max_hops:
            continue
        for v in adj[u]:
            if v not in dist:
                if (not mask_same) or int(g.node_states[v]) == sc:
                    dist[v] = du + 1
                    q.append(v)
    reached = set(dist.keys())
    boundary = set()
    for u in reached:
        for v in adj[u]:
            if v not in reached:
                boundary.add(v)
    return reached, boundary, dist


def oracle_boundary_state(g: GraphInstance, target_state: int = 0, max_hops: Optional[int] = None) -> float:
    _, boundary, _ = oracle_comp_stats(g, max_hops=max_hops, mask_same=True)
    return float(sum(1 for v in boundary if int(g.node_states[v]) == target_state))


def oracle_comp_size(g: GraphInstance, max_hops: Optional[int] = None, mask_same: bool = True) -> float:
    reached, _, _ = oracle_comp_stats(g, max_hops=max_hops, mask_same=mask_same)
    return float(len(reached))


def oracle_weighted_comp(g: GraphInstance, max_hops: Optional[int] = None) -> float:
    reached, _, _ = oracle_comp_stats(g, max_hops=max_hops, mask_same=True)
    assert g.node_feats is not None
    return float(sum(float(g.node_feats[v, 0]) for v in reached))


def oracle_1hop_diff_state(g: GraphInstance, target_state: Optional[int] = None) -> float:
    adj = _adj_from_edges(g.n_nodes, g.edges)
    s = int(g.seed)
    sc = int(g.node_states[s])
    if target_state is None:
        return float(sum(1 for v in adj[s] if int(g.node_states[v]) != sc))
    return float(sum(1 for v in adj[s] if int(g.node_states[v]) == target_state))


def oracle_ppr_fixedpoint(g: GraphInstance, gamma: float, readout: str = "feat_sum", scale: float = 1.0, bias: float = 0.0) -> float:
    n = g.n_nodes
    A = np.zeros((n, n), dtype=np.float64)
    for u, v in g.edges:
        A[u, v] = 1.0
        A[v, u] = 1.0
    deg = np.maximum(A.sum(axis=1), 1.0)
    P = A / deg[:, None]
    e0 = np.zeros(n, dtype=np.float64)
    e0[g.seed] = 1.0
    # Exact analytical linear system solution: (I - gamma P) h* = (1 - gamma) e0
    h = np.linalg.solve(np.eye(n) - gamma * P, (1.0 - gamma) * e0)
    if readout == "at_seed":
        val = float(h[g.seed])
    else:
        assert g.node_feats is not None
        val = float(np.dot(h, g.node_feats[:, 0]))
    return scale * val + bias


def oracle_kstep_diffusion(g: GraphInstance, k: int = 2, normalized: bool = True) -> float:
    n = g.n_nodes
    A = np.zeros((n, n), dtype=np.float64)
    for u, v in g.edges:
        A[u, v] = 1.0
        A[v, u] = 1.0
    M = A / np.maximum(A.sum(axis=1), 1.0)[:, None] if normalized else A
    h = np.zeros(n, dtype=np.float64)
    h[g.seed] = 1.0
    for _ in range(k):
        h = M @ h
    assert g.node_feats is not None
    return float(np.dot(h, g.node_feats[:, 0]))


def oracle_even_hop_parity(g: GraphInstance) -> float:
    """Hard wall probe: count same-state component nodes at EVEN shortest-path distance from seed."""
    _, _, dist = oracle_comp_stats(g, max_hops=None, mask_same=True)
    return float(sum(1 for d in dist.values() if d % 2 == 0))


# ---------------------------------------------------------------------------
# Dataset Builders
# ---------------------------------------------------------------------------

def _make_split_task(
    task_id: str,
    split_group: str,
    title: str,
    id_insts: List[GraphInstance],
    id_y: List[float],
    ood_insts: List[GraphInstance],
    ood_y: List[float],
    *,
    observed_states: Tuple[int, ...],
    oracle_fn: Optional[Callable[[GraphInstance], float]],
    query_spec: Optional[QueryDomainSpec],
    true_needs_recursion: bool,
    cat_threshold: float,
    noise_std: float = 0.0,
    seed: int = 42,
    metadata: Optional[Dict[str, Any]] = None,
) -> GraphTask:
    rng = np.random.default_rng(seed)
    n_id = len(id_insts)
    perm = rng.permutation(n_id)
    id_insts = [id_insts[int(i)] for i in perm]
    y_id_clean = np.asarray([id_y[int(i)] for i in perm], dtype=np.float64)
    y_ood_clean = np.asarray(ood_y, dtype=np.float64)

    n_tr = int(0.50 * n_id)
    n_va = int(0.25 * n_id)
    y_tr = y_id_clean[:n_tr] + (rng.normal(0.0, noise_std, n_tr) if noise_std > 0 else 0.0)
    y_va = y_id_clean[n_tr : n_tr + n_va] + (rng.normal(0.0, noise_std, n_va) if noise_std > 0 else 0.0)
    y_te_id = y_id_clean[n_tr + n_va :]  # Evaluate against clean conditional mean!
    y_te_ood = y_ood_clean

    noisy_oracle = oracle_fn
    if oracle_fn is not None and noise_std > 0:
        o_rng = np.random.default_rng(seed + 8888)
        def _n_oracle(g: GraphInstance, _fn=oracle_fn, _s=noise_std, _r=o_rng) -> float:
            return float(_fn(g) + _r.normal(0.0, _s))
        noisy_oracle = _n_oracle

    return GraphTask(
        task_id=task_id,
        split_group=split_group,
        title=title,
        train_batch=GraphBatch.from_instances(id_insts[:n_tr], observed_states=observed_states, keep_instances=True),
        y_train=y_tr,
        val_batch=GraphBatch.from_instances(id_insts[n_tr : n_tr + n_va], observed_states=observed_states, keep_instances=True),
        y_val=y_va,
        test_id_batch=GraphBatch.from_instances(id_insts[n_tr + n_va :], observed_states=observed_states),
        y_test_id=y_te_id,
        test_ood_batch=GraphBatch.from_instances(ood_insts, observed_states=observed_states),
        y_test_ood=y_te_ood,
        oracle_fn=noisy_oracle,
        query_spec=query_spec,
        true_needs_recursion=true_needs_recursion,
        cat_threshold=cat_threshold,
        noise_std=noise_std,
        metadata=metadata or {},
    )


def _sample_component_split_graphs(
    topo_fn: Callable[[np.random.Generator], Tuple[int, List[Tuple[int, int]]]],
    oracle_fn: Callable[[GraphInstance], float],
    *,
    n_id: int,
    n_ood: int,
    max_id_comp: int = 3,
    min_ood_comp: int = 4,
    states: Tuple[int, ...] = (-1, 0, 1),
    fixed_seed: Optional[int] = None,
    with_feats: bool = False,
    seed: int = 100,
) -> Tuple[List[GraphInstance], List[float], List[GraphInstance], List[float]]:
    """Sample graphs cleanly partitioned by connected-component size: ID (k <= max_id_comp) vs OOD (k >= min_ood_comp)!"""
    rng = np.random.default_rng(seed)
    id_g, id_y, ood_g, ood_y = [], [], [], []
    attempts = 0
    while (len(id_g) < n_id or len(ood_g) < n_ood) and attempts < (n_id + n_ood) * 40:
        attempts += 1
        n, edges = topo_fn(rng)
        s = fixed_seed if fixed_seed is not None else int(rng.integers(0, n))
        # Vary same-state density so both small and large components occur richly
        if len(id_g) < n_id and (len(ood_g) >= n_ood or attempts % 2 == 0):
            p_same = float(rng.uniform(0.08, 0.28))
        else:
            p_same = float(rng.uniform(0.32, 0.65))
        p_zero = float(rng.uniform(0.20, 0.55))
        u = rng.random(n)
        st = np.where(u < p_same, 1, np.where(u < p_same + p_zero, 0, -1)).astype(np.int64)
        st[s] = 1
        nf = rng.uniform(0.2, 2.0, size=(n, 1)) if with_feats else None
        g = GraphInstance(n_nodes=n, edges=edges, node_states=st, seed=s, node_feats=nf)
        comp, _, _ = oracle_comp_stats(g, max_hops=None, mask_same=True)
        k = len(comp)
        if k <= max_id_comp and len(id_g) < n_id:
            id_g.append(g)
            id_y.append(oracle_fn(g))
        elif k >= min_ood_comp and len(ood_g) < n_ood:
            ood_g.append(g)
            ood_y.append(oracle_fn(g))
    return id_g, id_y, ood_g, ood_y


def build_source_curriculum(seed: int = 2026) -> Tuple[List[GraphTask], List[GraphTask]]:
    """Build small-graph Source Train (6) and Source Dev (3) tasks for Level-3 self-abstraction."""
    grid5_edges = _gen_grid_edges(5, 5)
    grid5_topo = lambda _rng: (25, grid5_edges)
    er12_topo = lambda r: (12, _gen_er_edges(12, float(r.uniform(0.14, 0.28)), r))
    er14_topo = lambda r: (14, _gen_er_edges(14, float(r.uniform(0.14, 0.26)), r))

    spec_g5_free = QueryDomainSpec(mode="grid_free_seed", grid_shape=(5, 5), observed_states=(-1, 0, 1))
    spec_er = QueryDomainSpec(mode="general_graph", n_nodes_range=(10, 18), observed_states=(-1, 0, 1))
    spec_er_feat = QueryDomainSpec(mode="general_graph", n_nodes_range=(10, 18), observed_states=(-1, 0, 1), has_node_feats=True, d_cont=1, noise_std=0.02)

    src_train: List[GraphTask] = []
    src_dev: List[GraphTask] = []

    # 1. Source Train: 5x5 Go Liberties (True Recursion)
    ig, iy, og, oy = _sample_component_split_graphs(grid5_topo, lambda g: oracle_boundary_state(g, 0, None), n_id=400, n_ood=150, fixed_seed=12, seed=seed + 1)
    src_train.append(_make_split_task(
        "src_go_5x5_lib", "source_train", "5x5 Grid Component Empty Boundary (k<=3 -> k>=4)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_boundary_state(g, 0, None), query_spec=spec_g5_free,
        true_needs_recursion=True, cat_threshold=2.0, seed=seed + 1,
    ))

    # 2. Source Train: 5x5 Component Size (True Recursion, interior readout)
    ig, iy, og, oy = _sample_component_split_graphs(grid5_topo, lambda g: oracle_comp_size(g, None, True), n_id=400, n_ood=150, seed=seed + 2)
    src_train.append(_make_split_task(
        "src_grid_5x5_comp_size", "source_train", "5x5 Grid Component Size (k<=3 -> k>=4)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_comp_size(g, None, True), query_spec=spec_g5_free,
        true_needs_recursion=True, cat_threshold=2.0, seed=seed + 2,
    ))

    # 3. Source Train: 5x5 Capped-2 Boundary (Recursion is WRONG!)
    ig, iy, og, oy = _sample_component_split_graphs(grid5_topo, lambda g: oracle_boundary_state(g, 0, 2), n_id=400, n_ood=150, seed=seed + 3)
    src_train.append(_make_split_task(
        "src_grid_5x5_2hop_cap", "source_train", "5x5 Grid Exact 2-Hop Boundary (No Recursion)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_boundary_state(g, 0, 2), query_spec=spec_g5_free,
        true_needs_recursion=False, cat_threshold=2.0, seed=seed + 3,
    ))

    # 4. Source Train: ER-12 1-Hop Heterogeneous Contact Count (Depth 1)
    ig, iy, og, oy = _sample_component_split_graphs(er12_topo, lambda g: oracle_1hop_diff_state(g, None), n_id=360, n_ood=120, seed=seed + 4)
    src_train.append(_make_split_task(
        "src_er_12_1hop_hetero", "source_train", "ER-12 1-Hop Different-State Neighbors",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_1hop_diff_state(g, None), query_spec=spec_er,
        true_needs_recursion=False, cat_threshold=1.5, seed=seed + 4,
    ))

    # 5. Source Train: ER-14 Continuous Damped PPR Fixed-Point (gamma=0.60, noisy!)
    rng5 = np.random.default_rng(seed + 5)
    ig5, iy5, og5, oy5 = [], [], [], []
    for _ in range(360):
        n, e = er14_topo(rng5)
        g = GraphInstance(n, e, rng5.choice((-1, 0, 1), size=n), seed=int(rng5.integers(0, n)), node_feats=rng5.uniform(0.2, 2.0, (n, 1)))
        ig5.append(g)
        iy5.append(oracle_ppr_fixedpoint(g, 0.60, "feat_sum", scale=2.0, bias=0.0))
    for _ in range(120):
        n = 22
        e = _gen_er_edges(n, 0.18, rng5)
        g = GraphInstance(n, e, rng5.choice((-1, 0, 1), size=n), seed=int(rng5.integers(0, n)), node_feats=rng5.uniform(0.2, 2.0, (n, 1)))
        og5.append(g)
        oy5.append(oracle_ppr_fixedpoint(g, 0.60, "feat_sum", scale=2.0, bias=0.0))
    src_train.append(_make_split_task(
        "src_er_14_ppr_fp", "source_train", "ER-14 Damped PPR Fixed-Point (gamma=0.60, noisy)",
        ig5, iy5, og5, oy5, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_ppr_fixedpoint(g, 0.60, "feat_sum", scale=2.0, bias=0.0),
        query_spec=spec_er_feat, true_needs_recursion=True, cat_threshold=0.25, noise_std=0.02, seed=seed + 5,
    ))

    # 6. Source Train: ER-12 2-Step Continuous Diffusion (Bounded Continuous)
    rng6 = np.random.default_rng(seed + 6)
    ig6, iy6, og6, oy6 = [], [], [], []
    for _ in range(360):
        n, e = er12_topo(rng6)
        g = GraphInstance(n, e, rng6.choice((-1, 0, 1), size=n), seed=int(rng6.integers(0, n)), node_feats=rng6.uniform(0.2, 2.0, (n, 1)))
        ig6.append(g)
        iy6.append(oracle_kstep_diffusion(g, k=2, normalized=True))
    for _ in range(120):
        n = 20
        e = _gen_er_edges(n, 0.20, rng6)
        g = GraphInstance(n, e, rng6.choice((-1, 0, 1), size=n), seed=int(rng6.integers(0, n)), node_feats=rng6.uniform(0.2, 2.0, (n, 1)))
        og6.append(g)
        oy6.append(oracle_kstep_diffusion(g, k=2, normalized=True))
    src_train.append(_make_split_task(
        "src_er_12_2step_diff", "source_train", "ER-12 Exact 2-Step Continuous Diffusion",
        ig6, iy6, og6, oy6, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_kstep_diffusion(g, k=2, normalized=True),
        query_spec=spec_er_feat, true_needs_recursion=False, cat_threshold=0.25, seed=seed + 6,
    ))

    # --- Source Dev (3 held-out small tasks for Layer Cake meta-validation!) ---
    # 7. Dev: ER-12 Component Empty Boundary
    ig, iy, og, oy = _sample_component_split_graphs(er12_topo, lambda g: oracle_boundary_state(g, 0, None), n_id=360, n_ood=120, seed=seed + 11)
    src_dev.append(_make_split_task(
        "dev_er_12_comp_boundary", "source_dev", "ER-12 Component Empty Boundary (Dev)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_boundary_state(g, 0, None), query_spec=spec_er,
        true_needs_recursion=True, cat_threshold=2.0, seed=seed + 11,
    ))

    # 8. Dev: 5x5 Unmasked 2-Hop Reachability
    ig, iy, og, oy = _sample_component_split_graphs(grid5_topo, lambda g: oracle_comp_size(g, 2, False), n_id=360, n_ood=120, seed=seed + 12)
    src_dev.append(_make_split_task(
        "dev_grid_5x5_unmasked_2hop", "source_dev", "5x5 Unmasked 2-Hop Reachability (Dev)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_comp_size(g, 2, False), query_spec=spec_g5_free,
        true_needs_recursion=False, cat_threshold=2.0, seed=seed + 12,
    ))

    # 9. Dev: ER-14 Damped PPR Return-at-Seed (gamma=0.50)
    rng9 = np.random.default_rng(seed + 13)
    ig9, iy9, og9, oy9 = [], [], [], []
    for _ in range(360):
        n, e = er14_topo(rng9)
        g = GraphInstance(n, e, rng9.choice((-1, 0, 1), size=n), seed=int(rng9.integers(0, n)), node_feats=rng9.uniform(0.2, 2.0, (n, 1)))
        ig9.append(g)
        iy9.append(oracle_ppr_fixedpoint(g, 0.50, "at_seed", scale=1.0, bias=0.0))
    for _ in range(120):
        n = 22
        e = _gen_er_edges(n, 0.18, rng9)
        g = GraphInstance(n, e, rng9.choice((-1, 0, 1), size=n), seed=int(rng9.integers(0, n)), node_feats=rng9.uniform(0.2, 2.0, (n, 1)))
        og9.append(g)
        oy9.append(oracle_ppr_fixedpoint(g, 0.50, "at_seed", scale=1.0, bias=0.0))
    src_dev.append(_make_split_task(
        "dev_er_14_ppr_at_seed", "source_dev", "ER-14 Damped PPR Return-at-Seed (Dev)",
        ig9, iy9, og9, oy9, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_ppr_fixedpoint(g, 0.50, "at_seed", scale=1.0, bias=0.0),
        query_spec=spec_er_feat, true_needs_recursion=True, cat_threshold=0.15, noise_std=0.01, seed=seed + 13,
    ))

    return src_train, src_dev


def build_transfer_suite(seed: int = 4040) -> List[GraphTask]:
    """Build 14 held-out unfamiliar transfer tasks across sizes, topologies, counterexamples,
    continuous noisy fixed points, multi-regime contexts, null noise, and genuine hard walls."""
    tasks: List[GraphTask] = []

    grid7_e = _gen_grid_edges(7, 7)
    grid9_e = _gen_grid_edges(9, 9)
    hex6_e = _gen_grid_edges(6, 6, hex6=True)

    spec_g7 = QueryDomainSpec(mode="grid_free_seed", grid_shape=(7, 7), observed_states=(-1, 0, 1))
    spec_g9 = QueryDomainSpec(mode="grid_free_seed", grid_shape=(9, 9), observed_states=(-1, 0, 1))
    spec_gen = QueryDomainSpec(mode="general_graph", n_nodes_range=(14, 28), observed_states=(-1, 0, 1))
    spec_gen_feat = QueryDomainSpec(mode="general_graph", n_nodes_range=(14, 26), observed_states=(-1, 0, 1), has_node_feats=True, d_cont=1)

    # T1: Transfer Size -> 7x7 Go Liberties (free seed, k<=3 -> k>=5 OOD!)
    ig, iy, og, oy = _sample_component_split_graphs(lambda _r: (49, grid7_e), lambda g: oracle_boundary_state(g, 0, None), n_id=320, n_ood=200, max_id_comp=3, min_ood_comp=5, seed=seed + 1)
    tasks.append(_make_split_task(
        "T1_go_7x7_free_lib", "transfer_size", "7x7 Go Liberties (Arbitrary Seeds, k<=3 -> k>=5)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_boundary_state(g, 0, None), query_spec=spec_g7,
        true_needs_recursion=True, cat_threshold=2.0, seed=seed + 1,
    ))

    # T2: Transfer Size -> 9x9 Go Liberties (free seed, k<=3 -> k>=6 OOD!)
    ig, iy, og, oy = _sample_component_split_graphs(lambda _r: (81, grid9_e), lambda g: oracle_boundary_state(g, 0, None), n_id=320, n_ood=200, max_id_comp=3, min_ood_comp=6, seed=seed + 2)
    tasks.append(_make_split_task(
        "T2_go_9x9_free_lib", "transfer_size", "9x9 Go Liberties (Arbitrary Seeds, k<=3 -> k>=6)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_boundary_state(g, 0, None), query_spec=spec_g9,
        true_needs_recursion=True, cat_threshold=2.0, seed=seed + 2,
    ))

    # T3: Transfer Topology -> Barabasi-Albert Scale-Free Percolation Cluster Size (N=30..40)
    ba_topo = lambda r: (int(r.integers(28, 41)), _gen_ba_edges(int(r.integers(28, 41)), 2, r))
    def _ba_topo_clean(r: np.random.Generator) -> Tuple[int, List[Tuple[int, int]]]:
        n = int(r.integers(28, 41))
        return n, _gen_ba_edges(n, 2, r)
    ig, iy, og, oy = _sample_component_split_graphs(_ba_topo_clean, lambda g: oracle_comp_size(g, None, True), n_id=320, n_ood=200, max_id_comp=3, min_ood_comp=5, seed=seed + 3)
    tasks.append(_make_split_task(
        "T3_ba_percolation_size", "transfer_topology", "Barabasi-Albert Scale-Free Cluster Size (N=28-40)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_comp_size(g, None, True), query_spec=spec_gen,
        true_needs_recursion=True, cat_threshold=2.0, seed=seed + 3,
    ))

    # T4: Transfer Topology -> Watts-Strogatz Small-World Contagion Boundary (N=26..36)
    def _ws_topo(r: np.random.Generator) -> Tuple[int, List[Tuple[int, int]]]:
        n = int(r.integers(26, 37))
        return n, _gen_ws_edges(n, 4, 0.25, r)
    ig, iy, og, oy = _sample_component_split_graphs(_ws_topo, lambda g: oracle_boundary_state(g, 0, None), n_id=320, n_ood=200, max_id_comp=3, min_ood_comp=5, seed=seed + 4)
    tasks.append(_make_split_task(
        "T4_ws_contagion_boundary", "transfer_topology", "Watts-Strogatz Small-World Susceptible Boundary (N=26-36)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_boundary_state(g, 0, None), query_spec=spec_gen,
        true_needs_recursion=True, cat_threshold=2.0, seed=seed + 4,
    ))

    # T5: Transfer Topology + Novel Composition -> Random Tree Weighted Subtree Attribute Sum!
    def _tree_topo(r: np.random.Generator) -> Tuple[int, List[Tuple[int, int]]]:
        n = int(r.integers(22, 35))
        return n, _gen_tree_edges(n, r)
    ig, iy, og, oy = _sample_component_split_graphs(_tree_topo, lambda g: oracle_weighted_comp(g, None), n_id=320, n_ood=200, max_id_comp=3, min_ood_comp=5, with_feats=True, seed=seed + 5)
    tasks.append(_make_split_task(
        "T5_tree_weighted_subtree", "transfer_topology", "Random Tree Continuous-Weighted Subtree Sum (Novel Comp.)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_weighted_comp(g, None), query_spec=spec_gen_feat,
        true_needs_recursion=True, cat_threshold=2.0, seed=seed + 5,
    ))

    # T6: Transfer Topology -> 6-Neighbor Triangular/Hexagonal Lattice Liberties (N=36, deg=6)
    ig, iy, og, oy = _sample_component_split_graphs(lambda _r: (36, hex6_e), lambda g: oracle_boundary_state(g, 0, None), n_id=320, n_ood=200, max_id_comp=3, min_ood_comp=5, seed=seed + 6)
    tasks.append(_make_split_task(
        "T6_hex_lattice_liberties", "transfer_topology", "6-Neighbor Hex/Triangular Lattice Liberties (deg=6)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_boundary_state(g, 0, None), query_spec=spec_gen,
        true_needs_recursion=True, cat_threshold=2.0, seed=seed + 6,
    ))

    # T7: Counterexample (Recursion WRONG!) -> BA Scale-Free Exact 2-Hop Influence
    ig, iy, og, oy = _sample_component_split_graphs(_ba_topo_clean, lambda g: oracle_comp_size(g, 2, True), n_id=320, n_ood=200, max_id_comp=3, min_ood_comp=5, seed=seed + 7)
    tasks.append(_make_split_task(
        "T7_ba_2hop_influence", "transfer_no_recursion", "BA Scale-Free Exact 2-Hop Influence (Recursion WRONG!)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_comp_size(g, 2, True), query_spec=spec_gen,
        true_needs_recursion=False, cat_threshold=2.0, seed=seed + 7,
    ))

    # T8: Counterexample (Recursion WRONG!) -> 7x7 Grid Local 1-Hop Enemy Contacts
    ig, iy, og, oy = _sample_component_split_graphs(lambda _r: (49, grid7_e), lambda g: oracle_1hop_diff_state(g, -1), n_id=320, n_ood=200, max_id_comp=3, min_ood_comp=5, seed=seed + 8)
    tasks.append(_make_split_task(
        "T8_grid7_1hop_enemy", "transfer_no_recursion", "7x7 Grid Local 1-Hop Enemy Contacts (Depth 1 Only)",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_1hop_diff_state(g, -1), query_spec=spec_g7,
        true_needs_recursion=False, cat_threshold=1.5, seed=seed + 8,
    ))

    # T9: Counterexample (Recursion DIVERGES / INADMISSIBLE!) -> ER-25 3-Step Additive Linear Walk
    rng9 = np.random.default_rng(seed + 9)
    ig9, iy9, og9, oy9 = [], [], [], []
    for _ in range(320):
        n = 20
        e = _gen_er_edges(n, 0.14, rng9)
        g = GraphInstance(n, e, rng9.choice((-1, 0, 1), size=n), seed=int(rng9.integers(0, n)), node_feats=rng9.uniform(0.1, 1.0, (n, 1)))
        ig9.append(g)
        iy9.append(oracle_kstep_diffusion(g, k=3, normalized=False))
    for _ in range(180):
        n = 30
        e = _gen_er_edges(n, 0.14, rng9)
        g = GraphInstance(n, e, rng9.choice((-1, 0, 1), size=n), seed=int(rng9.integers(0, n)), node_feats=rng9.uniform(0.1, 1.0, (n, 1)))
        og9.append(g)
        oy9.append(oracle_kstep_diffusion(g, k=3, normalized=False))
    tasks.append(_make_split_task(
        "T9_er25_3step_walk", "transfer_no_recursion", "ER 3-Step Additive Linear Walk (Recursion Diverges!)",
        ig9, iy9, og9, oy9, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_kstep_diffusion(g, k=3, normalized=False),
        query_spec=spec_gen_feat, true_needs_recursion=False, cat_threshold=5.0, seed=seed + 9,
    ))

    # T10: Continuous Noisy Fixed-Point with UNSEEN Damping gamma=0.72 on Watts-Strogatz N=35!
    rng10 = np.random.default_rng(seed + 10)
    ig10, iy10, og10, oy10 = [], [], [], []
    for _ in range(360):
        n = 24
        e = _gen_ws_edges(n, 4, 0.25, rng10)
        g = GraphInstance(n, e, rng10.choice((-1, 0, 1), size=n), seed=int(rng10.integers(0, n)), node_feats=rng10.uniform(0.2, 2.0, (n, 1)))
        ig10.append(g)
        iy10.append(oracle_ppr_fixedpoint(g, 0.72, "feat_sum", scale=2.5, bias=-0.8))
    for _ in range(200):
        n = 40
        e = _gen_ws_edges(n, 4, 0.25, rng10)
        g = GraphInstance(n, e, rng10.choice((-1, 0, 1), size=n), seed=int(rng10.integers(0, n)), node_feats=rng10.uniform(0.2, 2.0, (n, 1)))
        og10.append(g)
        oy10.append(oracle_ppr_fixedpoint(g, 0.72, "feat_sum", scale=2.5, bias=-0.8))
    spec_ppr_noisy = QueryDomainSpec(mode="general_graph", n_nodes_range=(18, 32), observed_states=(-1, 0, 1), has_node_feats=True, d_cont=1, noise_std=0.03)
    tasks.append(_make_split_task(
        "T10_ws35_noisy_ppr", "transfer_continuous", "Watts-Strogatz Noisy Damped PPR (Unseen gamma=0.72, N=24->40)",
        ig10, iy10, og10, oy10, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_ppr_fixedpoint(g, 0.72, "feat_sum", scale=2.5, bias=-0.8),
        query_spec=spec_ppr_noisy, true_needs_recursion=True, cat_threshold=0.25, noise_std=0.03, seed=seed + 10,
    ))

    # T11: Multi-Regime Context Split (c=0: 1-hop empty boundary, c=1: full closure empty boundary!)
    rng11 = np.random.default_rng(seed + 11)
    ig11, iy11, og11, oy11 = [], [], [], []
    def _er20(r: np.random.Generator) -> Tuple[int, List[Tuple[int, int]]]:
        return 20, _gen_er_edges(20, 0.16, r)
    for is_ood, target_n in ((False, 400), (True, 200)):
        out_g = og11 if is_ood else ig11
        out_y = oy11 if is_ood else iy11
        for idx_i in range(target_n):
            n = 30 if is_ood else 20
            e = _gen_er_edges(n, 0.14 if is_ood else 0.16, rng11)
            s = int(rng11.integers(0, n))
            p_s = float(rng11.uniform(0.35, 0.55) if is_ood else rng11.uniform(0.25, 0.45))
            u = rng11.random(n)
            st = np.where(u < p_s, 1, np.where(u < p_s + 0.35, 0, -1)).astype(np.int64)
            st[s] = 1
            ctx = idx_i % 2
            g = GraphInstance(n, e, st, seed=s, context=ctx)
            y_val = oracle_boundary_state(g, 0, 0) if ctx == 0 else oracle_boundary_state(g, 0, None)
            out_g.append(g)
            out_y.append(y_val)
    tasks.append(_make_split_task(
        "T11_regime_switch_ctx", "transfer_regime", "Two-Context Regime Switch (ctx=0 Local vs ctx=1 Recursive)",
        ig11, iy11, og11, oy11, observed_states=(-1, 0, 1),
        oracle_fn=lambda g: oracle_boundary_state(g, 0, 0) if g.context == 0 else oracle_boundary_state(g, 0, None),
        query_spec=spec_gen, true_needs_recursion=True, cat_threshold=2.0, seed=seed + 11,
    ))

    # T12: Honesty Control -> Pure Noise on ER-35 (False Discovery Check!)
    rng12 = np.random.default_rng(seed + 12)
    ig12 = [GraphInstance(35, _gen_er_edges(35, 0.12, rng12), rng12.choice((-1, 0, 1), size=35), seed=int(rng12.integers(0, 35))) for _ in range(320)]
    og12 = [GraphInstance(45, _gen_er_edges(45, 0.10, rng12), rng12.choice((-1, 0, 1), size=45), seed=int(rng12.integers(0, 45))) for _ in range(160)]
    tasks.append(_make_split_task(
        "T12_null_noise_er35", "transfer_null", "Pure Gaussian Noise Control on ER-35 (Must Accept 0 Edits!)",
        ig12, rng12.normal(0.0, 1.0, len(ig12)).tolist(),
        og12, rng12.normal(0.0, 1.0, len(og12)).tolist(),
        observed_states=(-1, 0, 1), oracle_fn=None, query_spec=None,
        true_needs_recursion=False, cat_threshold=2.5, noise_std=0.0, seed=seed + 12,
    ))

    # T13: Hard Adversarial Wall #1 -> Even-Hop Distance Parity (Z_2 oscillation on trees!)
    ig, iy, og, oy = _sample_component_split_graphs(_tree_topo, oracle_even_hop_parity, n_id=320, n_ood=200, max_id_comp=4, min_ood_comp=6, seed=seed + 13)
    tasks.append(_make_split_task(
        "T13_wall_even_hop_parity", "transfer_hard_wall", "Hard Wall #1: Even-Distance Parity Count in Tree Component",
        ig, iy, og, oy, observed_states=(-1, 0, 1),
        oracle_fn=oracle_even_hop_parity, query_spec=spec_gen,
        true_needs_recursion=True, cat_threshold=2.0, seed=seed + 13,
    ))

    # T14: Hard Adversarial Wall #2 -> Real Delaney ESOL Molecular Solubility (Pure Raw Molecular Graphs!)
    esol_path = Path("/home/agy/.gemini/antigravity-cli/scratch/san-cross-domain-pilot/data/wave2_domains/esol_delaney.csv")
    if esol_path.exists():
        import pandas as pd
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        df = pd.read_csv(esol_path)
        mol_insts: List[GraphInstance] = []
        mol_y: List[float] = []
        mol_n: List[int] = []
        for smi, yv in zip(df["smiles"].tolist(), df["measured log solubility in mols per litre"].to_numpy()):
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None or mol.GetNumAtoms() < 2:
                continue
            n_at = mol.GetNumAtoms()
            # Map common atomic numbers: C=6 -> 0, O=8 -> 1, N=7 -> 2, other -> -1
            anums = [int(mol.GetAtomWithIdx(i).GetAtomicNum()) for i in range(n_at)]
            st = np.array([0 if a == 6 else (1 if a == 8 else (2 if a == 7 else -1)) for a in anums], dtype=np.int64)
            nf = np.column_stack([
                np.array(anums, dtype=np.float64) / 10.0,
                np.array([float(mol.GetAtomWithIdx(i).GetIsAromatic()) for i in range(n_at)], dtype=np.float64),
            ])
            edges = [(int(b.GetBeginAtomIdx()), int(b.GetEndAtomIdx())) for b in mol.GetBonds()]
            mol_insts.append(GraphInstance(n_nodes=n_at, edges=edges, node_states=st, seed=-1, node_feats=nf))
            mol_y.append(float(yv))
            mol_n.append(n_at)
        q80 = float(np.quantile(mol_n, 0.80))
        id_m = [g for g, n in zip(mol_insts, mol_n) if n < q80]
        id_my = [y for y, n in zip(mol_y, mol_n) if n < q80]
        ood_m = [g for g, n in zip(mol_insts, mol_n) if n >= q80]
        ood_my = [y for y, n in zip(mol_y, mol_n) if n >= q80]
        tasks.append(_make_split_task(
            "T14_wall_esol_molecules", "transfer_hard_wall", "Hard Wall #2: Real Delaney ESOL Solubility (Raw Mol Graphs, Top 20% Size OOD)",
            id_m, id_my, ood_m, ood_my, observed_states=(-1, 0, 1, 2),
            oracle_fn=None, query_spec=None,
            true_needs_recursion=False, cat_threshold=2.0, seed=seed + 14,
            metadata={"n_molecules": len(mol_insts), "ood_min_atoms": int(q80)},
        ))

    return tasks
