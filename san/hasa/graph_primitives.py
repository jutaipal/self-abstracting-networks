"""Universal Graph-Walk & Connected-Component Primitives (`san.hasa.graph_primitives`).

Provides strictly domain-agnostic, zero-torch topological walk primitives over any
undirected graph `G = (node_states, adjacency)`:
  - Connected-component BFS flood-fill (`comp_size`, `comp_perimeter`, `comp_boundary_by_state`,
    `comp_cycles`) — resolves the unbounded-chain wall (e.g., 4+ stone Go snakes where both
    flat SAN and 2D CNNs fail, or conjugated chains / connected clusters in networks).
  - Whole-graph structural invariants (`n_nodes`, `n_edges`, `cyclomatic_rings`, `avg_degree`,
    `max_degree`, `n_leaves`, `n_branch_nodes`, `diameter`, `mean_shortest_path`,
    `max_homog_comp`, `hetero_edge_count`) — applicable directly to molecular graphs,
    electrical circuits, food webs, or social/neural connectomes.

Thin, generic adapters convert 2D grids (`grid_to_graph`) and SMILES molecules
(`smiles_to_graph`, lazily importing RDKit only when called) into `(node_states, adj)`.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


def _bfs_component(
    node_states: Sequence[int],
    adj: Sequence[Sequence[int]],
    seed_node: int,
) -> Tuple[set, set, int]:
    """Flood-fill the same-state connected component containing `seed_node`.

    Returns `(comp_nodes, exterior_boundary_nodes, internal_edge_count)`.
    """
    n = len(node_states)
    if seed_node < 0 or seed_node >= n:
        return set(), set(), 0
    target_state = int(node_states[seed_node])
    comp = {int(seed_node)}
    boundary = set()
    q = deque([int(seed_node)])
    internal_twice = 0
    while q:
        u = q.popleft()
        for v in adj[u]:
            if int(node_states[v]) == target_state:
                internal_twice += 1
                if v not in comp:
                    comp.add(v)
                    q.append(v)
            else:
                boundary.add(v)
    return comp, boundary, internal_twice // 2


def extract_seed_walk_features(
    node_states: Sequence[int],
    adj: Sequence[Sequence[int]],
    seed_node: int,
    *,
    boundary_states: Sequence[int] = (0, -1),
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Extract universal connected-component walk primitives starting at `seed_node`."""
    comp, boundary, int_edges = _bfs_component(node_states, adj, seed_node)
    comp_size = float(len(comp))
    comp_perim = float(len(boundary))
    comp_cycles = float(max(0, int_edges - len(comp) + (1 if comp else 0)))

    # 1-hop & 2-hop neighborhood counts around seed (for comparison with unbounded component walk!)
    deg_seed = float(len(adj[seed_node])) if 0 <= seed_node < len(adj) else 0.0
    n_same_1hop = float(sum(1 for v in adj[seed_node] if int(node_states[v]) == int(node_states[seed_node]))) if 0 <= seed_node < len(adj) else 0.0

    vals = [comp_size, comp_perim, comp_cycles, deg_seed, n_same_1hop]
    names = ["walk_comp_size", "walk_comp_perim", "walk_comp_cycles", "walk_seed_deg", "walk_seed_same_1hop"]
    units = ["nodes", "nodes", "cycles", "nodes", "nodes"]

    for st in boundary_states:
        cnt = float(sum(1 for v in boundary if int(node_states[v]) == int(st)))
        vals.append(cnt)
        names.append(f"walk_boundary_state_{st}")
        units.append("nodes")
    return np.asarray(vals, dtype=np.float64), names, units


def extract_whole_graph_features(
    node_states: Sequence[int],
    adj: Sequence[Sequence[int]],
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Extract universal domain-agnostic topological invariants over an entire undirected graph."""
    n = len(node_states)
    if n == 0:
        names = [
            "g_n_nodes", "g_n_edges", "g_rings", "g_avg_deg", "g_max_deg",
            "g_n_leaves", "g_n_branch", "g_diameter", "g_mean_path",
            "g_max_homog_comp", "g_hetero_edges", "g_n_unique_states",
        ]
        units = ["nodes", "edges", "cycles", "deg", "deg", "nodes", "nodes", "hops", "hops", "nodes", "edges", "states"]
        return np.zeros(len(names), dtype=np.float64), names, units

    degs = [len(adj[u]) for u in range(n)]
    n_edges = sum(degs) // 2
    avg_deg = float(sum(degs)) / float(n)
    max_deg = float(max(degs))
    n_leaves = float(sum(1 for d in degs if d == 1))
    n_branch = float(sum(1 for d in degs if d >= 3))

    # Connected components of the full graph (for cyclomatic ring count = E - V + C)
    vis = [False] * n
    n_cc = 0
    for u in range(n):
        if not vis[u]:
            n_cc += 1
            q = deque([u])
            vis[u] = True
            while q:
                cur = q.popleft()
                for v in adj[cur]:
                    if not vis[v]:
                        vis[v] = True
                        q.append(v)
    rings = float(max(0, n_edges - n + n_cc))

    # All-pairs BFS distances (exact for small/medium graphs n <= 200; sampled for huge graphs)
    sources = list(range(n)) if n <= 120 else np.linspace(0, n - 1, 60, dtype=int).tolist()
    diam = 0
    dist_sum = 0
    dist_cnt = 0
    for src in sources:
        dist = [-1] * n
        dist[src] = 0
        q = deque([src])
        while q:
            cur = q.popleft()
            dc = dist[cur]
            if dc > diam:
                diam = dc
            for v in adj[cur]:
                if dist[v] == -1:
                    dist[v] = dc + 1
                    dist_sum += dc + 1
                    dist_cnt += 1
                    q.append(v)
    mean_path = float(dist_sum) / float(max(dist_cnt, 1))

    # Largest homogeneous (same-node-state) connected component & heterogeneous boundary edges
    vis_h = [False] * n
    max_homog = 0
    for u in range(n):
        if not vis_h[u]:
            comp, _, _ = _bfs_component(node_states, adj, u)
            for c_node in comp:
                vis_h[c_node] = True
            if len(comp) > max_homog:
                max_homog = len(comp)
    hetero_twice = 0
    for u in range(n):
        su = int(node_states[u])
        for v in adj[u]:
            if int(node_states[v]) != su:
                hetero_twice += 1
    hetero_edges = float(hetero_twice // 2)
    n_uniq_states = float(len(set(int(s) for s in node_states)))

    names = [
        "g_n_nodes", "g_n_edges", "g_rings", "g_avg_deg", "g_max_deg",
        "g_n_leaves", "g_n_branch", "g_diameter", "g_mean_path",
        "g_max_homog_comp", "g_hetero_edges", "g_n_unique_states",
    ]
    units = ["nodes", "edges", "cycles", "deg", "deg", "nodes", "nodes", "hops", "hops", "nodes", "edges", "states"]
    vals = np.array([
        float(n), float(n_edges), rings, avg_deg, max_deg,
        n_leaves, n_branch, float(diam), mean_path,
        float(max_homog), hetero_edges, n_uniq_states,
    ], dtype=np.float64)
    return vals, names, units


def grid_to_graph(board_2d: np.ndarray) -> Tuple[List[int], List[List[int]]]:
    """Convert any 2D `(H, W)` integer grid into a 4-neighbor undirected graph."""
    B = np.asarray(board_2d, dtype=np.int64)
    H, W = B.shape
    node_states = [int(B[r, c]) for r in range(H) for c in range(W)]
    adj: List[List[int]] = [[] for _ in range(H * W)]
    for r in range(H):
        for c in range(W):
            u = r * W + c
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W:
                    adj[u].append(nr * W + nc)
    return node_states, adj


def smiles_to_graph(smiles: str) -> Optional[Tuple[List[int], List[List[int]]]]:
    """Convert a SMILES string into `(atomic_numbers, bond_adjacency)` (lazy RDKit import)."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    node_states = [int(mol.GetAtomWithIdx(i).GetAtomicNum()) for i in range(n)]
    adj: List[List[int]] = [[] for _ in range(n)]
    for bond in mol.GetBonds():
        u = int(bond.GetBeginAtomIdx())
        v = int(bond.GetEndAtomIdx())
        adj[u].append(v)
        adj[v].append(u)
    return node_states, adj


__all__ = [
    "extract_seed_walk_features",
    "extract_whole_graph_features",
    "grid_to_graph",
    "smiles_to_graph",
]
