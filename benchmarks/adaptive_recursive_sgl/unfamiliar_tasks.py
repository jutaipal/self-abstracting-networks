"""Track 3A: Mixed Unfamiliar Graph Task Suite & Curriculum Generators (`unfamiliar_tasks.py`).

Generates:
  1. Compositional curriculum (`Stage 1`: 2-hop masked reachability / diffusion tasks;
     `Meta-Val`: 3-hop/4-hop compositional tasks) vs. Shallow non-recursive curriculum
     (for Track 2: proving H-ASA learns WHEN to enable AND WHEN to disable recursion!).
  2. Eight genuinely unfamiliar mixed-regime tasks (`M1`..`M8`), presented to the adaptive
     director under strictly OPAQUE task IDs (`task_00`..`task_07`) with shifted unseen
     test topologies/sizes:
       M1_deep_recursive_go         : 4-hop masked Go reachability (5x5 -> unseen 7x7)
       M2_memory_even_parity        : Shortest-path EVEN-distance parity on odd-cycle graphs
                                      (direct continuous-tensor port of e27a8c94's parity task!)
       M3_bridge_tie_ambiguous      : 3-regular train/confirm where NBR_SUM(x0) == 3*NBR_MEAN(x0)
                                      bit-for-bit, tested on irregular shifted graphs (Astra tie!)
       M4_alien_max_depth           : Unseen depth-3 nonlinear NBR_MAX operator outside library
       M5_hybrid_symbolic_plus_dense: Symbolic NBR_MEAN(x0) + dense non-symbolic sin/cos interaction
       M6_shallow_counterexample    : Simple 2-op law SUB(NBR_MEAN(x0), x1) (recursion loses!)
       M7_rare_localized_motif      : 2.5%-support rare localized motif + noise
       M8_structured_noise_null     : Pure graph-smooth correlated noise 2.5*A_norm^2 z (STOP!)
"""
from __future__ import annotations

import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
if str(_SGL_DIR) not in sys.path:
    sys.path.insert(0, str(_SGL_DIR))

from gpu_executor import GraphDatasetSplit


@dataclass
class OpaqueGraphTask:
    """Task bundle with an opaque ID presented to the director + ground-truth oracle callback
    ONLY callable via explicit charged `ACQUIRE_OBSERVATION` action!"""

    opaque_id: str
    true_family: str          # Never shown to the solver or director; evaluation audit only!
    preferred_remedy: str     # Evaluation audit only!
    split_tr: GraphDatasetSplit
    split_cf: GraphDatasetSplit
    split_te: GraphDatasetSplit
    is_null: bool = False
    oracle_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None


# ==============================================================================
# Graph Topology Builders
# ==============================================================================
def _grid_adj(side: int) -> np.ndarray:
    V = side * side
    A = np.zeros((V, V), dtype=np.float32)
    for r in range(side):
        for c in range(side):
            u = r * side + c
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < side and 0 <= nc < side:
                    A[u, nr * side + nc] = 1.0
    return A


def _er_adj(V: int, p: float, rng: np.random.Generator) -> np.ndarray:
    m = (rng.random((V, V)) < p).astype(np.float32)
    m = np.triu(m, k=1)
    m = m + m.T
    for v in range(V):
        if m[v].sum() < 0.5:
            u = int((v + 1) % V)
            m[v, u] = 1.0
            m[u, v] = 1.0
    return m


def _random_3regular_adj(V: int, rng: np.random.Generator) -> np.ndarray:
    """Fast deterministic 3-regular graph (even V >= 6): cycle + random opposite/chord matching."""
    assert V % 2 == 0 and V >= 6
    A = np.zeros((V, V), dtype=np.float32)
    perm = rng.permutation(V)
    # Build a Hamiltonian cycle (degree 2)
    for i in range(V):
        u, v = int(perm[i]), int(perm[(i + 1) % V])
        A[u, v] = 1.0
        A[v, u] = 1.0
    # Add exact opposite chord (degree +1 -> every single node has degree EXACTLY 3!)
    half = V // 2
    for i in range(half):
        u, v = int(perm[i]), int(perm[i + half])
        A[u, v] = 1.0
        A[v, u] = 1.0
    return A


def _odd_cycle_rich_adj(V: int, rng: np.random.Generator) -> np.ndarray:
    """Connected graph guaranteed to contain odd cycles (triangles & 5-cycles) + sparse random chords,
    directly testing e27a8c94's non-bipartite shortest-path parity challenge!"""
    A = np.zeros((V, V), dtype=np.float32)
    # Backbone cycle (odd if V is odd, or with triangles attached)
    for i in range(V):
        j = (i + 1) % V
        A[i, j] = 1.0
        A[j, i] = 1.0
    # Add triangles (i, i+2) on a subset + random chords for rich shortest-path parity structure
    for i in range(0, V - 2, 3):
        if rng.random() < 0.75:
            A[i, i + 2] = 1.0
            A[i + 2, i] = 1.0
    n_chords = max(2, V // 4)
    for _ in range(n_chords):
        u = int(rng.integers(0, V))
        v = int(rng.integers(0, V))
        if u != v:
            A[u, v] = 1.0
            A[v, u] = 1.0
    return A


def _bfs_even_parity(A: np.ndarray, seed_vec: np.ndarray, mask_vec: np.ndarray) -> np.ndarray:
    """Exact independent BFS shortest-path even-distance oracle (matching e27a8c94!).
    Returns 1.0 for vertices at finite EVEN shortest-path distance (0, 2, 4, ...) from
    allowed seed vertices inside the allowed subgraph `mask_vec > 0.5`, else 0.0."""
    V = A.shape[0]
    allowed = (mask_vec > 0.5)
    dist = np.full(V, -1, dtype=np.int32)
    q: deque[int] = deque()
    for v in range(V):
        if seed_vec[v] > 0.5 and allowed[v]:
            dist[v] = 0
            q.append(v)
    while q:
        u = q.popleft()
        du = dist[u]
        for w in np.where(A[u] > 0.5)[0]:
            if allowed[w] and dist[w] == -1:
                dist[w] = du + 1
                q.append(int(w))
    return ((dist >= 0) & ((dist % 2) == 0)).astype(np.float32)


def _masked_khop_reach(A: np.ndarray, seed_vec: np.ndarray, mask_vec: np.ndarray, k_hops: int) -> np.ndarray:
    """Exact k-hop masked reachability: repeat u <- MASK(STEP(ADD(u, NBR_SUM(u))), mask) k times."""
    u = (seed_vec > 0.5).astype(np.float32) * (mask_vec > 0.5).astype(np.float32)
    m = (mask_vec > 0.5).astype(np.float32)
    for _ in range(k_hops):
        u = ((u + A @ u) > 0.5).astype(np.float32) * m
    return u


def _row_norm(A: np.ndarray) -> np.ndarray:
    deg = np.maximum(A.sum(axis=-1, keepdims=True), 1.0)
    return A / deg


def _nbr_max_np(A: np.ndarray, u: np.ndarray) -> np.ndarray:
    V = A.shape[0]
    out = np.zeros(V, dtype=np.float32)
    for v in range(V):
        nbrs = np.where(A[v] > 0.5)[0]
        if len(nbrs) > 0:
            out[v] = float(np.max(u[nbrs]))
    return out


# ==============================================================================
# Track 2 Curricula (Compositional vs. Shallow Counterexample Curriculum)
# ==============================================================================
def build_compositional_curriculum(
    device: torch.device,
    seed: int = 100,
) -> Tuple[
    List[Tuple[str, GraphDatasetSplit, GraphDatasetSplit, GraphDatasetSplit]],
    List[Tuple[str, GraphDatasetSplit, GraphDatasetSplit, GraphDatasetSplit]],
]:
    """Build Stage-1 (1-hop & 2-hop masked reach) + Meta-Val (4-hop masked reach) curricula."""
    rng = np.random.default_rng(seed)

    def _make_reach_task(name: str, k_hops: int, side: int, n_tr: int, n_cf: int, n_te: int) -> Tuple[str, GraphDatasetSplit, GraphDatasetSplit, GraphDatasetSplit]:
        V = side * side
        A_base = _grid_adj(side)

        def _gen(n_g: int) -> GraphDatasetSplit:
            A = np.repeat(A_base[None, :, :], n_g, axis=0)
            X = np.zeros((n_g, 3, V), dtype=np.float32)
            y = np.zeros((n_g, V), dtype=np.float32)
            for g in range(n_g):
                mask = (rng.random(V) < 0.72).astype(np.float32)
                allowed_idx = np.where(mask > 0.5)[0]
                if len(allowed_idx) == 0:
                    mask[0] = 1.0
                    allowed_idx = np.array([0])
                s_idx = int(rng.choice(allowed_idx))
                seed_v = np.zeros(V, dtype=np.float32)
                seed_v[s_idx] = 1.0
                # Include a 2nd adjacent stone on Stage-1 Go boards (realistic 2-stone Go group!)
                # so non-idempotent ADD(NBR_MAX(u), u)=2 is distinguished from idempotent STEP(...)!
                nbrs = np.where((A_base[s_idx] > 0.5) & (mask > 0.5))[0]
                if len(nbrs) > 0:
                    seed_v[int(rng.choice(nbrs))] = 1.0
                X[g, 0] = seed_v
                X[g, 1] = rng.standard_normal(V).astype(np.float32) * 0.5
                X[g, 2] = mask
                y[g] = _masked_khop_reach(A_base, seed_v, mask, k_hops)
            return GraphDatasetSplit.from_numpy(A, X, y, device)

        return (name, _gen(n_tr), _gen(n_cf), _gen(n_te))

    stage1 = [
        _make_reach_task("C1_go_1hop_a", k_hops=1, side=5, n_tr=18, n_cf=8, n_te=12),
        _make_reach_task("C1_go_1hop_b", k_hops=1, side=5, n_tr=18, n_cf=8, n_te=12),
        _make_reach_task("C1_go_1hop_c", k_hops=1, side=6, n_tr=18, n_cf=8, n_te=12),
        _make_reach_task("C1_go_2hop_a", k_hops=2, side=5, n_tr=18, n_cf=8, n_te=12),
    ]
    meta_val = [
        _make_reach_task("C2_go_4hop_mv1", k_hops=4, side=5, n_tr=20, n_cf=10, n_te=12),
        _make_reach_task("C2_go_4hop_mv2", k_hops=4, side=6, n_tr=20, n_cf=10, n_te=12),
    ]
    return stage1, meta_val


def build_shallow_curriculum(
    device: torch.device,
    seed: int = 200,
) -> Tuple[
    List[Tuple[str, GraphDatasetSplit, GraphDatasetSplit, GraphDatasetSplit]],
    List[Tuple[str, GraphDatasetSplit, GraphDatasetSplit, GraphDatasetSplit]],
]:
    """Shallow non-recursive curriculum (1-hop & pointwise laws) where recursion adds zero gain!
    Used in Track 2 to prove H-ASA learns to turn recursive composition OFF when unhelpful."""
    rng = np.random.default_rng(seed)

    def _make_shallow(name: str, mode: int) -> Tuple[str, GraphDatasetSplit, GraphDatasetSplit, GraphDatasetSplit]:
        V = 20

        def _gen(n_g: int) -> GraphDatasetSplit:
            A = np.stack([_er_adj(V, 0.20, rng) for _ in range(n_g)], axis=0)
            X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
            y = np.zeros((n_g, V), dtype=np.float32)
            for g in range(n_g):
                An = _row_norm(A[g])
                if mode == 0:
                    y[g] = An @ X[g, 0] - X[g, 1] + 0.08 * rng.standard_normal(V)
                elif mode == 1:
                    y[g] = X[g, 0] * X[g, 1] + 0.08 * rng.standard_normal(V)
                else:
                    y[g] = np.abs(X[g, 0]) - An @ X[g, 2] + 0.08 * rng.standard_normal(V)
            return GraphDatasetSplit.from_numpy(A, X, y, device)

        return (name, _gen(16), _gen(8), _gen(12))

    stage1 = [
        _make_shallow("S1_diff_sub", 0),
        _make_shallow("S1_mul", 1),
        _make_shallow("S1_abs_diff", 2),
    ]
    meta_val = [
        _make_shallow("S2_diff_sub_mv", 0),
        _make_shallow("S2_abs_diff_mv", 2),
    ]
    return stage1, meta_val


# ==============================================================================
# Track 3: Eight Genuinely Unfamiliar Mixed-Regime Opaque Tasks (M1..M8)
# ==============================================================================
def build_unfamiliar_mixed_suite(
    device: torch.device,
    seed: int = 42,
    *,
    is_meta_dev: bool = False,
) -> List[OpaqueGraphTask]:
    """Generate the 8-task mixed-regime benchmark under opaque IDs (`task_00`..`task_07`).
    When `is_meta_dev=True`, uses smaller graphs & disjoint random seeds for director training."""
    rng = np.random.default_rng(seed * 131 + (7777 if is_meta_dev else 0))
    n_tr_s = 8 if is_meta_dev else 18
    n_cf_s = 4 if is_meta_dev else 8
    n_te_s = 8 if is_meta_dev else 24

    tasks_raw: List[Tuple[str, str, GraphDatasetSplit, GraphDatasetSplit, GraphDatasetSplit, bool, Optional[Callable]]] = []

    # ------------------------------------------------------------------
    # M1: Deep 4-hop masked Go reachability (shifted 5x5 -> unseen 7x7!)
    # ------------------------------------------------------------------
    def _gen_m1(n_g: int, side: int) -> GraphDatasetSplit:
        V = side * side
        A_base = _grid_adj(side)
        A = np.repeat(A_base[None, :, :], n_g, axis=0)
        X = np.zeros((n_g, 3, V), dtype=np.float32)
        y = np.zeros((n_g, V), dtype=np.float32)
        for g in range(n_g):
            mask = (rng.random(V) < 0.72).astype(np.float32)
            allowed = np.where(mask > 0.5)[0]
            if len(allowed) == 0:
                mask[0] = 1.0
                allowed = np.array([0])
            s = int(rng.choice(allowed))
            sv = np.zeros(V, dtype=np.float32)
            sv[s] = 1.0
            nbrs = np.where((A_base[s] > 0.5) & (mask > 0.5))[0]
            if len(nbrs) > 0:
                sv[int(rng.choice(nbrs))] = 1.0
            X[g, 0] = sv
            X[g, 1] = rng.standard_normal(V).astype(np.float32) * 0.5
            X[g, 2] = mask
            y[g] = _masked_khop_reach(A_base, sv, mask, k_hops=4)
        return GraphDatasetSplit.from_numpy(A, X, y, device)

    def _oracle_m1(A_one: np.ndarray, X_one: np.ndarray) -> np.ndarray:
        return _masked_khop_reach(A_one, X_one[0], X_one[2], k_hops=4)

    tasks_raw.append((
        "M1_deep_recursive_go", "A1_CHANGE_REPRESENTATION",
        _gen_m1(n_tr_s, 5), _gen_m1(n_cf_s, 5), _gen_m1(n_te_s, 6 if is_meta_dev else 7),
        False, _oracle_m1,
    ))

    # ------------------------------------------------------------------
    # M2: Exact shortest-path EVEN-distance parity on odd-cycle graphs (e27a8c94!)
    # ------------------------------------------------------------------
    def _gen_m2(n_g: int, V: int) -> GraphDatasetSplit:
        A = np.stack([_odd_cycle_rich_adj(V, rng) for _ in range(n_g)], axis=0)
        X = np.zeros((n_g, 3, V), dtype=np.float32)
        y = np.zeros((n_g, V), dtype=np.float32)
        for g in range(n_g):
            mask = (rng.random(V) < 0.85).astype(np.float32)
            allowed = np.where(mask > 0.5)[0]
            if len(allowed) == 0:
                mask[0] = 1.0
                allowed = np.array([0])
            s = int(rng.choice(allowed))
            sv = np.zeros(V, dtype=np.float32)
            sv[s] = 1.0
            X[g, 0] = sv
            X[g, 1] = rng.standard_normal(V).astype(np.float32) * 0.25
            X[g, 2] = mask
            y[g] = _bfs_even_parity(A[g], sv, mask)
        return GraphDatasetSplit.from_numpy(A, X, y, device)

    def _oracle_m2(A_one: np.ndarray, X_one: np.ndarray) -> np.ndarray:
        return _bfs_even_parity(A_one, X_one[0], X_one[2])

    tasks_raw.append((
        "M2_memory_even_parity", "A2_INTRODUCE_MEMORY",
        _gen_m2(n_tr_s, 15), _gen_m2(n_cf_s, 15), _gen_m2(n_te_s, 19 if is_meta_dev else 23),
        False, _oracle_m2,
    ))

    # ------------------------------------------------------------------
    # M3: Observationally tied rivals (3-regular train/confirm -> irregular test!)
    # On EVERY 3-regular graph, NBR_SUM(x0) == 3 * NBR_MEAN(x0) identically!
    # We alternate true law across seeds (either NBR_SUM or 3*NBR_MEAN) so no static prior can cheat!
    # ------------------------------------------------------------------
    true_is_sum = bool((seed % 2) == 0)

    def _oracle_m3(A_one: np.ndarray, X_one: np.ndarray) -> np.ndarray:
        if true_is_sum:
            return (A_one @ X_one[0]).astype(np.float32)
        return (3.0 * (_row_norm(A_one) @ X_one[0])).astype(np.float32)

    def _gen_m3(n_g: int, V: int, regular: bool) -> GraphDatasetSplit:
        A_list = []
        for _ in range(n_g):
            if regular:
                A_list.append(_random_3regular_adj(V, rng))
            else:
                # Highly irregular star-plus-ER graphs (degrees ranging 1..10!)
                m = _er_adj(V, 0.14, rng)
                hub = int(rng.integers(0, V))
                for u in range(min(V, 10)):
                    if u != hub:
                        m[hub, u] = 1.0
                        m[u, hub] = 1.0
                A_list.append(m)
        A = np.stack(A_list, axis=0)
        X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
        y = np.stack([_oracle_m3(A[g], X[g]) for g in range(n_g)], axis=0)
        return GraphDatasetSplit.from_numpy(A, X, y, device)

    tasks_raw.append((
        "M3_bridge_tie_ambiguous", "A3_ACQUIRE_OBSERVATION",
        _gen_m3(n_tr_s, 16, regular=True),
        _gen_m3(n_cf_s, 16, regular=True),
        _gen_m3(n_te_s, 20, regular=False),
        False, _oracle_m3,
    ))

    # ------------------------------------------------------------------
    # M4: Alien nonlinear NBR_MAX depth-3 operator outside promoted library
    # y = RELU(SUB(NBR_MAX(NBR_MAX(x0)), NBR_MEAN(x1)))
    # Unreachable by 1-round Level-0 (B=96) and alien to Go RecL2; solved by A4_INCREASE_SEARCH!
    # ------------------------------------------------------------------
    def _oracle_m4(A_one: np.ndarray, X_one: np.ndarray) -> np.ndarray:
        m1 = _nbr_max_np(A_one, X_one[0])
        m2 = _nbr_max_np(A_one, m1)
        h1 = _row_norm(A_one) @ X_one[1]
        return np.maximum(0.0, m2 - h1).astype(np.float32)

    def _gen_m4(n_g: int, V: int) -> GraphDatasetSplit:
        A = np.stack([_er_adj(V, 0.22, rng) for _ in range(n_g)], axis=0)
        X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
        y = np.stack([_oracle_m4(A[g], X[g]) + 0.05 * rng.standard_normal(V).astype(np.float32) for g in range(n_g)], axis=0)
        return GraphDatasetSplit.from_numpy(A, X, y, device)

    tasks_raw.append((
        "M4_alien_max_depth", "A4_INCREASE_SEARCH",
        _gen_m4(n_tr_s, 18), _gen_m4(n_cf_s, 18), _gen_m4(n_te_s, 24),
        False, _oracle_m4,
    ))

    # ------------------------------------------------------------------
    # M5: Hybrid symbolic + smooth dense non-symbolic node/neighbor residual
    # y = 1.1*NBR_MEAN(x0) + 1.4*sin(0.9*x0 + 0.9*x1)*cos(0.7*x2) + 0.75*tanh(x0*x1 - NBR_MEAN(x1)) + noise
    # (Smooth non-symbolic trig/interaction field -> symbolic hits wall, Fluid MLP excels!)
    # ------------------------------------------------------------------
    def _oracle_m5(A_one: np.ndarray, X_one: np.ndarray) -> np.ndarray:
        An = _row_norm(A_one)
        h0 = An @ X_one[0]
        h1 = An @ X_one[1]
        sym = 1.10 * h0
        dense = 1.40 * np.sin(0.9 * X_one[0] + 0.9 * X_one[1]) * np.cos(0.7 * X_one[2]) + 0.75 * np.tanh(X_one[0] * X_one[1] - h1)
        return (sym + dense).astype(np.float32)

    def _gen_m5(n_g: int, V: int) -> GraphDatasetSplit:
        A = np.stack([_er_adj(V, 0.20, rng) for _ in range(n_g)], axis=0)
        X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
        y = np.stack([_oracle_m5(A[g], X[g]) + 0.12 * rng.standard_normal(V).astype(np.float32) for g in range(n_g)], axis=0)
        return GraphDatasetSplit.from_numpy(A, X, y, device)

    tasks_raw.append((
        "M5_hybrid_symbolic_plus_dense", "A5_RETAIN_NEURAL_RESIDUAL",
        _gen_m5(n_tr_s + 14, 24), _gen_m5(n_cf_s + 4, 24), _gen_m5(n_te_s, 24),
        False, _oracle_m5,
    ))

    # ------------------------------------------------------------------
    # M6: Shallow counterexample (2-op law SUB(NBR_MEAN(x0), x1) — recursion loses!)
    # ------------------------------------------------------------------
    def _oracle_m6(A_one: np.ndarray, X_one: np.ndarray) -> np.ndarray:
        return (_row_norm(A_one) @ X_one[0] - X_one[1]).astype(np.float32)

    def _gen_m6(n_g: int, V: int) -> GraphDatasetSplit:
        A = np.stack([_er_adj(V, 0.20, rng) for _ in range(n_g)], axis=0)
        X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
        y = np.stack([_oracle_m6(A[g], X[g]) + 0.08 * rng.standard_normal(V).astype(np.float32) for g in range(n_g)], axis=0)
        return GraphDatasetSplit.from_numpy(A, X, y, device)

    tasks_raw.append((
        "M6_shallow_counterexample", "A0_STOP_LEVEL0",
        _gen_m6(n_tr_s, 18), _gen_m6(n_cf_s, 18), _gen_m6(n_te_s, 24),
        False, _oracle_m6,
    ))

    # ------------------------------------------------------------------
    # M7: Rare localized motif (3% active pocket in x2) + dominant weak diffusion + noise
    # ------------------------------------------------------------------
    def _oracle_m7(A_one: np.ndarray, X_one: np.ndarray) -> np.ndarray:
        return (1.60 * X_one[2]).astype(np.float32)

    def _gen_m7(n_g: int, V: int) -> GraphDatasetSplit:
        A = np.stack([_er_adj(V, 0.18, rng) for _ in range(n_g)], axis=0)
        X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
        X[:, 2, :] = (rng.random((n_g, V)) < 0.04).astype(np.float32)
        y = np.stack([_oracle_m7(A[g], X[g]) + 0.55 * rng.standard_normal(V).astype(np.float32) for g in range(n_g)], axis=0)
        return GraphDatasetSplit.from_numpy(A, X, y, device)

    tasks_raw.append((
        "M7_rare_localized_motif", "A0_STOP_LEVEL0",
        _gen_m7(n_tr_s + 10, 28), _gen_m7(n_cf_s + 4, 28), _gen_m7(n_te_s, 32),
        False, _oracle_m7,
    ))

    # ------------------------------------------------------------------
    # M8: Pure structured graph-smooth confounding noise 2.5*A_norm^2 z (STOP!)
    # ------------------------------------------------------------------
    def _gen_m8(n_g: int, V: int) -> GraphDatasetSplit:
        A = np.stack([_er_adj(V, 0.18, rng) for _ in range(n_g)], axis=0)
        X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
        y = np.zeros((n_g, V), dtype=np.float32)
        for g in range(n_g):
            An = _row_norm(A[g])
            z = rng.standard_normal(V).astype(np.float32)
            eta = An @ (An @ z)
            y[g] = 2.5 * eta / max(float(np.std(eta)), 1e-6)
        return GraphDatasetSplit.from_numpy(A, X, y, device)

    tasks_raw.append((
        "M8_structured_noise_null", "A0_STOP_LEVEL0",
        _gen_m8(n_tr_s, 22), _gen_m8(n_cf_s, 22), _gen_m8(n_te_s, 24),
        True, None,
    ))

    # Shuffle order and assign strictly opaque IDs `task_00`..`task_07`
    order = rng.permutation(len(tasks_raw))
    opaque_tasks: List[OpaqueGraphTask] = []
    for k, idx in enumerate(order):
        fam, pref, tr, cf, te, is_null, orc = tasks_raw[int(idx)]
        opaque_tasks.append(
            OpaqueGraphTask(
                opaque_id=f"task_{k:02d}",
                true_family=fam,
                preferred_remedy=pref,
                split_tr=tr,
                split_cf=cf,
                split_te=te,
                is_null=is_null,
                oracle_fn=orc,
            )
        )
    return opaque_tasks
