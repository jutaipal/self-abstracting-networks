"""Rapid Falsification Pilot: Zero-Pre-Bundled Go 5A + Three Dark-Valley Families."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
import time
from typing import List, Tuple
import numpy as np

PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from granularity_abstraction.dark_valley_search import DarkValleyGraphWriter
from granularity_abstraction.ir import GraphBatch, GraphInstance
from graph_rule_learner.active_query import QueryDomainSpec
from graph_rule_learner.go_pilot import (
    exact_go_liberties,
    load_exact_go_5a,
    matrix_to_batch,
)
from graph_rule_learner.tasks import _adj_from_edges, _gen_er_edges, _gen_tree_edges, oracle_comp_stats


def _oracle_bridge_reach(g: GraphInstance, max_bridges: int | None = None) -> float:
    """Alternating 1 -- 2 -- 1 mediated reachability weighted by zero-mean node feature x_v."""
    adj = _adj_from_edges(g.n_nodes, g.edges)
    s = int(g.seed)
    sc = int(g.node_states[s])
    reached = {s}
    frontier = {s}
    steps = 0
    while frontier and (max_bridges is None or steps < max_bridges):
        steps += 1
        # Hop 1: through mediator state == 2
        mids = set()
        for u in frontier:
            for v in adj[u]:
                if int(g.node_states[v]) == 2:
                    mids.add(v)
        # Hop 2: into target state == sc
        nxt = set()
        for m in mids:
            for v in adj[m]:
                if int(g.node_states[v]) == sc and v not in reached:
                    nxt.add(v)
        reached |= nxt
        frontier = nxt
    assert g.node_feats is not None
    return float(sum(float(g.node_feats[v, 0]) for v in reached))


def _oracle_even_parity_weighted(g: GraphInstance) -> float:
    _, _, dist = oracle_comp_stats(g, max_hops=None, mask_same=True)
    assert g.node_feats is not None
    return float(sum(float(g.node_feats[v, 0]) for v, d in dist.items() if d % 2 == 0))


def _oracle_laplacian(g: GraphInstance, order: int = 2) -> float:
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


def _build_bridge_pilot(seed: int = 101):
    rng = np.random.default_rng(seed)
    id_g, id_y, ood_g, ood_y = [], [], [], []
    # Graphs with alternating 1-2-1 chains of depth 1..2 on ID, depth 3..5 on OOD!
    for is_ood, target_n in ((False, 360), (True, 180)):
        out_g, out_y = (ood_g, ood_y) if is_ood else (id_g, id_y)
        while len(out_g) < target_n:
            n = int(rng.integers(18, 25)) if is_ood else int(rng.integers(11, 17))
            edges = _gen_tree_edges(n, rng)
            # Add a couple extra edges
            for _ in range(3):
                u, v = sorted(rng.choice(n, 2, replace=False).tolist())
                if (u, v) not in edges:
                    edges.append((u, v))
            s = 0
            st = np.zeros(n, dtype=np.int64)
            # Build a guaranteed alternating 1-2-1-2... path of length 2*hops from seed
            adj = _adj_from_edges(n, edges)
            # Random background states in {0, 1, 2}
            st = rng.choice((0, 1, 2), size=n, p=(0.35, 0.30, 0.35)).astype(np.int64)
            st[s] = 1
            # Ensure varied bridge depths by seeding an explicit alternating path on half the graphs
            depth_target = int(rng.integers(3, 6)) if is_ood else int(rng.integers(0, 3))
            cur = s
            vis = {s}
            for _ in range(depth_target):
                nbs1 = [v for v in adj[cur] if v not in vis]
                if not nbs1:
                    break
                m = nbs1[int(rng.integers(0, len(nbs1)))]
                st[m] = 2; vis.add(m)
                nbs2 = [v for v in adj[m] if v not in vis]
                if not nbs2:
                    break
                t = nbs2[int(rng.integers(0, len(nbs2)))]
                st[t] = 1; vis.add(t)
                cur = t
            # Zero-mean features on state!=2, EXACT ZERO on mediators (state==2) -> PURE DARK INTERMEDIATE!
            nf = np.where(st != 2, rng.normal(0.0, 1.0, size=n), 0.0)[:, None]
            g = GraphInstance(n, edges, st, seed=s, node_feats=nf)
            # Verify bridge depth partition cleanly
            y_all = _oracle_bridge_reach(g, None)
            y_cap2 = _oracle_bridge_reach(g, 2)
            if (not is_ood and abs(y_all - y_cap2) < 1e-9) or (is_ood and abs(y_all - y_cap2) > 0.25):
                out_g.append(g)
                out_y.append(y_all)
    tr_b = GraphBatch.from_instances(id_g[:180], observed_states=(0, 1, 2), keep_instances=True)
    va_b = GraphBatch.from_instances(id_g[180:], observed_states=(0, 1, 2), keep_instances=True)
    ood_b = GraphBatch.from_instances(ood_g, observed_states=(0, 1, 2))
    return tr_b, np.array(id_y[:180]), va_b, np.array(id_y[180:]), ood_b, np.array(ood_y)


def _build_parity_pilot(seed: int = 202):
    rng = np.random.default_rng(seed)
    id_g, id_y, ood_g, ood_y = [], [], [], []
    for is_ood, target_n in ((False, 360), (True, 180)):
        out_g, out_y = (ood_g, ood_y) if is_ood else (id_g, id_y)
        while len(out_g) < target_n:
            n = 22 if is_ood else 15
            edges = _gen_tree_edges(n, rng)
            s = int(rng.integers(0, n))
            p_same = 0.72 if is_ood else 0.52
            st = np.where(rng.random(n) < p_same, 1, 0).astype(np.int64)
            st[s] = 1
            nf = rng.normal(0.0, 1.0, size=(n, 1))
            g = GraphInstance(n, edges, st, seed=s, node_feats=nf)
            _, _, dist = oracle_comp_stats(g, None, True)
            max_d = max(dist.values())
            if (not is_ood and max_d <= 4) or (is_ood and max_d >= 6):
                out_g.append(g)
                out_y.append(_oracle_even_parity_weighted(g))
    tr_b = GraphBatch.from_instances(id_g[:180], observed_states=(0, 1), keep_instances=True)
    va_b = GraphBatch.from_instances(id_g[180:], observed_states=(0, 1), keep_instances=True)
    ood_b = GraphBatch.from_instances(ood_g, observed_states=(0, 1))
    return tr_b, np.array(id_y[:180]), va_b, np.array(id_y[180:]), ood_b, np.array(ood_y)


def _build_laplacian_pilot(seed: int = 303):
    rng = np.random.default_rng(seed)
    id_g, id_y, ood_g, ood_y = [], [], [], []
    for is_ood, target_n in ((False, 360), (True, 180)):
        out_g, out_y = (ood_g, ood_y) if is_ood else (id_g, id_y)
        for _ in range(target_n):
            n = 26 if is_ood else 14
            edges = _gen_er_edges(n, 0.22, rng)
            s = int(rng.integers(0, n))
            st = rng.choice((0, 1), size=n).astype(np.int64)
            # Giant common-mode confounder c_g ~ N(0, 20^2) hides raw x and raw nbr_mean(x)!
            c_g = float(rng.normal(0.0, 20.0))
            nf = (c_g + rng.normal(0.0, 1.0, size=n))[:, None]
            g = GraphInstance(n, edges, st, seed=s, node_feats=nf)
            out_g.append(g)
            out_y.append(_oracle_laplacian(g, order=2))
    tr_b = GraphBatch.from_instances(id_g[:180], observed_states=(0, 1), keep_instances=True)
    va_b = GraphBatch.from_instances(id_g[180:], observed_states=(0, 1), keep_instances=True)
    ood_b = GraphBatch.from_instances(ood_g, observed_states=(0, 1))
    return tr_b, np.array(id_y[:180]), va_b, np.array(id_y[180:]), ood_b, np.array(ood_y)


def main() -> None:
    t0 = time.perf_counter()

    # 1. Zero-Pre-Bundled Go 5A
    print("=== PILOT 1: GO 5A LIBERTIES (ZERO PRE-BUNDLED EXPAND OR SHELL!) ===")
    task, _ = load_exact_go_5a()
    tr_g = matrix_to_batch(task.X_train[:800], keep=True)
    va_g = matrix_to_batch(task.X_val[:400], keep=True)
    ood_g = matrix_to_batch(task.X_test_ood)
    spec_go = QueryDomainSpec(mode="grid_free_seed", grid_shape=(5, 5), observed_states=(-1, 0, 1), valid_fn=lambda g: int(g.node_states[g.seed]) == 1 and exact_go_liberties(g) > 0)
    for arm, ld, ds in (("Greedy_1Step_Atomic", 1, False), ("SAN_DarkValley_L6", 6, True)):
        w = DarkValleyGraphWriter(arm_name=arm, lookahead_depth=ld, beam_width=28, eval_budget_per_round=14, max_rounds=4, use_dark_scout=ds, use_pioneer=ds, enable_pair_states=ds, seed=42)
        r = w.fit("go_5a_raw", tr_g, task.y_train[:800], va_g, task.y_val[:400], oracle_fn=exact_go_liberties, query_spec=spec_go, query_budget=1 if ds else 0, query_strategy="active", include_spurious_scale_rival=ds)
        rmse = float(np.sqrt(np.mean((r.model.predict(ood_g) - task.y_test_ood) ** 2)))
        print(f"  {arm:22s} | evals={r.n_candidates_evaluated:2d} | rec={int(r.used_recursion)} | OOD_RMSE={rmse:.5f} | expr={r.model.describe()}")
        if ds:
            for ln in r.trace: print("    ", ln)

    # 2. Mediated 1-2-1 Bridge (Zero-Mean Dark Intermediate!)
    print("\n=== PILOT 2: MEDIATED 1-2-1 BRIDGE (ZERO-MEAN DARK INTERMEDIATE!) ===")
    tr_b, ytr_b, va_b, yva_b, ood_b, yood_b = _build_bridge_pilot()
    spec_br = QueryDomainSpec(mode="general_graph", n_nodes_range=(12, 20), observed_states=(0, 1, 2), has_node_feats=True, d_cont=1)
    for arm, ld, ds in (("Greedy_1Step_Atomic", 1, False), ("SAN_DarkValley_L5", 5, True)):
        w = DarkValleyGraphWriter(arm_name=arm, lookahead_depth=ld, beam_width=36, eval_budget_per_round=14, max_rounds=4, use_dark_scout=ds, use_pioneer=ds, seed=42)
        r = w.fit("bridge_121", tr_b, ytr_b, va_b, yva_b, oracle_fn=lambda g: _oracle_bridge_reach(g, None), query_spec=spec_br, query_budget=1 if ds else 0, query_strategy="active")
        rmse = float(np.sqrt(np.mean((r.model.predict(ood_b) - yood_b) ** 2)))
        print(f"  {arm:22s} | evals={r.n_candidates_evaluated:2d} | rec={int(r.used_recursion)} | OOD_RMSE={rmse:.5f} | expr={r.model.describe()}")
        if ds:
            for ln in r.trace: print("    ", ln)

    # 3. Even-Hop Z_2 Parity (Zero-Mean Dark Odd Shells -> Cracking Wall 1!)
    print("\n=== PILOT 3: EVEN-HOP Z2 PARITY ON TREES (ZERO-MEAN DARK ODD SHELLS!) ===")
    tr_p, ytr_p, va_p, yva_p, ood_p, yood_p = _build_parity_pilot()
    spec_pa = QueryDomainSpec(mode="general_graph", n_nodes_range=(12, 22), observed_states=(0, 1), has_node_feats=True, d_cont=1)
    for arm, ld, ds in (("Greedy_1Step_Atomic", 1, False), ("SAN_DarkValley_Pair", 4, True)):
        w = DarkValleyGraphWriter(arm_name=arm, lookahead_depth=ld, beam_width=32, eval_budget_per_round=14, max_rounds=4, use_dark_scout=ds, use_pioneer=ds, enable_pair_states=ds, seed=42)
        r = w.fit("parity_z2", tr_p, ytr_p, va_p, yva_p, oracle_fn=_oracle_even_parity_weighted, query_spec=spec_pa, query_budget=1 if ds else 0, query_strategy="active")
        rmse = float(np.sqrt(np.mean((r.model.predict(ood_p) - yood_p) ** 2)))
        print(f"  {arm:22s} | evals={r.n_candidates_evaluated:2d} | rec={int(r.used_recursion)} | OOD_RMSE={rmse:.5f} | expr={r.model.describe()}")
        if ds:
            for ln in r.trace: print("    ", ln)

    # 4. Confounded Common-Mode Biharmonic Laplacian L^2 (Giant Nuisance Shift c_g ~ N(0, 20^2)!)
    print("\n=== PILOT 4: CONFOUNDED COMMON-MODE BIHARMONIC LAPLACIAN L^2 ===")
    tr_l, ytr_l, va_l, yva_l, ood_l, yood_l = _build_laplacian_pilot()
    for arm, ld, ds in (("Greedy_1Step_Atomic", 1, False), ("SAN_DarkValley_L4", 4, True)):
        w = DarkValleyGraphWriter(arm_name=arm, lookahead_depth=ld, beam_width=32, eval_budget_per_round=14, max_rounds=4, use_dark_scout=ds, use_pioneer=ds, seed=42)
        r = w.fit("laplacian_L2", tr_l, ytr_l, va_l, yva_l)
        rmse = float(np.sqrt(np.mean((r.model.predict(ood_l) - yood_l) ** 2)))
        print(f"  {arm:22s} | evals={r.n_candidates_evaluated:2d} | rec={int(r.used_recursion)} | OOD_RMSE={rmse:.5f} | expr={r.model.describe()}")
        if ds:
            for ln in r.trace: print("    ", ln)

    print(f"\nDone in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
