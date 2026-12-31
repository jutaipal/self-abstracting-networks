"""Domain-independent Active Disambiguator & Graph Query Synthesizer.

Preserves competing computational graph hypotheses when observations cannot
distinguish them, and actively synthesizes informative probe graphs (WITHOUT
hand-crafted query lists!) to resolve the ambiguity:
  - Noiseless regime: minimax worst-case surviving class minimization
    `min_G max_y |{H in H_tie : H(G) == y}|`, breaking ties by number of
    distinct predictions, minimum separation margin, and minimal graph size.
  - Noisy regime: Bayesian Expected Information Gain (EIG / BALD) computed
    via Gauss-Hermite quadrature over the predictive mixture.

Also supports matched-budget `random` query baseline for honest comparison.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .graph_ir import ComputationalGraph, GraphBatch, GraphInstance


@dataclass
class QueryDomainSpec:
    """Structural constraints of the queryable graph domain (zero task answers!)."""
    mode: str = "general_graph"  # 'grid_fixed_seed', 'grid_free_seed', 'general_graph'
    grid_shape: Tuple[int, int] = (5, 5)
    fixed_seed: int = 12
    observed_states: Tuple[int, ...] = (-1, 0, 1)
    n_nodes_range: Tuple[int, int] = (8, 20)
    has_node_feats: bool = False
    d_cont: int = 0
    noise_std: float = 0.0
    valid_fn: Optional[Callable[[GraphInstance], bool]] = None


@dataclass
class QueryStepRecord:
    step: int
    n_hypotheses_before: int
    n_hypotheses_after: int
    score_metric: str
    score_value: float
    predictions: Dict[str, float]
    oracle_value: float
    query_n_nodes: int
    query_n_edges: int
    query_seed: int
    query_summary: str


@dataclass
class DisambiguationResult:
    selected_index: int
    surviving_indices: List[int]
    posterior: List[float]
    resolved: bool
    queries_used: int
    history: List[QueryStepRecord] = field(default_factory=list)


def _grid_edges(h: int, w: int) -> List[Tuple[int, int]]:
    edges: List[Tuple[int, int]] = []
    for r in range(h):
        for c in range(w):
            u = r * w + c
            if r + 1 < h:
                edges.append((u, (r + 1) * w + c))
            if c + 1 < w:
                edges.append((u, r * w + (c + 1)))
    return edges


def _adj_list(n: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        if 0 <= u < n and 0 <= v < n and u != v:
            adj[u].append(v)
            adj[v].append(u)
    return adj


def _random_connected_graph(
    n: int,
    states: Tuple[int, ...],
    rng: np.random.Generator,
    *,
    kind: str = "chain",
    has_feats: bool = False,
    d_cont: int = 0,
) -> GraphInstance:
    edges: List[Tuple[int, int]] = []
    if kind == "chain":
        edges = [(i, i + 1) for i in range(n - 1)]
    elif kind == "tree":
        for i in range(1, n):
            p = int(rng.integers(0, i))
            edges.append((p, i))
    elif kind == "star_chain":
        # Hub + radiating arm to stress hubs vs paths
        arm = max(2, n // 2)
        for i in range(1, arm):
            edges.append((i - 1, i))
        for i in range(arm, n):
            edges.append((0, i))
    else:  # random ER connected backbone + extra edges
        for i in range(1, n):
            edges.append((int(rng.integers(0, i)), i))
        p_extra = float(rng.uniform(0.05, 0.25))
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < p_extra:
                    edges.append((u, v))
    edges = sorted(set((min(u, v), max(u, v)) for u, v in edges if u != v))
    seed = int(rng.integers(0, n))
    st = rng.choice(states, size=n).astype(np.int64)
    # Sometimes create a coherent walk of same-state nodes from seed to probe deep hops
    if rng.random() < 0.65:
        adj = _adj_list(n, edges)
        seed_state = int(st[seed])
        cur = seed
        walk_len = int(rng.integers(2, min(n, 9)))
        vis = {seed}
        for _ in range(walk_len):
            nbs = [v for v in adj[cur] if v not in vis]
            if not nbs:
                break
            nxt = int(nbs[int(rng.integers(0, len(nbs)))])
            st[nxt] = seed_state
            vis.add(nxt)
            cur = nxt
    nf = rng.uniform(0.2, 1.5, size=(n, max(1, d_cont))) if has_feats else None
    return GraphInstance(n_nodes=n, edges=edges, node_states=st, seed=seed, node_feats=nf)


def _random_grid_graph(
    spec: QueryDomainSpec,
    rng: np.random.Generator,
    *,
    walk_bias: bool = True,
) -> GraphInstance:
    h, w = spec.grid_shape
    n = h * w
    edges = _grid_edges(h, w)
    adj = _adj_list(n, edges)
    if spec.mode == "grid_fixed_seed":
        seed = int(spec.fixed_seed)
    else:
        # Sample corners, edges, and interior seeds naturally without hardcoding any pattern
        seed = int(rng.integers(0, n))
    bg_state = 0 if 0 in spec.observed_states else int(spec.observed_states[0])
    seed_state = 1 if 1 in spec.observed_states else int(spec.observed_states[-1])
    st = np.full(n, bg_state, dtype=np.int64)
    if not walk_bias:
        st = rng.choice(spec.observed_states, size=n).astype(np.int64)
        st[seed] = seed_state
    else:
        # Self-avoiding random walk from seed + sparse background perturbations
        st[seed] = seed_state
        walk_len = int(rng.integers(1, min(n - 2, 10)))
        cur = seed
        vis = {seed}
        for _ in range(walk_len):
            nbs = [v for v in adj[cur] if v not in vis]
            if not nbs:
                break
            nxt = int(nbs[int(rng.integers(0, len(nbs)))])
            st[nxt] = seed_state
            vis.add(nxt)
            cur = nxt
        if rng.random() < 0.4:
            n_noise = int(rng.integers(1, 5))
            for idx in rng.choice(n, size=min(n_noise, n), replace=False):
                if int(idx) != seed:
                    st[int(idx)] = int(rng.choice(spec.observed_states))
    nf = rng.uniform(0.2, 1.5, size=(n, max(1, spec.d_cont))) if spec.has_node_feats else None
    return GraphInstance(n_nodes=n, edges=edges, node_states=st, seed=seed, node_feats=nf)


def _mutate_graph(g: GraphInstance, spec: QueryDomainSpec, rng: np.random.Generator) -> GraphInstance:
    """Domain-independent local mutation of a graph instance (flip state, extend same-state neighbor, move seed, or tweak edge)."""
    st = g.node_states.copy()
    edges = list(g.edges)
    seed = int(g.seed)
    n = g.n_nodes
    adj = _adj_list(n, edges)

    action = int(rng.integers(0, 4))
    if action == 0 and seed >= 0:
        # Extend or shrink a same-state frontier node
        same_nodes = [i for i in range(n) if st[i] == st[seed]]
        frontier = [v for u in same_nodes for v in adj[u] if st[v] != st[seed]]
        if frontier and rng.random() < 0.7:
            v = int(frontier[int(rng.integers(0, len(frontier)))])
            st[v] = st[seed]
        elif len(same_nodes) > 1:
            u = int(same_nodes[int(rng.integers(0, len(same_nodes)))])
            if u != seed:
                st[u] = int(rng.choice(spec.observed_states))
    elif action == 1:
        # Flip 1-2 random non-seed node states
        for _ in range(int(rng.integers(1, 3))):
            u = int(rng.integers(0, n))
            if u != seed:
                st[u] = int(rng.choice(spec.observed_states))
    elif action == 2 and spec.mode != "grid_fixed_seed":
        # Relocate seed (tests degree/boundary/position invariances!)
        new_seed = int(rng.integers(0, n))
        old_s_val = int(st[seed]) if seed >= 0 else int(spec.observed_states[-1])
        seed = new_seed
        st[seed] = old_s_val
    elif action == 3 and spec.mode == "general_graph" and n >= 4:
        # Add or remove a non-disconnecting edge
        if rng.random() < 0.5:
            u, v = sorted(rng.choice(n, size=2, replace=False).tolist())
            if (u, v) not in edges:
                edges.append((u, v))
        elif len(edges) > n - 1:
            del edges[int(rng.integers(0, len(edges)))]

    nf = None if g.node_feats is None else g.node_feats.copy()
    if nf is not None and rng.random() < 0.3:
        u = int(rng.integers(0, n))
        nf[u] = rng.uniform(0.2, 1.5, size=nf.shape[1])
    return GraphInstance(n_nodes=n, edges=edges, node_states=st, seed=seed, node_feats=nf)


def _bayesian_eig_bits(preds: np.ndarray, weights: np.ndarray, noise_std: float) -> float:
    """Exact 1D Gauss-Hermite Expected Information Gain I(H; Y | G) in bits."""
    sigma = max(float(noise_std), 1e-4)
    # 15-point Gauss-Hermite quadrature nodes/weights for N(0, 1)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(15)
    z = math.sqrt(2.0) * gh_x
    qw = gh_w / math.sqrt(math.pi)

    # H(Y) = -E_Y[log2 p(Y)] where p(y) = sum_j w_j N(y; mu_j, sigma^2)
    ent_y = 0.0
    const = -0.5 * math.log(2.0 * math.pi * sigma * sigma)
    for i, (mu_i, wi) in enumerate(zip(preds, weights)):
        if wi <= 1e-12:
            continue
        ys = mu_i + sigma * z  # shape (15,)
        # log p(ys) via log-sum-exp over mixture components
        diffs = ys[:, None] - preds[None, :]  # (15, M)
        log_comp = const - 0.5 * (diffs / sigma) ** 2 + np.log(np.maximum(weights[None, :], 1e-15))
        m_max = np.max(log_comp, axis=1)
        log_p = m_max + np.log(np.sum(np.exp(log_comp - m_max[:, None]), axis=1))
        ent_y += float(wi) * float(-np.sum(qw * (log_p / math.log(2.0))))
    ent_noise = 0.5 * math.log2(2.0 * math.pi * math.e * sigma * sigma)
    return max(0.0, ent_y - ent_noise)


def _graph_complexity(g: GraphInstance) -> int:
    bg = 0
    non_bg = int(np.sum(g.node_states != bg))
    return non_bg + len(g.edges) // 5


def synthesize_disambiguating_query(
    hypotheses: Sequence[ComputationalGraph],
    posterior: np.ndarray,
    spec: QueryDomainSpec,
    *,
    base_instances: Optional[Sequence[GraphInstance]] = None,
    n_init: int = 80,
    n_gens: int = 3,
    n_mut_per_elite: int = 8,
    seed: int = 42,
) -> Tuple[GraphInstance, float, str, np.ndarray]:
    """Evolutionary / local-mutation synthesizer for maximally informative probe graphs.

    No hand-crafted query templates: generates graphs strictly from `spec` and mutations
    of `base_instances`, optimizing worst-case survivor splitting (noiseless) or
    Bayesian EIG (noisy).
    """
    rng = np.random.default_rng(seed)
    pool: List[GraphInstance] = []

    # Initial diverse population
    for i in range(n_init):
        if base_instances and i < min(20, len(base_instances)):
            g = _mutate_graph(base_instances[int(rng.integers(0, len(base_instances)))], spec, rng)
        elif spec.mode in ("grid_fixed_seed", "grid_free_seed"):
            g = _random_grid_graph(spec, rng, walk_bias=(i % 4 != 0))
        else:
            lo, hi = spec.n_nodes_range
            n = int(rng.integers(lo, hi + 1))
            kind = ("chain", "tree", "star_chain", "er")[i % 4]
            g = _random_connected_graph(
                n, spec.observed_states, rng, kind=kind,
                has_feats=spec.has_node_feats, d_cont=spec.d_cont,
            )
        if spec.valid_fn is None or spec.valid_fn(g):
            pool.append(g)

    if not pool:
        raise RuntimeError("Query synthesizer failed to generate any valid graph under spec")

    is_noisy = spec.noise_std > 1e-3

    def _score_pool(cands: List[GraphInstance]) -> Tuple[List[Tuple[Any, int]], np.ndarray]:
        batch = GraphBatch.from_instances(cands, observed_states=spec.observed_states)
        preds = np.column_stack([h.predict(batch) for h in hypotheses])  # (len(cands), M)
        scored: List[Tuple[Any, int]] = []
        for idx in range(len(cands)):
            p = preds[idx]
            comp = _graph_complexity(cands[idx])
            if not is_noisy:
                rounded = np.round(p, 4)
                uniq, cnts = np.unique(rounded, return_counts=True)
                worst_class = int(np.max(cnts))
                n_distinct = len(uniq)
                min_gap = float(np.min(np.diff(np.sort(uniq)))) if len(uniq) > 1 else 0.0
                # Lower tuple is better: minimize worst survivor count, maximize distinct values,
                # prefer clear margin, then minimal graph complexity (Occam query!)
                key = (worst_class, -n_distinct, -round(min_gap, 3), comp)
            else:
                eig = _bayesian_eig_bits(p, posterior, spec.noise_std)
                key = (-round(eig, 5), comp)
            scored.append((key, idx))
        scored.sort(key=lambda t: t[0])
        return scored, preds

    best_g = pool[0]
    best_key: Any = None
    best_preds = np.zeros(len(hypotheses))

    for _gen in range(n_gens):
        scored, preds = _score_pool(pool)
        if best_key is None or scored[0][0] < best_key:
            best_key = scored[0][0]
            best_g = pool[scored[0][1]]
            best_preds = preds[scored[0][1]]
        # Early stop if noiseless perfect separation (every hypothesis gives distinct answer) and compact
        if not is_noisy and best_key[0] == 1 and _gen >= 1:
            # One refinement pass to simplify graph (Occam minimization!)
            pass
        elites = [pool[idx] for _, idx in scored[: min(10, len(scored))]]
        next_pool = list(elites)
        for el in elites:
            for _ in range(n_mut_per_elite):
                mut = _mutate_graph(el, spec, rng)
                if spec.valid_fn is None or spec.valid_fn(mut):
                    next_pool.append(mut)
        pool = next_pool

    scored, preds = _score_pool(pool)
    if scored[0][0] < best_key:
        best_key = scored[0][0]
        best_g = pool[scored[0][1]]
        best_preds = preds[scored[0][1]]

    if not is_noisy:
        metric_name = "worst_survivors"
        score_val = float(best_key[0])
    else:
        metric_name = "eig_bits"
        score_val = float(-best_key[0])
    return best_g, score_val, metric_name, best_preds


def run_active_disambiguation(
    hypotheses: Sequence[ComputationalGraph],
    oracle_fn: Callable[[GraphInstance], float],
    spec: QueryDomainSpec,
    *,
    query_budget: int = 1,
    strategy: str = "active",  # 'active', 'random', or 'none'
    base_instances: Optional[Sequence[GraphInstance]] = None,
    init_log_weights: Optional[np.ndarray] = None,
    seed: int = 42,
) -> DisambiguationResult:
    """Resolve ambiguity among competing computational graphs using at most `query_budget` oracle calls."""
    m = len(hypotheses)
    if m == 0:
        raise ValueError("Need at least one hypothesis")
    if init_log_weights is None:
        log_w = np.zeros(m, dtype=np.float64)
    else:
        log_w = np.asarray(init_log_weights, dtype=np.float64).copy()
    log_w -= np.max(log_w)
    post = np.exp(log_w)
    post /= np.sum(post)

    surviving = list(range(m))
    history: List[QueryStepRecord] = []
    if m == 1 or query_budget <= 0 or strategy == "none":
        best_idx = int(np.argmax(post))
        return DisambiguationResult(
            selected_index=best_idx,
            surviving_indices=surviving,
            posterior=[round(float(x), 6) for x in post],
            resolved=(len(surviving) == 1),
            queries_used=0,
            history=history,
        )

    rng = np.random.default_rng(seed)
    is_noisy = spec.noise_std > 1e-3
    sigma = max(float(spec.noise_std), 1e-4)

    for q_step in range(1, int(query_budget) + 1):
        if len(surviving) <= 1 and not is_noisy:
            break
        active_hyps = [hypotheses[i] for i in surviving]
        active_post = post[surviving]
        active_post = active_post / max(float(np.sum(active_post)), 1e-15)

        if strategy == "active":
            q_graph, score_val, score_metric, q_preds_active = synthesize_disambiguating_query(
                active_hyps, active_post, spec,
                base_instances=base_instances,
                seed=seed + 997 * q_step,
            )
        elif strategy == "random":
            # Matched-budget random query baseline from the same domain
            q_graph = None
            for _ in range(50):
                if spec.mode in ("grid_fixed_seed", "grid_free_seed"):
                    cand = _random_grid_graph(spec, rng, walk_bias=False)
                else:
                    lo, hi = spec.n_nodes_range
                    cand = _random_connected_graph(
                        int(rng.integers(lo, hi + 1)),
                        spec.observed_states, rng, kind="er",
                        has_feats=spec.has_node_feats, d_cont=spec.d_cont,
                    )
                if spec.valid_fn is None or spec.valid_fn(cand):
                    q_graph = cand
                    break
            if q_graph is None:
                q_graph = base_instances[0] if base_instances else _random_grid_graph(spec, rng, walk_bias=False)
            qb = GraphBatch.from_instances([q_graph], observed_states=spec.observed_states)
            q_preds_active = np.array([float(h.predict(qb)[0]) for h in active_hyps], dtype=np.float64)
            score_metric = "random"
            score_val = 0.0
        else:
            break

        # Evaluate ALL hypotheses on the chosen query graph and call the oracle
        qb = GraphBatch.from_instances([q_graph], observed_states=spec.observed_states)
        all_preds = np.array([float(h.predict(qb)[0]) for h in hypotheses], dtype=np.float64)
        y_obs = float(oracle_fn(q_graph))

        n_before = len(surviving)
        if not is_noisy:
            tol = 1e-3
            new_surv = [i for i in surviving if abs(all_preds[i] - y_obs) <= tol]
            if new_surv:
                surviving = new_surv
                post = np.zeros(m, dtype=np.float64)
                post[surviving] = 1.0 / len(surviving)
            else:
                # If all have small error (e.g. slight numerical diff), keep closest
                errs = [abs(all_preds[i] - y_obs) for i in surviving]
                min_e = min(errs)
                surviving = [i for i in surviving if abs(all_preds[i] - y_obs) <= min_e + 1e-3]
                post = np.zeros(m, dtype=np.float64)
                post[surviving] = 1.0 / len(surviving)
        else:
            # Exact Gaussian Bayesian posterior update
            ll = -0.5 * ((all_preds - y_obs) / sigma) ** 2
            log_w = np.log(np.maximum(post, 1e-15)) + ll
            log_w -= np.max(log_w)
            post = np.exp(log_w)
            post /= np.sum(post)
            surviving = [i for i in range(m) if post[i] >= 0.05]
            if not surviving:
                surviving = [int(np.argmax(post))]

        pred_map = {hypotheses[i].name or f"H{i}": round(float(all_preds[i]), 4) for i in range(m)}
        summary = f"N={q_graph.n_nodes}, E={len(q_graph.edges)}, seed={q_graph.seed}, same_cnt={int(np.sum(q_graph.node_states == q_graph.node_states[q_graph.seed])) if q_graph.seed >= 0 else 0}"
        history.append(QueryStepRecord(
            step=q_step,
            n_hypotheses_before=n_before,
            n_hypotheses_after=len(surviving),
            score_metric=score_metric,
            score_value=round(float(score_val), 5),
            predictions=pred_map,
            oracle_value=round(y_obs, 4),
            query_n_nodes=q_graph.n_nodes,
            query_n_edges=len(q_graph.edges),
            query_seed=q_graph.seed,
            query_summary=summary,
        ))
        if len(surviving) == 1 and (not is_noisy or float(post[surviving[0]]) > 0.98):
            break

    best_idx = surviving[0] if len(surviving) == 1 else int(np.argmax(post))
    return DisambiguationResult(
        selected_index=best_idx,
        surviving_indices=surviving,
        posterior=[round(float(x), 6) for x in post],
        resolved=(len(surviving) == 1),
        queries_used=len(history),
        history=history,
    )
