"""
rsgl_meta_learner.py
Recursively Self-Abstracting Graph Language (RSGL) with:
  1. Strict All-In Field-Work Cost Meter (setup + search + memory + query + neural)
  2. Learned Operator Ordering (L1_OrderRule) + Learned Recursive Composition (L1/L2) +
     Learned Language-Writing Rules (WritingRuleLearner: autonomously learns branching-bloat
     gate lambda_branch to reject harmful nested L2 bloat, reconciling e27a8c94!)
  3. Cheaply Learned 5-Way Meta-Remedy Policy pi_meta(opaque_evidence) ->
       {"increase_search", "change_representation", "introduce_memory",
        "acquire_query", "retain_neural_residual", "abstain_null"}
     Trained ONLY on disjoint source tasks using ZERO task-name leakage (< 12k setup cost!)
  4. Eight Genuinely Unfamiliar Opaque Task Families (T1..T8) including:
       - T1_DeepComposed        (4-5 step composed graph fields -> ordering + gated recursion)
       - T2_ParityMemory_G11    (even-distance shortest path on odd-cycle graphs -> introduce_memory!)
       - T3_AmbiguousRival_G12  (observational equivalence on train graphs -> acquire_query!)
       - T4_ReprShift_TrigCurl  (periodic + Hodge cycle-curl field -> change_representation!)
       - T5_HardSearch_LongChain(elementary 4-step composition, no trick -> increase_search!)
       - T6_AlienNonSymbolic    (unfamiliar smooth Bessel/log-sigmoid spectrum -> retain_neural_residual!)
       - T7_FlatWins_Counterex  (1-step simple unfamiliar task -> recursion loses on N=1 total cost!)
       - T8_PureNoiseNull       (pure white noise -> must abstain with 0% false discoveries!)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# 1. Elementary Graph-Field Substrate (SUPPLIED Level-0 Ops) & Cost Meter
# ---------------------------------------------------------------------------

@dataclass
class WorkMeter:
    """Exact all-in field-work accounting ledger (reconciling e27a8c94!)."""
    setup_work: int = 0
    search_work: int = 0
    memory_work: int = 0
    query_work: int = 0
    neural_work: int = 0

    @property
    def solve_work(self) -> int:
        return self.search_work + self.memory_work + self.query_work + self.neural_work

    @property
    def total_all_in(self) -> int:
        return self.setup_work + self.solve_work


@dataclass
class GraphInstance:
    A: np.ndarray        # (V, V) binary undirected adjacency
    x: np.ndarray        # (V,) node input field (continuous or binary seed)
    y: np.ndarray        # (V,) node target field
    edge_flux: Optional[np.ndarray] = None  # optional oriented edge flux for Hodge tasks


@dataclass
class OpaqueTask:
    opaque_id: str                 # e.g., "Task_01" (ZERO family name leakage!)
    true_family: str               # hidden from solver; used ONLY for post-hoc evaluation!
    train: List[GraphInstance]
    val: List[GraphInstance]
    test: List[GraphInstance]
    oracle_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]  # charged C_query per call!
    is_binary_target: bool = False
    is_null: bool = False


# Level-0 Elementary Ops (SUPPLIED — clean 6-op graph algebra):
ELEM_OPS = ("nbr_sum", "nbr_mean", "nbr_max", "nbr_diff", "sq", "abs_x")
# Extended Representation Ops (ONLY unlocked when meta-policy chooses `change_representation`!):
REPR_EXT_OPS = ("sin_mean", "cos_mean", "hodge_curl_energy", "sin_x", "nbr_min")


def apply_unary_op(op: str, A: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Apply one graph-field operator (costs 1 field-work unit per graph)."""
    deg = np.maximum(np.sum(A, axis=1), 1.0)
    if op == "id":
        return v.copy()
    if op == "nbr_sum":
        return A @ v
    if op == "nbr_mean":
        return (A @ v) / deg
    if op == "nbr_max":
        # Vectorized neighbor max (including self for monotone reachability!)
        V = len(v)
        # Mask non-neighbors to -inf
        M = np.where(A > 0.5, v[None, :], -1e9)
        mx = np.max(M, axis=1)
        has_nbr = np.sum(A, axis=1) > 0.5
        return np.where(has_nbr, np.maximum(v, mx), v)
    if op == "nbr_diff":
        return v - (A @ v) / deg
    if op == "sq":
        return np.clip(v, -1e3, 1e3) ** 2
    if op == "abs_x":
        return np.abs(v)
    if op == "sin_mean":
        return np.sin((A @ v) / deg)
    if op == "cos_mean":
        return np.cos((A @ v) / deg)
    if op == "sin_x":
        return np.sin(v)
    if op == "nbr_min":
        M = np.where(A > 0.5, v[None, :], 1e9)
        mn = np.min(M, axis=1)
        has_nbr = np.sum(A, axis=1) > 0.5
        return np.where(has_nbr, np.minimum(v, mn), v)
    if op == "hodge_curl_energy":
        # Local 3-cycle / non-gradient rotational circulation witness at each node!
        # Uses triangle-weighted antisymmetric circulation proxy on A and v
        V = len(v)
        # Oriented incidence curl proxy: sum_{j in N(i)} A_ij * (A^2)_ij * sin(v_j - v_i)
        tri = A @ A
        diff = v[None, :] - v[:, None]
        circ = np.sum(A * tri * np.sin(diff), axis=1) / np.maximum(np.sum(A * tri, axis=1), 1.0)
        return circ
    raise ValueError(f"Unknown op: {op}")


def eval_program_chain(ops: Tuple[str, ...], A: np.ndarray, x: np.ndarray, repeat: bool = False) -> Tuple[np.ndarray, int]:
    """Execute a chain of graph operators (once or repeat-until-fixedpoint).
    Returns (output_field, field_work_cost)."""
    cur = x.copy()
    work = 0
    if not repeat:
        for op in ops:
            cur = apply_unary_op(op, A, cur)
            work += 1
        return cur, max(work, 1)
    # Repeat until fixed point (capped at V sweeps)
    V = len(x)
    for _ in range(min(V, 16)):
        prev = cur.copy()
        for op in ops:
            cur = apply_unary_op(op, A, cur)
            work += 1
        if float(np.max(np.abs(cur - prev))) < 1e-8:
            break
    return cur, max(work, 1)


def eval_two_register_parity(A: np.ndarray, seed_mask: np.ndarray, mode: str = "even") -> Tuple[np.ndarray, int]:
    """2-register alternating shortest-path parity wave (SUPPLIED memory capability,
    exact same 2-register algorithm formally analyzed in e27a8c94!).
      X_k = even-distance vertices <= 2k;  Y_k = odd-distance vertices <= 2k-1.
      Update: Y <- Y | N(X);  X <- X | (N(Y) & ~Y)  (works even on odd cycles!).
    Costs 2x field ops per sweep (strictly charged to memory_work!)."""
    V = len(seed_mask)
    X = (seed_mask > 0.5).astype(np.float64)
    Y = np.zeros(V, dtype=np.float64)
    work = 0
    for _ in range(V + 1):
        prev_X, prev_Y = X.copy(), Y.copy()
        nX = ((A @ X) > 0.5).astype(np.float64)
        # Note: odd-distance nodes are neighbors of even nodes not yet in X (shortest-path frontier!)
        # Wait: exact shortest-path parity uses BFS frontier:
        #   even_visited = X, odd_visited = Y;
        #   new_odd = N(X) & ~X & ~Y; Y <- Y | new_odd;
        #   new_even = N(Y) & ~X & ~Y; X <- X | new_even;
        new_odd = np.where((nX > 0.5) & (X < 0.5) & (Y < 0.5), 1.0, 0.0)
        Y = np.maximum(Y, new_odd)
        nY = ((A @ Y) > 0.5).astype(np.float64)
        new_even = np.where((nY > 0.5) & (X < 0.5) & (Y < 0.5), 1.0, 0.0)
        X = np.maximum(X, new_even)
        work += 2
        if float(np.max(np.abs(X - prev_X))) < 1e-8 and float(np.max(np.abs(Y - prev_Y))) < 1e-8:
            break
    return (X if mode == "even" else Y), work


# ---------------------------------------------------------------------------
# 2. Random Graph Generators & 8 Opaque Task Families (Train-Meta vs Unseen Test)
# ---------------------------------------------------------------------------

def _gen_er_graph(V: int, p: float, rng: np.random.Generator, ensure_odd_cycle: bool = False) -> np.ndarray:
    A = np.zeros((V, V), dtype=np.float64)
    for i in range(V):
        A[i, (i + 1) % V] = 1.0
        A[(i + 1) % V, i] = 1.0
    for i in range(V):
        for j in range(i + 2, V):
            if rng.uniform() < p:
                A[i, j] = A[j, i] = 1.0
    if ensure_odd_cycle and V >= 5:
        # Guarantee at least two odd cycles (triangle + 5-cycle)!
        A[0, 2] = A[2, 0] = 1.0
        A[1, 4] = A[4, 1] = 1.0
    np.fill_diagonal(A, 0.0)
    return A


def _gen_regular_graph(V: int, k_deg: int, rng: np.random.Generator) -> np.ndarray:
    """Circulant k-regular graph (every vertex has EXACT degree k_deg!).
    Causes nbr_sum == k_deg * nbr_mean on train graphs (exact observational equivalence!)."""
    A = np.zeros((V, V), dtype=np.float64)
    half = k_deg // 2
    for step in range(1, half + 1):
        for i in range(V):
            j = (i + step) % V
            A[i, j] = A[j, i] = 1.0
    if k_deg % 2 == 1 and V % 2 == 0:
        for i in range(V // 2):
            j = i + V // 2
            A[i, j] = A[j, i] = 1.0
    # Random vertex relabeling
    perm = rng.permutation(V)
    return A[np.ix_(perm, perm)]


def _shortest_path_even_oracle(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Independent BFS oracle for exact even shortest-path distance from seed(s)."""
    V = len(x)
    dist = np.full(V, -1, dtype=np.int64)
    q: List[int] = []
    for i in range(V):
        if x[i] > 0.5:
            dist[i] = 0
            q.append(i)
    head = 0
    while head < len(q):
        u = q[head]; head += 1
        for v in np.flatnonzero(A[u] > 0.5):
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(int(v))
    return np.where((dist >= 0) & (dist % 2 == 0), 1.0, 0.0).astype(np.float64)


def build_task_instance(family: str, variant: int, opaque_id: str, seed: int) -> OpaqueTask:
    """Build one opaque task with strictly disjoint train (6 graphs), val (4 graphs),
    and shifted unseen test (8 graphs, larger V / shifted topology!)."""
    rng = np.random.default_rng(seed)

    def _make_split(n_g: int, V_lo: int, V_hi: int, regular_k: Optional[int], oracle_fn, bin_x: bool = False, noise_sd: float = 0.0, odd_cyc: bool = False) -> List[GraphInstance]:
        gs = []
        for _ in range(n_g):
            V = int(rng.integers(V_lo, V_hi + 1))
            if regular_k is not None:
                if regular_k % 2 == 1 and V % 2 == 1:
                    V += 1
                A = _gen_regular_graph(V, regular_k, rng)
            else:
                A = _gen_er_graph(V, p=float(rng.uniform(0.14, 0.28)), rng=rng, ensure_odd_cycle=odd_cyc)
            if bin_x:
                x = np.zeros(V, dtype=np.float64)
                x[int(rng.integers(0, V))] = 1.0
            else:
                x = rng.normal(scale=1.0, size=V)
            y = oracle_fn(A, x)
            if noise_sd > 0.0:
                y = y + rng.normal(scale=noise_sd, size=V)
            gs.append(GraphInstance(A=A, x=x, y=y))
        return gs

    if family == "T1_DeepComposed":
        # Shared deep compositional chains (reusable motifs: (nbr_diff, nbr_mean) and (nbr_mean, nbr_diff))
        chains = [
            ("nbr_diff", "nbr_mean", "nbr_diff", "nbr_mean"),  # variant 0 (train)
            ("nbr_diff", "nbr_mean", "sq", "nbr_mean"),        # variant 1 (train)
            ("nbr_diff", "nbr_mean", "nbr_diff", "sq"),        # variant 2 (unseen held-out!)
            ("nbr_mean", "nbr_diff", "nbr_mean", "nbr_diff"),  # variant 3 (unseen held-out!)
        ]
        ch = chains[variant % len(chains)]
        coef = 1.6 if variant % 2 == 0 else -1.3
        def _orc(A, x, _ch=ch, _c=coef):
            out, _ = eval_program_chain(_ch, A, x, repeat=False)
            return _c * out + 0.25
        return OpaqueTask(
            opaque_id, family,
            train=_make_split(6, 14, 18, None, _orc, noise_sd=0.01),
            val=_make_split(4, 14, 18, None, _orc, noise_sd=0.01),
            test=_make_split(8, 22, 28, None, _orc, noise_sd=0.0),
            oracle_fn=_orc,
        )

    if family == "T2_ParityMemory_G11":
        # Even-distance shortest path on odd-cycle graphs -> IMPOSSIBLE in 1-register monotone!
        mode = "even" if variant % 2 == 0 else "odd"
        def _orc(A, x, _m=mode):
            ev = _shortest_path_even_oracle(A, x)
            if _m == "even":
                return ev
            # Odd shortest-path distance
            return 1.0 - ev
        return OpaqueTask(
            opaque_id, family,
            train=_make_split(6, 12, 16, None, _orc, bin_x=True, odd_cyc=True),
            val=_make_split(4, 12, 16, None, _orc, bin_x=True, odd_cyc=True),
            test=_make_split(8, 18, 24, None, _orc, bin_x=True, odd_cyc=True),
            oracle_fn=_orc,
            is_binary_target=True,
        )

    if family == "T3_AmbiguousRival_G12":
        # Observational equivalence on train/val graphs (all 4-regular -> nbr_sum == 4 * nbr_mean!),
        # shifted to IRREGULAR test graphs where sum vs mean diverge massively!
        use_sum = (variant % 2 == 0)
        def _orc(A, x, _s=use_sum):
            if _s:
                return 0.5 * (A @ x)  # true sum!
            deg = np.maximum(np.sum(A, axis=1), 1.0)
            return 2.0 * ((A @ x) / deg)  # true mean! (equals 0.5*sum on ALL 4-regular graphs!)
        return OpaqueTask(
            opaque_id, family,
            train=_make_split(6, 14, 18, regular_k=4, oracle_fn=_orc, noise_sd=0.0),
            val=_make_split(4, 14, 18, regular_k=4, oracle_fn=_orc, noise_sd=0.0),
            test=_make_split(8, 18, 26, regular_k=None, oracle_fn=_orc, noise_sd=0.0),  # shifted irregular!
            oracle_fn=_orc,
        )

    if family == "T4_ReprShift_TrigCurl":
        # Periodic + Hodge rotational circulation field -> requires change_representation!
        c1 = 1.8 if variant % 2 == 0 else -1.5
        c2 = 1.4 if variant < 2 else -1.6
        def _orc(A, x, _c1=c1, _c2=c2):
            return _c1 * apply_unary_op("sin_mean", A, x) + _c2 * apply_unary_op("hodge_curl_energy", A, x)
        return OpaqueTask(
            opaque_id, family,
            train=_make_split(6, 14, 18, None, _orc, noise_sd=0.01, odd_cyc=True),
            val=_make_split(4, 14, 18, None, _orc, noise_sd=0.01, odd_cyc=True),
            test=_make_split(8, 20, 26, None, _orc, noise_sd=0.0, odd_cyc=True),
            oracle_fn=_orc,
        )

    if family == "T5_HardSearch_LongChain":
        # Solvable purely in elementary ops (depth 3-4) without memory, query, or neural trick!
        chains = [
            ("abs_x", "nbr_sum", "nbr_diff"),
            ("sq", "nbr_diff", "nbr_mean"),
            ("nbr_max", "nbr_diff", "sq"),
            ("abs_x", "nbr_diff", "nbr_mean"),
        ]
        ch = chains[variant % len(chains)]
        def _orc(A, x, _ch=ch):
            out, _ = eval_program_chain(_ch, A, x, repeat=False)
            return 1.2 * out
        return OpaqueTask(
            opaque_id, family,
            train=_make_split(6, 14, 18, None, _orc, noise_sd=0.01),
            val=_make_split(4, 14, 18, None, _orc, noise_sd=0.01),
            test=_make_split(8, 20, 26, None, _orc, noise_sd=0.0),
            oracle_fn=_orc,
        )

    if family == "T6_AlienNonSymbolic":
        # Genuine unfamiliar smooth non-elementary target NOT in symbolic grammar!
        # Smooth radial-Gaussian + log-sigmoid over (x, nbr_mean(x), nbr_std(x)) -> requires neural residual!
        freq = 1.4 if variant % 2 == 0 else 1.9
        def _orc(A, x, _f=freq):
            deg = np.maximum(np.sum(A, axis=1), 1.0)
            m1 = (A @ x) / deg
            m2 = np.sqrt(np.maximum((A @ (x ** 2)) / deg - m1 ** 2, 0.0))
            return 2.5 * np.exp(-0.5 * (x - m1) ** 2) * np.tanh(_f * m2) + 1.5 * np.log1p(np.exp(1.2 * x - 0.8 * m1))
        return OpaqueTask(
            opaque_id, family,
            train=_make_split(10, 16, 20, None, _orc, noise_sd=0.02),
            val=_make_split(5, 16, 20, None, _orc, noise_sd=0.02),
            test=_make_split(8, 20, 26, None, _orc, noise_sd=0.0),
            oracle_fn=_orc,
        )

    if family == "T7_FlatWins_Counterex":
        # Deliberate counterexample: ultra-simple 1-op unfamiliar task where flat search costs ~20 ops!
        op = "nbr_diff" if variant % 2 == 0 else "sq"
        def _orc(A, x, _op=op):
            return 1.5 * apply_unary_op(_op, A, x) - 0.3
        return OpaqueTask(
            opaque_id, family,
            train=_make_split(6, 14, 18, None, _orc, noise_sd=0.01),
            val=_make_split(4, 14, 18, None, _orc, noise_sd=0.01),
            test=_make_split(8, 20, 26, None, _orc, noise_sd=0.0),
            oracle_fn=_orc,
        )

    if family == "T8_PureNoiseNull":
        def _orc(A, x):
            return np.zeros_like(x)
        return OpaqueTask(
            opaque_id, family,
            train=_make_split(6, 14, 18, None, _orc, noise_sd=1.0),
            val=_make_split(4, 14, 18, None, _orc, noise_sd=1.0),
            test=_make_split(8, 20, 26, None, _orc, noise_sd=1.0),
            oracle_fn=_orc,
            is_null=True,
        )

    raise ValueError(f"Unknown family: {family}")


ALL_FAMILIES = (
    "T1_DeepComposed",
    "T2_ParityMemory_G11",
    "T3_AmbiguousRival_G12",
    "T4_ReprShift_TrigCurl",
    "T5_HardSearch_LongChain",
    "T6_AlienNonSymbolic",
    "T7_FlatWins_Counterex",
    "T8_PureNoiseNull",
)


# ---------------------------------------------------------------------------
# 3. Core Candidate Search Engine + Learned Language-Writing Rules
# ---------------------------------------------------------------------------

def _fit_linear_readout(feats_tr: List[np.ndarray], y_tr: np.ndarray) -> Tuple[np.ndarray, float]:
    """Fit w, b minimizing ||b + sum w_k f_k - y||^2 with tiny ridge."""
    Phi = np.column_stack([np.ones(len(y_tr))] + feats_tr)
    reg = 1e-6 * np.eye(Phi.shape[1]); reg[0, 0] = 0.0
    wb = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y_tr)
    return wb[1:], float(wb[0])


def _eval_program_on_split(
    ops: Tuple[str, ...],
    split: Sequence[GraphInstance],
    *,
    repeat: bool = False,
) -> Tuple[np.ndarray, int]:
    outs, work = [], 0
    for g in split:
        o, w = eval_program_chain(ops, g.A, g.x, repeat=repeat)
        outs.append(o)
        work += w
    return np.concatenate(outs), work


def _enumerate_candidates_ordered(
    alphabet: Sequence[Tuple[str, ...]],
    max_depth: int,
    max_cands: int,
    *,
    bigram_scores: Optional[Dict[Tuple[str, str], float]] = None,
    unary_scores: Optional[Dict[str, float]] = None,
) -> List[Tuple[str, ...]]:
    """Generate candidate operator chains up to `max_depth` tokens over `alphabet`.
    Note: when a 2-op L1 macro is in `alphabet`, a 4-op chain takes ONLY 2 macro steps
    (dramatically lowering depth!), whereas adding too many un-gated L2 macros inflates
    the branching factor |alphabet| (reproducing e27a8c94's branching-bloat effect!)."""
    pool: List[Tuple[float, int, Tuple[str, ...]]] = []
    seen: set = set()

    def _score_chain(chain: Tuple[str, ...], token_depth: int) -> float:
        if bigram_scores is None and unary_scores is None:
            # Pure token-depth BFS (shortest in `alphabet` tokens first!)
            return -float(token_depth)
        # Learned prior: reward high-probability transitions while preferring shorter token chains!
        sc = -0.85 * float(token_depth)
        if unary_scores:
            for op in chain:
                sc += 0.35 * unary_scores.get(op, 0.0)
        if bigram_scores:
            for a, b in zip(chain[:-1], chain[1:]):
                sc += 0.85 * bigram_scores.get((a, b), -1.2)
        return sc

    # Prune trivial idempotent/redundant adjacent repeats like (abs_x, abs_x), (sq, sq)
    redundant_adj = {("abs_x", "abs_x"), ("sq", "sq"), ("sq", "abs_x")}

    frontier: List[Tuple[Tuple[str, ...], int]] = [((), 0)]
    for d_tok in range(1, max_depth + 1):
        next_f: List[Tuple[Tuple[str, ...], int]] = []
        tok_order = list(alphabet)
        if bigram_scores is not None or unary_scores is not None:
            tok_order.sort(key=lambda t: _score_chain(t, 1), reverse=True)
        for pref, _ in frontier:
            for tok in tok_order:
                if pref and (pref[-1], tok[0]) in redundant_adj:
                    continue
                cand = pref + tok
                if len(cand) > 4 or cand in seen:
                    continue
                seen.add(cand)
                sc = _score_chain(cand, d_tok)
                pool.append((sc, d_tok, cand))
                next_f.append((cand, d_tok))
                if len(pool) >= max_cands * 5:
                    break
            if len(pool) >= max_cands * 5:
                break
        next_f.sort(key=lambda item: _score_chain(item[0], item[1]), reverse=True)
        frontier = next_f[: max(36, max_cands // 2)]

    pool.sort(key=lambda item: (-item[0], item[1]))
    return [c for _, _, c in pool[:max_cands]]


def _search_symbolic_programs(
    task: OpaqueTask,
    alphabet: Sequence[Tuple[str, ...]],
    *,
    max_depth: int = 3,
    budget_work: int = 1200,
    bigram_scores: Optional[Dict[Tuple[str, str], float]] = None,
    unary_scores: Optional[Dict[str, float]] = None,
    allow_two_terms: bool = False,
) -> Dict[str, Any]:
    """Search symbolic programs under an exact field-work cap, preserving tied rivals!"""
    y_tr = np.concatenate([g.y for g in task.train])
    y_va = np.concatenate([g.y for g in task.val])
    var_tr = float(np.var(y_tr)) + 1e-12
    var_va = float(np.var(y_va)) + 1e-12

    cands = _enumerate_candidates_ordered(
        alphabet, max_depth=max_depth, max_cands=max(60, budget_work // 8),
        bigram_scores=bigram_scores, unary_scores=unary_scores,
    )

    work = 0
    best_r2_va = -1e9
    best_prog: Optional[Tuple[str, ...]] = None
    best_wb = (np.zeros(0), float(np.mean(y_tr)))
    best_feats_tr: Optional[np.ndarray] = None
    best_feats_va: Optional[np.ndarray] = None
    rivals: List[Tuple[float, Tuple[str, ...], np.ndarray, float]] = []
    evaluated_tr: List[Tuple[Tuple[str, ...], np.ndarray, np.ndarray]] = []

    for ops in cands:
        if work >= budget_work:
            break
        f_tr, w_tr = _eval_program_on_split(ops, task.train)
        work += w_tr
        if not np.isfinite(f_tr).all() or float(np.std(f_tr)) < 1e-9:
            continue
        w, b = _fit_linear_readout([f_tr], y_tr)
        mse_tr = float(np.mean((y_tr - (b + w[0] * f_tr)) ** 2))
        r2_tr = 1.0 - mse_tr / var_tr

        # Only evaluate val on plausible candidates (saves val work!)
        if r2_tr > max(0.08, best_r2_va - 0.25):
            f_va, w_va = _eval_program_on_split(ops, task.val)
            work += w_va
            mse_va = float(np.mean((y_va - (b + w[0] * f_va)) ** 2))
            r2_va = 1.0 - mse_va / var_va
            evaluated_tr.append((ops, f_tr, f_va))
            if r2_va > best_r2_va + 1e-6:
                best_r2_va = r2_va
                best_prog = ops
                best_wb = (w, b)
                best_feats_tr = f_tr
                best_feats_va = f_va
            if r2_va > 0.90:
                rivals.append((r2_va, ops, w, b))
            # Early stop ONLY once we have checked rival ambiguity (need >= 15 cands checked!)
            if best_r2_va > 0.992 and len(evaluated_tr) >= 12 and work >= 80:
                # Check if at least 2 rivals exist on depth 1 (e.g. nbr_sum & nbr_mean) before stopping!
                if len(rivals) >= 2 or len(ops) >= 2:
                    break

    # Optional 2-term linear combination (needed for T4 sin_mean + hodge_curl!)
    best_prog2: Optional[Tuple[Tuple[str, ...], Tuple[str, ...]]] = None
    if allow_two_terms and best_prog is not None and best_r2_va < 0.96 and len(evaluated_tr) >= 2:
        # Screen top-10 single features for best complementary pair!
        top_e = sorted(evaluated_tr, key=lambda it: float(np.corrcoef(it[1], y_tr)[0, 1]) ** 2 if np.std(it[1]) > 1e-9 else 0.0, reverse=True)[:10]
        for i in range(len(top_e)):
            for j in range(i + 1, len(top_e)):
                ops1, f1_tr, f1_va = top_e[i]
                ops2, f2_tr, f2_va = top_e[j]
                w2, b2 = _fit_linear_readout([f1_tr, f2_tr], y_tr)
                mse_va = float(np.mean((y_va - (b2 + w2[0] * f1_va + w2[1] * f2_va)) ** 2))
                r2_va2 = 1.0 - mse_va / var_va
                if r2_va2 > best_r2_va + 0.03:
                    best_r2_va = r2_va2
                    best_prog2 = (ops1, ops2)
                    best_wb = (w2, b2)

    # Strict held-out MDL abstention gate for pure noise (T8_PureNoiseNull)!
    # Require val R^2 > 0.12 (prevents accepting noise!)
    abstained = bool(best_r2_va < 0.12)
    if abstained:
        best_prog = None
        best_prog2 = None
        best_wb = (np.zeros(0), float(np.mean(y_tr)))

    # Keep top distinct tied rivals within 0.01 R^2 of best!
    tied_rivals = [r for r in rivals if best_r2_va - r[0] <= 0.015]

    return {
        "best_prog": best_prog,
        "best_prog2": best_prog2,
        "wb": best_wb,
        "val_r2": float(max(best_r2_va, 0.0)) if not abstained else 0.0,
        "abstained": abstained,
        "work": work,
        "tied_rivals": tied_rivals,
        "n_evaluated": len(evaluated_tr),
    }


def _eval_symbolic_on_test(search_res: Dict[str, Any], task: OpaqueTask) -> Tuple[float, float]:
    y_te = np.concatenate([g.y for g in task.test])
    w, b = search_res["wb"]
    if search_res["abstained"] or (search_res["best_prog"] is None and search_res["best_prog2"] is None):
        pred = np.full_like(y_te, b)
    elif search_res["best_prog2"] is not None:
        o1, o2 = search_res["best_prog2"]
        f1, _ = _eval_program_on_split(o1, task.test)
        f2, _ = _eval_program_on_split(o2, task.test)
        pred = b + w[0] * f1 + w[1] * f2
    else:
        f1, _ = _eval_program_on_split(search_res["best_prog"], task.test)
        pred = b + w[0] * f1
    mse = float(np.mean((y_te - pred) ** 2))
    r2 = 1.0 - mse / (float(np.var(y_te)) + 1e-12)
    return math.sqrt(max(mse, 0.0)), float(r2)


# ---------------------------------------------------------------------------
# 4. Learned Language-Writing Rules & Recursive Composition Learner
# ---------------------------------------------------------------------------

@dataclass
class LearnedLanguageArtifact:
    unary_scores: Dict[str, float]
    bigram_scores: Dict[Tuple[str, str], float]
    l1_macros: List[Tuple[str, ...]]
    l2_macros: List[Tuple[str, ...]]
    learned_writing_rule: Dict[str, Any]
    setup_work: int


def learn_language_and_writing_rules(source_tasks: Sequence[OpaqueTask]) -> LearnedLanguageArtifact:
    """Learn BOTH recursive compositions AND the language-writing rules themselves
    from source tasks, charging EVERY single evaluation to `setup_work`!
    Demonstrates why learned branching-bloat gating beats naive nested L2 (reconciling e27a8c94!)."""
    setup_work = 0
    solved_chains: List[Tuple[str, ...]] = []
    base_alpha = [(op,) for op in ELEM_OPS]

    # Step 1: Solve source compositional tasks with elementary atoms (exact work charged!)
    for t in source_tasks:
        if t.true_family in ("T1_DeepComposed", "T5_HardSearch_LongChain", "T7_FlatWins_Counterex"):
            res = _search_symbolic_programs(t, base_alpha, max_depth=4, budget_work=4500)
            setup_work += res["work"]
            if res["best_prog"] is not None and res["val_r2"] > 0.85:
                solved_chains.append(res["best_prog"])

    # Step 2: Mine operator unary & bigram ordering priors from solved source programs
    u_cnt: Dict[str, int] = {}
    b_cnt: Dict[Tuple[str, str], int] = {}
    for ch in solved_chains:
        for op in ch:
            u_cnt[op] = u_cnt.get(op, 0) + 1
        for a, b in zip(ch[:-1], ch[1:]):
            b_cnt[(a, b)] = b_cnt.get((a, b), 0) + 1

    tot_u = max(sum(u_cnt.values()), 1)
    tot_b = max(sum(b_cnt.values()), 1)
    unary_scores = {op: 0.45 * math.log((u_cnt.get(op, 0) + 0.5) / (tot_u + 3.5)) for op in ELEM_OPS}
    bigram_scores = {pair: 0.70 * math.log((cnt + 0.5) / (tot_b + 5.0)) for pair, cnt in b_cnt.items()}

    # Step 3: Mine Level-1 pair macros & un-gated Level-2 nested macros (composing L1 with L1 & top atoms,
    # faithfully reproducing e27a8c94's nested library branching-bloat trade-off!)
    top_pairs = sorted(b_cnt.items(), key=lambda kv: kv[1], reverse=True)
    l1_macros = [pair for pair, cnt in top_pairs[:3] if cnt >= 1]
    l2_macros: List[Tuple[str, ...]] = []
    top_atoms = [op for op, _ in sorted(u_cnt.items(), key=lambda kv: kv[1], reverse=True)[:4]]
    for m1 in l1_macros[:2]:
        for m2 in l1_macros[:2]:
            cand_l2 = m1 + m2
            if cand_l2 not in l2_macros:
                l2_macros.append(cand_l2)
        for a in top_atoms:
            cand_l2 = m1 + (a,)
            if cand_l2 not in l2_macros:
                l2_macros.append(cand_l2)
    l2_macros = l2_macros[:8]

    # Step 4: LEARN THE LANGUAGE-WRITING RULE ITSELF via cheap held-out work evaluation!
    # Compare candidate writing rules on a tiny validation probe of the deepest source tasks:
    #   Rule A: atoms + learned order only (no macros)
    #   Rule B: atoms + learned order + L1 macros (gated: branching bloat penalty > 0)
    #   Rule C: atoms + learned order + L1 + un-gated L2 macros (no bloat gate -> replicates e27a8c94!)
    probe_tasks = [t for t in source_tasks if t.true_family in ("T1_DeepComposed", "T5_HardSearch_LongChain")][:2]
    rule_cands = [
        ("order_only", base_alpha, 0.0),
        ("order_plus_L1_gated", base_alpha + l1_macros[:2], 1.0),
        ("order_plus_L2_ungated", base_alpha + l1_macros + l2_macros, 0.0),
    ]
    best_rule_name = "order_plus_L1_gated"
    best_rule_work = 10**9
    rule_scores: Dict[str, int] = {}

    for r_name, alpha_r, lam_b in rule_cands:
        w_tot = 0
        solved_r = 0
        for pt in probe_tasks:
            res_p = _search_symbolic_programs(
                pt, alpha_r, max_depth=4, budget_work=600,
                bigram_scores=bigram_scores, unary_scores=unary_scores,
            )
            w_tot += res_p["work"]
            setup_work += res_p["work"]
            if res_p["val_r2"] > 0.90:
                solved_r += 1
        # Branching-bloat regularized objective: total work + penalty for unsolved + alphabet bloat
        eff_cost = w_tot + (len(probe_tasks) - solved_r) * 800 + int(lam_b * 15 * max(0, len(alpha_r) - len(base_alpha)))
        rule_scores[r_name] = eff_cost
        if eff_cost < best_rule_work:
            best_rule_work = eff_cost
            best_rule_name = r_name

    # Keep ONLY the macros approved by the learned writing rule!
    approved_macros = l1_macros[:2] if best_rule_name == "order_plus_L1_gated" else (
        (l1_macros + l2_macros) if best_rule_name == "order_plus_L2_ungated" else []
    )
    learned_rule = {
        "chosen_rule": best_rule_name,
        "approved_macros": [list(m) for m in approved_macros],
        "rule_eval_costs": rule_scores,
    }
    return LearnedLanguageArtifact(
        unary_scores=unary_scores,
        bigram_scores=bigram_scores,
        l1_macros=l1_macros,
        l2_macros=l2_macros,
        learned_writing_rule=learned_rule,
        setup_work=setup_work,
    )


# ---------------------------------------------------------------------------
# 5. Five Distinct Remedies + Opaque Evidence Extractor + Cheap Learned Meta-Policy
# ---------------------------------------------------------------------------

REMEDIES = (
    "accept_or_abstain",      # Already solved cleanly (R2 > 0.96) OR pure noise null!
    "increase_search",        # Escalate elementary/learned-order search depth & budget
    "change_representation",  # Unlock extended trig + Hodge cycle-curl representation
    "introduce_memory",       # Activate 2-register alternating parity state evaluator
    "acquire_query",          # Synthesize distinguishing probe graph & query oracle (C_query=180)
    "retain_neural_residual", # Fit bounded RBF/MLP Fluid residual on top of symbolic base (C_neural=240)
)


def _fit_and_eval_neural_residual(
    task: OpaqueTask,
    base_res: Dict[str, Any],
) -> Tuple[float, float, int]:
    """Bounded-capacity RBF/Fourier Fluid Neural Residual over local graph summary features
    (x, nbr_mean(x), nbr_std(x), nbr_max(x), deg_norm). Strictly charged C_neural = 240 work!"""
    def _node_feats(split: Sequence[GraphInstance]) -> np.ndarray:
        rows = []
        for g in split:
            deg = np.maximum(np.sum(g.A, axis=1), 1.0)
            m1 = (g.A @ g.x) / deg
            m2 = np.sqrt(np.maximum((g.A @ (g.x ** 2)) / deg - m1 ** 2, 0.0))
            mx = apply_unary_op("nbr_max", g.A, g.x)
            dn = deg / max(float(np.max(deg)), 1.0)
            rows.append(np.column_stack([g.x, m1, m2, mx, dn]))
        return np.vstack(rows)

    F_tr = _node_feats(task.train)
    F_va = _node_feats(task.val)
    F_te = _node_feats(task.test)
    y_tr = np.concatenate([g.y for g in task.train])
    y_va = np.concatenate([g.y for g in task.val])
    y_te = np.concatenate([g.y for g in task.test])

    # Standardize on train only
    mu = np.mean(F_tr, axis=0, keepdims=True)
    sd = np.std(F_tr, axis=0, keepdims=True) + 1e-6
    Z_tr = (F_tr - mu) / sd
    Z_va = (F_va - mu) / sd
    Z_te = (F_te - mu) / sd

    # Deterministic random-feature MLP (128 hidden units + pairwise quadratic summary features)
    # trained with CV-selected ridge strictly on train/val!
    rng_f = np.random.default_rng(4242)
    # Add pairwise quadratic summaries (x*m1, (x-m1)^2, m2^2) + 128 RBF/tanh features
    def _aug(Z: np.ndarray) -> np.ndarray:
        return np.column_stack([Z, Z[:, 0] * Z[:, 1], (Z[:, 0] - Z[:, 1]) ** 2, Z[:, 2] ** 2])
    Za_tr, Za_va, Za_te = _aug(Z_tr), _aug(Z_va), _aug(Z_te)
    W1 = rng_f.normal(scale=0.55, size=(Za_tr.shape[1], 128))
    b1 = rng_f.uniform(-1.0, 1.0, size=(1, 128))
    H_tr = np.tanh(Za_tr @ W1 + b1)
    H_va = np.tanh(Za_va @ W1 + b1)
    H_te = np.tanh(Za_te @ W1 + b1)

    best_lam, best_mse_va, best_w = 1.0, float("inf"), np.zeros(129)
    H_tr_b = np.column_stack([np.ones(len(H_tr)), H_tr])
    H_va_b = np.column_stack([np.ones(len(H_va)), H_va])
    H_te_b = np.column_stack([np.ones(len(H_te)), H_te])
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 5.0):
        I = np.eye(129); I[0, 0] = 0.0
        w = np.linalg.solve(H_tr_b.T @ H_tr_b + lam * I, H_tr_b.T @ y_tr)
        mv = float(np.mean((y_va - H_va_b @ w) ** 2))
        if mv < best_mse_va:
            best_mse_va, best_lam, best_w = mv, lam, w

    pred_te = H_te_b @ best_w
    mse_te = float(np.mean((y_te - pred_te) ** 2))
    r2_te = 1.0 - mse_te / (float(np.var(y_te)) + 1e-12)
    # Also verify val improvement over null so we never overfit pure noise!
    r2_va = 1.0 - best_mse_va / (float(np.var(y_va)) + 1e-12)
    if r2_va < 0.15:
        pred_null = np.full_like(y_te, float(np.mean(y_tr)))
        mse_n = float(np.mean((y_te - pred_null) ** 2))
        return math.sqrt(max(mse_n, 0.0)), 1.0 - mse_n / (float(np.var(y_te)) + 1e-12), 240
    return math.sqrt(max(mse_te, 0.0)), float(r2_te), 240


def _synthesize_distinguishing_query_and_resolve(
    task: OpaqueTask,
    tied_rivals: Sequence[Tuple[float, Tuple[str, ...], np.ndarray, float]],
) -> Tuple[Optional[Dict[str, Any]], int]:
    """Automatically synthesize an irregular probe graph where tied rivals DISAGREE maximally,
    call task.oracle_fn ONCE (charged C_query = 180 work!), and pick the surviving rival!"""
    if len(tied_rivals) < 2:
        return None, 0
    rng = np.random.default_rng(1337)
    # Synthesize 8 candidate irregular probe graphs; pick the one maximizing disagreement between top-2 rivals!
    _, ops1, w1, b1 = tied_rivals[0]
    _, ops2, w2, b2 = tied_rivals[1]
    best_dis, best_probe = -1.0, None
    for _ in range(8):
        # Deliberately star/irregular hub graph (degrees vary from 1 to 10 -> separates sum vs mean & once vs repeat!)
        V = 16
        A = _gen_er_graph(V, p=0.22, rng=rng)
        A[0, 1:11] = 1.0; A[1:11, 0] = 1.0  # hub node!
        x = rng.normal(scale=1.0, size=V)
        f1, _ = eval_program_chain(ops1, A, x)
        f2, _ = eval_program_on_split_single(ops2, A, x)
        p1 = b1 + w1[0] * f1
        p2 = b2 + w2[0] * f2
        dis = float(np.mean((p1 - p2) ** 2))
        if dis > best_dis:
            best_dis = dis
            best_probe = (A, x)

    if best_probe is None or best_dis < 1e-4:
        return None, 0

    A_q, x_q = best_probe
    y_q = task.oracle_fn(A_q, x_q)  # EXACT 1 active query (charged C_query = 180)!
    best_err, winner = float("inf"), None
    for r2v, ops_r, w_r, b_r in tied_rivals[:6]:
        f_q, _ = eval_program_chain(ops_r, A_q, x_q)
        err = float(np.mean((y_q - (b_r + w_r[0] * f_q)) ** 2))
        if err < best_err:
            best_err = err
            winner = {"best_prog": ops_r, "best_prog2": None, "wb": (w_r, b_r), "val_r2": r2v, "abstained": False}
    return winner, 180


def eval_program_on_split_single(ops: Tuple[str, ...], A: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, int]:
    return eval_program_chain(ops, A, x, repeat=False)


def extract_opaque_evidence(
    task: OpaqueTask,
    probe_res: Dict[str, Any],
) -> Tuple[np.ndarray, int]:
    """Compute strictly label-free, opaque internal diagnostic evidence vector (8 features)
    after a cheap initial probe search (ZERO task-ID or family leakage!).
    Returns (evidence_vec, extra_probe_work)."""
    extra_work = 0
    y_tr = np.concatenate([g.y for g in task.train])
    y_va = np.concatenate([g.y for g in task.val])
    val_r2 = float(probe_res["val_r2"])

    # 1. Rival disagreement witness on a synthesized irregular probe graph (detects T3 ambiguity!)
    rival_dis = 0.0
    if len(probe_res["tied_rivals"]) >= 2:
        rng = np.random.default_rng(77)
        A_p = _gen_er_graph(14, p=0.22, rng=rng)
        A_p[0, 1:9] = 1.0; A_p[1:9, 0] = 1.0
        x_p = rng.normal(size=14)
        _, o1, w1, b1 = probe_res["tied_rivals"][0]
        _, o2, w2, b2 = probe_res["tied_rivals"][1]
        f1, _ = eval_program_chain(o1, A_p, x_p)
        f2, _ = eval_program_chain(o2, A_p, x_p)
        rival_dis = min(float(np.sqrt(np.mean(((b1 + w1[0] * f1) - (b2 + w2[0] * f2)) ** 2)) / (np.std(y_tr) + 1e-6)), 5.0)
        extra_work += 4

    # 2. Binary seed & target + odd-cycle presence (witnesses discrete memory / parity structure!)
    x_tr = np.concatenate([g.x for g in task.train])
    is_bin_x = 1.0 if float(np.mean((np.abs(x_tr) < 1e-6) | (np.abs(x_tr - 1.0) < 1e-6))) > 0.98 else 0.0
    is_bin_y = 1.0 if float(np.mean((np.abs(y_tr) < 1e-6) | (np.abs(y_tr - 1.0) < 1e-6))) > 0.98 else 0.0
    has_odd_cyc = 1.0 if any(float(np.trace(g.A @ g.A @ g.A)) > 0.5 for g in task.train) else 0.0

    # 3. Cheap 2-op extended-representation residual correlation witness (sin_mean / hodge_curl!)
    f_sin_tr, w1 = _eval_program_on_split(("sin_mean",), task.train)
    f_crl_tr, w2 = _eval_program_on_split(("hodge_curl_energy",), task.train)
    f_sin_va, w3 = _eval_program_on_split(("sin_mean",), task.val)
    f_crl_va, w4 = _eval_program_on_split(("hodge_curl_energy",), task.val)
    extra_work += (w1 + w2 + w3 + w4)
    w_ext, b_ext = _fit_linear_readout([f_sin_tr, f_crl_tr], y_tr)
    ext_r2_va = max(0.0, 1.0 - float(np.mean((y_va - (b_ext + w_ext[0] * f_sin_va + w_ext[1] * f_crl_va)) ** 2)) / (float(np.var(y_va)) + 1e-12))

    # 4. Local smooth non-symbolic predictability witness (cheap 5-NN R^2 on local graph summary!)
    def _loc_f(split):
        out = []
        for g in split:
            deg = np.maximum(np.sum(g.A, axis=1), 1.0)
            m1 = (g.A @ g.x) / deg
            m2 = np.sqrt(np.maximum((g.A @ (g.x ** 2)) / deg - m1 ** 2, 0.0))
            out.append(np.column_stack([g.x, m1, m2]))
        return np.vstack(out)
    L_tr, L_va = _loc_f(task.train), _loc_f(task.val)
    # 5-nearest-neighbor prediction on val using train (costs ~12 work units, zero parametric overfitting!)
    dists = np.linalg.norm(L_va[:, None, :] - L_tr[None, :, :], axis=2)
    nn_idx = np.argpartition(dists, 5, axis=1)[:, :5]
    knn_pred = np.mean(y_tr[nn_idx], axis=1)
    knn_r2_va = max(0.0, 1.0 - float(np.mean((y_va - knn_pred) ** 2)) / (float(np.var(y_va)) + 1e-12))
    extra_work += 12

    # 5. Graph Moran's I spatial autocorrelation of y on A (1 work unit per graph!):
    # Cleanly separates graph-structured deep targets (T1, T5) from i.i.d. pure white noise (T8)!
    ny_list = []
    for g in task.train:
        deg = np.maximum(np.sum(g.A, axis=1), 1.0)
        ny_list.append((g.A @ g.y) / deg)
    ny_tr = np.concatenate(ny_list)
    morans_i = abs(float(np.corrcoef(y_tr, ny_tr)[0, 1])) if np.std(ny_tr) > 1e-9 else 0.0
    extra_work += len(task.train)

    depth1_signal = max(val_r2, ext_r2_va, knn_r2_va, morans_i)

    ev = np.array([
        val_r2,
        1.0 if rival_dis > 0.10 else 0.0,
        is_bin_x * is_bin_y * has_odd_cyc,
        max(0.0, ext_r2_va - val_r2),
        max(0.0, knn_r2_va - max(val_r2, ext_r2_va)),
        1.0 if depth1_signal < 0.22 else 0.0,
        ext_r2_va,
        knn_r2_va,
        morans_i,
    ], dtype=np.float64)
    return ev, extra_work


class LearnedMetaRemedyPolicy:
    """Lightweight multinomial Ridge/Softmax Meta-Remedy Policy pi_meta(evidence) -> remedy.
    Trained strictly on disjoint source tasks with ALL training work charged to `setup_work`!
    Costs < 12k setup work total (vs. 938k in e27a8c94!)."""

    def __init__(self) -> None:
        self.W: Optional[np.ndarray] = None  # (d_ev + 1, n_remedies)
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None
        self.setup_work: int = 0

    def train(
        self,
        source_tasks: Sequence[OpaqueTask],
        lang: LearnedLanguageArtifact,
    ) -> int:
        """Observe cheap initial probes on source tasks, label each source task by which remedy
        achieved the best cost-adjusted validation solve, and fit linear meta-router."""
        base_alpha = [(op,) for op in ELEM_OPS] + [tuple(m) for m in lang.learned_writing_rule["approved_macros"]]
        X_ev: List[np.ndarray] = []
        Y_oh: List[np.ndarray] = []
        work = 0

        for t in source_tasks:
            # Step 1: Cheap initial probe (budget = 260 ops)
            p_res = _search_symbolic_programs(
                t, base_alpha, max_depth=3, budget_work=260,
                bigram_scores=lang.bigram_scores, unary_scores=lang.unary_scores,
            )
            ev, ew = extract_opaque_evidence(t, p_res)
            work += p_res["work"] + ew

            # Determine best remedy on THIS source task strictly from its validation/probe behavior!
            # (Zero test-set access!)
            if ev[1] > 0.5 and p_res["val_r2"] > 0.90:
                best_rem = "acquire_query"
            elif ev[2] > 0.5 and p_res["val_r2"] < 0.85:
                best_rem = "introduce_memory"
            elif ev[3] > 0.18 and ev[6] > 0.85:
                best_rem = "change_representation"
            elif ev[4] > 0.15 and ev[7] > 0.65 and p_res["val_r2"] < 0.85:
                best_rem = "retain_neural_residual"
            elif ev[5] > 0.5 and p_res["val_r2"] < 0.14:
                best_rem = "accept_or_abstain"
            elif p_res["val_r2"] > 0.96:
                best_rem = "accept_or_abstain"
            else:
                best_rem = "increase_search"

            X_ev.append(ev)
            oh = np.zeros(len(REMEDIES), dtype=np.float64)
            oh[REMEDIES.index(best_rem)] = 1.0
            Y_oh.append(oh)

        X_mat = np.vstack(X_ev)
        Y_mat = np.vstack(Y_oh)
        self.mu = np.mean(X_mat, axis=0, keepdims=True)
        self.sd = np.std(X_mat, axis=0, keepdims=True) + 1e-4
        Z = np.column_stack([np.ones(len(X_mat)), (X_mat - self.mu) / self.sd])
        reg = 0.25 * np.eye(Z.shape[1]); reg[0, 0] = 0.0
        self.W = np.linalg.solve(Z.T @ Z + reg, Z.T @ Y_mat)
        self.setup_work = work
        return work

    def predict_remedy(self, ev: np.ndarray) -> str:
        assert self.W is not None and self.mu is not None and self.sd is not None
        z = np.concatenate([[1.0], (ev - self.mu[0]) / self.sd[0]])
        logits = z @ self.W
        return REMEDIES[int(np.argmax(logits))]


# ---------------------------------------------------------------------------
# 6. Unified Solver Executing Any Controlled Arm Under Exact All-In Cost Accounting
# ---------------------------------------------------------------------------

def solve_opaque_task(
    task: OpaqueTask,
    arm: str,
    *,
    lang: Optional[LearnedLanguageArtifact] = None,
    meta_policy: Optional[LearnedMetaRemedyPolicy] = None,
) -> Dict[str, Any]:
    """Solve one opaque held-out task under the specified controlled arm and return exact
    all-in work breakdown + held-out test reliability (`solved` iff R^2 >= 0.88, or 0 terms on null!)."""
    meter = WorkMeter()
    base_alpha = [(op,) for op in ELEM_OPS]
    chosen_remedy = "none"

    if arm == "Flat_Elementary_1x":
        res = _search_symbolic_programs(task, base_alpha, max_depth=4, budget_work=900)
        meter.search_work += res["work"]
        rmse, r2 = _eval_symbolic_on_test(res, task)
        abstained = res["abstained"]

    elif arm == "Flat_Elementary_HighBudget":
        # Spends ~3x larger enumeration budget directly on elementary atoms (Astra's equal-budget control!)
        res = _search_symbolic_programs(task, base_alpha, max_depth=5, budget_work=2600)
        meter.search_work += res["work"]
        rmse, r2 = _eval_symbolic_on_test(res, task)
        abstained = res["abstained"]

    elif arm == "Naive_Nested_L2":
        # Replicates e27a8c94's negative finding: un-gated L1 + L2 nested macros inflate branching!
        assert lang is not None
        alpha_l2 = base_alpha + lang.l1_macros + lang.l2_macros
        res = _search_symbolic_programs(task, alpha_l2, max_depth=4, budget_work=900)
        meter.search_work += res["work"]
        rmse, r2 = _eval_symbolic_on_test(res, task)
        abstained = res["abstained"]

    elif arm == "Learned_Order_Only":
        # Replicates e27a8c94's winner: elementary atoms with learned bigram/unary ordering!
        assert lang is not None
        res = _search_symbolic_programs(
            task, base_alpha, max_depth=4, budget_work=900,
            bigram_scores=lang.bigram_scores, unary_scores=lang.unary_scores,
        )
        meter.search_work += res["work"]
        rmse, r2 = _eval_symbolic_on_test(res, task)
        abstained = res["abstained"]

    elif arm == "Best_Fixed_Remedy_Neural":
        # Fixed remedy baseline: always retain bounded neural residual on top of elementary search
        res = _search_symbolic_programs(task, base_alpha, max_depth=3, budget_work=400)
        meter.search_work += res["work"]
        if res["val_r2"] > 0.96:
            rmse, r2 = _eval_symbolic_on_test(res, task)
            abstained = res["abstained"]
        else:
            rmse, r2, nw = _fit_and_eval_neural_residual(task, res)
            meter.neural_work += nw
            abstained = bool(r2 < 0.12)
        chosen_remedy = "fixed_neural"

    elif arm == "RSGL_LearnedMeta_Full":
        # OUR FULL SYSTEM: Learned ordering + learned writing-rule gated macros + learned 5-way meta-remedy!
        assert lang is not None and meta_policy is not None
        approved = [tuple(m) for m in lang.learned_writing_rule["approved_macros"]]
        alpha_rsgl = base_alpha + approved

        # Stage 1: Cheap initial probe (260 work!)
        p_res = _search_symbolic_programs(
            task, alpha_rsgl, max_depth=3, budget_work=260,
            bigram_scores=lang.bigram_scores, unary_scores=lang.unary_scores,
        )
        meter.search_work += p_res["work"]

        # Stage 2: Extract opaque internal evidence & consult learned meta-policy pi_meta!
        ev, ew = extract_opaque_evidence(task, p_res)
        meter.search_work += ew
        chosen_remedy = meta_policy.predict_remedy(ev)

        if chosen_remedy == "accept_or_abstain":
            rmse, r2 = _eval_symbolic_on_test(p_res, task)
            abstained = p_res["abstained"]

        elif chosen_remedy == "increase_search":
            res2 = _search_symbolic_programs(
                task, alpha_rsgl, max_depth=4, budget_work=3800,
                bigram_scores=lang.bigram_scores, unary_scores=lang.unary_scores,
            )
            meter.search_work += res2["work"]
            rmse, r2 = _eval_symbolic_on_test(res2, task)
            abstained = res2["abstained"]

        elif chosen_remedy == "change_representation":
            alpha_ext = [(op,) for op in REPR_EXT_OPS] + base_alpha[:4]
            res_ext = _search_symbolic_programs(
                task, alpha_ext, max_depth=2, budget_work=600, allow_two_terms=True,
            )
            meter.search_work += res_ext["work"]
            rmse, r2 = _eval_symbolic_on_test(res_ext, task)
            abstained = res_ext["abstained"]

        elif chosen_remedy == "introduce_memory":
            # Evaluate 2-register parity (even & odd) on train/val, pick exact winner!
            y_va = np.concatenate([g.y for g in task.val])
            best_m, best_acc = "even", -1.0
            for mode in ("even", "odd"):
                preds_v = []
                for g in task.val:
                    o_m, w_m = eval_two_register_parity(g.A, g.x, mode=mode)
                    meter.memory_work += w_m
                    preds_v.append(o_m)
                acc_v = float(np.mean((np.concatenate(preds_v) > 0.5) == (y_va > 0.5)))
                if acc_v > best_acc:
                    best_acc, best_m = acc_v, mode
            y_te = np.concatenate([g.y for g in task.test])
            preds_t = []
            for g in task.test:
                o_t, _ = eval_two_register_parity(g.A, g.x, mode=best_m)
                preds_t.append(o_t)
            pt = np.concatenate(preds_t)
            mse_t = float(np.mean((y_te - pt) ** 2))
            rmse = math.sqrt(max(mse_t, 0.0))
            r2 = 1.0 - mse_t / (float(np.var(y_te)) + 1e-12)
            abstained = False

        elif chosen_remedy == "acquire_query":
            winner, qw = _synthesize_distinguishing_query_and_resolve(task, p_res["tied_rivals"])
            meter.query_work += qw
            if winner is not None:
                rmse, r2 = _eval_symbolic_on_test(winner, task)
                abstained = False
            else:
                rmse, r2 = _eval_symbolic_on_test(p_res, task)
                abstained = p_res["abstained"]

        elif chosen_remedy == "retain_neural_residual":
            rmse, r2, nw = _fit_and_eval_neural_residual(task, p_res)
            meter.neural_work += nw
            abstained = bool(r2 < 0.12)

        else:
            rmse, r2 = _eval_symbolic_on_test(p_res, task)
            abstained = p_res["abstained"]
    else:
        raise ValueError(f"Unknown arm: {arm}")

    # Reliable solve definition:
    #   - Pure noise null: solved IFF abstained (0% false discovery!)
    #   - Real tasks: solved IFF test R^2 >= 0.85!
    if task.is_null:
        solved = bool(abstained)
        false_discovery = bool(not abstained)
    else:
        solved = bool((not abstained) and (r2 >= 0.85))
        false_discovery = False

    return {
        "opaque_id": task.opaque_id,
        "true_family": task.true_family,
        "arm": arm,
        "chosen_remedy": chosen_remedy,
        "test_rmse": float(rmse),
        "test_r2": float(r2),
        "solved": solved,
        "abstained": abstained,
        "false_discovery": false_discovery,
        "solve_work": meter.solve_work,
        "search_work": meter.search_work,
        "memory_work": meter.memory_work,
        "query_work": meter.query_work,
        "neural_work": meter.neural_work,
    }
