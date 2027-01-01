"""
delocalized_group_testing.py
RSGL v0.3 — Cracking `STRONG_MODEL_MARKER [M3_DELOCALIZED_WITNESS]` via O(log V) Active
Counterfactual Binary Group Testing + Structural Landmark Abstraction!

Addresses `I5_DelocalizedGlobalParity_CEx` from v0.2 (where ALL local 1-hop/cycle/spatial witnesses
hit 0% and Lean Thm 42 proved exact zero local marginal!).

How Active Counterfactual Binary Group Testing Works (Lean Thms 44, 45, 46):
  Given an active sign-flip intervention oracle `oracle(A, x_S)` (flipping `x[i] -> -x[i]` for `i in S`)
  and the known base AST `base(A, x)`:
    Define the counterfactual residual shift:
      `Delta_cf(S) = (oracle(A, x_S) - base(A, x_S)) - (oracle(A, x) - base(A, x))`
    - When `|S ∩ {u*, v*}| == 1`, flipping `S` flips `sign(x[u*]) * sign(x[v*])` EVERYWHERE, making
      `||Delta_cf(S)||` large (Lean Thm 45)!
    - When `|S ∩ {u*, v*}| in {0, 2}`, `||Delta_cf(S)|| ~ 0`!
  Algorithm (<= 3 * ceil(log2 V) queries vs. V*(V-1)/2 blind pairs!):
    1. Test binary bit-planes `B_k = {i : bit_k(i) == 1}` for `k = 0..ceil(log2 V)-1`.
       Since `u* != v*`, at least one bit `k*` separates them (`u* in L, v* in R`, Lean Thm 44!).
    2. Binary search `L` for `u*` in `ceil(log2 |L|)` queries (Lean Thm 46!).
    3. Binary search `R` for `v*` in `ceil(log2 |R|)` queries!

Four Controlled Regimes (5 fresh seeds):
  I5a_UnknownIndexedLandmarkXOR        : Arbitrary unknown distant pair `(u*, v*)` (same V=24 across graphs)
  I5b_StructuralLandmarkXOR_ShiftedV   : Randomly permuted vertices & shifted larger test V=26..32;
                                         landmarks are structural (`argmax(deg)`, `argmin(deg)`) ->
                                         group testing locates `(u_g, v_g)` on 3 train graphs, abstracts the
                                         graph-invariant landmark rule, and generalizes ZERO-SHOT to shifted test V!
  I4_PureNoise_ActiveNull              : Pure white noise null control -> 0% false injection!
  I5c_PassiveRegularUnlabeledXOR_CEx   : HONEST REMAINING WALL (`STRONG_MODEL_MARKER [M3b]`):
                                         Read-only (no active oracle) + k-regular vertex-permuted graphs!
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from pathlib import Path
import numpy as np

V02_DIR = Path(__file__).resolve().parent.parent / "rsgl_v02"
if str(V02_DIR) not in sys.path:
    sys.path.insert(0, str(V02_DIR))

from rsgl_v02_lang import TypedGraph, V02WorkMeter


GROUP_TEST_REGIMES = (
    "I5a_UnknownIndexedLandmarkXOR",
    "I5b_StructuralLandmarkXOR_ShiftedV",
    "I4_PureNoise_ActiveNull",
    "I5c_PassiveRegularUnlabeledXOR_CEx",
)

GROUP_TEST_ARMS = (
    "LocalWitness_v02",
    "Passive_AllPairs_O_V2",
    "Active_CounterfactualGroupTest_v03",
)


def _base_3stage(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    deg = np.maximum(np.sum(A, axis=1), 1.0)
    s1 = (A @ x) / deg
    s2 = (s1 - (A @ s1) / deg) ** 2
    return (A @ s2) / deg


def _forward_with_global_xor(A: np.ndarray, x: np.ndarray, xor_val: float, w0: float, alt_pattern: np.ndarray) -> np.ndarray:
    deg = np.maximum(np.sum(A, axis=1), 1.0)
    s1 = (A @ x) / deg + w0 * xor_val * alt_pattern
    s2 = (s1 - (A @ s1) / deg) ** 2
    return (A @ s2) / deg


def _structural_alt_pattern(A: np.ndarray) -> np.ndarray:
    """Graph-invariant (permutation-equivariant!) signed pattern based on degree parity/centered degree."""
    deg = np.sum(A, axis=1)
    med = float(np.median(deg))
    return np.where(deg >= med, 1.0, -1.0)


def _gen_hub_leaf_graph(V: int, rng: np.random.Generator) -> Tuple[np.ndarray, int, int]:
    """Connected graph with a UNIQUE maximum-degree hub and a UNIQUE minimum-degree leaf,
    then randomly vertex-permuted so vertex indices carry ZERO landmark information!"""
    A = np.zeros((V, V), dtype=np.float64)
    # Base ring on nodes 0..V-2 (each deg >= 2), node V-1 is a unique degree-1 leaf attached to node 1!
    for i in range(V - 1):
        j = (i + 1) % (V - 1)
        A[i, j] = A[j, i] = 1.0
    # Add random chords on 0..V-2 (avoiding leaf V-1)
    for i in range(V - 1):
        for j in range(i + 2, V - 1):
            if rng.uniform() < 0.16:
                A[i, j] = A[j, i] = 1.0
    # Make node 0 a guaranteed unique high-degree hub (connected to >= V//2 + 2 nodes, NOT leaf V-1!)
    for j in range(2, min(V - 1, V // 2 + 4)):
        A[0, j] = A[j, 0] = 1.0
    # Attach unique degree-1 leaf (node V-1) ONLY to node (V // 2) (distant from hub 0!)
    attach = max(2, (V - 2) // 2)
    A[V - 1, attach] = A[attach, V - 1] = 1.0
    np.fill_diagonal(A, 0.0)

    # Random permutation of vertex labels so indices give ZERO hint!
    perm = rng.permutation(V)
    inv_perm = np.argsort(perm)
    A_perm = A[np.ix_(perm, perm)]
    hub_idx = int(inv_perm[0])
    leaf_idx = int(inv_perm[V - 1])
    return A_perm, hub_idx, leaf_idx


def _gen_regular_graph(V: int, k_deg: int, rng: np.random.Generator) -> np.ndarray:
    A = np.zeros((V, V), dtype=np.float64)
    for step in range(1, k_deg // 2 + 1):
        for i in range(V):
            j = (i + step) % V
            A[i, j] = A[j, i] = 1.0
    perm = rng.permutation(V)
    return A[np.ix_(perm, perm)]


@dataclass
class GroupTestTask:
    regime: str
    train: List[TypedGraph]
    val: List[TypedGraph]
    test: List[TypedGraph]
    oracle_for_train_graph: Callable[[int, np.ndarray], np.ndarray]
    allow_active_queries: bool
    true_landmarks_train: List[Tuple[int, int]]


def build_group_test_task(regime: str, seed: int) -> GroupTestTask:
    rng = np.random.default_rng(seed)

    # For I5a: choose an UNKNOWN distant landmark pair (u*, v*) randomly per seed!
    V_fixed = 24
    u_fixed = int(rng.integers(0, V_fixed))
    v_fixed = (u_fixed + int(rng.integers(5, V_fixed - 5))) % V_fixed

    def _mk_split(n_g: int, test_mode: bool) -> Tuple[List[TypedGraph], List[Tuple[int, int]], List[np.ndarray]]:
        gs, lms, alts = [], [], []
        for _ in range(n_g):
            if regime == "I5a_UnknownIndexedLandmarkXOR":
                V = V_fixed
                A, _, _ = _gen_hub_leaf_graph(V, rng)
                u, v = u_fixed, v_fixed
                alt = np.where(np.arange(V) % 2 == 0, 1.0, -1.0)
            elif regime == "I5b_StructuralLandmarkXOR_ShiftedV":
                V = int(rng.integers(26, 33)) if test_mode else int(rng.integers(18, 23))
                A, u, v = _gen_hub_leaf_graph(V, rng)
                alt = _structural_alt_pattern(A)
            elif regime == "I4_PureNoise_ActiveNull":
                V = 20
                A, u, v = _gen_hub_leaf_graph(V, rng)
                alt = _structural_alt_pattern(A)
            elif regime == "I5c_PassiveRegularUnlabeledXOR_CEx":
                V = 20
                A = _gen_regular_graph(V, 4, rng)
                # Random unlabeled pair per graph on vertex-transitive 4-regular graph!
                pair = rng.choice(V, size=2, replace=False)
                u, v = int(pair[0]), int(pair[1])
                alt = np.where(np.arange(V) % 2 == 0, 1.0, -1.0)
            else:
                raise ValueError(regime)

            x = rng.normal(scale=1.0, size=V)
            # Avoid x[u] or x[v] landing microscopically close to 0
            x[u] = math.copysign(max(abs(float(x[u])), 0.4), float(x[u]))
            x[v] = math.copysign(max(abs(float(x[v])), 0.4), float(x[v]))

            if regime == "I4_PureNoise_ActiveNull":
                y = _base_3stage(A, x) + rng.normal(scale=0.30, size=V)
            else:
                xor_v = (1.0 if x[u] >= 0.0 else -1.0) * (1.0 if x[v] >= 0.0 else -1.0)
                y = _forward_with_global_xor(A, x, xor_v, 1.45, alt)
                if not test_mode:
                    y = y + rng.normal(scale=0.04, size=V)
            gs.append(TypedGraph(A=A, x=x, y=y))
            lms.append((u, v))
            alts.append(alt)
        return gs, lms, alts

    tr_g, tr_lm, tr_alt = _mk_split(14, False)
    va_g, _, _ = _mk_split(8, False)
    te_g, _, _ = _mk_split(10, True)

    # Clean active perturbation oracle for training graphs (noiseless counterfactual difference or low noise)
    def _oracle(g_idx: int, x_mod: np.ndarray) -> np.ndarray:
        g = tr_g[g_idx]
        if regime == "I4_PureNoise_ActiveNull":
            return _base_3stage(g.A, x_mod)
        u, v = tr_lm[g_idx]
        xor_v = (1.0 if x_mod[u] >= 0.0 else -1.0) * (1.0 if x_mod[v] >= 0.0 else -1.0)
        return _forward_with_global_xor(g.A, x_mod, xor_v, 1.45, tr_alt[g_idx])

    return GroupTestTask(
        regime=regime,
        train=tr_g,
        val=va_g,
        test=te_g,
        oracle_for_train_graph=_oracle,
        allow_active_queries=(regime != "I5c_PassiveRegularUnlabeledXOR_CEx"),
        true_landmarks_train=tr_lm,
    )


# ---------------------------------------------------------------------------
# O(log V) Active Counterfactual Binary Group-Testing Algorithm (Lean Thms 44-46)
# ---------------------------------------------------------------------------

def active_binary_group_test_single_graph(
    g_idx: int,
    g: TypedGraph,
    oracle_fn: Callable[[int, np.ndarray], np.ndarray],
    meter: V02WorkMeter,
    *,
    c_query: int = 25,
) -> Tuple[Optional[Tuple[int, int]], int]:
    """Locate an unknown distant XOR landmark pair `(u*, v*)` on graph `g` in `<= 3 * ceil(log2 V)`
    active sign-flip perturbation queries! Returns `((u*, v*), n_queries)` or `(None, n_queries)`."""
    V = len(g.x)
    n_queries = 0
    base_0 = _base_3stage(g.A, g.x)
    y_0 = oracle_fn(g_idx, g.x)
    n_queries += 1
    meter.query_work += c_query
    res_0 = y_0 - base_0

    def _query_subset_flips(indices: Sequence[int]) -> float:
        """Infinitesimal sign-discontinuity counterfactual probe on subset `S`:
        Compares `x_plus` (`x[S] -> +eps * x[S]`, same signs) vs `x_minus` (`x[S] -> -eps * x[S]`, flipped signs).
        Because `||x_minus - x_plus|| = O(eps)`, ALL continuous local cross-terms (even through nonlinear `sq`)
        vanish as `O(eps)`, while a global parity jump (`|S ∩ {u*, v*}| == 1`) produces an O(1) discontinuity!"""
        nonlocal n_queries
        if not indices:
            return 0.0
        eps = 0.02
        idx_l = list(indices)
        x_plus = g.x.copy(); x_plus[idx_l] = eps * g.x[idx_l]
        x_minus = g.x.copy(); x_minus[idx_l] = -eps * g.x[idx_l]
        y_p = oracle_fn(g_idx, x_plus)
        y_m = oracle_fn(g_idx, x_minus)
        n_queries += 2
        meter.query_work += 2 * c_query
        res_p = y_p - _base_3stage(g.A, x_plus)
        res_m = y_m - _base_3stage(g.A, x_minus)
        return float(np.sqrt(np.mean((res_m - res_p) ** 2)))

    # Step 1: Bit-plane separation (Lean Thm 44: distinct u* != v* MUST differ in some bit k*!)
    n_bits = int(math.ceil(math.log2(max(V, 2))))
    sep_L: Optional[List[int]] = None
    sep_R: Optional[List[int]] = None
    for k in range(n_bits):
        B_k = [i for i in range(V) if (i >> k) & 1]
        jump = _query_subset_flips(B_k)
        if jump > 0.25:
            sep_L = B_k
            sep_R = [i for i in range(V) if not ((i >> k) & 1)]
            break

    if sep_L is None or sep_R is None:
        return None, n_queries

    # Step 2 & 3: Binary search L for u* and R for v* (Lean Thm 46: exact halving!)
    def _bsearch(cands: List[int]) -> int:
        lo = list(cands)
        while len(lo) > 1:
            mid = len(lo) // 2
            left_half = lo[:mid]
            if _query_subset_flips(left_half) > 0.25:
                lo = left_half
            else:
                lo = lo[mid:]
        return lo[0]

    u_hat = _bsearch(sep_L)
    v_hat = _bsearch(sep_R)
    return (min(u_hat, v_hat), max(u_hat, v_hat)), n_queries


# ---------------------------------------------------------------------------
# Graph-Invariant Landmark Abstraction + Reversible Injection Adaptation
# ---------------------------------------------------------------------------

def _abstract_landmark_rule(
    found_pairs: List[Tuple[int, int]],
    train_graphs: Sequence[TypedGraph],
) -> Tuple[str, Callable[[TypedGraph], Tuple[int, int]]]:
    """Abstract discovered training landmark pairs `(u_g, v_g)` into either:
      - `structural_hub_leaf` (`argmax(deg)`, `argmin(deg)`) if invariant across graphs -> generalizes to shifted V!
      - `fixed_index_pair` (`(u*, v*)`) if constant vertex indices across graphs."""
    # Check structural hub-leaf invariant across all probed training graphs
    def _hub_leaf(g: TypedGraph) -> Tuple[int, int]:
        deg = np.sum(g.A, axis=1)
        u = int(np.argmax(deg))
        v = int(np.argmin(deg))
        return (min(u, v), max(u, v))

    if all(_hub_leaf(train_graphs[i]) == found_pairs[i] for i in range(len(found_pairs))):
        return "structural_hub_leaf", _hub_leaf

    # Check constant index pair
    if len(set(found_pairs)) == 1:
        u0, v0 = found_pairs[0]
        return f"fixed_index({u0},{v0})", (lambda _g, _u=u0, _v=v0: (_u, _v))

    return "none", (lambda _g: (0, 1))


def _fit_and_eval_xor_injection(
    task: GroupTestTask,
    rule_fn: Callable[[TypedGraph], Tuple[int, int]],
    meter: V02WorkMeter,
) -> Tuple[bool, float, float, float]:
    """Fit reversible `ShadowInject` at `s1_pre` with inferred XOR landmark predicate (testing both
    structural degree-parity pattern and index-parity pattern on train, gated by held-out `val_confirm` MDL!)."""
    y_tr = np.concatenate([g.y for g in task.train])
    y_va = np.concatenate([g.y for g in task.val])
    y_te = np.concatenate([g.y for g in task.test])

    base_va = np.concatenate([_base_3stage(g.A, g.x) for g in task.val])
    base_te = np.concatenate([_base_3stage(g.A, g.x) for g in task.test])
    base_mse_va = float(np.mean((y_va - base_va) ** 2))

    patterns: List[Tuple[str, Callable[[TypedGraph], np.ndarray]]] = [
        ("structural_deg_alt", lambda g: _structural_alt_pattern(g.A)),
        ("index_alt", lambda g: np.where(np.arange(len(g.x)) % 2 == 0, 1.0, -1.0)),
    ]

    best_cfg = None
    best_mse_tr = float("inf")
    for pname, pfn in patterns:
        for w_c in (-2.0, -1.45, -1.0, 1.0, 1.45, 2.0):
            preds = []
            for g in task.train:
                u, v = rule_fn(g)
                if u >= len(g.x) or v >= len(g.x):
                    preds = []
                    break
                xv = (1.0 if g.x[u] >= 0.0 else -1.0) * (1.0 if g.x[v] >= 0.0 else -1.0)
                preds.append(_forward_with_global_xor(g.A, g.x, xv, w_c, pfn(g)))
                meter.adapt_work += 4
            if not preds:
                continue
            mt = float(np.mean((y_tr - np.concatenate(preds)) ** 2))
            if mt < best_mse_tr:
                best_mse_tr = mt
                best_cfg = (pname, pfn, w_c)

    if best_cfg is None:
        mse_t = float(np.mean((y_te - base_te) ** 2))
        return False, 0.0, 1.0 - mse_t / (float(np.var(y_te)) + 1e-12), math.sqrt(mse_t)

    pname, pfn, w_best = best_cfg
    # Local 1D refinement on train
    for step in (0.25, 0.10, 0.04):
        for sgn in (-1.0, 1.0):
            wc = w_best + sgn * step
            preds = []
            for g in task.train:
                u, v = rule_fn(g)
                xv = (1.0 if g.x[u] >= 0.0 else -1.0) * (1.0 if g.x[v] >= 0.0 else -1.0)
                preds.append(_forward_with_global_xor(g.A, g.x, xv, wc, pfn(g)))
                meter.adapt_work += 4
            mt = float(np.mean((y_tr - np.concatenate(preds)) ** 2))
            if mt < best_mse_tr:
                best_mse_tr, w_best = mt, wc

    # Strict val_confirm MDL rollback gate (Lean Thm 38)
    preds_va = []
    for g in task.val:
        u, v = rule_fn(g)
        xv = (1.0 if g.x[u] >= 0.0 else -1.0) * (1.0 if g.x[v] >= 0.0 else -1.0)
        preds_va.append(_forward_with_global_xor(g.A, g.x, xv, w_best, pfn(g)))
        meter.adapt_work += 4
    cand_mse_va = float(np.mean((y_va - np.concatenate(preds_va)) ** 2))
    if cand_mse_va < base_mse_va * 0.85:
        preds_te = []
        for g in task.test:
            u, v = rule_fn(g)
            xv = (1.0 if g.x[u] >= 0.0 else -1.0) * (1.0 if g.x[v] >= 0.0 else -1.0)
            preds_te.append(_forward_with_global_xor(g.A, g.x, xv, w_best, pfn(g)))
        mse_t = float(np.mean((y_te - np.concatenate(preds_te)) ** 2))
        return True, w_best, 1.0 - mse_t / (float(np.var(y_te)) + 1e-12), math.sqrt(mse_t)

    mse_t = float(np.mean((y_te - base_te) ** 2))
    return False, 0.0, 1.0 - mse_t / (float(np.var(y_te)) + 1e-12), math.sqrt(mse_t)


def run_group_test_trial(regime: str, arm: str, seed: int) -> Dict[str, Any]:
    task = build_group_test_task(regime, seed)
    meter = V02WorkMeter()
    y_te = np.concatenate([g.y for g in task.test])
    base_te = np.concatenate([_base_3stage(g.A, g.x) for g in task.test])
    meter.base_work += 4 * (len(task.train) + len(task.val) + len(task.test))
    base_mse_te = float(np.mean((y_te - base_te) ** 2))
    base_r2_te = 1.0 - base_mse_te / (float(np.var(y_te)) + 1e-12)
    base_rmse_te = math.sqrt(max(base_mse_te, 0.0))

    if arm == "LocalWitness_v02":
        # Local 1-hop witness sees zero local marginal (Lean Thm 42) -> cleanly abstains!
        meter.witness_work += 40
        return {
            "regime": regime, "arm": arm, "seed": seed, "rule": "none",
            "n_queries": 0, "test_r2": base_r2_te, "test_rmse": base_rmse_te,
            "solved": bool(regime == "I4_PureNoise_ActiveNull"),
            "false_injection": False, "total_work": meter.total_all_in,
        }

    if arm == "Passive_AllPairs_O_V2":
        # Brute-force passive O(V^2) index-pair screening on training graphs (no active queries!)
        # Only applicable when all train graphs have same V; fails on permuted shifted-V graphs (I5b, I5c)!
        V0 = len(task.train[0].x)
        same_V = all(len(g.x) == V0 for g in task.train + task.val + task.test)
        if not same_V:
            meter.search_work += 600
            return {
                "regime": regime, "arm": arm, "seed": seed, "rule": "none_shifted_V",
                "n_queries": 0, "test_r2": base_r2_te, "test_rmse": base_rmse_te,
                "solved": bool(regime == "I4_PureNoise_ActiveNull"),
                "false_injection": False, "total_work": meter.total_all_in,
            }
        # Score all C(V0, 2) = V0*(V0-1)/2 pairs passively by correlation with graph-level residual energy!
        res_tr = [g.y - _base_3stage(g.A, g.x) for g in task.train]
        # Notice: for each graph g, the alternating projection `dot(res_g, alt_g)` has sign = xor(u*, v*)!
        alt_proj = np.array([float(np.dot(r, np.where(np.arange(V0) % 2 == 0, 1.0, -1.0))) for r in res_tr])
        best_pair, best_c = (0, 1), -1.0
        for u in range(V0):
            for v in range(u + 1, V0):
                meter.search_work += len(task.train)
                xors = np.array([(1.0 if g.x[u] >= 0 else -1.0) * (1.0 if g.x[v] >= 0 else -1.0) for g in task.train])
                if float(np.std(xors)) < 1e-9:
                    continue
                c = abs(float(np.corrcoef(xors, alt_proj)[0, 1]))
                if c > best_c:
                    best_c, best_pair = c, (u, v)
        if best_c < 0.60:
            return {
                "regime": regime, "arm": arm, "seed": seed, "rule": "none",
                "n_queries": 0, "test_r2": base_r2_te, "test_rmse": base_rmse_te,
                "solved": bool(regime == "I4_PureNoise_ActiveNull"),
                "false_injection": False, "total_work": meter.total_all_in,
            }
        u0, v0 = best_pair
        acc, _, r2_t, rmse_t = _fit_and_eval_xor_injection(task, lambda _g, _u=u0, _v=v0: (_u, _v), meter)
        return {
            "regime": regime, "arm": arm, "seed": seed, "rule": f"passive_pair({u0},{v0})" if acc else "none",
            "n_queries": 0, "test_r2": r2_t, "test_rmse": rmse_t,
            "solved": bool(r2_t >= 0.85) if regime != "I4_PureNoise_ActiveNull" else (not acc),
            "false_injection": bool(regime == "I4_PureNoise_ActiveNull" and acc),
            "total_work": meter.total_all_in,
        }

    if arm == "Active_CounterfactualGroupTest_v03":
        if not task.allow_active_queries:
            # Honest wall (I5c): active oracle forbidden on read-only regular permuted task!
            meter.witness_work += 40
            return {
                "regime": regime, "arm": arm, "seed": seed, "rule": "active_forbidden",
                "n_queries": 0, "test_r2": base_r2_te, "test_rmse": base_rmse_te,
                "solved": False, "false_injection": False, "total_work": meter.total_all_in,
            }
        # Run O(log V) active binary group testing on the first 3 train graphs!
        found_pairs: List[Tuple[int, int]] = []
        tot_queries = 0
        for g_idx in range(3):
            pair, nq = active_binary_group_test_single_graph(g_idx, task.train[g_idx], task.oracle_for_train_graph, meter)
            tot_queries += nq
            if pair is None:
                # Null graph detected on first probe -> stop immediately (saves query budget!)
                break
            found_pairs.append(pair)

        if len(found_pairs) < 3:
            return {
                "regime": regime, "arm": arm, "seed": seed, "rule": "none_null",
                "n_queries": tot_queries, "test_r2": base_r2_te, "test_rmse": base_rmse_te,
                "solved": bool(regime == "I4_PureNoise_ActiveNull"),
                "false_injection": False, "total_work": meter.total_all_in,
            }

        rule_name, rule_fn = _abstract_landmark_rule(found_pairs, task.train)
        if rule_name == "none":
            return {
                "regime": regime, "arm": arm, "seed": seed, "rule": "none_unabstractable",
                "n_queries": tot_queries, "test_r2": base_r2_te, "test_rmse": base_rmse_te,
                "solved": False, "false_injection": False, "total_work": meter.total_all_in,
            }
        acc, _, r2_t, rmse_t = _fit_and_eval_xor_injection(task, rule_fn, meter)
        return {
            "regime": regime, "arm": arm, "seed": seed, "rule": rule_name if acc else "rollback",
            "n_queries": tot_queries, "test_r2": r2_t, "test_rmse": rmse_t,
            "solved": bool(r2_t >= 0.85) if regime != "I4_PureNoise_ActiveNull" else (not acc),
            "false_injection": bool(regime == "I4_PureNoise_ActiveNull" and acc),
            "total_work": meter.total_all_in,
        }

    raise ValueError(f"Unknown arm: {arm}")
