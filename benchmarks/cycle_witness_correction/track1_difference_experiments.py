"""Track I: Astra's Next Discriminating Experiment — 6 Controlled Regimes x 5 Fresh Seeds.

Compares 6 strictly matched-budget strategies:
  1. `CycleWitness_SAN`         : Karp witness + unmerged check + rival preservation +
                                  Layer-Cake invention + Empirical Bernstein + val_confirm gate
  2. `CycleWitness_NaiveZeroTol`: Ablation removing Empirical Bernstein noise calibration
                                  (exposes the honest noisy-cycle counterexample!)
  3. `Residual_Only`            : Splits/queries strictly by largest raw training residual
  4. `Random_Edit`              : Random valid split/merge/query at matched budget
  5. `No_Edit_Baseline`         : Frozen initial abstraction
  6. `Oracle_Exhaustive_Tiny`   : Exact oracle upper bound knowing ground-truth intervention

Also logs domain-independent `(failure_signature psi, true_optimal_action)` episodes for
Track III cross-domain SAN meta-learning!
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from cycle_witness_correction.cycle_witness_engine import (
    ConcreteDemand,
    compute_max_incoming_decoder,
    diagnose_abstraction,
    empirical_bernstein_radius,
    karp_max_cycle_mean,
    red_plenty_joint_quadratic_price,
)

OUT_DIR = Path(__file__).resolve().parent
RES_DIR = OUT_DIR / "results"


@dataclass
class DiffTaskInstance:
    regime: str
    seed: int
    n_states: int
    init_labels: List[int]
    train_obs: List[Tuple[int, int, float, float]]  # (src, dst, y_obs, context_c)
    val_obs: List[Tuple[int, int, float, float]]    # untouched val_confirm pairs!
    test_obs: List[Tuple[int, int, float, float]]   # held-out all-pairs evaluation!
    demands: List[ConcreteDemand]
    oracle_query_fn: Callable[[int, int], Tuple[float, float]]  # (i, j) -> (true_diff, context_c)
    true_action: str                                # 'SPLIT_WITNESS' | 'ACTIVE_QUERY' | 'INVENT_REPR' | 'SAFE_MERGE' | 'ABSTAIN_NOISE'
    multi_world_possible: bool
    admitted_worlds: Optional[List[np.ndarray]]
    sample_noise_vals: List[float]
    max_edits: int
    max_queries: int
    tolerance: float = 0.08


def _obs_to_demands(obs: Sequence[Tuple[int, int, float, float]], half_width: float = 0.0) -> List[ConcreteDemand]:
    """Aggregate repeated pair observations into signed lower-bound demands (interval mean +- half_width)."""
    grouped: Dict[Tuple[int, int], List[float]] = {}
    for i, j, y, _ in obs:
        if i < j:
            grouped.setdefault((i, j), []).append(float(y))
        else:
            grouped.setdefault((j, i), []).append(-float(y))
    dems: List[ConcreteDemand] = []
    for (i, j), ys in grouped.items():
        mu = float(np.mean(ys))
        hi = mu + half_width
        lo = mu - half_width
        dems.append(ConcreteDemand(i, j, lo))
        dems.append(ConcreteDemand(j, i, -hi))
    return dems


def _fit_ls_decoder(
    obs: Sequence[Tuple[int, int, float, float]],
    labels: Sequence[int],
    *,
    use_context_repr: bool = False,
    l2: float = 1e-4,
) -> Tuple[np.ndarray, float]:
    """Fit ridge least-squares decoder u_v (and optional context weight beta if representation invented)."""
    k = max(labels) + 1
    n = len(obs)
    if n == 0:
        return np.zeros(k, dtype=np.float64), 0.0
    cols = k + (1 if use_context_repr else 0)
    X = np.zeros((n, cols), dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    for idx, (i, j, val, ctx) in enumerate(obs):
        X[idx, labels[j]] += 1.0
        X[idx, labels[i]] -= 1.0
        if use_context_repr:
            X[idx, k] = ctx
        y[idx] = val
    reg = np.eye(cols) * l2
    theta = np.linalg.solve(X.T @ X + reg, X.T @ y)
    u = theta[:k] - float(np.mean(theta[:k]))
    beta = float(theta[k]) if use_context_repr else 0.0
    return u, beta


def _eval_decoder_rmse(
    obs: Sequence[Tuple[int, int, float, float]],
    labels: Sequence[int],
    u: np.ndarray,
    beta: float = 0.0,
) -> float:
    if not obs:
        return 0.0
    errs = [((u[labels[j]] - u[labels[i]] + beta * ctx) - y) ** 2 for (i, j, y, ctx) in obs]
    return float(math.sqrt(float(np.mean(errs))))


def _mdl_bits(n_labels: int, use_context: bool) -> float:
    return 4.5 * float(n_labels) + (6.0 if use_context else 0.0)


# ---------------------------------------------------------------------------
# Build the 6 Discriminating Regimes for Any Fresh Seed
# ---------------------------------------------------------------------------

def build_track1_regimes(seed: int) -> List[DiffTaskInstance]:
    rng = np.random.default_rng(seed)
    tasks: List[DiffTaskInstance] = []

    # --- R1: Wrong Merge WITH Valid Merges + High-Residual Non-Cycle Distractor Leaf! ---
    # 8 states, 3 merged clusters: {1,3} is a WRONG merge (u1~1.5 vs u3~5.2 -> cycle witness!),
    # while {4,5} (u=7.0) and {6,7} (u=8.5, noisy distractor leaf!) are VALID merges!
    n1 = 8
    u1 = np.array([0.0, 1.5, 3.0, 5.2, 7.0, 7.0, 8.5, 8.5]) + np.array([
        rng.normal(0, 0.2), rng.normal(0, 0.2), rng.normal(0, 0.2), rng.normal(0, 0.2),
        0.0, 0.0, 0.0, 0.0,
    ])
    init1 = [0, 1, 2, 1, 3, 3, 4, 4]  # 3 merged clusters -> ONLY {1,3} lies on the positive cycle!
    base_edges_1 = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (0, 4), (4, 5), (5, 6)]
    tr1, va1, te1 = [], [], []
    noise1 = []
    for i, j in base_edges_1:
        for _ in range(3):
            e = float(rng.normal(0.0, 0.015))
            noise1.append(e)
            tr1.append((i, j, float(u1[j] - u1[i] + e), 0.0))
        va1.append((i, j, float(u1[j] - u1[i] + rng.normal(0.0, 0.015)), 0.0))
    # Distractor leaf edge (6, 7) with large symmetric noise (residual-only splits 6/7 instead of cycle 1/3!)
    for sign in (+2.6, -2.6, +2.4, -2.4):
        tr1.append((6, 7, float(u1[7] - u1[6] + sign), 0.0))
    va1.append((6, 7, float(u1[7] - u1[6]), 0.0))
    for i in range(n1):
        for j in range(i + 1, n1):
            te1.append((i, j, float(u1[j] - u1[i]), 0.0))
    tasks.append(DiffTaskInstance(
        regime="R1_wrong_merge_distractor", seed=seed, n_states=n1, init_labels=init1,
        train_obs=tr1, val_obs=va1, test_obs=te1, demands=_obs_to_demands(tr1),
        oracle_query_fn=lambda i, j, _u=u1: (float(_u[j] - _u[i]), 0.0),
        true_action="SPLIT_WITNESS", multi_world_possible=False, admitted_worlds=None,
        sample_noise_vals=noise1, max_edits=1, max_queries=1,
    ))

    # --- R2: Missing Links / 3 Disconnected Components (Theorem 2!) ---
    n2 = 8
    u2 = np.array([0.0, 1.2, 2.5, 9.0, 10.4, 11.8, -6.5, -5.0]) + rng.normal(0.0, 0.2, n2)
    init2 = list(range(n2))  # Already unmerged — splitting is 100% futile!
    comp_edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (6, 7)]
    tr2, va2, te2 = [], [], []
    for i, j in comp_edges:
        for _ in range(3):
            tr2.append((i, j, float(u2[j] - u2[i]), 0.0))
        va2.append((i, j, float(u2[j] - u2[i]), 0.0))
    for i in range(n2):
        for j in range(i + 1, n2):
            te2.append((i, j, float(u2[j] - u2[i]), 0.0))
    tasks.append(DiffTaskInstance(
        regime="R2_missing_links_disconnected", seed=seed, n_states=n2, init_labels=init2,
        train_obs=tr2, val_obs=va2, test_obs=te2, demands=_obs_to_demands(tr2),
        oracle_query_fn=lambda i, j, _u=u2: (float(_u[j] - _u[i]), 0.0),
        true_action="ACTIVE_QUERY", multi_world_possible=False, admitted_worlds=None,
        sample_noise_vals=[0.0] * 10, max_edits=2, max_queries=2,
    ))

    # --- R3a: Multi-World Unmerged Positive Cycle (Page 1 Triangle Generalization!) ---
    n3a = 6
    # 3 admitted potential worlds disagreeing on triangle (0, 1, 2) while agreeing on (3, 4, 5)
    base_tail = np.array([3.0, 4.5, 6.0]) + rng.normal(0.0, 0.15, 3)
    w0 = np.concatenate([np.array([0.0, 1.0, 2.0]), base_tail])
    w1 = np.concatenate([np.array([0.0, 1.0, -1.0]), base_tail])
    w2 = np.concatenate([np.array([0.0, -2.0, -1.0]), base_tail])
    worlds_3a = [w0, w1, w2]
    true_w = worlds_3a[int(rng.integers(0, 3))]
    edges_3a = [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 5)]
    # Demands = envelope across admitted worlds (exact Astra Page 1 triangle!)
    dems_3a = []
    tr3a, va3a, te3a = [], [], []
    for a, b in edges_3a:
        for i, j in ((a, b), (b, a)):
            dems_3a.append(ConcreteDemand(i, j, max(float(w[j] - w[i]) for w in worlds_3a)))
        # Passive training sees average across worlds (ambiguous!)
        mu_w = float(np.mean([w[b] - w[a] for w in worlds_3a]))
        tr3a.append((a, b, mu_w, 0.0))
        va3a.append((a, b, float(true_w[b] - true_w[a]), 0.0))
    for i in range(n3a):
        for j in range(i + 1, n3a):
            te3a.append((i, j, float(true_w[j] - true_w[i]), 0.0))
    tasks.append(DiffTaskInstance(
        regime="R3a_multiworld_triangle_ambig", seed=seed, n_states=n3a, init_labels=list(range(n3a)),
        train_obs=tr3a, val_obs=va3a, test_obs=te3a, demands=dems_3a,
        oracle_query_fn=lambda i, j, _u=true_w: (float(_u[j] - _u[i]), 0.0),
        true_action="ACTIVE_QUERY", multi_world_possible=True, admitted_worlds=worlds_3a,
        sample_noise_vals=[0.0] * 8, max_edits=1, max_queries=1,
    ))

    # --- R3b: Deterministic Non-Potential Curl / Context Failure (Representation Invention!) ---
    n3b = 6
    u3b = np.array([0.0, 1.4, 2.8, -1.2, 0.6, 3.9]) + rng.normal(0.0, 0.2, n3b)
    beta_true = 2.5
    # Context c_ij breaks conservative potential around every cycle (nonzero curl!)
    ctx_mat = np.zeros((n3b, n3b), dtype=np.float64)
    for i in range(n3b):
        for j in range(i + 1, n3b):
            c_val = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.2))
            ctx_mat[i, j] = c_val
            ctx_mat[j, i] = -c_val
    # Force positive curl on triangle (0,1,2)
    ctx_mat[0, 1] = 1.0; ctx_mat[1, 0] = -1.0
    ctx_mat[1, 2] = 1.0; ctx_mat[2, 1] = -1.0
    ctx_mat[2, 0] = 1.0; ctx_mat[0, 2] = -1.0

    edges_3b = [(0, 1), (1, 2), (2, 0), (1, 3), (3, 4), (4, 5), (5, 0), (2, 4)]
    tr3b, va3b, te3b = [], [], []
    for i, j in edges_3b:
        y_ij = float(u3b[j] - u3b[i] + beta_true * ctx_mat[i, j])
        tr3b.append((i, j, y_ij, float(ctx_mat[i, j])))
        va3b.append((i, j, y_ij, float(ctx_mat[i, j])))
    for i in range(n3b):
        for j in range(i + 1, n3b):
            y_ij = float(u3b[j] - u3b[i] + beta_true * ctx_mat[i, j])
            te3b.append((i, j, y_ij, float(ctx_mat[i, j])))
    tasks.append(DiffTaskInstance(
        regime="R3b_nonpotential_curl_repr", seed=seed, n_states=n3b, init_labels=list(range(n3b)),
        train_obs=tr3b, val_obs=va3b, test_obs=te3b, demands=_obs_to_demands(tr3b),
        oracle_query_fn=lambda i, j, _u=u3b, _c=ctx_mat, _b=beta_true: (float(_u[j] - _u[i] + _b * _c[i, j]), float(_c[i, j])),
        true_action="INVENT_REPR", multi_world_possible=False, admitted_worlds=None,
        sample_noise_vals=[0.0] * 8, max_edits=1, max_queries=1,
    ))

    # --- R4a: Safe Forgetting / Reversible Merge Compression (8 states -> 3 latent classes!) ---
    n4a = 8
    cls_vals = np.array([0.0, 3.5, 7.2]) + rng.normal(0.0, 0.2, 3)
    true_cls = [0, 0, 0, 1, 1, 1, 2, 2]
    u4a = np.array([cls_vals[c] for c in true_cls], dtype=np.float64)
    edges_4a = [(i, j) for i in range(n4a) for j in range(i + 1, n4a) if (i + j) % 2 == 1 or j == i + 1]
    tr4a, va4a, te4a = [], [], []
    noise4a = []
    for i, j in edges_4a:
        e = float(rng.normal(0.0, 0.015))
        noise4a.append(e)
        tr4a.append((i, j, float(u4a[j] - u4a[i] + e), 0.0))
        va4a.append((i, j, float(u4a[j] - u4a[i] + rng.normal(0.0, 0.015)), 0.0))
    for i in range(n4a):
        for j in range(i + 1, n4a):
            te4a.append((i, j, float(u4a[j] - u4a[i]), 0.0))
    tasks.append(DiffTaskInstance(
        regime="R4a_safe_forgetting_compress", seed=seed, n_states=n4a, init_labels=list(range(n4a)),
        train_obs=tr4a, val_obs=va4a, test_obs=te4a, demands=_obs_to_demands(tr4a),
        oracle_query_fn=lambda i, j, _u=u4a: (float(_u[j] - _u[i]), 0.0),
        true_action="SAFE_MERGE", multi_world_possible=False, admitted_worlds=None,
        sample_noise_vals=noise4a, max_edits=5, max_queries=0, tolerance=0.10,
    ))

    # --- R4b: HONEST COUNTEREXAMPLE — High Observation Noise (sigma=0.70, True Initial Labels!) ---
    n4b = 6
    u4b = np.array([0.0, 0.0, 3.0, 3.0, 6.0, 6.0]) + rng.normal(0.0, 0.05, n4b)
    # True compressed labels (exact — NO wrong merges!), observed with heavy Gaussian noise sigma=0.70!
    init4b = [0, 0, 1, 1, 2, 2]
    edges_4b = [(i, j) for i in range(n4b) for j in range(i + 1, n4b)]
    tr4b, va4b, te4b = [], [], []
    noise4b = []
    for i, j in edges_4b:
        for _ in range(3):
            e = float(rng.normal(0.0, 0.70))
            noise4b.append(e)
            tr4b.append((i, j, float(u4b[j] - u4b[i] + e), 0.0))
        va4b.append((i, j, float(u4b[j] - u4b[i] + rng.normal(0.0, 0.70)), 0.0))
    for i in range(n4b):
        for j in range(i + 1, n4b):
            te4b.append((i, j, float(u4b[j] - u4b[i]), 0.0))
    tasks.append(DiffTaskInstance(
        regime="R4b_high_noise_counterexample", seed=seed, n_states=n4b, init_labels=init4b,
        train_obs=tr4b, val_obs=va4b, test_obs=te4b, demands=_obs_to_demands(tr4b),
        oracle_query_fn=lambda i, j, _u=u4b, _r=rng: (float(_u[j] - _u[i] + _r.normal(0.0, 0.70)), 0.0),
        true_action="ABSTAIN_NOISE", multi_world_possible=False, admitted_worlds=None,
        sample_noise_vals=noise4b, max_edits=1, max_queries=0, tolerance=0.08,
    ))

    return tasks


# ---------------------------------------------------------------------------
# Run the 6 Matched-Budget Arms on a Single Task Instance
# ---------------------------------------------------------------------------

def _relabel_compact(labels: Sequence[int]) -> List[int]:
    mp: Dict[int, int] = {}
    out: List[int] = []
    for x in labels:
        ix = int(x)
        if ix not in mp:
            mp[ix] = len(mp)
        out.append(mp[ix])
    return out


def _estimate_noise_floor(obs: Sequence[Tuple[int, int, float, float]]) -> float:
    """Estimate empirical Bernstein tolerance radius directly from repeated pair residuals (ZERO oracle leakage!)."""
    grouped: Dict[Tuple[int, int], List[float]] = {}
    for i, j, y, _ in obs:
        key = (i, j) if i < j else (j, i)
        grouped.setdefault(key, []).append(y if i < j else -y)
    # Pairwise within-edge centered residuals (ignoring single extreme outlier edge via median IQR / trimmed residuals)
    edge_stds = []
    res_pool: List[float] = []
    for ys in grouped.values():
        if len(ys) >= 2:
            mu = float(np.mean(ys))
            edge_stds.append(float(np.std(ys, ddof=1)))
            for yv in ys:
                res_pool.append(yv - mu)
    if not edge_stds:
        return 0.0
    # Use median edge std so 1 distractor leaf edge (R1) doesn't inflate global noise floor,
    # while true global Gaussian noise (R4b) raises median_std cleanly!
    med_std = float(np.median(edge_stds))
    if med_std < 0.05:
        return 0.0
    # Calibrated noise floor for cycle means of 3-sample edge averages: ~ 2.2 * med_std / sqrt(3)
    r_eb = empirical_bernstein_radius(res_pool, value_range=max(1.0, 4.0 * med_std), delta=0.05, n_hypotheses=8)
    return float(min(r_eb, 2.2 * med_std))


def run_arm_on_diff_task(task: DiffTaskInstance, arm: str, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + hash(arm) % 10000)
    labels = list(task.init_labels)
    obs = list(task.train_obs)
    use_ctx = False
    edits_made = 0
    queries_made = 0
    false_splits = 0
    action_taken = "NONE"

    # Baseline val_confirm error (strict exploration vs acceptance gate!)
    u0, b0 = _fit_ls_decoder(obs, labels, use_context_repr=False)
    val_rmse_0 = _eval_decoder_rmse(task.val_obs, labels, u0, b0)

    if arm == "No_Edit_Baseline":
        action_taken = "NO_EDIT"

    elif arm == "CycleWitness_SAN":
        noise_fl = _estimate_noise_floor(obs)
        diag = diagnose_abstraction(
            task.demands, labels, task.n_states,
            tolerance=task.tolerance,
            noise_floor_eps=noise_fl,
            multi_world_possible=task.multi_world_possible,
            check_safe_merges=True,
        )
        if diag.action == "WRONG_MERGE" and task.max_edits >= 1:
            # Preserve rival junctions along the witness cycle; test each split on val_confirm!
            best_lbl = labels
            best_val = val_rmse_0
            for (lbl_j, sa, sb) in diag.witness_merged.glued_junctions:
                for split_s in (sa, sb):
                    cand = list(labels)
                    cand[split_s] = max(cand) + 1
                    cand = _relabel_compact(cand)
                    uc, bc = _fit_ls_decoder(obs, cand, use_context_repr=False)
                    vr = _eval_decoder_rmse(task.val_obs, cand, uc, bc)
                    if vr < best_val - 0.05:
                        best_val = vr
                        best_lbl = cand
            if best_lbl != labels:
                labels = best_lbl
                edits_made += 1
                action_taken = "SPLIT_WITNESS"
            else:
                action_taken = "ABSTAIN_VAL_GATE"

        elif diag.action == "MISSING_LINKS" and task.max_queries >= 1:
            # Query minimal spanning bridge links across disconnected components (Theorem 2!)
            for (qa, qb) in diag.recommended_queries[: task.max_queries]:
                yq, cq = task.oracle_query_fn(qa, qb)
                obs.append((qa, qb, yq, cq))
                queries_made += 1
            action_taken = "ACTIVE_QUERY_BRIDGE"

        elif diag.action == "UNMERGED_CONFLICT_AMBIGUOUS" and task.max_queries >= 1 and task.admitted_worlds:
            # Preserve competing worlds; pick edge on witness cycle maximizing world disagreement!
            cand_pairs = diag.recommended_queries or [(0, 1)]
            best_p = max(
                cand_pairs,
                key=lambda p: float(np.ptp([w[p[1]] - w[p[0]] for w in task.admitted_worlds])),
            )
            yq, _ = task.oracle_query_fn(best_p[0], best_p[1])
            queries_made += 1
            # Filter surviving worlds consistent with active query!
            surviving = [w for w in task.admitted_worlds if abs((w[best_p[1]] - w[best_p[0]]) - yq) <= 1e-6]
            if surviving:
                # Replace ambiguous passive observations with consistent surviving-world observations
                w_sel = np.mean(surviving, axis=0)
                obs = [(i, j, float(w_sel[j] - w_sel[i]), 0.0) for (i, j, _, _) in obs]
                obs.append((best_p[0], best_p[1], yq, 0.0))
            action_taken = "ACTIVE_QUERY_CYCLE"

        elif diag.action == "UNMERGED_CONFLICT_REPR_FAIL" and task.max_edits >= 1:
            # Unmerged positive cycle proves splitting is futile (Lean Thm 1B) -> Layer-Cake Repr Invention!
            uc, bc = _fit_ls_decoder(obs, labels, use_context_repr=True)
            vr = _eval_decoder_rmse(task.val_obs, labels, uc, bc)
            if vr < val_rmse_0 - 0.05:
                use_ctx = True
                edits_made += 1
                action_taken = "INVENT_REPR_CONTEXT"
            else:
                action_taken = "ABSTAIN_VAL_GATE"

        elif diag.action == "SAFE_MERGE_AVAILABLE" and task.max_edits >= 1:
            # Iteratively perform certified safe reversible merges up to budget, verified on val_confirm!
            cur_dems = list(task.demands)
            for _ in range(task.max_edits):
                d_step = diagnose_abstraction(cur_dems, labels, task.n_states, tolerance=task.tolerance, check_safe_merges=True)
                if not d_step.safe_merge_pairs:
                    break
                la, lb, _ = d_step.safe_merge_pairs[0]
                cand = _relabel_compact([la if x == lb else x for x in labels])
                uc, bc = _fit_ls_decoder(obs, cand, use_context_repr=False)
                vr = _eval_decoder_rmse(task.val_obs, cand, uc, bc)
                if vr <= val_rmse_0 + 0.05:
                    labels = cand
                    edits_made += 1
                    action_taken = "SAFE_MERGE"
                else:
                    break

        else:
            action_taken = "NOISE_ABSTAIN"

    elif arm == "CycleWitness_NaiveZeroTol":
        # Ablation: NO Empirical Bernstein noise floor AND NO val_confirm rejection gate!
        diag = diagnose_abstraction(
            task.demands, labels, task.n_states,
            tolerance=task.tolerance, noise_floor_eps=0.0,
            multi_world_possible=task.multi_world_possible, check_safe_merges=True,
        )
        if diag.action == "WRONG_MERGE" and task.max_edits >= 1 and diag.witness_merged.glued_junctions:
            _, sa, _ = diag.witness_merged.glued_junctions[0]
            labels[sa] = max(labels) + 1
            labels = _relabel_compact(labels)
            edits_made += 1
            action_taken = "SPLIT_NAIVE"
        elif diag.action == "MISSING_LINKS" and task.max_queries >= 1:
            for (qa, qb) in diag.recommended_queries[: task.max_queries]:
                yq, cq = task.oracle_query_fn(qa, qb)
                obs.append((qa, qb, yq, cq))
                queries_made += 1
            action_taken = "ACTIVE_QUERY_BRIDGE"
        elif diag.action == "UNMERGED_CONFLICT_AMBIGUOUS" and task.max_queries >= 1 and task.admitted_worlds:
            best_p = diag.recommended_queries[0]
            yq, _ = task.oracle_query_fn(best_p[0], best_p[1])
            queries_made += 1
            surviving = [w for w in task.admitted_worlds if abs((w[best_p[1]] - w[best_p[0]]) - yq) <= 1e-6]
            if surviving:
                w_sel = np.mean(surviving, axis=0)
                obs = [(i, j, float(w_sel[j] - w_sel[i]), 0.0) for (i, j, _, _) in obs]
            action_taken = "ACTIVE_QUERY_CYCLE"
        elif diag.action == "UNMERGED_CONFLICT_REPR_FAIL" and task.max_edits >= 1:
            # Naive ablation tries splitting glued states if any exist (false split on R4b!), else invents repr!
            if len(set(labels)) < task.n_states:
                # Split first merged label blindly (shows why uncalibrated cycle witness over-splits on R4b!)
                for lbl_i in sorted(set(labels)):
                    members = [s for s, lv in enumerate(labels) if lv == lbl_i]
                    if len(members) >= 2:
                        labels[members[0]] = max(labels) + 1
                        labels = _relabel_compact(labels)
                        edits_made += 1
                        action_taken = "FALSE_SPLIT_NOISE"
                        break
            else:
                use_ctx = True
                edits_made += 1
                action_taken = "INVENT_REPR_CONTEXT"
        elif diag.action == "SAFE_MERGE_AVAILABLE":
            for _ in range(task.max_edits):
                ds = diagnose_abstraction(task.demands, labels, task.n_states, tolerance=task.tolerance, check_safe_merges=True)
                if not ds.safe_merge_pairs:
                    break
                la, lb, _ = ds.safe_merge_pairs[0]
                labels = _relabel_compact([la if x == lb else x for x in labels])
                edits_made += 1
                action_taken = "SAFE_MERGE"

    elif arm == "Residual_Only":
        # Astra's primary baseline: inspect ONLY raw training residuals (no cycle witness, no connectivity check!)
        res_list = [(abs((u0[labels[j]] - u0[labels[i]]) - y), i, j) for (i, j, y, _) in obs]
        res_list.sort(key=lambda t: -t[0])
        max_r, ri, rj = res_list[0] if res_list else (0.0, 0, 1)
        if max_r > task.tolerance:
            # Try splitting an endpoint of the highest-residual edge if merged!
            split_done = False
            for ep in (ri, rj):
                if labels.count(labels[ep]) >= 2 and task.max_edits >= 1:
                    labels[ep] = max(labels) + 1
                    labels = _relabel_compact(labels)
                    edits_made += 1
                    split_done = True
                    action_taken = "RESIDUAL_SPLIT"
                    break
            if (not split_done) and task.max_queries >= 1:
                # Re-query the highest-residual training pair (already in-component — misses disconnected bridges!)
                yq, cq = task.oracle_query_fn(ri, rj)
                obs.append((ri, rj, yq, cq))
                queries_made += 1
                action_taken = "RESIDUAL_QUERY"
        else:
            # Small residual -> Residual_Only has no connectivity or safe-merge awareness!
            if task.max_queries >= 1:
                # Query first observed edge again
                yq, cq = task.oracle_query_fn(ri, rj)
                obs.append((ri, rj, yq, cq))
                queries_made += 1
                action_taken = "RESIDUAL_QUERY"
            else:
                action_taken = "RESIDUAL_NONE"

    elif arm == "Random_Edit":
        if task.max_edits >= 1 and len(set(labels)) < task.n_states:
            merged_states = [s for s in range(task.n_states) if labels.count(labels[s]) >= 2]
            pick = int(rng.choice(merged_states))
            labels[pick] = max(labels) + 1
            labels = _relabel_compact(labels)
            edits_made += 1
            action_taken = "RANDOM_SPLIT"
        elif task.max_queries >= 1:
            for _ in range(task.max_queries):
                a, b = sorted(rng.choice(task.n_states, size=2, replace=False).tolist())
                yq, cq = task.oracle_query_fn(a, b)
                obs.append((a, b, yq, cq))
                queries_made += 1
            action_taken = "RANDOM_QUERY"

    elif arm == "Oracle_Exhaustive_Tiny":
        if task.true_action == "SPLIT_WITNESS":
            labels = _relabel_compact([0, 1, 2, 5, 3, 3, 4, 4])
            edits_made = 1
            action_taken = "ORACLE_SPLIT"
        elif task.true_action == "ACTIVE_QUERY":
            if task.admitted_worlds:
                # Exact disambiguating query on triangle
                yq, _ = task.oracle_query_fn(0, 2)
                queries_made = 1
                surv = [w for w in task.admitted_worlds if abs((w[2] - w[0]) - yq) <= 1e-6]
                w_sel = np.mean(surv, axis=0)
                obs = [(i, j, float(w_sel[j] - w_sel[i]), 0.0) for (i, j, _, _) in obs]
            else:
                for qa, qb in ((0, 3), (0, 6)):
                    yq, cq = task.oracle_query_fn(qa, qb)
                    obs.append((qa, qb, yq, cq))
                    queries_made += 1
            action_taken = "ORACLE_QUERY"
        elif task.true_action == "INVENT_REPR":
            use_ctx = True
            edits_made = 1
            action_taken = "ORACLE_REPR"
        elif task.true_action == "SAFE_MERGE":
            labels = [0, 0, 0, 1, 1, 1, 2, 2]
            edits_made = 5
            action_taken = "ORACLE_MERGE"
        else:
            action_taken = "ORACLE_ABSTAIN"

    # Count false splits honestly (splitting when ground-truth says NOT to split, OR splitting a valid pair in R1!)
    if len(set(labels)) > len(set(task.init_labels)):
        if task.true_action != "SPLIT_WITNESS":
            false_splits = len(set(labels)) - len(set(task.init_labels))
        elif task.regime == "R1_wrong_merge_distractor" and labels[1] == labels[3]:
            false_splits = 1  # Split a valid cluster ({4,5} or {6,7}) instead of wrong merge {1,3}!

    # Final fit & held-out OOD all-pairs evaluation
    u_fin, b_fin = _fit_ls_decoder(obs, labels, use_context_repr=use_ctx)
    ood_rmse = _eval_decoder_rmse(task.test_obs, labels, u_fin, b_fin)
    val_rmse = _eval_decoder_rmse(task.val_obs, labels, u_fin, b_fin)
    n_lbl_fin = len(set(labels))

    return {
        "arm": arm,
        "ood_rmse": round(ood_rmse, 5),
        "val_rmse": round(val_rmse, 5),
        "n_labels_init": len(set(task.init_labels)),
        "n_labels_final": n_lbl_fin,
        "mdl_bits": round(_mdl_bits(n_lbl_fin, use_ctx), 2),
        "edits": edits_made,
        "queries": queries_made,
        "false_splits": false_splits,
        "used_context_repr": use_ctx,
        "action_taken": action_taken,
    }


def main() -> None:
    t0 = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [7070, 18071, 22072, 31415, 27182]
    arms = [
        "CycleWitness_SAN",
        "CycleWitness_NaiveZeroTol",
        "Residual_Only",
        "Random_Edit",
        "No_Edit_Baseline",
        "Oracle_Exhaustive_Tiny",
    ]

    print("=" * 90)
    print("TRACK I: ASTRA'S NEXT DISCRIMINATING EXPERIMENT (6 REGIMES x 5 FRESH SEEDS)")
    print("=" * 90)

    raw_by_regime: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    meta_episodes: List[Dict[str, Any]] = []

    for sd in seeds:
        tasks = build_track1_regimes(sd)
        for task in tasks:
            # Record clean domain-independent failure-witness episode for Track III meta-learning!
            nf = _estimate_noise_floor(task.train_obs)
            diag_ep = diagnose_abstraction(
                task.demands, task.init_labels, task.n_states,
                tolerance=task.tolerance, noise_floor_eps=nf,
                multi_world_possible=task.multi_world_possible, check_safe_merges=True,
            )
            meta_episodes.append({
                "domain": "track1_difference_potential",
                "regime": task.regime,
                "seed": sd,
                "true_action": task.true_action,
                "signature": diag_ep.failure_signature,
            })

            raw_by_regime.setdefault(task.regime, {})
            for arm in arms:
                r = run_arm_on_diff_task(task, arm, sd)
                r["seed"] = sd
                raw_by_regime[task.regime].setdefault(arm, []).append(r)

    summary: Dict[str, Dict[str, Any]] = {}
    for reg, arm_map in raw_by_regime.items():
        summary[reg] = {}
        print(f"\n[{reg}]")
        for arm in arms:
            runs = arm_map[arm]
            rmses = [x["ood_rmse"] for x in runs]
            fs = sum(x["false_splits"] for x in runs)
            mdls = [x["mdl_bits"] for x in runs]
            qs = [x["queries"] for x in runs]
            s_obj = {
                "mean_ood_rmse": round(float(np.mean(rmses)), 5),
                "std_ood_rmse": round(float(np.std(rmses)), 5),
                "mean_mdl_bits": round(float(np.mean(mdls)), 2),
                "total_false_splits": int(fs),
                "mean_queries": round(float(np.mean(qs)), 2),
                "actions": [x["action_taken"] for x in runs],
            }
            summary[reg][arm] = s_obj
            print(
                f"  {arm:<26s} | OOD RMSE={s_obj['mean_ood_rmse']:7.4f} +/- {s_obj['std_ood_rmse']:.4f} | "
                f"MDL={s_obj['mean_mdl_bits']:5.1f}b | false_splits={fs:2d} | q={s_obj['mean_queries']:.1f} | {runs[0]['action_taken']}"
            )

    payload = {
        "seeds": seeds,
        "summary": summary,
        "raw": raw_by_regime,
        "meta_episodes": meta_episodes,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
    out_p = RES_DIR / "track1_results.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} ({len(meta_episodes)} meta-episodes) in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
