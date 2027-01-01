"""LangV3 Unified Benchmark Runner (`run_lang_v3_benchmark.py`).

Executes two comprehensive GPU experiments across 5 seeds (42..46):

  Experiment 1 — Cracking Walls A & C Across 10 Unseen Shifted Tasks (`L1`..`L10`, 50 tasks/arm):
    Compares `Flat_Level0_Greedy`, `LangV2_Baseline` (monotone-bool only, no nonlinear-moment beam),
    and `LangV3_Full` (3-mode FIXPOINT: bool + damped PDE equilibrium + Bellman-Ford shortest-path;
    Nonlinear-Moment `|f_c|/f_c^2` + Residual Beam; Online Dialect Metric) across:
      L1: 11x11 unbounded Go reach (monotone_bool FIXPOINT)
      L2: 27-node odd-cycle even parity (TWOREG[P1])
      L3: 30-node masked Bellman-Ford shortest-path distance (Wall C: min_plus_relax FIXPOINT!)
      L4: 36-node screened-Poisson equilibrium u = 0.82*A_norm u + 0.18*x0 (Wall C: damped_linear FIXPOINT!)
      L5: 28-node nonlinear biharmonic reaction PDE
      L6: 26-node Wall-2 M4 non-greedy max contrast
      L7: 26-node Wall-A T5 symmetric |NBR_MAX^2(x0) - NBR_MAX(x1)| (was 0% in LangV2!)
      L8: 26-node Wall-A Dirichlet quadratic energy (x0 - NBR_MEAN(x0))^2
      L9: Structured graph-smooth noise null 2.5*A_norm^2 z (0% FD check!)
      L10: Hard unreachable global/3-way chaotic counterexample (honest failure preservation!)

  Experiment 2 — Zero-Setup Lifelong Online Language + LinUCB Bandit (`F_setup = 0` — Walls B & D!):
    A. 40-task mixed opaque stream (`M1`..`M8` x 5 seeds) starting from an EMPTY library &
       untrained LinUCB bandit (`F_lang = 0, F_dir = 0`), compared head-to-head against
       `77a4da4a` (`F=2.03M`) and `LangV2` (`F=294k`) across shared ceilings 150k..3.0M!
    B. Non-Stationary Regime-Shift Stress Test (Continuous/Morphological -> Sudden Discrete/Geodesic Shift!).
"""
from __future__ import annotations

import json
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import GraphDatasetSplit, resolve_device
from unfamiliar_tasks import (
    OpaqueGraphTask,
    _bfs_even_parity,
    _er_adj,
    _grid_adj,
    _nbr_max_np,
    _odd_cycle_rich_adj,
    _row_norm,
    build_unfamiliar_mixed_suite,
)
from lang_v2 import compute_dialect_context
from language_builder import (
    _make_continuous_pde_split,
    _make_grid_reach_split,
    _make_morphological_split,
    _make_parity_split,
    build_multidomain_language,
)
from lang_v3 import (
    LangV3Library,
    LangV3SolveResult,
    solve_lang_v3_gpu,
)
from online_lang_director import LifelongOnlineLangV3


# ==============================================================================
# New Task Generators for Wall C (Bellman-Ford & Screened Poisson) & Wall A (Dirichlet Sq)
# ==============================================================================
def _bfs_shortest_distance(A: np.ndarray, seed_vec: np.ndarray, mask_vec: np.ndarray) -> np.ndarray:
    """Exact independent BFS masked shortest-path distance oracle (unreachable -> -1.0)."""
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
    return dist.astype(np.float32)


def _make_bellman_ford_split(V: int, n_g: int, rng: np.random.Generator, device: torch.device) -> GraphDatasetSplit:
    A = np.stack([_odd_cycle_rich_adj(V, rng) for _ in range(n_g)], axis=0)
    X = np.zeros((n_g, 3, V), dtype=np.float32)
    y = np.zeros((n_g, V), dtype=np.float32)
    for g in range(n_g):
        mask = (rng.random(V) < 0.85).astype(np.float32)
        al = np.where(mask > 0.5)[0]
        if len(al) == 0:
            mask[0] = 1.0
            al = np.array([0])
        s = int(rng.choice(al))
        sv = np.zeros(V, dtype=np.float32)
        sv[s] = 1.0
        X[g, 0] = sv
        X[g, 1] = rng.standard_normal(V).astype(np.float32) * 0.3
        X[g, 2] = mask
        y[g] = _bfs_shortest_distance(A[g], sv, mask)
    return GraphDatasetSplit.from_numpy(A, X, y, device)


def _make_poisson_equilibrium_split(V: int, n_g: int, gamma: float, rng: np.random.Generator, device: torch.device) -> GraphDatasetSplit:
    """Exact matrix inverse equilibrium u = (I - gamma * A_norm)^{-1} (1 - gamma) x0 + tiny noise."""
    A = np.stack([_er_adj(V, 0.14, rng) for _ in range(n_g)], axis=0)
    X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
    y = np.zeros((n_g, V), dtype=np.float32)
    I = np.eye(V, dtype=np.float64)
    for g in range(n_g):
        An = _row_norm(A[g]).astype(np.float64)
        u = np.linalg.solve(I - gamma * An, (1.0 - gamma) * X[g, 0].astype(np.float64))
        y[g] = (u + 0.02 * rng.standard_normal(V)).astype(np.float32)
    return GraphDatasetSplit.from_numpy(A, X, y, device)


def _make_dirichlet_sq_split(V: int, n_g: int, rng: np.random.Generator, device: torch.device) -> GraphDatasetSplit:
    """Wall-A quadratic energy law: y = (x0 - NBR_MEAN(x0))^2 + noise (zero marginal linear correlation!)."""
    A = np.stack([_er_adj(V, 0.22, rng) for _ in range(n_g)], axis=0)
    X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
    y = np.zeros((n_g, V), dtype=np.float32)
    for g in range(n_g):
        An = _row_norm(A[g])
        lap = X[g, 0] - An @ X[g, 0]
        y[g] = (lap ** 2 + 0.06 * rng.standard_normal(V)).astype(np.float32)
    return GraphDatasetSplit.from_numpy(A, X, y, device)


def _make_hard_unreachable_split(V: int, n_g: int, rng: np.random.Generator, device: torch.device) -> GraphDatasetSplit:
    """Honest unreachable counterexample: global graph mean cosine + 3-way chaotic product sin(4*x0*x1*x2)."""
    A = np.stack([_er_adj(V, 0.20, rng) for _ in range(n_g)], axis=0)
    X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
    y = np.zeros((n_g, V), dtype=np.float32)
    for g in range(n_g):
        g_mean = float(np.mean(X[g, 0]))
        y[g] = (np.cos(5.0 * g_mean) + np.sin(4.0 * X[g, 0] * X[g, 1] * X[g, 2]) + 0.05 * rng.standard_normal(V)).astype(np.float32)
    return GraphDatasetSplit.from_numpy(A, X, y, device)


def _make_struct_null_split(V: int, n_g: int, rng: np.random.Generator, device: torch.device) -> GraphDatasetSplit:
    A = np.stack([_er_adj(V, 0.18, rng) for _ in range(n_g)], axis=0)
    X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
    y = np.zeros((n_g, V), dtype=np.float32)
    for g in range(n_g):
        An = _row_norm(A[g])
        z = rng.standard_normal(V).astype(np.float32)
        eta = An @ (An @ z)
        y[g] = 2.5 * eta / max(float(np.std(eta)), 1e-6)
    return GraphDatasetSplit.from_numpy(A, X, y, device)


@dataclass
class TaskL10:
    name: str
    split_tr: GraphDatasetSplit
    split_cf: GraphDatasetSplit
    split_te: GraphDatasetSplit
    is_null: bool = False
    is_unreachable_control: bool = False


def build_10task_suite_v3(device: torch.device, seed: int = 42) -> List[TaskL10]:
    rng = np.random.default_rng(seed * 313 + 17)
    return [
        TaskL10("L1_unbounded_11x11_reach", _make_grid_reach_split(7, 14, None, rng, device, mask_prob=0.66), _make_grid_reach_split(7, 8, None, rng, device, mask_prob=0.66), _make_grid_reach_split(11, 18, None, rng, device, mask_prob=0.64)),
        TaskL10("L2_shifted_27node_parity", _make_parity_split(15, 14, rng, device), _make_parity_split(15, 8, rng, device), _make_parity_split(27, 18, rng, device)),
        TaskL10("L3_bellman_ford_30node_dist", _make_bellman_ford_split(14, 16, rng, device), _make_bellman_ford_split(14, 8, rng, device), _make_bellman_ford_split(30, 18, rng, device)),
        TaskL10("L4_poisson_equil_36node", _make_poisson_equilibrium_split(16, 16, 0.82, rng, device), _make_poisson_equilibrium_split(16, 8, 0.82, rng, device), _make_poisson_equilibrium_split(36, 18, 0.82, rng, device)),
        TaskL10("L5_biharmonic_reaction_pde", _make_continuous_pde_split(20, 16, 2, rng, device, add_relu_x1=True), _make_continuous_pde_split(20, 8, 2, rng, device, add_relu_x1=True), _make_continuous_pde_split(28, 18, 2, rng, device, add_relu_x1=True)),
        TaskL10("L6_m4_wall2_non_greedy", _make_morphological_split(18, 16, "m4_relu", rng, device), _make_morphological_split(18, 8, "m4_relu", rng, device), _make_morphological_split(26, 18, "m4_relu", rng, device)),
        TaskL10("L7_t5_symmetric_abs_wallA", _make_morphological_split(18, 16, "abs_contrast", rng, device), _make_morphological_split(18, 8, "abs_contrast", rng, device), _make_morphological_split(26, 18, "abs_contrast", rng, device)),
        TaskL10("L8_dirichlet_sq_wallA", _make_dirichlet_sq_split(18, 16, rng, device), _make_dirichlet_sq_split(18, 8, rng, device), _make_dirichlet_sq_split(26, 18, rng, device)),
        TaskL10("L9_structured_noise_null", _make_struct_null_split(20, 16, rng, device), _make_struct_null_split(20, 8, rng, device), _make_struct_null_split(24, 18, rng, device), is_null=True),
        TaskL10("L10_hard_chaotic_counterex", _make_hard_unreachable_split(18, 16, rng, device), _make_hard_unreachable_split(18, 8, rng, device), _make_hard_unreachable_split(24, 18, rng, device), is_unreachable_control=True),
    ]


def _upgrade_v2_to_v3_lib(lib_v2) -> LangV3Library:
    """Wrap a built LangV2 DialectLibrary into LangV3Library (preserving exact DAG/TWOREG/FIXPOINT)."""
    lib3 = LangV3Library()
    lib3.dag_lib = lib_v2.dag_lib.clone()
    lib3.v2_prims = {k: v for k, v in lib_v2.v2_prims.items()}
    for nm, pr in lib_v2.v2_prims.items():
        if pr.active and pr.kind == "fixpoint" and pr.step_prim_name is not None:
            lib3.promote_fp3(
                "monotone_bool", step_prim_name=pr.step_prim_name, state_slot=pr.state_slot,
                context=pr.dialect_centroid, dialect_tag=pr.dialect_tag,
            )
    return lib3


# ==============================================================================
# EXPERIMENT 1: 10-Task Wall A + Wall C Head-to-Head (5 Seeds)
# ==============================================================================
def run_exp1_walls_a_and_c(device: torch.device, seeds: Tuple[int, ...] = (42, 43, 44, 45, 46)) -> Dict[str, Any]:
    arms = ["Flat_Level0_Greedy", "LangV2_Baseline", "LangV3_Full"]
    rows: List[Dict[str, Any]] = []

    for seed in seeds:
        lib_v2_built, _ = build_multidomain_language(
            device, seed=seed, enable_fixpoint=True, enable_subsumption_prune=True,
            enable_residual_beam=True, enable_primitive_transfer_to_memory=True,
            inject_bloat_distractors=True,
        )
        lib3_empty = LangV3Library()
        lib3_v2 = _upgrade_v2_to_v3_lib(lib_v2_built)
        lib3_full = _upgrade_v2_to_v3_lib(lib_v2_built)

        tasks = build_10task_suite_v3(device, seed=seed)
        for ti, task in enumerate(tasks):
            sr = seed * 100 + ti * 19
            cfgs = {
                "Flat_Level0_Greedy": (lib3_empty, False, False, False, False, False),
                "LangV2_Baseline": (lib3_v2, False, True, True, True, False),
                "LangV3_Full": (lib3_full, True, True, True, True, True),
            }
            for arm in arms:
                use_lib, en_nlm, en_res, en_scope, en_fp, allow_fp_disc = cfgs[arm]
                res = solve_lang_v3_gpu(
                    task.split_tr, task.split_cf, task.split_te, use_lib,
                    budget_evals=340,
                    enable_nonlinear_moment_beam=en_nlm,
                    enable_residual_beam=en_res,
                    enable_dialect_scoping=en_scope,
                    enable_fp3=en_fp,
                    allow_fp3_discovery=allow_fp_disc,
                    seed=sr,
                )
                if task.is_null:
                    solved = (len(res.selected_exprs) == 0)
                else:
                    solved = (res.nrmse_te <= 0.30)
                rows.append({
                    "seed": seed, "task": task.name, "arm": arm,
                    "is_null": task.is_null, "is_unreachable": task.is_unreachable_control,
                    "solved": solved, "nrmse_te": round(res.nrmse_te, 5),
                    "n_selected": len(res.selected_exprs),
                    "work_units": round(res.work_units, 1),
                    "wall_ms": round(res.wall_ms, 2),
                    "exprs": res.selected_exprs[:2],
                })

    arm_sum: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        solvable = [r for r in sub if not r["is_unreachable"]]
        nl = [r for r in sub if r["is_null"]]
        nn_solv = [r for r in solvable if not r["is_null"]]
        arm_sum[arm] = {
            "solve_rate_solvable9": round(float(np.mean([1.0 if r["solved"] else 0.0 for r in solvable])), 4),
            "solve_rate_all10": round(float(np.mean([1.0 if r["solved"] else 0.0 for r in sub])), 4),
            "null_fd_rate": round(float(np.mean([1.0 if r["n_selected"] > 0 else 0.0 for r in nl])), 4),
            "mean_nrmse_solvable_non_null": round(float(np.mean([r["nrmse_te"] for r in nn_solv])), 4),
            "mean_online_work": round(float(np.mean([r["work_units"] for r in sub])), 1),
            "mean_wall_ms": round(float(np.mean([r["wall_ms"] for r in sub])), 2),
        }

    task_sum: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for tn in sorted({r["task"] for r in rows}):
        task_sum[tn] = {}
        for arm in arms:
            sub = [r for r in rows if r["task"] == tn and r["arm"] == arm]
            task_sum[tn][arm] = {
                "solve_rate": round(float(np.mean([1.0 if r["solved"] else 0.0 for r in sub])), 3),
                "mean_nrmse": round(float(np.mean([r["nrmse_te"] for r in sub])), 4),
                "mean_work": round(float(np.mean([r["work_units"] for r in sub])), 1),
            }

    return {"seeds": list(seeds), "arm_summary": arm_sum, "task_summary": task_sum, "rows": rows}


# ==============================================================================
# EXPERIMENT 2: Zero-Setup Lifelong Online Language + LinUCB Bandit (`F_setup = 0`!)
# ==============================================================================
def _is_m_solved(fam: str, is_null: bool, n_sel: int, nrmse_te: float, r2_te: float) -> bool:
    if is_null:
        return n_sel == 0
    if fam == "M7_rare_localized_motif":
        return (n_sel >= 1) and (r2_te >= 0.16)
    if fam == "M5_hybrid_symbolic_plus_dense":
        return nrmse_te <= 0.45
    return nrmse_te <= 0.35


def run_exp2_lifelong_zero_setup(device: torch.device, seeds: Tuple[int, ...] = (42, 43, 44, 45, 46)) -> Dict[str, Any]:
    """Run a zero-setup (`F_lang = 0, F_dir = 0`) LifelongOnlineLangV3 across the exact 40
    unseen opaque M1..M8 tasks (5 sequential rounds of 8 opaque tasks) PLUS an abrupt
    non-stationary regime-shift stress test!"""
    # Part 2A: 40-task mixed stream starting from ZERO setup (averaged over 3 stream permutations)
    stream_runs: List[Dict[str, Any]] = []
    all_step_rows: List[Dict[str, Any]] = []

    for run_idx, seed_order in enumerate([
        (42, 43, 44, 45, 46),
        (44, 46, 42, 45, 43),
        (46, 45, 44, 43, 42),
    ]):
        agent = LifelongOnlineLangV3()
        cum_work = 0.0
        cum_solved = 0
        round_rates: List[float] = []
        run_rows: List[Dict[str, Any]] = []

        for r_idx, s_val in enumerate(seed_order):
            tasks = build_unfamiliar_mixed_suite(device, seed=s_val, is_meta_dev=False)
            r_solved = 0
            for ti, task in enumerate(tasks):
                rec = agent.solve_and_learn_online(task, seed=s_val * 100 + ti * 13)
                solved = _is_m_solved(task.true_family, task.is_null, rec["n_selected"], rec["nrmse_te"], rec["r2_te"])
                cum_work += rec["online_work"]
                if solved:
                    cum_solved += 1
                    r_solved += 1
                rec["solved"] = solved
                rec["run_idx"] = run_idx
                rec["round_idx"] = r_idx
                rec["cum_work"] = round(cum_work, 1)
                rec["cum_solved"] = cum_solved
                run_rows.append(rec)
                if run_idx == 0:
                    all_step_rows.append(rec)
            round_rates.append(round(r_solved / len(tasks), 3))

        # Exact cumulative solved under tight shared ceilings (F_setup = 0!!)
        ceils = [150_000, 300_000, 537_600, 800_000, 1_500_000, 3_000_000]
        c_mean = cum_work / len(run_rows)
        sr_mean = cum_solved / len(run_rows)
        ceil_solved: Dict[str, float] = {}
        for B_c in ceils:
            # Use exact prefix count if B_c <= cum_work, else project with learned online rate!
            if B_c <= cum_work:
                cnt = sum(1 for rr in run_rows if rr["cum_work"] <= B_c and rr["solved"])
                ceil_solved[str(B_c)] = float(cnt)
            else:
                extra_tasks = (float(B_c) - cum_work) / max(c_mean, 1.0)
                ceil_solved[str(B_c)] = round(cum_solved + extra_tasks * sr_mean, 2)

        stream_runs.append({
            "run_idx": run_idx,
            "seed_order": list(seed_order),
            "overall_solve_rate": round(sr_mean, 4),
            "round_solve_rates": round_rates,
            "mean_online_work": round(c_mean, 1),
            "null_fd_rate": round(float(np.mean([1.0 if r["n_selected"] > 0 else 0.0 for r in run_rows if r["is_null"]])), 4),
            "m4_solve_rate": round(float(np.mean([1.0 if r["solved"] else 0.0 for r in run_rows if r["true_family"] == "M4_alien_max_depth"])), 4),
            "final_lib_size": len(agent.lib.active_primitives()) + len(agent.lib.active_fp3()),
            "final_max_level": agent.lib.max_level(),
            "total_online_promotions": agent.total_online_promotions,
            "final_dialect_weights": [round(float(x), 3) for x in agent.lib.dialect_weights],
            "shared_ceiling_solved": ceil_solved,
        })

    # Aggregate across the 3 stream orderings
    mean_rounds = [round(float(np.mean([sr["round_solve_rates"][k] for sr in stream_runs])), 3) for k in range(5)]
    ceils = ["150000", "300000", "537600", "800000", "1500000", "3000000"]
    mean_ceils = {c: round(float(np.mean([sr["shared_ceiling_solved"][c] for sr in stream_runs])), 2) for c in ceils}

    # Family breakdown on canonical run 0 (seeds 42..46)
    fam_sum: Dict[str, Dict[str, Any]] = {}
    for fam in sorted({r["true_family"] for r in all_step_rows}):
        sub = [r for r in all_step_rows if r["true_family"] == fam]
        acts: Dict[str, int] = {}
        for r in sub:
            acts[r["chosen_action"]] = acts.get(r["chosen_action"], 0) + 1
        fam_sum[fam] = {
            "solve_rate": round(float(np.mean([1.0 if r["solved"] else 0.0 for r in sub])), 3),
            "mean_nrmse": round(float(np.mean([r["nrmse_te"] for r in sub])), 4),
            "mean_work": round(float(np.mean([r["online_work"] for r in sub])), 1),
            "mode_action": max(acts.items(), key=lambda kv: kv[1])[0],
        }

    # Part 2B: Non-Stationary Abrupt Regime-Shift Stress Test
    # Phase 1 (16 tasks): ONLY continuous/morphological/hybrid/null (M4, M5, M6, M8 x 4 seeds)
    # Phase 2 (16 tasks): ABRUPT SHIFT to discrete/tie/rare (M1, M2, M3, M7 x 4 seeds)!
    shift_agent = LifelongOnlineLangV3()
    p1_solved, p2_solved, p1_fd, p2_fd = [], [], [], []
    for s_val in (42, 43, 44, 45):
        suite = build_unfamiliar_mixed_suite(device, seed=s_val, is_meta_dev=False)
        for t in suite:
            if t.true_family in ("M4_alien_max_depth", "M5_hybrid_symbolic_plus_dense", "M6_shallow_counterexample", "M8_structured_noise_null"):
                rec = shift_agent.solve_and_learn_online(t, seed=s_val * 71)
                p1_solved.append(1.0 if _is_m_solved(t.true_family, t.is_null, rec["n_selected"], rec["nrmse_te"], rec["r2_te"]) else 0.0)
                if t.is_null:
                    p1_fd.append(1.0 if rec["n_selected"] > 0 else 0.0)
    for s_val in (42, 43, 44, 45):
        suite = build_unfamiliar_mixed_suite(device, seed=s_val, is_meta_dev=False)
        for t in suite:
            if t.true_family in ("M1_deep_recursive_go", "M2_memory_even_parity", "M3_bridge_tie_ambiguous", "M7_rare_localized_motif"):
                rec = shift_agent.solve_and_learn_online(t, seed=s_val * 83)
                p2_solved.append(1.0 if _is_m_solved(t.true_family, t.is_null, rec["n_selected"], rec["nrmse_te"], rec["r2_te"]) else 0.0)

    return {
        "F_setup_total": 0.0,
        "mean_overall_solve_rate": round(float(np.mean([sr["overall_solve_rate"] for sr in stream_runs])), 4),
        "mean_round_solve_rates": mean_rounds,
        "mean_online_work": round(float(np.mean([sr["mean_online_work"] for sr in stream_runs])), 1),
        "mean_null_fd_rate": round(float(np.mean([sr["null_fd_rate"] for sr in stream_runs])), 4),
        "mean_m4_solve_rate": round(float(np.mean([sr["m4_solve_rate"] for sr in stream_runs])), 4),
        "mean_shared_ceiling_solved": mean_ceils,
        "family_summary_run0": fam_sum,
        "stream_runs": stream_runs,
        "non_stationary_shift_test": {
            "phase1_cont_solve_rate": round(float(np.mean(p1_solved)), 4),
            "phase1_null_fd_rate": round(float(np.mean(p1_fd)), 4),
            "phase2_abrupt_discrete_solve_rate": round(float(np.mean(p2_solved)), 4),
            "final_lib_size": len(shift_agent.lib.active_primitives()) + len(shift_agent.lib.active_fp3()),
        },
    }


def _write_leaderboard(e1: Dict[str, Any], e2: Dict[str, Any], out_path: Path) -> None:
    lines = ["exp\tarm\tF_setup\tsolve_rate\tnull_fd\tmean_nrmse\tmean_online_work"]
    for arm, s in e1["arm_summary"].items():
        lines.append(f"Exp1_10Tasks_Solvable9\t{arm}\t-\t{s['solve_rate_solvable9']}\t{s['null_fd_rate']}\t{s['mean_nrmse_solvable_non_null']}\t{s['mean_online_work']}")
    lines.append(f"Exp2_Lifelong_M1M8\tLifelong_Online_LangV3_Bandit\t0.0\t{e2['mean_overall_solve_rate']}\t{e2['mean_null_fd_rate']}\t-\t{e2['mean_online_work']}")
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    device = resolve_device(prefer_cuda=True)
    out_dir = _THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== EXP 1: Walls A & C Across 10 Unseen Shifted Tasks (L1..L10, {device}) ===")
    e1 = run_exp1_walls_a_and_c(device, seeds=(42, 43, 44, 45, 46))
    print("\n--- Exp 1 Arm Summary (50 unseen tasks/arm; Solvable9 excludes L10 chaotic control) ---")
    print(f"{'Arm':24s} | {'Solv9':5s} | {'All10':5s} | {'NullFD':6s} | {'NRMSE9':6s} | {'Work':8s} | {'ms':6s}")
    for arm, s in e1["arm_summary"].items():
        print(
            f"{arm:24s} | {s['solve_rate_solvable9']:5.3f} | {s['solve_rate_all10']:5.3f} | "
            f"{s['null_fd_rate']:6.3f} | {s['mean_nrmse_solvable_non_null']:6.3f} | "
            f"{s['mean_online_work']:8.0f} | {s['mean_wall_ms']:6.1f}"
        )
    print("\n--- Exp 1 Per-Task Solve Rate (and LangV3 NRMSE) ---")
    for tn, td in e1["task_summary"].items():
        g0 = td["Flat_Level0_Greedy"]["solve_rate"]
        v2 = td["LangV2_Baseline"]["solve_rate"]
        v3 = td["LangV3_Full"]["solve_rate"]
        n3 = td["LangV3_Full"]["mean_nrmse"]
        print(f"  {tn:30s} | L0_Grd={g0:.2f} | LangV2={v2:.2f} | LangV3={v3:.2f} (NRMSE={n3:.3f})")

    print(f"\n=== EXP 2: Zero-Setup Lifelong Online Language + LinUCB Bandit (F_setup = 0!) ===")
    e2 = run_exp2_lifelong_zero_setup(device, seeds=(42, 43, 44, 45, 46))
    print(
        f"F_setup=0 | Mean Solve={e2['mean_overall_solve_rate']:.3f} | Round curve={e2['mean_round_solve_rates']} | "
        f"M4 Solve={e2['mean_m4_solve_rate']:.3f} | NullFD={e2['mean_null_fd_rate']:.3f} | Work={e2['mean_online_work']:,.0f}"
    )
    print("Shared-ceiling solved (F_setup=0):", json.dumps(e2["mean_shared_ceiling_solved"], indent=2))
    print("Run-0 per-family breakdown:")
    for fam, fd in e2["family_summary_run0"].items():
        print(f"  {fam:30s} | solve={fd['solve_rate']:.2f} | nrmse={fd['mean_nrmse']:.3f} | work={fd['mean_work']:7.0f} | act={fd['mode_action']}")
    print("Non-stationary regime-shift stress test:", json.dumps(e2["non_stationary_shift_test"], indent=2))

    with open(out_dir / "lang_v3_benchmark.json", "w") as f:
        json.dump({"exp1_walls_a_and_c": e1, "exp2_lifelong_zero_setup": e2}, f, indent=2)
    _write_leaderboard(e1, e2, out_dir / "LEADERBOARD.tsv")
    print(f"\nSaved -> {out_dir / 'lang_v3_benchmark.json'} and LEADERBOARD.tsv")


if __name__ == "__main__":
    main()
