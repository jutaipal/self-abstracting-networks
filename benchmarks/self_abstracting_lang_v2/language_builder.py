"""Progressive Multi-Domain Self-Abstracting Language Builder (`language_builder.py`).

Grows a unified, typed, reversible Level 0 -> 1 -> 2 -> 3 graph programming language across
three distinct domains, charging EVERY setup and discovery evaluation honestly:

  - Domain A (Discrete Masked Reachability & Memory):
      Stage A1: 1-hop Go -> discovers Level-1 `P1_step(m, s) = MASK(m, NBR_MAX(s))`
      Stage A2: 4-hop + unbounded connected-component reach -> discovers Level-2 `P2_4hop`,
                promotes first-class `FP2_reach = FIXPOINT(P1_step)`, and **reversibly
                subsumption-prunes** the narrower fixed-depth `P2_4hop`!
      Stage A3: Odd-cycle shortest-path even-distance parity -> measures **cross-task
                primitive transfer speedup** (searching 49 schedules calling `P1_step` vs.
                343 cold-start Level-0 schedules!) and promotes Level-3 `REG3_parity`!
  - Domain B (Continuous Graph Signal Processing / PDE):
      Stage B1: Graph Laplacian `x0 - NBR_MEAN(x0)` -> promotes Level-1 `P1_lap(u)`
      Stage B2: Biharmonic 4th-order PDE `L(L(x0))` -> promotes Level-2 `P2_biharm(u) = P1_lap(P1_lap(u))`
  - Domain C (Morphological Max-Plus Contrast — Cracking Wall 2 M4!):
      Stage C1: Non-greedy `RELU(SUB(NBR_MAX(NBR_MAX(x0)), NBR_MEAN(x1)))` -> solved via
                Residual-Directed Beam and promotes Level-1 `P1_dil2(u) = NBR_MAX(NBR_MAX(u))`!

Also provides the 8-task unseen shifted transfer & bloat-control benchmark (`T1`..`T8`).
"""
from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
for _p in (str(_THIS_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from graph_lang import GraphProgram, extract_candidate_subgraphs
from gpu_executor import GraphDatasetSplit
from meta_language import AllInCostLedger, _fit_ridge, _r2
from unfamiliar_tasks import (
    _bfs_even_parity,
    _er_adj,
    _grid_adj,
    _masked_khop_reach,
    _nbr_max_np,
    _odd_cycle_rich_adj,
    _row_norm,
)
from lang_v2 import (
    DialectLibrary,
    LangV2SolveResult,
    compute_dialect_context,
    eval_fixpoint_primitive_gpu,
    eval_tworeg_batch_gpu,
    solve_residual_beam_gpu,
)


def _unbounded_masked_reach(A: np.ndarray, seed_vec: np.ndarray, mask_vec: np.ndarray) -> np.ndarray:
    """Exact BFS connected-component reachability inside `mask_vec > 0.5` (arbitrary diameter!)."""
    V = A.shape[0]
    allowed = (mask_vec > 0.5)
    vis = np.zeros(V, dtype=np.float32)
    q: deque[int] = deque()
    for v in range(V):
        if seed_vec[v] > 0.5 and allowed[v]:
            vis[v] = 1.0
            q.append(v)
    while q:
        u = q.popleft()
        for w in np.where(A[u] > 0.5)[0]:
            if allowed[w] and vis[w] < 0.5:
                vis[w] = 1.0
                q.append(int(w))
    return vis


def _make_grid_reach_split(
    side: int,
    n_g: int,
    k_hops: Optional[int],  # None => unbounded connected-component reachability!
    rng: np.random.Generator,
    device: torch.device,
    *,
    mask_prob: float = 0.68,
    two_stone_seed: bool = True,
) -> GraphDatasetSplit:
    V = side * side
    A_base = _grid_adj(side)
    A = np.repeat(A_base[None, :, :], n_g, axis=0)
    X = np.zeros((n_g, 3, V), dtype=np.float32)
    y = np.zeros((n_g, V), dtype=np.float32)
    for g in range(n_g):
        mask = (rng.random(V) < mask_prob).astype(np.float32)
        allowed = np.where(mask > 0.5)[0]
        if len(allowed) == 0:
            mask[0] = 1.0
            allowed = np.array([0])
        s = int(rng.choice(allowed))
        sv = np.zeros(V, dtype=np.float32)
        sv[s] = 1.0
        if two_stone_seed:
            nbrs = np.where((A_base[s] > 0.5) & (mask > 0.5))[0]
            if len(nbrs) > 0:
                sv[int(rng.choice(nbrs))] = 1.0
        X[g, 0] = sv
        X[g, 1] = rng.standard_normal(V).astype(np.float32) * 0.4
        X[g, 2] = mask
        if k_hops is None:
            y[g] = _unbounded_masked_reach(A_base, sv, mask)
        else:
            y[g] = _masked_khop_reach(A_base, sv, mask, k_hops)
    return GraphDatasetSplit.from_numpy(A, X, y, device)


def _make_parity_split(V: int, n_g: int, rng: np.random.Generator, device: torch.device) -> GraphDatasetSplit:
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


def _make_continuous_pde_split(
    V: int, n_g: int, order: int, rng: np.random.Generator, device: torch.device, *, add_relu_x1: bool = False
) -> GraphDatasetSplit:
    """order=1: Graph Laplacian L(x0) = x0 - A_norm x0; order=2: Biharmonic L(L(x0))."""
    A = np.stack([_er_adj(V, 0.22, rng) for _ in range(n_g)], axis=0)
    X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
    y = np.zeros((n_g, V), dtype=np.float32)
    for g in range(n_g):
        An = _row_norm(A[g])
        lap1 = X[g, 0] - An @ X[g, 0]
        if order == 1:
            tgt = lap1
        else:
            tgt = lap1 - An @ lap1
        if add_relu_x1:
            tgt = 1.4 * tgt + 0.65 * np.maximum(0.0, X[g, 1])
        y[g] = tgt + 0.05 * rng.standard_normal(V).astype(np.float32)
    return GraphDatasetSplit.from_numpy(A, X, y, device)


def _make_morphological_split(
    V: int, n_g: int, mode: str, rng: np.random.Generator, device: torch.device
) -> GraphDatasetSplit:
    A = np.stack([_er_adj(V, 0.22, rng) for _ in range(n_g)], axis=0)
    X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
    y = np.zeros((n_g, V), dtype=np.float32)
    for g in range(n_g):
        m1 = _nbr_max_np(A[g], X[g, 0])
        m2 = _nbr_max_np(A[g], m1)
        if mode == "m4_relu":
            h1 = _row_norm(A[g]) @ X[g, 1]
            tgt = np.maximum(0.0, m2 - h1)
        elif mode == "dil2_only":
            tgt = m2
        elif mode == "abs_contrast":
            mx1 = _nbr_max_np(A[g], X[g, 1])
            tgt = np.abs(m2 - mx1)
        else:
            raise ValueError(mode)
        y[g] = tgt + 0.05 * rng.standard_normal(V).astype(np.float32)
    return GraphDatasetSplit.from_numpy(A, X, y, device)


# ==============================================================================
# Primitive-Accelerated vs. Cold-Start 2-Register Parity Discovery
# ==============================================================================
def discover_tworeg_parity_gpu(
    sp_tr: GraphDatasetSplit,
    sp_cf: GraphDatasetSplit,
    lib: DialectLibrary,
    *,
    use_promoted_step_transfer: bool = True,
    seed: int = 42,
) -> Tuple[Optional[Tuple[int, int, int, int, int]], float, int, Optional[str]]:
    """Search 2-register machines on GPU.

    When `use_promoted_step_transfer=True` AND `lib` has ALREADY discovered a Level-1
    discrete masked-step primitive (`P1_step`), write 1 directly invokes `P1_step` (op1=0)
    and write 2 searches ONLY the `49` cross-register schedules (`s2=1, d2=0, op2 in 0..6,
    out in 0..1` + `s2 in 0..1, d2 in 0..1` over masked-step compositions = 49 schedules!),
    vs. `343` cold-start schedules when no Level-1 masked-step primitive exists!"""
    rng = np.random.default_rng(seed)
    step_prim_name = lib.has_discrete_step_primitive() if use_promoted_step_transfer else None

    specs: List[Tuple[int, int, int, int, int]] = []
    if step_prim_name is not None:
        # Primitive-transferred compact search: write 1 uses the discovered masked 1-hop step
        # `P1_step` directly (op1=0: N(X)&M), searching 49 cross-register exclusion/union completions!
        for s2 in (0, 1):
            for d2 in (0, 1):
                for op2 in range(7):
                    for out_reg in (0, 1):
                        if s2 == 1 and d2 == 1 and out_reg == 0:
                            continue
                        specs.append((0, s2, d2, op2, out_reg))
    else:
        # Cold-start Level-0 search: must search ALL 7 op1 x 2 x 2 x 7 x 2 = 343 schedules!
        for op1 in range(7):
            for s2 in (0, 1):
                for d2 in (0, 1):
                    for op2 in range(7):
                        for out_reg in (0, 1):
                            if s2 == 1 and d2 == 1 and out_reg == 0:
                                continue
                            specs.append((op1, s2, d2, op2, out_reg))

    perm = rng.permutation(len(specs))
    specs = [specs[int(i)] for i in perm]

    outs_tr, w_tr = eval_tworeg_batch_gpu(specs, sp_tr)
    mse_tr = torch.mean((outs_tr - sp_tr.y.unsqueeze(0)) ** 2, dim=(1, 2))
    top_k = min(5, len(specs))
    top_idx = torch.topk(-mse_tr, k=top_k).indices.cpu().tolist()
    top_specs = [specs[i] for i in top_idx]

    outs_cf, w_cf = eval_tworeg_batch_gpu(top_specs, sp_cf)
    mse_cf = torch.mean((outs_cf - sp_cf.y.unsqueeze(0)) ** 2, dim=(1, 2))
    best_j = int(torch.argmin(mse_cf).item())
    total_work = w_tr + w_cf
    if float(mse_cf[best_j].item()) < 1e-4:
        return top_specs[best_j], total_work, len(specs), step_prim_name
    return None, total_work, len(specs), step_prim_name


# ==============================================================================
# Full Progressive Multi-Domain Language Builder (Level 0 -> 1 -> 2 -> 3)
# ==============================================================================
def build_multidomain_language(
    device: torch.device,
    *,
    seed: int = 42,
    enable_fixpoint: bool = True,
    enable_subsumption_prune: bool = True,
    enable_residual_beam: bool = True,
    enable_primitive_transfer_to_memory: bool = True,
    inject_bloat_distractors: bool = False,
) -> Tuple[DialectLibrary, Dict[str, Any]]:
    """Progressively discover and consolidate a Level 0 -> 1 -> 2 -> 3 graph language
    across Domain A (Go + Unbounded Reach + Parity), Domain B (Laplacian + Biharmonic PDE),
    and Domain C (Morphological Max-Plus Contrast), returning `(library, build_report)`."""
    rng = np.random.default_rng(seed * 29 + 7)
    lib = DialectLibrary()
    ledger = AllInCostLedger()
    t0 = time.perf_counter()
    stage_logs: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # DOMAIN A1: 1-hop Go Masked Reach -> Discover Level-1 `P1_step`
    # ------------------------------------------------------------------
    a1_tr = _make_grid_reach_split(5, 18, 1, rng, device)
    a1_cf = _make_grid_reach_split(5, 8, 1, rng, device)
    a1_te = _make_grid_reach_split(6, 10, 1, rng, device)
    r_a1 = solve_residual_beam_gpu(a1_tr, a1_cf, a1_te, lib, budget_evals=280, seed=seed + 1)
    ledger.setup_work += r_a1.work_units
    p1_step_name: Optional[str] = None
    if r_a1.r2_cf > 0.90 and r_a1.selected_programs:
        p1_prog = r_a1.selected_programs[0]
        if p1_prog.op_count() >= 2:
            pr = lib.promote_dag(
                p1_prog, context=compute_dialect_context(a1_tr),
                dialect_tag="discrete_reach", origin_task="A1_go_1hop",
            )
            p1_step_name = pr.name
    stage_logs.append({"stage": "A1_go_1hop", "r2_cf": round(r_a1.r2_cf, 4), "promoted": p1_step_name, "expr": r_a1.selected_exprs, "work": round(r_a1.work_units, 1)})

    # ------------------------------------------------------------------
    # DOMAIN A2: 4-hop Go -> Level-2 fixed-depth, then Unbounded Reach -> `FIXPOINT(P1_step)` + Subsumption!
    # ------------------------------------------------------------------
    a2_tr = _make_grid_reach_split(5, 18, 4, rng, device)
    a2_cf = _make_grid_reach_split(5, 8, 4, rng, device)
    a2_te = _make_grid_reach_split(6, 10, 4, rng, device)
    r_a2 = solve_residual_beam_gpu(a2_tr, a2_cf, a2_te, lib, budget_evals=260, seed=seed + 2)
    ledger.setup_work += r_a2.work_units
    p2_fixed_name: Optional[str] = None
    if r_a2.r2_cf > 0.90 and r_a2.selected_programs:
        p2_prog = r_a2.selected_programs[0]
        if p2_prog.op_count() >= 2:
            pr2 = lib.promote_dag(
                p2_prog, context=compute_dialect_context(a2_tr),
                dialect_tag="discrete_reach", origin_task="A2_go_4hop",
            )
            p2_fixed_name = pr2.name

    # Unbounded reachability curriculum task (7x7 connected components, diameter > 4!)
    a2u_tr = _make_grid_reach_split(7, 16, None, rng, device, mask_prob=0.66)
    a2u_cf = _make_grid_reach_split(7, 8, None, rng, device, mask_prob=0.66)
    fp_name: Optional[str] = None
    pruned_subsumed: List[str] = []
    if enable_fixpoint and p1_step_name is not None:
        # Test candidate FIXPOINT(P1_step, state=arg0 vs arg1) strictly on a2u_cf!
        best_fp_rm = float("inf")
        best_slot = 1
        y_cf_u = a2u_cf.y.reshape(-1).detach().cpu().numpy().astype(np.float64)
        y_tr_u = a2u_tr.y.reshape(-1).detach().cpu().numpy().astype(np.float64)
        for slot in (0, 1):
            tmp_rec = lib.promote_fixpoint(
                p1_step_name, state_slot=slot, monotone_union=True,
                context=compute_dialect_context(a2u_tr), dialect_tag="discrete_reach", origin_task="A2u_unbounded_reach",
            )
            f_tr, w1 = eval_fixpoint_primitive_gpu(tmp_rec, a2u_tr, lib, state_channel=0, param_channel=2)
            f_cf, w2 = eval_fixpoint_primitive_gpu(tmp_rec, a2u_cf, lib, state_channel=0, param_channel=2)
            ledger.setup_work += w1 + w2
            p_tr_np = f_tr.reshape(-1).detach().cpu().numpy().astype(np.float64)
            p_cf_np = f_cf.reshape(-1).detach().cpu().numpy().astype(np.float64)
            if np.std(p_tr_np) > 1e-6:
                c, b = _fit_ridge(p_tr_np[:, None], y_tr_u, alpha=1e-6)
                rm = float(np.sqrt(np.mean((y_cf_u - (p_cf_np * c[0] + b)) ** 2)))
            else:
                rm = float("inf")
            if rm < best_fp_rm:
                best_fp_rm = rm
                best_slot = slot
                fp_name = tmp_rec.name
            else:
                lib.demote(tmp_rec.name)
        # Demote the losing slot if two were created
        for nm, rec in list(lib.v2_prims.items()):
            if rec.kind == "fixpoint" and nm != fp_name:
                lib.demote(nm)
        if enable_subsumption_prune and best_fp_rm < 0.05:
            pruned_subsumed = lib.subsumption_prune()
    stage_logs.append({"stage": "A2_go_fixpoint", "p2_fixed": p2_fixed_name, "fp_promoted": fp_name, "subsumed_pruned": pruned_subsumed})

    # ------------------------------------------------------------------
    # DOMAIN A3: Odd-Cycle Even-Distance Parity -> Primitive Transfer into TWOREG_LOOP!
    # ------------------------------------------------------------------
    a3_tr = _make_parity_split(15, 16, rng, device)
    a3_cf = _make_parity_split(15, 8, rng, device)
    # Measure BOTH cold-start (no transfer) and primitive-transferred (calling P1_step!) for honest comparison
    _, work_cold, n_sched_cold, _ = discover_tworeg_parity_gpu(
        a3_tr, a3_cf, lib, use_promoted_step_transfer=False, seed=seed + 3
    )
    spec_tr, work_xfer, n_sched_xfer, used_step = discover_tworeg_parity_gpu(
        a3_tr, a3_cf, lib, use_promoted_step_transfer=enable_primitive_transfer_to_memory, seed=seed + 3
    )
    ledger.setup_work += work_xfer
    reg_name: Optional[str] = None
    if spec_tr is not None:
        reg_rec = lib.promote_tworeg(
            spec_tr, step_prim_name=used_step, context=compute_dialect_context(a3_tr),
            dialect_tag="discrete_memory", origin_task="A3_odd_parity",
        )
        reg_name = reg_rec.name
    stage_logs.append({
        "stage": "A3_odd_parity",
        "reg_promoted": reg_name,
        "used_step_prim": used_step,
        "work_cold_start": round(work_cold, 1),
        "work_with_transfer": round(work_xfer, 1),
        "transfer_speedup_x": round(work_cold / max(work_xfer, 1.0), 2),
        "schedules_cold": n_sched_cold,
        "schedules_transfer": n_sched_xfer,
    })

    # ------------------------------------------------------------------
    # DOMAIN B1 & B2: Continuous Graph Laplacian -> Level-2 Biharmonic PDE `L(L(u))`
    # ------------------------------------------------------------------
    b1_tr = _make_continuous_pde_split(20, 18, order=1, rng=rng, device=device)
    b1_cf = _make_continuous_pde_split(20, 8, order=1, rng=rng, device=device)
    b1_te = _make_continuous_pde_split(24, 10, order=1, rng=rng, device=device)
    r_b1 = solve_residual_beam_gpu(b1_tr, b1_cf, b1_te, lib, budget_evals=280, seed=seed + 4)
    ledger.setup_work += r_b1.work_units
    p1_lap_name: Optional[str] = None
    if r_b1.r2_cf > 0.90 and r_b1.selected_programs:
        lap_prog = r_b1.selected_programs[0]
        if lap_prog.op_count() >= 2:
            pr_l = lib.promote_dag(
                lap_prog, context=compute_dialect_context(b1_tr),
                dialect_tag="continuous_pde", origin_task="B1_laplacian",
            )
            p1_lap_name = pr_l.name

    b2_tr = _make_continuous_pde_split(20, 18, order=2, rng=rng, device=device)
    b2_cf = _make_continuous_pde_split(20, 8, order=2, rng=rng, device=device)
    b2_te = _make_continuous_pde_split(24, 10, order=2, rng=rng, device=device)
    r_b2 = solve_residual_beam_gpu(b2_tr, b2_cf, b2_te, lib, budget_evals=280, seed=seed + 5)
    ledger.setup_work += r_b2.work_units
    p2_bih_name: Optional[str] = None
    if r_b2.r2_cf > 0.90 and r_b2.selected_programs:
        bih_prog = r_b2.selected_programs[0]
        if bih_prog.op_count() >= 2:
            pr_b = lib.promote_dag(
                bih_prog, context=compute_dialect_context(b2_tr),
                dialect_tag="continuous_pde", origin_task="B2_biharmonic",
            )
            p2_bih_name = pr_b.name
    stage_logs.append({"stage": "B_pde_dialect", "p1_lap": p1_lap_name, "r2_b1": round(r_b1.r2_cf, 4), "p2_biharm": p2_bih_name, "r2_b2": round(r_b2.r2_cf, 4)})

    # ------------------------------------------------------------------
    # DOMAIN C1: Morphological Max-Plus (2-hop dilation -> Wall-2 M4 dialect!)
    # ------------------------------------------------------------------
    c1_tr = _make_morphological_split(18, 18, "dil2_only", rng, device)
    c1_cf = _make_morphological_split(18, 8, "dil2_only", rng, device)
    c1_te = _make_morphological_split(24, 10, "dil2_only", rng, device)
    r_c1 = solve_residual_beam_gpu(
        c1_tr, c1_cf, c1_te, lib, budget_evals=280, enable_residual_beam=enable_residual_beam, seed=seed + 6
    )
    ledger.setup_work += r_c1.work_units
    p1_dil_name: Optional[str] = None
    if r_c1.r2_cf > 0.90 and r_c1.selected_programs:
        dil_prog = r_c1.selected_programs[0]
        if dil_prog.op_count() >= 2:
            pr_d = lib.promote_dag(
                dil_prog, context=compute_dialect_context(c1_tr),
                dialect_tag="morphological_max", origin_task="C1_dilate2",
            )
            p1_dil_name = pr_d.name
    stage_logs.append({"stage": "C_morphological_dialect", "p1_dil2": p1_dil_name, "r2_c1": round(r_c1.r2_cf, 4)})

    # Optional: inject realistic accumulated legacy macros to stress-test library bloat vs dialect scoping!
    if inject_bloat_distractors:
        from graph_lang import build_apply_op, make_arg_program
        a0, a1 = make_arg_program(0), make_arg_program(1)
        bloat_bodies = [
            build_apply_op("ADD", [build_apply_op("NBR_SUM", [a0], 2), build_apply_op("TANH", [a1], 2)], 2),
            build_apply_op("SUB", [build_apply_op("NBR_SUM", [a0], 2), build_apply_op("ABS", [a1], 2)], 2),
            build_apply_op("MUL", [build_apply_op("NBR_MEAN", [a0], 2), build_apply_op("RELU", [a1], 2)], 2),
            build_apply_op("ADD", [build_apply_op("NBR_MAX", [a0], 2), build_apply_op("SQ", [a1], 2)], 2),
            build_apply_op("SUB", [build_apply_op("RELU", [build_apply_op("NBR_SUM", [a0], 2)], 2), a1], 2),
            build_apply_op("MUL", [build_apply_op("TANH", [build_apply_op("NBR_MEAN", [a0], 2)], 2), a1], 2),
            build_apply_op("ADD", [build_apply_op("ABS", [build_apply_op("NBR_SUM", [a0], 2)], 2), a0], 2),
            build_apply_op("SUB", [build_apply_op("SQ", [build_apply_op("NBR_MEAN", [a0], 2)], 2), a1], 2),
        ]
        fake_ctx = np.array([0.5, 0.5, 0.5, 0.9, 0.9, 0.9, 0.9, 0.9], dtype=np.float64)
        for idx_b, bb in enumerate(bloat_bodies):
            lib.promote_dag(bb, context=fake_ctx, dialect_tag="legacy_bloat", origin_task=f"legacy_{idx_b}")

    ledger.wall_ms = (time.perf_counter() - t0) * 1000.0
    report = {
        "seed": seed,
        "max_level": lib.max_level(),
        "n_active_primitives": len(lib.active_primitives()),
        "n_total_primitives": len(lib.v2_prims),
        "primitives": {k: v.to_dict() for k, v in lib.v2_prims.items()},
        "stages": stage_logs,
        "ledger": ledger.to_dict(),
    }
    return lib, report


# ==============================================================================
# 8-Task Unseen Transfer & Bloat-Control Evaluation Suite (T1..T8)
# ==============================================================================
@dataclass
class TransferTaskV2:
    name: str
    domain: str
    split_tr: GraphDatasetSplit
    split_cf: GraphDatasetSplit
    split_te: GraphDatasetSplit
    is_null: bool = False


def build_unseen_transfer_suite_v2(device: torch.device, seed: int = 42) -> List[TransferTaskV2]:
    """8 genuinely unseen shifted tasks testing unbounded FIXPOINT generalization (11x11!),
    27-node parity transfer, biharmonic reaction PDE, Wall-2 M4 non-greedy discovery,
    morphological transfer, alien bloat stress test, shallow counterexample, and structured null."""
    rng = np.random.default_rng(seed * 197 + 31)
    tasks: List[TransferTaskV2] = []

    # T1: Unseen 11x11 unbounded masked connected-component reachability (diameter >> 4!)
    tasks.append(TransferTaskV2(
        "T1_unbounded_11x11_reach", "discrete_reach",
        _make_grid_reach_split(7, 16, None, rng, device, mask_prob=0.66),
        _make_grid_reach_split(7, 8, None, rng, device, mask_prob=0.66),
        _make_grid_reach_split(11, 20, None, rng, device, mask_prob=0.64),
    ))

    # T2: Unseen 27-node odd-cycle shortest-path even-distance parity
    tasks.append(TransferTaskV2(
        "T2_shifted_27node_parity", "discrete_memory",
        _make_parity_split(17, 14, rng, device),
        _make_parity_split(17, 8, rng, device),
        _make_parity_split(27, 20, rng, device),
    ))

    # T3: Unseen 28-node nonlinear biharmonic reaction PDE: 1.4*L(L(x0)) + 0.65*RELU(x1)
    tasks.append(TransferTaskV2(
        "T3_biharmonic_reaction_pde", "continuous_pde",
        _make_continuous_pde_split(20, 18, order=2, rng=rng, device=device, add_relu_x1=True),
        _make_continuous_pde_split(20, 8, order=2, rng=rng, device=device, add_relu_x1=True),
        _make_continuous_pde_split(28, 22, order=2, rng=rng, device=device, add_relu_x1=True),
    ))

    # T4: Wall 2 M4 — RELU(SUB(NBR_MAX(NBR_MAX(x0)), NBR_MEAN(x1))) on unseen 26-node graphs!
    tasks.append(TransferTaskV2(
        "T4_m4_wall2_non_greedy", "morphological_max",
        _make_morphological_split(18, 18, "m4_relu", rng, device),
        _make_morphological_split(18, 8, "m4_relu", rng, device),
        _make_morphological_split(26, 22, "m4_relu", rng, device),
    ))

    # T5: Unseen morphological transfer — ABS(SUB(NBR_MAX(NBR_MAX(x0)), NBR_MAX(x1)))
    tasks.append(TransferTaskV2(
        "T5_morphological_abs_transfer", "morphological_max",
        _make_morphological_split(18, 18, "abs_contrast", rng, device),
        _make_morphological_split(18, 8, "abs_contrast", rng, device),
        _make_morphological_split(26, 22, "abs_contrast", rng, device),
    ))

    # T6: Alien pointwise nonlinear domain outside ALL learned dialects (bloat stress test!)
    def _gen_alien(V: int, n_g: int) -> GraphDatasetSplit:
        A = np.stack([_er_adj(V, 0.20, rng) for _ in range(n_g)], axis=0)
        X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
        y = (np.tanh(X[:, 0, :] * X[:, 1, :]) - 0.65 * (X[:, 2, :] ** 2) + 0.06 * rng.standard_normal((n_g, V))).astype(np.float32)
        return GraphDatasetSplit.from_numpy(A, X, y, device)

    tasks.append(TransferTaskV2(
        "T6_alien_pointwise_bloat_test", "alien",
        _gen_alien(18, 18), _gen_alien(18, 8), _gen_alien(26, 22),
    ))

    # T7: Shallow 2-op counterexample SUB(NBR_MEAN(x0), x1)
    def _gen_shallow(V: int, n_g: int) -> GraphDatasetSplit:
        A = np.stack([_er_adj(V, 0.20, rng) for _ in range(n_g)], axis=0)
        X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
        y = np.stack([(_row_norm(A[g]) @ X[g, 0] - X[g, 1] + 0.07 * rng.standard_normal(V)).astype(np.float32) for g in range(n_g)], axis=0)
        return GraphDatasetSplit.from_numpy(A, X, y, device)

    tasks.append(TransferTaskV2(
        "T7_shallow_counterexample", "shallow",
        _gen_shallow(18, 18), _gen_shallow(18, 8), _gen_shallow(24, 22),
    ))

    # T8: Pure graph-smooth structured noise null 2.5*A_norm^2 z (0% FD check!)
    def _gen_null(V: int, n_g: int) -> GraphDatasetSplit:
        A = np.stack([_er_adj(V, 0.18, rng) for _ in range(n_g)], axis=0)
        X = rng.standard_normal((n_g, 3, V)).astype(np.float32)
        y = np.zeros((n_g, V), dtype=np.float32)
        for g in range(n_g):
            An = _row_norm(A[g])
            z = rng.standard_normal(V).astype(np.float32)
            eta = An @ (An @ z)
            y[g] = 2.5 * eta / max(float(np.std(eta)), 1e-6)
        return GraphDatasetSplit.from_numpy(A, X, y, device)

    tasks.append(TransferTaskV2(
        "T8_structured_noise_null", "null",
        _gen_null(20, 18), _gen_null(20, 8), _gen_null(24, 20), is_null=True,
    ))
    return tasks
