"""GraphLang v2 Op-Fused Bytecode VM (Solving Wall 1: Heterogeneous AST Kernel-Launch Overhead).

Backed by Lean 4 theorem `HASAGraphLangV2.compile_exec_equiv`:
Compiles an arbitrary heterogeneous frontier of K GraphLang ASTs into a shared,
common-subexpression-eliminated (CSE), topological level-aligned register-tape bytecode
schedule where ALL instances of the same opcode across ALL distinct AST templates at level L
execute in ONE single batched RTX 3060 CUDA tensor op!

Also fuses compatible `fix` nodes across different templates while sharing all pre-fix and
post-fix incidence/algebra/readout ops in the single flat register bank.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from graphlang_core import Expr, GraphLangLibrary, expand_expr
from graphlang_runtime import (
    FixStatus,
    INF_SENTINEL,
    RichGraphBatch,
    _agg_gpu,
    _eval_batch_expr_gpu,
    _extract_structural_template,
    _readout_gpu,
    ensure_gpu_batch,
)


@dataclass
class CompiledVMProgram:
    """Level-aligned op-fused bytecode schedule for K heterogeneous GraphLang ASTs."""
    n_programs: int
    n_unique_nodes: int
    n_levels: int
    n_op_dispatches: int
    output_regs: List[int]
    # levels[lvl] = dict[op_key -> list[(reg_id, arg_regs, expr)]]
    levels: List[Dict[str, List[Tuple[int, Tuple[int, ...], Expr]]]]
    reg_exprs: List[Expr]


def compile_frontier_to_vm(
    exprs: Sequence[Expr],
    lib: Optional[GraphLangLibrary] = None,
) -> CompiledVMProgram:
    """Compile K arbitrary GraphLang ASTs into a CSE-deduplicated, level-aligned bytecode schedule."""
    expr_to_reg: Dict[Expr, int] = {}
    reg_exprs: List[Expr] = []
    reg_level: Dict[int, int] = {}
    reg_args: Dict[int, Tuple[int, ...]] = {}

    def _visit(e: Expr) -> int:
        if e in expr_to_reg:
            return expr_to_reg[e]
        if e.op in ("fix", "repeat"):
            # Only compile outer init & ctx args as DAG dependencies; inner body uses local slots!
            outer_regs = tuple(_visit(a) for a in e.args[1:])
            lvl = (1 + max((reg_level[r] for r in outer_regs), default=-1))
            rid = len(reg_exprs)
            expr_to_reg[e] = rid
            reg_exprs.append(e)
            reg_level[rid] = lvl
            reg_args[rid] = outer_regs
            return rid
        arg_regs = tuple(_visit(a) for a in e.args)
        lvl = 0 if not arg_regs else 1 + max(reg_level[r] for r in arg_regs)
        rid = len(reg_exprs)
        expr_to_reg[e] = rid
        reg_exprs.append(e)
        reg_level[rid] = lvl
        reg_args[rid] = arg_regs
        return rid

    output_regs: List[int] = []
    for ex in exprs:
        exp = expand_expr(ex, lib)
        output_regs.append(_visit(exp))

    max_lvl = max(reg_level.values(), default=-1)
    levels: List[Dict[str, List[Tuple[int, Tuple[int, ...], Expr]]]] = [{} for _ in range(max_lvl + 1)]
    for rid, ex in enumerate(reg_exprs):
        lvl = reg_level[rid]
        # Group fix/repeat by structural body template so identical loops batch across ASTs!
        if ex.op in ("fix", "repeat"):
            op_key = f"{ex.op}::{ex.val}::{ex.args[0].pretty()}"
        elif ex.op == "damp_mix":
            op_key = f"damp_mix::{ex.val}"
        else:
            op_key = ex.op
        levels[lvl].setdefault(op_key, []).append((rid, reg_args[rid], ex))

    n_dispatches = sum(len(d) for d in levels)
    return CompiledVMProgram(
        n_programs=len(exprs),
        n_unique_nodes=len(reg_exprs),
        n_levels=len(levels),
        n_op_dispatches=n_dispatches,
        output_regs=output_regs,
        levels=levels,
        reg_exprs=reg_exprs,
    )


@torch.no_grad()
def execute_vm_gpu(
    vm: CompiledVMProgram,
    batch: RichGraphBatch,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Execute level-aligned op-fused bytecode VM on RTX 3060 CUDA!"""
    t0 = time.perf_counter()
    gc, h2d_ms = ensure_gpu_batch(batch, dtype)
    dev = gc["ones"].device
    torch.cuda.reset_peak_memory_stats(dev)
    torch.cuda.synchronize()
    t_ex0 = time.perf_counter()

    V, E, G = batch.n_nodes, batch.n_edges, batch.n_graphs
    regs: Dict[int, object] = {}        # reg_id -> Tensor (V,) or (E,) or (G,) or tuple of Tensors
    reg_ok: Dict[int, torch.Tensor] = {}  # reg_id -> (G,) bool health tensor (only for fix-dependent regs)

    def _merge_health(arg_rids: Tuple[int, ...]) -> Optional[torch.Tensor]:
        h = None
        for r in arg_rids:
            if r in reg_ok:
                h = reg_ok[r] if h is None else (h & reg_ok[r])
        return h

    for lvl_dict in vm.levels:
        for op_key, items in lvl_dict.items():
            op = items[0][2].op
            W = len(items)

            # ---- Leaf inputs (Level 0) ----
            if op == "seed":
                for rid, _, _ in items:
                    regs[rid] = gc["seed_ind"]
                continue
            if op == "ones":
                for rid, _, _ in items:
                    regs[rid] = gc["ones"]
                continue
            if op == "zeros":
                for rid, _, _ in items:
                    regs[rid] = gc["zeros"]
                continue
            if op == "const":
                for rid, _, ex in items:
                    regs[rid] = torch.full((V,), float(ex.val), dtype=dtype, device=dev)
                continue
            if op == "eq":
                for rid, _, ex in items:
                    regs[rid] = (gc["states"] == int(ex.val)).to(dtype)
                continue
            if op == "neq":
                for rid, _, ex in items:
                    regs[rid] = (gc["states"] != int(ex.val)).to(dtype)
                continue
            if op == "feat":
                for rid, _, ex in items:
                    regs[rid] = gc["node_feats"][:, int(ex.val)]
                continue
            if op == "edge_feat":
                for rid, _, ex in items:
                    regs[rid] = gc["edge_feats"][:, int(ex.val)]
                continue

            # ---- Tuple constructors & projections ----
            if op in ("pair", "triple"):
                for rid, ar, _ in items:
                    regs[rid] = tuple(regs[a] for a in ar)
                    h = _merge_health(ar)
                    if h is not None:
                        reg_ok[rid] = h
                continue
            if op in ("fst", "snd", "t0", "t1", "t2"):
                p_idx = {"fst": 0, "snd": 1, "t0": 0, "t1": 1, "t2": 2}[op]
                for rid, ar, _ in items:
                    regs[rid] = regs[ar[0]][p_idx]
                    if ar[0] in reg_ok:
                        reg_ok[rid] = reg_ok[ar[0]]
                continue

            # ---- Fused Unary Ops across ALL W heterogeneous registers at once! ----
            if op in ("abs", "e_abs", "neg", "e_neg", "gt0", "inf_mask", "step_mod3", "src", "dst", "edge_diff"):
                A = torch.stack([regs[ar[0]] for _, ar, _ in items], dim=1)
                if op in ("abs", "e_abs"):
                    R = torch.abs(A)
                elif op in ("neg", "e_neg"):
                    R = -A
                elif op == "gt0":
                    R = (A > 0.5).to(dtype)
                elif op == "inf_mask":
                    R = torch.where(A > 0.5, torch.zeros_like(A), torch.full_like(A, INF_SENTINEL))
                elif op == "step_mod3":
                    R = torch.remainder(torch.round(A) + 1.0, 3.0)
                elif op == "src":
                    R = A[gc["src_idx"]]
                elif op == "dst":
                    R = A[gc["dst_idx"]]
                elif op == "edge_diff":
                    R = A[gc["dst_idx"]] - A[gc["src_idx"]]
                for j, (rid, ar, _) in enumerate(items):
                    regs[rid] = R[:, j]
                    if ar[0] in reg_ok:
                        reg_ok[rid] = reg_ok[ar[0]]
                continue

            # ---- Fused Edge -> Node Aggregations across ALL W heterogeneous registers! ----
            if op.startswith("agg_"):
                A = torch.stack([regs[ar[0]] for _, ar, _ in items], dim=1)
                R = _agg_gpu(A, gc, batch, op[4:])
                for j, (rid, ar, _) in enumerate(items):
                    regs[rid] = R[:, j]
                    if ar[0] in reg_ok:
                        reg_ok[rid] = reg_ok[ar[0]]
                continue

            # ---- Fused Binary Ops across ALL W heterogeneous registers! ----
            if op in ("add", "e_add", "sub", "e_sub", "mul", "e_mul", "max", "e_max", "min", "e_min", "and_not", "damp_mix", "neg_cycle_witness"):
                A = torch.stack([regs[ar[0]] for _, ar, _ in items], dim=1)
                B = torch.stack([regs[ar[1]] for _, ar, _ in items], dim=1)
                if op in ("add", "e_add"):
                    R = A + B
                elif op in ("sub", "e_sub"):
                    R = A - B
                elif op in ("mul", "e_mul"):
                    R = A * B
                elif op in ("max", "e_max"):
                    R = torch.maximum(A, B)
                elif op in ("min", "e_min"):
                    R = torch.minimum(A, B)
                elif op == "and_not":
                    R = torch.clamp(A - B, min=0.0)
                elif op == "damp_mix":
                    gm = float(items[0][2].val)
                    R = (1.0 - gm) * A + gm * B
                elif op == "neg_cycle_witness":
                    d = A.clone()
                    n_per_node = gc["graph_n_nodes"][gc["graph_id"]].to(torch.int64).unsqueeze(1)
                    max_n = int(batch.graph_n_nodes.max()) if G > 0 else 0
                    for t in range(1, max_n):
                        cand = torch.minimum(d, _agg_gpu(d[gc["src_idx"]] + B, gc, batch, "min"))
                        d = torch.where(t < n_per_node, cand, d)
                    cand_n = torch.minimum(d, _agg_gpu(d[gc["src_idx"]] + B, gc, batch, "min"))
                    R = ((d - cand_n) > 1e-5).to(dtype)
                for j, (rid, ar, _) in enumerate(items):
                    regs[rid] = R[:, j]
                    h = _merge_health(ar)
                    if h is not None:
                        reg_ok[rid] = h
                continue

            # ---- Fused Global Readouts across ALL W heterogeneous registers! ----
            if op in ("g_sum", "g_mean", "g_max", "g_min", "at_seed", "eg_sum", "eg_mean", "eg_max"):
                A = torch.stack([regs[ar[0]] for _, ar, _ in items], dim=1)
                R = _readout_gpu(A, gc, batch, op)
                for j, (rid, ar, _) in enumerate(items):
                    regs[rid] = R[:, j]
                    if ar[0] in reg_ok:
                        reg_ok[rid] = reg_ok[ar[0]]
                continue

            # ---- Fused Fixpoint / Repeat Blocks grouped by body template across ALL ASTs! ----
            if op in ("fix", "repeat"):
                ex0 = items[0][2]
                n_outer = len(items[0][1])
                slot_vals: Dict[int, object] = {}
                for oi in range(n_outer):
                    v0 = regs[items[0][1][oi]]
                    if isinstance(v0, tuple):
                        slot_vals[oi] = tuple(
                            torch.stack([regs[ar[oi]][ci] for _, ar, _ in items], dim=1)
                            for ci in range(len(v0))
                        )
                    else:
                        slot_vals[oi] = torch.stack([regs[ar[oi]] for _, ar, _ in items], dim=1)
                # Build slotted fix/repeat AST referencing outer slot_vals
                outer_slots = tuple(Expr("slot", (), oi) for oi in range(n_outer))
                slotted_ex = Expr(op, (ex0.args[0],) + outer_slots, ex0.val)
                st_list: List[torch.Tensor] = []
                res_w = _eval_batch_expr_gpu(slotted_ex, gc, batch, slot_vals, W, dtype, st_list)
                ok_w = torch.ones((G, W), dtype=torch.bool, device=dev)
                for sc in st_list:
                    ok_w = ok_w & (sc == int(FixStatus.CONVERGED))
                for j, (rid, ar, _) in enumerate(items):
                    if isinstance(res_w, tuple):
                        regs[rid] = tuple(c[:, j] for c in res_w)
                    else:
                        regs[rid] = res_w[:, j]
                    h_prev = _merge_health(ar)
                    reg_ok[rid] = ok_w[:, j] if h_prev is None else (h_prev & ok_w[:, j])
                continue

            raise ValueError(f"VM unsupported op: {op}")

    # Collect K output scalars into (G, K)
    out_t = torch.stack([regs[r] for r in vm.output_regs], dim=1)
    ok_cols = [reg_ok[r] if r in reg_ok else torch.ones(G, dtype=torch.bool, device=dev) for r in vm.output_regs]
    ok_t = torch.stack(ok_cols, dim=1)

    torch.cuda.synchronize()
    exec_ms = (time.perf_counter() - t_ex0) * 1000.0
    td0 = time.perf_counter()
    vals_np = out_t.detach().cpu().numpy().astype(np.float64)
    ok_np = ok_t.detach().cpu().numpy()
    d2h_ms = (time.perf_counter() - td0) * 1000.0
    peak_mem_mb = torch.cuda.max_memory_allocated(dev) / 1e6
    total_ms = (time.perf_counter() - t0) * 1000.0

    return vals_np, ok_np, {
        "backend": f"vm_gpu_{'fp64' if dtype == torch.float64 else 'fp32'}",
        "n_programs": vm.n_programs,
        "n_unique_nodes": vm.n_unique_nodes,
        "n_levels": vm.n_levels,
        "n_op_dispatches": vm.n_op_dispatches,
        "h2d_ms": round(h2d_ms, 2),
        "exec_ms": round(exec_ms, 2),
        "d2h_ms": round(d2h_ms, 2),
        "total_ms": round(total_ms, 2),
        "peak_gpu_mem_mb": round(peak_mem_mb, 2),
    }
