"""Full Level-1 / Level-2 / Level-3 Graph-Writing Rules Benchmark.

Phase 1 (Source Curriculum):
  - Solves 6 source_train + 3 source_dev small-graph tasks strictly from elementary
    atomic operations (Level 2 scratch), logging all paired intervention steps.
  - Consolidates discovered reusable subgraphs into a frozen MacroLibrary via
    repetition detection + Plotkin anti-unification.
  - Learns a sparse transferable GraphWritingPolicy via pinned Layer Cake
    (`layer_cake_fit_gaussian`) plus a dependence-preserving task-permuted null control.
  - Computes strict two-part MDL compression bits (`L_atomic` vs `L_lib + L_compressed`).

Phase 2 (Held-Out Transfer across 14 Unfamiliar Tasks):
  - Evaluates 12 arms (Level-1 Ceiling, Level-2 Scratch, Level-3 Full, Level-3 Macros-Only,
    Level-3 Permuted, Level-3 No-Query, Level-3 Random-Query, Greedy-Atomic, BFS-Grammar,
    Always-Depth-2, Always-Closure, PyTorch 3-layer & 6-layer MPNN GNNs) at matched budgets.
  - Retains ALL negative results and open walls (e.g. Even-Hop Z_2 Parity, Real ESOL).

Phase 3 (Active vs Random Query Multi-Seed Check):
  - Runs 10 seeds on ambiguous tasks (Go 5A, Go-Capped-2, BA-2Hop, WS-Noisy-PPR) to measure
    unbiased disambiguation accuracy at Q=1..2.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.linear_model import RidgeCV

PKG_PARENT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from graph_rule_learner.graph_ir import (
    ComputationalGraph,
    Expr,
    GraphBatch,
    MacroLibrary,
    evaluate_expr,
    fit_leashed_graph,
)
from graph_rule_learner.graph_writer import (
    DiscoveryResult,
    SANGraphWriter,
    consolidate_macro_library,
)
from graph_rule_learner.meta_policy import (
    EditStepLog,
    GraphWritingPolicy,
    fit_meta_policy_layer_cake,
)
from graph_rule_learner.tasks import (
    GraphTask,
    build_source_curriculum,
    build_transfer_suite,
    oracle_boundary_state,
    oracle_comp_size,
    oracle_weighted_comp,
)


def _metrics(pred: np.ndarray, y: np.ndarray, cat_thr: float) -> Dict[str, Any]:
    pred = np.asarray(pred, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    err = pred - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    var_y = float(np.var(y))
    r2 = 1.0 - float(np.mean(err ** 2)) / max(var_y, 1e-12) if var_y > 1e-12 else 0.0
    cat_rate = float(np.mean(np.abs(err) >= cat_thr))
    exact_rate = float(np.mean(np.abs(err) <= 1e-2))
    return {
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "r2": round(r2, 4),
        "cat_rate": round(cat_rate, 5),
        "exact_rate": round(exact_rate, 5),
    }


def _eval_level1_bfs_ceiling(task: GraphTask) -> Dict[str, Any]:
    """Level-1 Ceiling: hand-supplied BFS connected-component & 1-hop features + Ridge.
    Explicitly labeled as a SUPPLIED CEILING (NOT autonomous discovery!)."""
    t0 = time.perf_counter()

    tr_b = task.train_batch

    # Fast direct feature extraction on instances stored via subset if needed
    def _batch_to_insts(b: GraphBatch):
        if b.instances is not None:
            return b.instances
        # Extract from CSR once
        from graph_rule_learner.graph_ir import GraphInstance
        coo = b.adj.tocoo()
        emap: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(b.n_graphs)}
        for u, v in zip(coo.row, coo.col):
            if u < v:
                gid = int(b.graph_id[u])
                off = int(b.graph_offsets[gid])
                emap[gid].append((int(u) - off, int(v) - off))
        out = []
        for gid in range(b.n_graphs):
            off = int(b.graph_offsets[gid])
            n = int(b.n_nodes_per_graph[gid])
            sg = int(b.seed_indices[gid])
            nf = None if b.node_feats is None else b.node_feats[off : off + n]
            out.append(GraphInstance(n, emap[gid], b.node_states[off : off + n], seed=(sg - off) if sg >= 0 else -1, node_feats=nf, context=int(b.context[gid])))
        return out

    def _featurize_fast(b: GraphBatch) -> np.ndarray:
        rows = []
        for g in _batch_to_insts(b):
            if g.seed >= 0:
                c_sz = oracle_comp_size(g, None, True)
                b_0 = oracle_boundary_state(g, 0, None)
                b_m1 = oracle_boundary_state(g, -1, None)
                b0_0 = oracle_boundary_state(g, 0, 0)
                c_2 = oracle_comp_size(g, 2, True)
                b0_2 = oracle_boundary_state(g, 0, 2)
                w_c = oracle_weighted_comp(g, None) if g.node_feats is not None else 0.0
                rows.append([c_sz, b_0, b_m1, b0_0, c_2, b0_2, w_c, float(g.n_nodes), float(len(g.edges))])
            else:
                n_c = float(np.sum(g.node_states == 0))
                n_o = float(np.sum(g.node_states == 1))
                n_n = float(np.sum(g.node_states == 2))
                ar = float(np.sum(g.node_feats[:, 1])) if (g.node_feats is not None and g.node_feats.shape[1] > 1) else 0.0
                rows.append([n_c, n_o, n_n, ar, 0.0, 0.0, 0.0, float(g.n_nodes), float(len(g.edges))])
        return np.asarray(rows, dtype=np.float64)

    Xtr = _featurize_fast(tr_b)
    Xid = _featurize_fast(task.test_id_batch)
    Xood = _featurize_fast(task.test_ood_batch)
    reg = RidgeCV(alphas=np.logspace(-5, 3, 17)).fit(Xtr, task.y_train)
    return {
        "id": _metrics(reg.predict(Xid), task.y_test_id, task.cat_threshold),
        "ood": _metrics(reg.predict(Xood), task.y_test_ood, task.cat_threshold),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def _eval_mpnn_gnn(task: GraphTask, *, n_layers: int = 3, hidden: int = 48, epochs: int = 100, seed: int = 42) -> Dict[str, Any]:
    """PyTorch Message-Passing GNN baseline (trained on exact same train/val graphs!)."""
    import torch
    import torch.nn as nn

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    obs_states = task.train_batch.observed_states
    has_feats = task.train_batch.node_feats is not None
    d_cont = task.train_batch.node_feats.shape[1] if has_feats else 0

    def _to_t(b: GraphBatch):
        cols = [b.seed_mask, b.eq_seed]
        for st in obs_states:
            cols.append((b.node_states == st).astype(np.float32))
        if has_feats and b.node_feats is not None:
            for j in range(d_cont):
                cols.append(b.node_feats[:, j].astype(np.float32))
        # Append per-node context flag
        cols.append(b.context[b.graph_id].astype(np.float32))
        nf = np.column_stack(cols).astype(np.float32)
        coo = b.adj.tocoo()
        if len(coo.row) > 0:
            idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device)
            val = torch.ones(len(coo.row), dtype=torch.float32, device=device)
            adj_t = torch.sparse_coo_tensor(idx, val, size=(b.n_total, b.n_total), device=device).coalesce()
            # Normalized adjacency for stable multi-layer MPNN
            coo_n = b.adj_norm.tocoo()
            idx_n = torch.tensor(np.vstack([coo_n.row, coo_n.col]), dtype=torch.long, device=device)
            val_n = torch.tensor(coo_n.data, dtype=torch.float32, device=device)
            adj_nt = torch.sparse_coo_tensor(idx_n, val_n, size=(b.n_total, b.n_total), device=device).coalesce()
        else:
            adj_t = torch.sparse_coo_tensor(torch.zeros((2, 0), dtype=torch.long, device=device), torch.zeros(0, device=device), size=(b.n_total, b.n_total), device=device).coalesce()
            adj_nt = adj_t
        gid_t = torch.tensor(b.graph_id, dtype=torch.long, device=device)
        return torch.tensor(nf, dtype=torch.float32, device=device), adj_t, adj_nt, gid_t, b.n_graphs

    class MPNN(nn.Module):
        def __init__(self, d_in: int, h: int, L: int):
            super().__init__()
            self.enc = nn.Linear(d_in, h)
            self.self_lin = nn.ModuleList([nn.Linear(h, h) for _ in range(L)])
            self.sum_lin = nn.ModuleList([nn.Linear(h, h) for _ in range(L)])
            self.mean_lin = nn.ModuleList([nn.Linear(h, h) for _ in range(L)])
            self.head = nn.Sequential(nn.Linear(h * 2, h), nn.SiLU(), nn.Linear(h, 1))

        def forward(self, x, adj_t, adj_nt, gid_t, n_g: int):
            h = torch.relu(self.enc(x))
            for sl, sml, ml in zip(self.self_lin, self.sum_lin, self.mean_lin):
                a_sum = torch.sparse.mm(adj_t, h)
                a_mean = torch.sparse.mm(adj_nt, h)
                h = torch.relu(sl(h) + 0.25 * sml(a_sum) + ml(a_mean))
            p_sum = torch.zeros((n_g, h.shape[1]), dtype=h.dtype, device=h.device)
            p_sum.index_add_(0, gid_t, h)
            cnts = torch.zeros((n_g, 1), dtype=h.dtype, device=h.device)
            cnts.index_add_(0, gid_t, torch.ones((h.shape[0], 1), dtype=h.dtype, device=h.device))
            p_mean = p_sum / torch.clamp(cnts, min=1.0)
            return self.head(torch.cat([p_sum, p_mean], dim=1)).squeeze(-1)

    tr_t = _to_t(task.train_batch)
    va_t = _to_t(task.val_batch)
    y_tr_t = torch.tensor(task.y_train, dtype=torch.float32, device=device)
    y_va_t = torch.tensor(task.y_val, dtype=torch.float32, device=device)

    model = MPNN(tr_t[0].shape[1], hidden, n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=2e-4)
    best_va = float("inf")
    best_st = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = torch.mean((model(*tr_t) - y_tr_t) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(torch.mean((model(*va_t) - y_va_t) ** 2).item())
        if vl < best_va:
            best_va = vl
            best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        p_id = model(*_to_t(task.test_id_batch)).cpu().numpy().astype(np.float64)
        p_ood = model(*_to_t(task.test_ood_batch)).cpu().numpy().astype(np.float64)
    return {
        "id": _metrics(p_id, task.y_test_id, task.cat_threshold),
        "ood": _metrics(p_ood, task.y_test_ood, task.cat_threshold),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def _eval_fixed_policy(task: GraphTask, lib: MacroLibrary, *, force_recursion: bool) -> Dict[str, Any]:
    """Fixed-depth (always bounded d<=2, no recursion) vs Always-Closure (always prefer FixPoint) baselines."""
    t0 = time.perf_counter()
    if not force_recursion:
        w = SANGraphWriter(
            mode="level3_macros_only", library=lib, eval_budget_per_round=8, max_rounds=4,
            enable_compression=False, enable_recursion=False, use_pioneer=False, seed=42,
        )
        res = w.fit(task.task_id, task.train_batch, task.y_train, task.val_batch, task.y_val)
        m = res.model
    else:
        # Always-Closure: run Level-3 macros and always pick recursive rival if any tie exists!
        w = SANGraphWriter(
            mode="level3_macros_only", library=lib, eval_budget_per_round=8, max_rounds=4,
            enable_compression=True, enable_recursion=True, use_pioneer=False, seed=42,
        )
        res = w.fit(task.task_id, task.train_batch, task.y_train, task.val_batch, task.y_val)
        rec_cands = [cm for cm in res.competing_models if cm.uses_recursion()]
        m = rec_cands[0] if rec_cands else res.model
    return {
        "id": _metrics(m.predict(task.test_id_batch), task.y_test_id, task.cat_threshold),
        "ood": _metrics(m.predict(task.test_ood_batch), task.y_test_ood, task.cat_threshold),
        "used_recursion": m.uses_recursion(),
        "evals": res.n_candidates_evaluated,
        "expr": m.describe(),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def run_phase1_source_curriculum() -> Tuple[MacroLibrary, GraphWritingPolicy, GraphWritingPolicy, Dict[str, Any]]:
    print("=========================================================================")
    print("PHASE 1: SOURCE CURRICULUM SELF-ABSTRACTION (Level-2 Scratch -> Level-3)")
    print("=========================================================================")
    src_train, src_dev = build_source_curriculum(seed=2026)

    train_results: List[DiscoveryResult] = []
    dev_results: List[DiscoveryResult] = []
    train_logs: List[EditStepLog] = []
    dev_logs: List[EditStepLog] = []
    summary_rows: List[Dict[str, Any]] = []

    # 1A. Solve source_train tasks from scratch (empty library!) to discover reusable subgraphs
    running_lib = MacroLibrary()
    for t in src_train:
        w = SANGraphWriter(
            mode="level2_scratch",
            library=running_lib,  # Accumulate macros sequentially across curriculum!
            eval_budget_per_round=14,
            max_rounds=5,
            use_pioneer=True,
            seed=42,
        )
        q_bud = 2 if t.noise_std > 0 else 1
        res = w.fit(
            t.task_id, t.train_batch, t.y_train, t.val_batch, t.y_val,
            oracle_fn=t.oracle_fn, query_spec=t.query_spec,
            query_budget=q_bud, query_strategy="active",
            record_full_step_logs=True,
        )
        train_results.append(res)
        train_logs.extend(res.step_logs)
        for m in res.discovered_macros:
            running_lib.add(m)
        sc_ood = _metrics(res.model.predict(t.test_ood_batch), t.y_test_ood, t.cat_threshold)
        print(
            f"[SRC-TR] {t.task_id:26s} | evals={res.n_candidates_evaluated:3d} | rec={int(res.used_recursion)}/{int(t.true_needs_recursion)} | "
            f"OOD_RMSE={sc_ood['rmse']:.5f} (R2={sc_ood['r2']:+.3f}) | bits={res.atomic_bits:.1f}->{res.compressed_bits:.1f}"
        )
        print(f"         expr: {res.model.describe()}")
        summary_rows.append({
            "task_id": t.task_id, "split": "source_train", "evals": res.n_candidates_evaluated,
            "used_recursion": res.used_recursion, "true_recursion": t.true_needs_recursion,
            "ood_rmse": sc_ood["rmse"], "ood_r2": sc_ood["r2"],
            "atomic_bits": res.atomic_bits, "compressed_bits": res.compressed_bits,
            "expr": res.model.describe(),
        })

    # Consolidate frozen MacroLibrary (deduplication + Plotkin anti-unification)
    frozen_lib = consolidate_macro_library(train_results)
    print(f"\nConsolidated Frozen MacroLibrary ({len(frozen_lib.macros)} macros, L_lib={frozen_lib.library_mdl_bits():.1f} bits):")
    for mid, m in frozen_lib.macros.items():
        print(f"  {mid}: {m.body.pretty()} | slots={m.n_slots} | fixpoint={m.is_fixpoint_admissible} ({m.convergence_mode}) | uses={m.usage_count} | origin={m.origin}")

    # 1B. Run second pass on source_train (with frozen_lib!) AND source_dev so Layer Cake sees
    #     macro/fixpoint descriptors in BOTH train and dev trajectories!
    lc_train_logs: List[EditStepLog] = list(train_logs)
    for t in src_train:
        w = SANGraphWriter(mode="level3_macros_only", library=frozen_lib, eval_budget_per_round=14, max_rounds=4, use_pioneer=True, seed=101)
        res = w.fit(t.task_id, t.train_batch, t.y_train, t.val_batch, t.y_val, oracle_fn=t.oracle_fn, query_spec=t.query_spec, query_budget=1, query_strategy="active", record_full_step_logs=True)
        lc_train_logs.extend(res.step_logs)

    for t in src_dev:
        w = SANGraphWriter(mode="level3_macros_only", library=frozen_lib, eval_budget_per_round=14, max_rounds=4, use_pioneer=True, seed=42)
        res = w.fit(t.task_id, t.train_batch, t.y_train, t.val_batch, t.y_val, oracle_fn=t.oracle_fn, query_spec=t.query_spec, query_budget=1, query_strategy="active", record_full_step_logs=True)
        dev_results.append(res)
        dev_logs.extend(res.step_logs)
        sc_ood = _metrics(res.model.predict(t.test_ood_batch), t.y_test_ood, t.cat_threshold)
        print(
            f"[SRC-DV] {t.task_id:26s} | evals={res.n_candidates_evaluated:3d} | rec={int(res.used_recursion)}/{int(t.true_needs_recursion)} | "
            f"OOD_RMSE={sc_ood['rmse']:.5f} (R2={sc_ood['r2']:+.3f})"
        )
        summary_rows.append({
            "task_id": t.task_id, "split": "source_dev", "evals": res.n_candidates_evaluated,
            "used_recursion": res.used_recursion, "true_recursion": t.true_needs_recursion,
            "ood_rmse": sc_ood["rmse"], "ood_r2": sc_ood["r2"],
            "atomic_bits": res.atomic_bits, "compressed_bits": res.compressed_bits,
            "expr": res.model.describe(),
        })

    # 1C. Fit sparse Layer Cake Graph-Writing Policy + Dependence-Preserving Permuted Control!
    policy_san = fit_meta_policy_layer_cake(lc_train_logs, dev_logs, permute_tasks=False, seed=1230)
    policy_perm = fit_meta_policy_layer_cake(lc_train_logs, dev_logs, permute_tasks=True, seed=1230)
    print(f"\nLearned Layer Cake Policy ({len(policy_san.weights)} sparse terms, sha={policy_san.layer_cake_sha256[:12]}):")
    for k, v in policy_san.weights.items():
        print(f"  {k:24s}: {v:+.5f}")
    print(f"Permuted Null Control Policy ({len(policy_perm.weights)} terms): {policy_perm.weights}")

    # Two-part MDL accounting across source curriculum
    sum_atomic = sum(r["atomic_bits"] for r in summary_rows)
    sum_comp = sum(r["compressed_bits"] for r in summary_rows)
    lib_bits = frozen_lib.library_mdl_bits()
    phase1_info = {
        "source_tasks": summary_rows,
        "frozen_library": frozen_lib.to_dict(),
        "policy_san": policy_san.to_dict(),
        "policy_permuted": policy_perm.to_dict(),
        "mdl_source": {
            "total_atomic_bits": round(sum_atomic, 2),
            "library_bits": round(lib_bits, 2),
            "total_compressed_code_bits": round(sum_comp, 2),
            "total_two_part_bits": round(lib_bits + sum_comp, 2),
            "compression_ratio": round(sum_atomic / max(lib_bits + sum_comp, 1.0), 3),
        },
    }
    return frozen_lib, policy_san, policy_perm, phase1_info


def run_phase2_transfer(
    frozen_lib: MacroLibrary,
    policy_san: GraphWritingPolicy,
    policy_perm: GraphWritingPolicy,
) -> Dict[str, Any]:
    print("\n=========================================================================")
    print("PHASE 2: HELD-OUT TRANSFER ACROSS 14 UNFAMILIAR TASKS (FROZEN RULES!)")
    print("=========================================================================")
    transfer_tasks = build_transfer_suite(seed=4040)
    results_by_budget: Dict[str, List[Dict[str, Any]]] = {}

    # Run at THREE strictly matched candidate evaluation budgets: Ultra-Tight (1/round), Tight (6/round), & Standard (12/round)
    for bud_label, bud_per_round in (("ultra_b1", 1), ("tight_b6", 6), ("std_b12", 12)):
        print(f"\n--- Budget Regime: {bud_label} (eval_budget_per_round={bud_per_round}, max_rounds=4) ---")
        rows: List[Dict[str, Any]] = []
        for task in transfer_tasks:
            q_bud = 0 if task.oracle_fn is None else (2 if task.noise_std > 0 else 1)
            t_rec: Dict[str, Any] = {
                "task_id": task.task_id,
                "split_group": task.split_group,
                "title": task.title,
                "true_needs_recursion": task.true_needs_recursion,
                "noise_std": task.noise_std,
                "arms": {},
            }

            san_arms = [
                ("L2_Scratch_Active", "level2_scratch", MacroLibrary(), None, True, True, True, q_bud, "active"),
                ("L3_Full_Active", "level3_full", frozen_lib, policy_san, True, True, True, q_bud, "active"),
                ("L3_MacrosOnly_Active", "level3_macros_only", frozen_lib, None, True, True, True, q_bud, "active"),
                ("L3_Permuted_Active", "level3_permuted", frozen_lib, policy_perm, True, True, True, q_bud, "active"),
                ("L3_Full_NoQuery", "level3_full", frozen_lib, policy_san, True, True, True, 0, "none"),
                ("L3_Full_RandomQuery", "level3_full", frozen_lib, policy_san, True, True, True, q_bud, "random"),
                ("Greedy_Atomic", "greedy_atomic", MacroLibrary(), None, False, False, False, 0, "none"),
                ("BFS_Grammar", "bfs_grammar", MacroLibrary(), None, False, False, False, 0, "none"),
            ]

            for arm_name, mode, lib_in, pol_in, comp, rec, pio, qb, qs in san_arms:
                w = SANGraphWriter(
                    mode=mode, library=lib_in, policy=pol_in,
                    eval_budget_per_round=bud_per_round, max_rounds=4,
                    enable_compression=comp, enable_recursion=rec,
                    use_pioneer=pio, seed=42,
                )
                res = w.fit(
                    task.task_id, task.train_batch, task.y_train, task.val_batch, task.y_val,
                    oracle_fn=task.oracle_fn, query_spec=task.query_spec,
                    query_budget=qb, query_strategy=qs,
                )
                sc_id = _metrics(res.model.predict(task.test_id_batch), task.y_test_id, task.cat_threshold)
                sc_ood = _metrics(res.model.predict(task.test_ood_batch), task.y_test_ood, task.cat_threshold)
                t_rec["arms"][arm_name] = {
                    "id": sc_id,
                    "ood": sc_ood,
                    "evals": res.n_candidates_evaluated,
                    "rounds": res.n_rounds,
                    "n_branches": len(res.model.branches),
                    "used_recursion": res.used_recursion,
                    "ambiguous_before": res.ambiguous_before_query,
                    "queries_used": 0 if res.disambiguation is None else res.disambiguation.queries_used,
                    "resolved": True if res.disambiguation is None else res.disambiguation.resolved,
                    "atomic_bits": res.atomic_bits,
                    "compressed_bits": res.compressed_bits,
                    "rp_alpha": res.red_plenty_alpha_final,
                    "rp_rejected": res.red_plenty_prior_rejected,
                    "expr": res.model.describe(),
                    "wall_s": res.wall_seconds,
                }

            # Fixed-policy and conventional baselines (compute once at std_b12 and reuse or run per budget)
            if bud_label == "std_b12":
                t_rec["arms"]["L1_Ceiling_BFS"] = _eval_level1_bfs_ceiling(task)
                t_rec["arms"]["Always_Depth2"] = _eval_fixed_policy(task, frozen_lib, force_recursion=False)
                t_rec["arms"]["Always_Closure"] = _eval_fixed_policy(task, frozen_lib, force_recursion=True)
                t_rec["arms"]["MPNN_GNN_3L"] = _eval_mpnn_gnn(task, n_layers=3, seed=42)
                t_rec["arms"]["MPNN_GNN_6L"] = _eval_mpnn_gnn(task, n_layers=6, seed=42)

            a_l2 = t_rec["arms"]["L2_Scratch_Active"]
            a_l3 = t_rec["arms"]["L3_Full_Active"]
            a_gr = t_rec["arms"]["Greedy_Atomic"]
            gnn_str = ""
            if "MPNN_GNN_3L" in t_rec["arms"]:
                gnn_str = f" | GNN3={t_rec['arms']['MPNN_GNN_3L']['ood']['rmse']:.4f} | L1_Ceil={t_rec['arms']['L1_Ceiling_BFS']['ood']['rmse']:.4f}"
            print(
                f"{task.task_id:25s} | L3={a_l3['ood']['rmse']:.4f} (ev={a_l3['evals']:2d},rec={int(a_l3['used_recursion'])},a={a_l3['rp_alpha']:.2f}) | "
                f"L2={a_l2['ood']['rmse']:.4f} (ev={a_l2['evals']:2d}) | Greedy={a_gr['ood']['rmse']:.4f}{gnn_str}"
            )
            if task.split_group in ("transfer_hard_wall", "transfer_regime", "transfer_continuous", "transfer_null"):
                print(f"   L3 expr: {a_l3['expr']}")
            rows.append(t_rec)
        results_by_budget[bud_label] = rows

    # Compute two-part MDL across the 14 transfer tasks (std_b12 L3_Full_Active)
    std_rows = results_by_budget["std_b12"]
    tot_at = sum(r["arms"]["L3_Full_Active"]["atomic_bits"] for r in std_rows)
    tot_co = sum(r["arms"]["L3_Full_Active"]["compressed_bits"] for r in std_rows)
    lib_b = frozen_lib.library_mdl_bits()
    mdl_transfer = {
        "total_atomic_bits": round(tot_at, 2),
        "library_bits": round(lib_b, 2),
        "total_compressed_code_bits": round(tot_co, 2),
        "total_two_part_bits": round(lib_b + tot_co, 2),
        "compression_ratio": round(tot_at / max(lib_b + tot_co, 1.0), 3),
    }
    print(f"\nTransfer Two-Part MDL: atomic={tot_at:.1f} bits vs library({lib_b:.1f}) + compressed({tot_co:.1f}) = {lib_b+tot_co:.1f} bits (ratio={mdl_transfer['compression_ratio']:.2f}x)")
    return {"by_budget": results_by_budget, "mdl_transfer": mdl_transfer}


def run_phase3_query_multiseed(frozen_lib: MacroLibrary, policy_san: GraphWritingPolicy) -> Dict[str, Any]:
    """10-seed unbiased active vs random query comparison on ambiguous tasks (randomizing rival order!)."""
    print("\n=========================================================================")
    print("PHASE 3: MULTI-SEED ACTIVE vs RANDOM QUERY DISAMBIGUATION (10 SEEDS)")
    print("=========================================================================")
    transfer_tasks = {t.task_id: t for t in build_transfer_suite(seed=4040)}
    probe_ids = ["T1_go_7x7_free_lib", "T3_ba_percolation_size", "T7_ba_2hop_influence", "T10_ws35_noisy_ppr"]
    out: Dict[str, Any] = {}

    for tid in probe_ids:
        t = transfer_tasks[tid]
        q_bud = 2 if t.noise_std > 0 else 1
        rec_stats = {"active": [], "random": [], "none": []}
        for s_i in range(10):
            sd = 300 + s_i * 17
            for strat, qb in (("active", q_bud), ("random", q_bud), ("none", 0)):
                w = SANGraphWriter(
                    mode="level3_full", library=frozen_lib, policy=policy_san,
                    eval_budget_per_round=10, max_rounds=4, seed=sd,
                )
                res = w.fit(
                    t.task_id, t.train_batch, t.y_train, t.val_batch, t.y_val,
                    oracle_fn=t.oracle_fn, query_spec=t.query_spec,
                    query_budget=qb, query_strategy=strat,
                )
                ood_m = _metrics(res.model.predict(t.test_ood_batch), t.y_test_ood, t.cat_threshold)
                rec_stats[strat].append({
                    "seed": sd,
                    "ood_rmse": ood_m["rmse"],
                    "rec_match": int(res.used_recursion == t.true_needs_recursion),
                    "resolved": int(True if res.disambiguation is None else res.disambiguation.resolved),
                })
        agg = {}
        for strat in ("active", "random", "none"):
            arr = rec_stats[strat]
            agg[strat] = {
                "mean_ood_rmse": round(float(np.mean([x["ood_rmse"] for x in arr])), 5),
                "rec_accuracy": round(float(np.mean([x["rec_match"] for x in arr])), 3),
                "resolve_rate": round(float(np.mean([x["resolved"] for x in arr])), 3),
            }
        print(
            f"{tid:24s} | Active RMSE={agg['active']['mean_ood_rmse']:.4f} (rec_acc={agg['active']['rec_accuracy']:.2f}, res={agg['active']['resolve_rate']:.2f}) | "
            f"Random RMSE={agg['random']['mean_ood_rmse']:.4f} (rec_acc={agg['random']['rec_accuracy']:.2f}) | "
            f"NoQuery RMSE={agg['none']['mean_ood_rmse']:.4f}"
        )
        out[tid] = agg
    return out


def write_leaderboard(out_dir: Path, p2: Dict[str, Any]) -> None:
    """Write machine-readable LEADERBOARD.tsv across all 14 transfer tasks and arms."""
    tsv_path = out_dir.parent / "LEADERBOARD.tsv"
    with open(tsv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["budget", "task_id", "split_group", "true_rec", "arm", "id_rmse", "ood_rmse", "ood_r2", "ood_cat_rate", "ood_exact_rate", "evals", "used_rec", "queries", "wall_s"])
        for bud, rows in p2["by_budget"].items():
            for r in rows:
                for arm, d in r["arms"].items():
                    w.writerow([
                        bud, r["task_id"], r["split_group"], int(r["true_needs_recursion"]), arm,
                        d["id"]["rmse"], d["ood"]["rmse"], d["ood"]["r2"],
                        d["ood"]["cat_rate"], d["ood"]["exact_rate"],
                        d.get("evals", ""), int(d.get("used_recursion", False)) if "used_recursion" in d else "",
                        d.get("queries_used", ""), d.get("wall_s", ""),
                    ])
    print(f"Wrote leaderboard -> {tsv_path}")


def main() -> None:
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "benchmarks" / "graph_rule_learner" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    frozen_lib, policy_san, policy_perm, p1 = run_phase1_source_curriculum()
    (out_dir / "learned_rules.json").write_text(json.dumps(p1, indent=2) + "\n", encoding="utf-8")

    p2 = run_phase2_transfer(frozen_lib, policy_san, policy_perm)
    p3 = run_phase3_query_multiseed(frozen_lib, policy_san)

    payload = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "phase1_source": p1,
        "phase2_transfer": p2,
        "phase3_query_multiseed": p3,
    }
    res_file = out_dir / "full_benchmark_results.json"
    res_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_leaderboard(out_dir, p2)
    print(f"\nCompleted full Level-1/2/3 benchmark in {payload['wall_seconds']}s -> {res_file}")


if __name__ == "__main__":
    main()
