"""Go 5A Discriminating Pilot & Capped-2 Counterexample.

Tests whether SAN can:
  1. Discover iteration strictly from elementary atomic operations (NO BFS / NO closure supplied!),
  2. Recognise repeated computational subgraphs in its constructed DAG,
  3. Compress them into a reusable MacroDef and certify Tarski fixed-point recursion,
  4. Preserve competing explanations (bounded vs recursive, plus spurious degree scaling),
  5. Synthesize a minimal disambiguating query WITHOUT a hand-crafted query list,
  6. Determine BOTH when recursion is RIGHT (Go 5A liberties) AND when recursion is WRONG
     (Go-Capped-2 counterfactual),
  7. Transfer the discovered graph directly to unseen 7x7 and 9x9 Go boards!
"""
from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Tuple
import numpy as np

# Ensure graph_rule_learner package is importable without shadowing site-packages `benchmarks`
PKG_PARENT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from graph_rule_learner.active_query import QueryDomainSpec
from graph_rule_learner.graph_ir import GraphBatch, GraphInstance
from graph_rule_learner.graph_writer import SANGraphWriter


def load_exact_go_5a() -> Tuple[Any, Dict[str, Any]]:
    """Load the exact pinned Go 5A task builder from commit 019edf7 (zero modification!)."""
    src = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", "019edf7c3ec66e305dc2c0943a692dccd1de7d5e:experiments/cross_domain_pilot/go_task.py"],
        text=True,
    )
    src = src.replace("from .harness import DomainTask", "from types import SimpleNamespace as DomainTask")
    src = src[: src.index("    # Task 5B:")] + "    return tasks\n"
    env: Dict[str, Any] = {}
    exec(compile(src, "go_task_019edf7.py", "exec"), env)
    task = env["build_go_tasks"](seed=2026)[0]
    return task, env


def board_to_graph_instance(board_2d: np.ndarray, seed_rc: Tuple[int, int] = (2, 2)) -> GraphInstance:
    b = np.rint(board_2d).astype(np.int64)
    h, w = b.shape
    edges: List[Tuple[int, int]] = []
    for r in range(h):
        for c in range(w):
            u = r * w + c
            if r + 1 < h:
                edges.append((u, (r + 1) * w + c))
            if c + 1 < w:
                edges.append((u, r * w + (c + 1)))
    seed = int(seed_rc[0]) * w + int(seed_rc[1])
    return GraphInstance(n_nodes=h * w, edges=edges, node_states=b.ravel(), seed=seed, undirected=True)


def matrix_to_batch(X: np.ndarray, shape: Tuple[int, int] = (5, 5), seed_rc: Tuple[int, int] = (2, 2), keep: bool = False) -> GraphBatch:
    h, w = shape
    insts = [board_to_graph_instance(row.reshape(h, w), seed_rc=seed_rc) for row in X]
    return GraphBatch.from_instances(insts, observed_states=(-1, 0, 1), keep_instances=keep)


def exact_go_liberties(g: GraphInstance) -> float:
    """Exact ground-truth oracle for Go liberties on any arbitrary graph."""
    n = g.n_nodes
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in g.edges:
        adj[u].append(v)
        adj[v].append(u)
    s = int(g.seed)
    color = int(g.node_states[s])
    comp = {s}
    libs = set()
    q = deque([s])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if int(g.node_states[v]) == color:
                if v not in comp:
                    comp.add(v)
                    q.append(v)
            elif int(g.node_states[v]) == 0:
                libs.add(v)
    return float(len(libs))


def exact_go_capped_liberties(g: GraphInstance, max_hops: int = 2) -> float:
    """Counterfactual ground-truth oracle: exact `max_hops`-capped same-color boundary empty count."""
    n = g.n_nodes
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in g.edges:
        adj[u].append(v)
        adj[v].append(u)
    s = int(g.seed)
    color = int(g.node_states[s])
    reached = {s}
    frontier = {s}
    for _ in range(max_hops):
        nxt = set()
        for u in frontier:
            for v in adj[u]:
                if int(g.node_states[v]) == color and v not in reached:
                    nxt.add(v)
        reached |= nxt
        frontier = nxt
    libs = set()
    for u in reached:
        for v in adj[u]:
            if v not in reached and int(g.node_states[v]) == 0:
                libs.add(v)
    return float(len(libs))


def generate_larger_go_boards(side: int, n_samples: int = 300, seed: int = 777) -> Tuple[GraphBatch, np.ndarray, np.ndarray]:
    """Unseen larger Go boards (7x7, 9x9) with arbitrary seed positions and long chains (k >= 4)."""
    rng = np.random.default_rng(seed + side * 13)
    insts: List[GraphInstance] = []
    y_full: List[float] = []
    y_cap2: List[float] = []
    while len(insts) < n_samples:
        p_b = float(rng.uniform(0.20, 0.48))
        p_w = float(rng.uniform(0.15, 0.40))
        u = rng.random((side, side))
        b = np.where(u < p_b, 1, np.where(u < p_b + p_w, -1, 0)).astype(np.int64)
        sr = int(rng.integers(0, side))
        sc = int(rng.integers(0, side))
        b[sr, sc] = 1
        g = board_to_graph_instance(b, seed_rc=(sr, sc))
        lf = exact_go_liberties(g)
        if lf == 0.0:
            continue
        insts.append(g)
        y_full.append(lf)
        y_cap2.append(exact_go_capped_liberties(g, max_hops=2))
    return GraphBatch.from_instances(insts, observed_states=(-1, 0, 1)), np.array(y_full), np.array(y_cap2)


def eval_predictions(pred: np.ndarray, y: np.ndarray, cat_thr: float = 2.0) -> Dict[str, Any]:
    err = np.abs(pred - y)
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    n_wrong = int(np.sum(err > 1e-3))
    n_cat = int(np.sum(err >= cat_thr))
    return {
        "n": int(len(y)),
        "rmse": round(rmse, 6),
        "wrong": n_wrong,
        "exact_acc": round(1.0 - n_wrong / max(len(y), 1), 5),
        "cat_ge2": n_cat,
    }


def run_gnn_baseline(
    tr_b: GraphBatch, y_tr: np.ndarray,
    va_b: GraphBatch, y_va: np.ndarray,
    eval_batches: Dict[str, Tuple[GraphBatch, np.ndarray]],
    *,
    n_layers: int = 3,
    hidden: int = 48,
    epochs: int = 120,
    seed: int = 42,
) -> Dict[str, Any]:
    """Strong conventional Message-Passing GNN baseline (PyTorch, GPU/CPU, exact same inputs!)."""
    import torch
    import torch.nn as nn

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    def _to_tensors(b: GraphBatch):
        # Node features: [is_seed, is_black(1), is_empty(0), is_white(-1), eq_seed]
        nf = np.column_stack([
            b.seed_mask,
            (b.node_states == 1).astype(np.float32),
            (b.node_states == 0).astype(np.float32),
            (b.node_states == -1).astype(np.float32),
            b.eq_seed,
        ]).astype(np.float32)
        coo = b.adj.tocoo()
        idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device)
        val = torch.ones(len(coo.row), dtype=torch.float32, device=device)
        adj_t = torch.sparse_coo_tensor(idx, val, size=(b.n_total, b.n_total), device=device).coalesce()
        gid_t = torch.tensor(b.graph_id, dtype=torch.long, device=device)
        return torch.tensor(nf, dtype=torch.float32, device=device), adj_t, gid_t, b.n_graphs

    class MPNN(nn.Module):
        def __init__(self, d_in: int, h: int, L: int):
            super().__init__()
            self.enc = nn.Linear(d_in, h)
            self.self_lin = nn.ModuleList([nn.Linear(h, h) for _ in range(L)])
            self.nbr_lin = nn.ModuleList([nn.Linear(h, h) for _ in range(L)])
            self.head = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))

        def forward(self, x, adj_t, gid_t, n_g: int):
            h = torch.relu(self.enc(x))
            for sl, nl in zip(self.self_lin, self.nbr_lin):
                agg = torch.sparse.mm(adj_t, h)
                h = torch.relu(sl(h) + nl(agg))
            # Sum pool per graph
            pooled = torch.zeros((n_g, h.shape[1]), dtype=h.dtype, device=h.device)
            pooled.index_add_(0, gid_t, h)
            return self.head(pooled).squeeze(-1)

    tr_t = _to_tensors(tr_b)
    va_t = _to_tensors(va_b)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=device)
    y_va_t = torch.tensor(y_va, dtype=torch.float32, device=device)

    model = MPNN(5, hidden, n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    best_va = float("inf")
    best_st = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = torch.mean((model(*tr_t) - y_tr_t) ** 2)
        loss.backward()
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
    scores = {}
    with torch.no_grad():
        for name, (eb, ey) in eval_batches.items():
            pred = model(*_to_tensors(eb)).cpu().numpy().astype(np.float64)
            scores[name] = eval_predictions(pred, ey)
    return {"n_layers": n_layers, "wall_s": round(time.perf_counter() - t0, 2), "scores": scores}


def main() -> None:
    t0 = time.perf_counter()
    print("=== Loading exact Go 5A task (commit 019edf7, seed=2026) ===")
    task, env = load_exact_go_5a()
    tr_b = matrix_to_batch(task.X_train, keep=True)
    va_b = matrix_to_batch(task.X_val, keep=True)
    id_b = matrix_to_batch(task.X_test_id)
    ood_b = matrix_to_batch(task.X_test_ood)

    # Larger unseen Go boards (7x7 and 9x9, arbitrary seed positions!)
    b7, y7_full, y7_cap2 = generate_larger_go_boards(7, n_samples=300, seed=701)
    b9, y9_full, y9_cap2 = generate_larger_go_boards(9, n_samples=300, seed=901)

    # Counterfactual 2-hop capped labels on exact same 5x5 boards!
    y_tr_cap2 = np.array([exact_go_capped_liberties(g, 2) for g in tr_b.instances])
    y_va_cap2 = np.array([exact_go_capped_liberties(g, 2) for g in va_b.instances])
    y_id_cap2 = np.array([exact_go_capped_liberties(board_to_graph_instance(r.reshape(5, 5)), 2) for r in task.X_test_id])
    y_ood_cap2 = np.array([exact_go_capped_liberties(board_to_graph_instance(r.reshape(5, 5)), 2) for r in task.X_test_ood])

    # Sanity check: exact Go 5A oracle agrees 100% with task.y_train
    assert np.allclose([exact_go_liberties(g) for g in tr_b.instances], task.y_train)
    # Sanity check: capped-2 agrees 100% on train (k<=3), differs on OOD (k>=4)!
    assert np.allclose(y_tr_cap2, task.y_train)
    assert int(np.sum(y_ood_cap2 != task.y_test_ood)) == 420, f"Expected 420 diffs, got {int(np.sum(y_ood_cap2 != task.y_test_ood))}"
    print("Verified exact parity with walk_probe.py (0 diffs on train k<=3, exactly 420/900 diffs on OOD k>=4).")

    def _valid_go_query(g: GraphInstance) -> bool:
        return int(g.node_states[g.seed]) == 1 and exact_go_liberties(g) > 0

    spec_center = QueryDomainSpec(
        mode="grid_fixed_seed", grid_shape=(5, 5), fixed_seed=12,
        observed_states=(-1, 0, 1), noise_std=0.0, valid_fn=_valid_go_query,
    )
    spec_free = QueryDomainSpec(
        mode="grid_free_seed", grid_shape=(5, 5), fixed_seed=12,
        observed_states=(-1, 0, 1), noise_std=0.0, valid_fn=_valid_go_query,
    )

    eval_full = {
        "5x5_id": (id_b, task.y_test_id),
        "5x5_ood": (ood_b, task.y_test_ood),
        "7x7_free": (b7, y7_full),
        "9x9_free": (b9, y9_full),
    }
    eval_cap2 = {
        "5x5_id": (id_b, y_id_cap2),
        "5x5_ood": (ood_b, y_ood_cap2),
        "7x7_free": (b7, y7_cap2),
        "9x9_free": (b9, y9_cap2),
    }

    report: Dict[str, Any] = {"go_5a_true_recursion": {}, "go_5a_capped2_counterexample": {}}

    # ------------------------------------------------------------------
    # PART 1: Go 5A True Liberties (Withholding BFS & closure!)
    # ------------------------------------------------------------------
    print("\n--- PART 1: GO 5A LIBERTIES (True Target = Connected Component Closure) ---")
    arms_1 = [
        ("san_L2_passive_no_query", "level2_scratch", True, True, 0, "none", spec_free),
        ("san_L2_random_q1_free", "level2_scratch", True, True, 1, "random", spec_free),
        ("san_L2_active_q1_center_only", "level2_scratch", True, True, 1, "active", spec_center),
        ("san_L2_active_q1_free_seed", "level2_scratch", True, True, 1, "active", spec_free),
        ("greedy_atomic_no_compress", "greedy_atomic", False, False, 0, "none", spec_free),
        ("bfs_grammar_matched_budget", "bfs_grammar", False, False, 0, "none", spec_free),
    ]
    for arm_name, mode, comp, rec, qbud, qstrat, qspec in arms_1:
        writer = SANGraphWriter(
            mode=mode,
            eval_budget_per_round=10,
            max_rounds=5,
            enable_compression=comp,
            enable_recursion=rec,
            use_pioneer=(mode == "level2_scratch"),
            seed=42,
        )
        res = writer.fit(
            "go_5a", tr_b, task.y_train, va_b, task.y_val,
            oracle_fn=exact_go_liberties if qbud > 0 else None,
            query_spec=qspec if qbud > 0 else None,
            query_budget=qbud,
            query_strategy=qstrat,
            include_spurious_scale_rival=(mode == "level2_scratch"),
        )
        sc = {k: eval_predictions(res.model.predict(eb), ey) for k, (eb, ey) in eval_full.items()}
        print(
            f"{arm_name:30s} | evals={res.n_candidates_evaluated:3d} | ambig={int(res.ambiguous_before_query)} | "
            f"rivals={len(res.competing_models)} | rec={int(res.used_recursion)} | "
            f"OOD_5x5={sc['5x5_ood']['rmse']:.5f} ({sc['5x5_ood']['wrong']}/900) | "
            f"7x7={sc['7x7_free']['rmse']:.5f} | 9x9={sc['9x9_free']['rmse']:.5f}"
        )
        print(f"   selected: {res.model.describe()}")
        if res.disambiguation and res.disambiguation.history:
            h0 = res.disambiguation.history[0]
            print(f"   query[1]: {h0.query_summary} | preds={h0.predictions} | oracle={h0.oracle_value} | surv={h0.n_hypotheses_after}/{h0.n_hypotheses_before}")
        report["go_5a_true_recursion"][arm_name] = {
            "mode": mode,
            "evals": res.n_candidates_evaluated,
            "ambiguous_before_query": res.ambiguous_before_query,
            "n_competing": len(res.competing_models),
            "competing_names": [m.name for m in res.competing_models],
            "used_recursion": res.used_recursion,
            "discovered_macros": [m.to_dict() for m in res.discovered_macros],
            "atomic_bits": res.atomic_bits,
            "compressed_bits": res.compressed_bits,
            "selected_expr": res.model.describe(),
            "disambiguation": None if res.disambiguation is None else {
                "resolved": res.disambiguation.resolved,
                "queries_used": res.disambiguation.queries_used,
                "surviving": res.disambiguation.surviving_indices,
                "history": [vars(r) for r in res.disambiguation.history],
            },
            "scores": sc,
            "trace": res.trace,
            "wall_s": res.wall_seconds,
        }

    # GNN Baselines (3-layer and 6-layer PyTorch MPNN)
    for L in (3, 6):
        g_res = run_gnn_baseline(tr_b, task.y_train, va_b, task.y_val, eval_full, n_layers=L, seed=42)
        sc = g_res["scores"]
        print(
            f"{f'mpnn_gnn_{L}layer':30s} | wall={g_res['wall_s']:5.2f}s | "
            f"OOD_5x5={sc['5x5_ood']['rmse']:.5f} ({sc['5x5_ood']['wrong']}/900) | "
            f"7x7={sc['7x7_free']['rmse']:.5f} | 9x9={sc['9x9_free']['rmse']:.5f}"
        )
        report["go_5a_true_recursion"][f"mpnn_gnn_{L}layer"] = g_res

    # ------------------------------------------------------------------
    # PART 2: Go-Capped-2 Counterexample (Recursion is WRONG!)
    # ------------------------------------------------------------------
    print("\n--- PART 2: GO-CAPPED-2 COUNTEREXAMPLE (True Target = Exact 2-Hop; Recursion is WRONG!) ---")
    for arm_name, qbud, qstrat in [
        ("san_L2_active_q1_free_seed", 1, "active"),
        ("san_L2_random_q1_free_seed", 1, "random"),
    ]:
        writer = SANGraphWriter(
            mode="level2_scratch",
            eval_budget_per_round=10,
            max_rounds=5,
            enable_compression=True,
            enable_recursion=True,
            use_pioneer=True,
            seed=42,
        )
        res = writer.fit(
            "go_5a_capped2", tr_b, y_tr_cap2, va_b, y_va_cap2,
            oracle_fn=lambda g: exact_go_capped_liberties(g, 2),
            query_spec=spec_free,
            query_budget=qbud,
            query_strategy=qstrat,
            include_spurious_scale_rival=True,
        )
        sc = {k: eval_predictions(res.model.predict(eb), ey) for k, (eb, ey) in eval_cap2.items()}
        print(
            f"{arm_name:30s} | evals={res.n_candidates_evaluated:3d} | ambig={int(res.ambiguous_before_query)} | "
            f"rec={int(res.used_recursion)} | OOD_5x5={sc['5x5_ood']['rmse']:.5f} ({sc['5x5_ood']['wrong']}/900) | "
            f"7x7={sc['7x7_free']['rmse']:.5f} | 9x9={sc['9x9_free']['rmse']:.5f}"
        )
        if res.disambiguation and res.disambiguation.history:
            h0 = res.disambiguation.history[0]
            print(f"   query[1]: {h0.query_summary} | preds={h0.predictions} | oracle={h0.oracle_value} | surv={h0.n_hypotheses_after}/{h0.n_hypotheses_before}")
        report["go_5a_capped2_counterexample"][arm_name] = {
            "evals": res.n_candidates_evaluated,
            "used_recursion": res.used_recursion,
            "selected_expr": res.model.describe(),
            "disambiguation": None if res.disambiguation is None else {
                "resolved": res.disambiguation.resolved,
                "queries_used": res.disambiguation.queries_used,
                "history": [vars(r) for r in res.disambiguation.history],
            },
            "scores": sc,
        }

    # Always-Closure heuristic evaluated on Go-Capped-2 (shows why blind recursion fails!)
    # Use the recursive model discovered in Part 1 evaluated on Capped-2 targets!
    w_tmp = SANGraphWriter(mode="level2_scratch", eval_budget_per_round=10, max_rounds=5, seed=42)
    r_tmp = w_tmp.fit("tmp", tr_b, task.y_train, va_b, task.y_val, oracle_fn=exact_go_liberties, query_spec=spec_free, query_budget=1, query_strategy="active")
    sc_always_rec = {k: eval_predictions(r_tmp.model.predict(eb), ey) for k, (eb, ey) in eval_cap2.items()}
    print(
        f"{'always_closure_heuristic':30s} | OOD_5x5={sc_always_rec['5x5_ood']['rmse']:.5f} ({sc_always_rec['5x5_ood']['wrong']}/900) | "
        f"7x7={sc_always_rec['7x7_free']['rmse']:.5f} | 9x9={sc_always_rec['9x9_free']['rmse']:.5f}"
    )
    report["go_5a_capped2_counterexample"]["always_closure_heuristic"] = {"scores": sc_always_rec}

    out_dir = REPO_ROOT / "benchmarks" / "graph_rule_learner" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "go_pilot_results.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Go pilot results -> {out_file} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
