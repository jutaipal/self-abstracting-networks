"""Full Benchmark: Learning the Granularity of Abstraction & Dark-Valley Compositions.

Phase 1 (Source Curriculum, 6 small-graph tasks, ZERO pre-bundled templates, pure 1-op atoms):
  - Solves S1..S6 from scratch with DarkValleyGraphWriter (`enable_pair_states=False`).
  - Runs `learn_optimal_granularity_library` to:
      (a) Learn the optimal multi-granularity library (g in {2, 3, 5}) via Two-Part MDL + Dark-Valley utility.
      (b) Build the Fixed-Coarse whole-program memorization baseline.
      (c) Record the complete Granularity Spectrum (`g_max = 1, 2, 3, 5, 9, whole`).

Phase 2 (12 Held-Out Transfer Tasks across Granularity & Dark-Valley Ablations + GNN Baselines):
  - Compares at matched budgets:
      * SAN_Learned_Granularity_IAD   (MDL-learned library + Dark-Valley Scout + Reversible Split + Active Q)
      * SAN_Learned_Granularity_NoSplit
      * Fixed_Fine_g1_DarkScout       (g=1 atomic + Dark-Valley Scout, no library)
      * Fixed_Fine_g1_Greedy          (g=1 atomic, 1-step greedy, no Dark-Valley Scout)
      * Fixed_Coarse_Whole            (Whole-program memorization library, no reversible split!)
      * SAN_Learned_NoQuery & SAN_Learned_RandomQuery
      * Always_Closure_Fixed
      * MPNN_GNN_3L & MPNN_GNN_6L (PyTorch RTX 3060)
      * SAN_WithPairState_Diag (explicitly labeled 2-channel diagnostic on G11 odd-cycle wall)

Phase 3 (Granularity Spectrum Transfer Curve):
  - Evaluates transfer solve rate & mean refits across granularity caps g_max in {1, 2, 3, 5, whole}
    to map the exact U-shaped under-/over-abstraction frontier!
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

PKG_PARENT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from granularity_abstraction.dark_valley_search import (
    DarkValleyGraphWriter,
    GranularDiscoveryResult,
)
from granularity_abstraction.granularity_learner import (
    GranularitySpectrumPoint,
    learn_optimal_granularity_library,
)
from granularity_abstraction.granularity_tasks import (
    GranularityTask,
    build_granularity_source_curriculum,
    build_granularity_transfer_suite,
)
from granularity_abstraction.ir import GranularLibrary, GraphBatch


def _metrics(pred: np.ndarray, y: np.ndarray, cat_thr: float) -> Dict[str, Any]:
    err = np.asarray(pred, dtype=np.float64).ravel() - np.asarray(y, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    rmse = float(np.sqrt(np.mean(err ** 2)))
    var_y = float(np.var(y_arr))
    r2 = 1.0 - float(np.mean(err ** 2)) / max(var_y, 1e-12) if var_y > 1e-12 else 0.0
    return {
        "rmse": round(rmse, 6),
        "r2": round(r2, 4),
        "cat_rate": round(float(np.mean(np.abs(err) >= cat_thr)), 5),
        "exact_rate": round(float(np.mean(np.abs(err) <= 1e-2)), 5),
    }


def _eval_mpnn_gnn(task: GranularityTask, *, n_layers: int = 3, hidden: int = 48, epochs: int = 100, seed: int = 42) -> Dict[str, Any]:
    import torch
    import torch.nn as nn

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    obs = task.train_batch.observed_states
    has_f = task.train_batch.node_feats is not None
    d_c = task.train_batch.node_feats.shape[1] if has_f else 0

    # Fit continuous feature normalization strictly on train
    if has_f and task.train_batch.node_feats is not None:
        f_mu = np.mean(task.train_batch.node_feats, axis=0)
        f_sd = np.maximum(np.std(task.train_batch.node_feats, axis=0), 1e-5)
    else:
        f_mu, f_sd = None, None

    def _pack(b: GraphBatch):
        cols = [b.seed_mask, b.eq_seed]
        for st in obs:
            cols.append((b.node_states == st).astype(np.float32))
        if has_f and b.node_feats is not None and f_mu is not None and f_sd is not None:
            for j in range(d_c):
                cols.append(((b.node_feats[:, j] - f_mu[j]) / f_sd[j]).astype(np.float32))
        nf = np.column_stack(cols).astype(np.float32)
        coo = b.adj.tocoo()
        if len(coo.row) > 0:
            idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device)
            adj_t = torch.sparse_coo_tensor(idx, torch.ones(len(coo.row), dtype=torch.float32, device=device), (b.n_total, b.n_total), device=device).coalesce()
            cn = b.adj_norm.tocoo()
            idx_n = torch.tensor(np.vstack([cn.row, cn.col]), dtype=torch.long, device=device)
            adj_nt = torch.sparse_coo_tensor(idx_n, torch.tensor(cn.data, dtype=torch.float32, device=device), (b.n_total, b.n_total), device=device).coalesce()
        else:
            z = torch.zeros((2, 0), dtype=torch.long, device=device)
            adj_t = torch.sparse_coo_tensor(z, torch.zeros(0, device=device), (b.n_total, b.n_total), device=device).coalesce()
            adj_nt = adj_t
        gid = torch.tensor(b.graph_id, dtype=torch.long, device=device)
        return torch.tensor(nf, dtype=torch.float32, device=device), adj_t, adj_nt, gid, b.n_graphs

    class MPNN(nn.Module):
        def __init__(self, d_in: int, h: int, L: int):
            super().__init__()
            self.enc = nn.Linear(d_in, h)
            self.ls = nn.ModuleList([nn.Linear(h, h) for _ in range(L)])
            self.ln = nn.ModuleList([nn.Linear(h, h) for _ in range(L)])
            self.lm = nn.ModuleList([nn.Linear(h, h) for _ in range(L)])
            self.head = nn.Sequential(nn.Linear(h * 2, h), nn.SiLU(), nn.Linear(h, 1))

        def forward(self, x, a, an, g, ng: int):
            h = nn.functional.silu(self.enc(x))
            for s, n, m in zip(self.ls, self.ln, self.lm):
                h = nn.functional.silu(s(h) + 0.25 * n(torch.sparse.mm(a, h)) + m(torch.sparse.mm(an, h)))
            ps = torch.zeros((ng, h.shape[1]), dtype=h.dtype, device=h.device)
            ps.index_add_(0, g, h)
            cnt = torch.zeros((ng, 1), dtype=h.dtype, device=h.device)
            cnt.index_add_(0, g, torch.ones((h.shape[0], 1), dtype=h.dtype, device=h.device))
            return self.head(torch.cat([ps, ps / torch.clamp(cnt, min=1.0)], dim=1)).squeeze(-1)

    tr_p = _pack(task.train_batch)
    va_p = _pack(task.val_batch)
    y_tr_t = torch.tensor(task.y_train, dtype=torch.float32, device=device)
    y_va_t = torch.tensor(task.y_val, dtype=torch.float32, device=device)

    model = MPNN(tr_p[0].shape[1], hidden, n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=2e-4)
    best_vl, best_st = float("inf"), None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = torch.mean((model(*tr_p) - y_tr_t) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(torch.mean((model(*va_p) - y_va_t) ** 2).item())
        if vl < best_vl:
            best_vl = vl
            best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        p_id = model(*_pack(task.test_id_batch)).cpu().numpy().astype(np.float64)
        p_ood = model(*_pack(task.test_ood_batch)).cpu().numpy().astype(np.float64)
    return {
        "id": _metrics(p_id, task.y_test_id, task.cat_threshold),
        "ood": _metrics(p_ood, task.y_test_ood, task.cat_threshold),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def run_phase1_source() -> Tuple[GranularLibrary, GranularLibrary, List[GranularitySpectrumPoint], Dict[str, Any]]:
    print("==========================================================================")
    print("PHASE 1: SOURCE CURRICULUM — ZERO PRE-BUNDLING & GRANULARITY LEARNING")
    print("==========================================================================")
    src_tasks = build_granularity_source_curriculum(seed=2026)
    src_results: List[GranularDiscoveryResult] = []
    rows = []

    for t in src_tasks:
        # Strictly pure 1-op elementary discovery (NO pre-bundled expand/shell/bridge/laplacian, NO pair shortcut!)
        w = DarkValleyGraphWriter(
            arm_name="src_pure_1op",
            library=GranularLibrary(),
            lookahead_depth=6 if t.task_id in ("S1_go_5x5_raw", "S6_go_5x5_capped2") else 5,
            beam_width=40,
            eval_budget_per_round=14,
            max_rounds=4,
            use_dark_scout=True,
            use_pioneer=True,
            enable_pair_states=False,
            seed=42,
        )
        qb = 0 if t.oracle_fn is None else (2 if t.noise_std > 0 else 1)
        res = w.fit(
            t.task_id, t.train_batch, t.y_train, t.val_batch, t.y_val,
            oracle_fn=t.oracle_fn, query_spec=t.query_spec,
            query_budget=qb, query_strategy="active",
            include_spurious_scale_rival=("go_5x5" in t.task_id),
        )
        src_results.append(res)
        sc = _metrics(res.model.predict(t.test_ood_batch), t.y_test_ood, t.cat_threshold)
        n_dark = max((a.n_dark_intermediates for a in res.dark_audits), default=0)
        min_ic = min((a.min_intermediate_corr for a in res.dark_audits), default=1.0)
        print(
            f"[SRC] {t.task_id:22s} (true g={t.true_granularity}) | evals={res.n_candidates_evaluated:2d} | "
            f"rec={int(res.used_recursion)}/{int(t.true_needs_recursion)} | dark={n_dark} (min_c={min_ic:.3f}) | "
            f"OOD_RMSE={sc['rmse']:.5f}"
        )
        print(f"      expr: {res.model.describe()}")
        rows.append({
            "task_id": t.task_id, "true_granularity": t.true_granularity,
            "true_rec": t.true_needs_recursion, "used_rec": res.used_recursion,
            "evals": res.n_candidates_evaluated, "n_dark_inter": n_dark, "min_inter_corr": min_ic,
            "ood_rmse": sc["rmse"], "ood_r2": sc["r2"],
            "atomic_bits": res.atomic_bits, "compressed_bits": res.compressed_bits,
            "expr": res.model.describe(),
            "discovered_macros": [m.to_dict() for m in res.discovered_macros],
        })

    learned_lib, coarse_lib, spectrum = learn_optimal_granularity_library(src_results, dark_bonus_bits=10.0, max_macros=6)

    print(f"\nLearned Multi-Granularity Library ({len(learned_lib.macros)} macros, L_lib={learned_lib.library_mdl_bits():.1f} bits):")
    for mid, m in learned_lib.macros.items():
        print(
            f"  {mid} [g={m.granularity}, hops={m.hop_span}, fix={m.is_fixpoint_admissible}({m.convergence_mode}), "
            f"dark={m.dark_intermediates}, origin={m.origin}]: {m.body.pretty()}"
        )

    print("\nGranularity Spectrum on Source Corpus (Two-Part MDL):")
    for sp in spectrum:
        lbl = "WHOLE" if sp.max_granularity == 99 else f"g<={sp.max_granularity}"
        print(
            f"  {lbl:6s} | macros={sp.n_macros} (mean_g={sp.mean_macro_granularity:.1f}) | "
            f"L_lib={sp.library_bits:5.1f} + L_code={sp.corpus_code_bits:5.1f} = {sp.total_two_part_bits:5.1f} b "
            f"(ratio={sp.compression_ratio:.2f}x) | dark_bridges={sp.n_dark_bridges}"
        )

    p1 = {
        "source_tasks": rows,
        "learned_library": learned_lib.to_dict(),
        "coarse_whole_library": coarse_lib.to_dict(),
        "granularity_spectrum_source": [vars(s) for s in spectrum],
    }
    return learned_lib, coarse_lib, spectrum, p1


def run_phase2_transfer(learned_lib: GranularLibrary, coarse_lib: GranularLibrary) -> Dict[str, Any]:
    print("\n==========================================================================")
    print("PHASE 2: 12 HELD-OUT TRANSFER TASKS (GRANULARITY & DARK-VALLEY ABLATIONS)")
    print("==========================================================================")
    tasks = build_granularity_transfer_suite(seed=7070)
    all_rows: List[Dict[str, Any]] = []

    # Matched evaluation budget: 10 candidate refits/round, max 3 rounds (tight enough that g=1 scratch struggles on dark valleys!)
    BUD = 10
    for t in tasks:
        qb = 0 if t.oracle_fn is None else (2 if t.noise_std > 0 else 1)
        rec: Dict[str, Any] = {
            "task_id": t.task_id, "split_group": t.split_group, "title": t.title,
            "true_granularity": t.true_granularity, "true_needs_recursion": t.true_needs_recursion,
            "has_dark_intermediates": t.has_dark_intermediates, "arms": {},
        }

        # Note: With learned library, lookahead_depth=2 suffices (fast macro recombination!),
        # whereas Fixed_Fine_g1 gets lookahead_depth=4 (scratch multi-op) or 1 (greedy 1-step),
        # and Fixed_Coarse_Whole gets lookahead_depth=1 with coarse library & NO reversible split!
        arm_specs = [
            ("SAN_Learned_Gran_IAD", learned_lib, 3, True, True, True, True, True, False, qb, "active"),
            ("SAN_Learned_NoSplit", learned_lib, 3, True, True, True, True, False, False, qb, "active"),
            ("Fixed_Fine_g1_DarkL4", GranularLibrary(), 4, True, True, True, True, False, False, qb, "active"),
            ("Fixed_Fine_g1_Greedy", GranularLibrary(), 1, False, False, False, False, False, False, 0, "none"),
            ("Fixed_Coarse_Whole", coarse_lib, 1, False, False, False, False, False, False, qb, "active"),
            ("SAN_Learned_NoQuery", learned_lib, 3, True, True, True, True, True, False, 0, "none"),
            ("SAN_Learned_RandQuery", learned_lib, 3, True, True, True, True, True, False, qb, "random"),
            ("Always_Closure_Fixed", learned_lib, 2, True, False, True, True, False, False, 0, "none"),
        ]
        # On Hard Wall #1 (G11 non-bipartite triangles), also run the explicit 2-channel pair diagnostic!
        if t.task_id == "G11_wall_oddcycle_parity":
            arm_specs.append(("SAN_WithPairState_Diag", learned_lib, 3, True, True, True, True, True, True, qb, "active"))

        for aname, lib_in, ld, ds, pio, comp, re_en, rsplit, pair_en, q_b, q_s in arm_specs:
            w = DarkValleyGraphWriter(
                arm_name=aname, library=lib_in, lookahead_depth=ld, beam_width=28,
                eval_budget_per_round=BUD, max_rounds=3,
                use_dark_scout=ds, use_pioneer=pio,
                enable_compression=comp, enable_recursion=re_en,
                enable_reversible_split=rsplit, enable_pair_states=pair_en, seed=42,
            )
            res = w.fit(
                t.task_id, t.train_batch, t.y_train, t.val_batch, t.y_val,
                oracle_fn=t.oracle_fn, query_spec=t.query_spec,
                query_budget=q_b, query_strategy=q_s,
            )
            model_use = res.model
            if aname == "Always_Closure_Fixed":
                recs = [m for m in res.competing_models if m.uses_recursion()]
                if recs:
                    model_use = recs[0]
            sc_id = _metrics(model_use.predict(t.test_id_batch), t.y_test_id, t.cat_threshold)
            sc_ood = _metrics(model_use.predict(t.test_ood_batch), t.y_test_ood, t.cat_threshold)
            n_dark = max((a.n_dark_intermediates for a in res.dark_audits), default=0)
            rec["arms"][aname] = {
                "id": sc_id, "ood": sc_ood,
                "evals": res.n_candidates_evaluated,
                "beam_fields": res.n_beam_fields_explored,
                "n_branches": len(model_use.branches),
                "used_recursion": model_use.uses_recursion(),
                "disaggregated": res.disaggregated_macros,
                "n_dark_inter": n_dark,
                "atomic_bits": res.atomic_bits,
                "compressed_bits": res.compressed_bits,
                "expr": model_use.describe(),
                "wall_s": res.wall_seconds,
            }

        # PyTorch MPNN GNN Baselines (3-layer and 6-layer)
        rec["arms"]["MPNN_GNN_3L"] = _eval_mpnn_gnn(t, n_layers=3, seed=42)
        rec["arms"]["MPNN_GNN_6L"] = _eval_mpnn_gnn(t, n_layers=6, seed=42)

        a_iad = rec["arms"]["SAN_Learned_Gran_IAD"]
        a_f4 = rec["arms"]["Fixed_Fine_g1_DarkL4"]
        a_gr = rec["arms"]["Fixed_Fine_g1_Greedy"]
        a_cw = rec["arms"]["Fixed_Coarse_Whole"]
        a_g3 = rec["arms"]["MPNN_GNN_3L"]
        extra = ""
        if "SAN_WithPairState_Diag" in rec["arms"]:
            extra = f" | PairDiag={rec['arms']['SAN_WithPairState_Diag']['ood']['rmse']:.4f}"
        print(
            f"{t.task_id:27s} (g={t.true_granularity:2d}) | SAN_Gran={a_iad['ood']['rmse']:.4f} (ev={a_iad['evals']:2d},rec={int(a_iad['used_recursion'])}) | "
            f"Fine_L4={a_f4['ood']['rmse']:.4f} | Greedy={a_gr['ood']['rmse']:.4f} | Coarse={a_cw['ood']['rmse']:.4f} | GNN3={a_g3['ood']['rmse']:.4f}{extra}"
        )
        print(f"   SAN_Gran expr: {a_iad['expr']}")
        all_rows.append(rec)

    # Phase 3: Explicit Granularity Spectrum Transfer Evaluation (g_max = 1, 2, 3, 5, whole) on Core T1..T9!
    print("\n==========================================================================")
    print("PHASE 3: GRANULARITY SPECTRUM TRANSFER CURVE (g_max = 1, 2, 3, 5, WHOLE)")
    print("==========================================================================")
    core9 = tasks[:9]
    spec_transfer = []
    for label, g_cap, use_coarse in (("g=1 (Fine)", 1, False), ("g<=2", 2, False), ("g<=3", 3, False), ("g<=5 (Learned)", 5, False), ("WHOLE (Coarse)", 99, True)):
        if use_coarse:
            sub_lib = coarse_lib
            ld = 1
        elif g_cap == 1:
            sub_lib = GranularLibrary()
            ld = 2  # matched fast recombination depth!
        else:
            sub_lib = GranularLibrary({k: v for k, v in learned_lib.macros.items() if v.granularity <= g_cap})
            ld = 2
        solved = 0
        rmses, evs = [], []
        tot_at, tot_co = 0.0, 0.0
        for t in core9:
            qb = 0 if t.oracle_fn is None else (2 if t.noise_std > 0 else 1)
            w = DarkValleyGraphWriter(
                arm_name=label, library=sub_lib, lookahead_depth=ld, beam_width=24,
                eval_budget_per_round=8, max_rounds=3,
                use_dark_scout=True, use_pioneer=False, enable_pair_states=False,
                enable_reversible_split=(not use_coarse), seed=42,
            )
            r = w.fit(t.task_id, t.train_batch, t.y_train, t.val_batch, t.y_val, oracle_fn=t.oracle_fn, query_spec=t.query_spec, query_budget=qb, query_strategy="active")
            m_ood = _metrics(r.model.predict(t.test_ood_batch), t.y_test_ood, t.cat_threshold)
            rmses.append(m_ood["rmse"]); evs.append(r.n_candidates_evaluated)
            tot_at += r.atomic_bits; tot_co += r.compressed_bits
            if m_ood["rmse"] < 0.05:
                solved += 1
        lb = sub_lib.library_mdl_bits()
        pt = {
            "label": label, "g_cap": g_cap, "n_macros": len(sub_lib.macros),
            "solved_of_9": solved, "mean_ood_rmse": round(float(np.mean(rmses)), 5),
            "mean_evals": round(float(np.mean(evs)), 1),
            "atomic_bits": round(tot_at, 1), "two_part_bits": round(lb + tot_co, 1),
            "mdl_ratio": round(tot_at / max(lb + tot_co, 1.0), 3),
        }
        print(
            f"  {label:15s} | macros={pt['n_macros']} | solved={solved}/9 | mean_OOD={pt['mean_ood_rmse']:.4f} | "
            f"evals={pt['mean_evals']:4.1f} | MDL={pt['atomic_bits']:.0f}->{pt['two_part_bits']:.0f} ({pt['mdl_ratio']:.2f}x)"
        )
        spec_transfer.append(pt)

    return {"transfer_tasks": all_rows, "granularity_spectrum_transfer": spec_transfer}


def write_leaderboard(out_dir: Path, p2: Dict[str, Any]) -> None:
    tsv = out_dir.parent / "LEADERBOARD.tsv"
    with open(tsv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["task_id", "split_group", "true_g", "true_rec", "has_dark", "arm", "id_rmse", "ood_rmse", "ood_r2", "ood_cat", "evals", "used_rec", "wall_s"])
        for r in p2["transfer_tasks"]:
            for arm, d in r["arms"].items():
                w.writerow([
                    r["task_id"], r["split_group"], r["true_granularity"], int(r["true_needs_recursion"]), int(r["has_dark_intermediates"]),
                    arm, d["id"]["rmse"], d["ood"]["rmse"], d["ood"]["r2"], d["ood"]["cat_rate"],
                    d.get("evals", ""), int(d.get("used_recursion", False)) if "used_recursion" in d else "", d.get("wall_s", ""),
                ])
    print(f"Wrote leaderboard -> {tsv}")


def main() -> None:
    t0 = time.perf_counter()
    out_dir = REPO_ROOT / "benchmarks" / "granularity_abstraction" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    learned_lib, coarse_lib, spectrum, p1 = run_phase1_source()
    (out_dir / "learned_granularity_library.json").write_text(json.dumps(p1, indent=2) + "\n", encoding="utf-8")

    p2 = run_phase2_transfer(learned_lib, coarse_lib)
    payload = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "phase1_source": p1,
        "phase2_transfer": p2,
    }
    out_file = out_dir / "granularity_benchmark_results.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_leaderboard(out_dir, p2)
    print(f"\nCompleted full Granularity & Dark-Valley benchmark in {payload['wall_seconds']}s -> {out_file}")


if __name__ == "__main__":
    main()
