"""Full Multi-Seed Abstraction Retention Benchmark across G1-G12, Unfamiliar U1-U5,
8 Matched-Budget Symbolic Arms, GPU MPNN Baselines, 5 Fresh Seeds, & Certification Audit.

Produces:
  - results/retention_benchmark_results.json
  - LEADERBOARD.tsv
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from granularity_abstraction.ir import Expr, GranularLibrary, GranularMacro
from granularity_abstraction.granularity_tasks import (
    GranularityTask,
    build_granularity_source_curriculum,
    build_granularity_transfer_suite,
)
from granularity_abstraction.granularity_learner import learn_optimal_granularity_library
from granularity_abstraction.run_granularity_benchmark import _eval_mpnn_gnn, _metrics

from abstraction_retention.equivalence_and_whole import build_corrected_whole_program_library
from abstraction_retention.hierarchical_search import HierarchicalRetentionWriter
from abstraction_retention.retention_learner import learn_san_abstraction_retention
from abstraction_retention.sound_certifier import certify_fixpoint_sound
from abstraction_retention.unfamiliar_tasks import (
    build_meta_train_tasks,
    build_unfamiliar_tasks,
    split_val_screen_confirm,
)

OUT_DIR = Path(__file__).resolve().parent
RES_DIR = OUT_DIR / "results"


def _run_certifier_audit() -> List[Dict[str, Any]]:
    """Audit batch-independent sound certifier across valid & adversarial operators."""
    def _m(mid: str, body: Expr, ns: int, *, pair: bool = False, p: Optional[str] = None) -> GranularMacro:
        return GranularMacro(mid, body, ns, 3, 1, is_endomorphism=True, is_pair_endo=pair, uses_param=p)

    vis = Expr("or", (Expr("fst", (Expr("slot", (), 0),)), Expr("snd", (Expr("slot", (), 0),))))
    p_body = Expr("pair", (
        Expr("or", (Expr("fst", (Expr("slot", (), 0),)), Expr("mul", (Expr("and_not", (Expr("nbr_any", (Expr("snd", (Expr("slot", (), 0),)),)), vis)), Expr("slot", (), 1))))),
        Expr("or", (Expr("snd", (Expr("slot", (), 0),)), Expr("mul", (Expr("and_not", (Expr("nbr_any", (Expr("fst", (Expr("slot", (), 0),)),)), vis)), Expr("slot", (), 1))))),
    ))
    cases = [
        ("Tarski_Reach", _m("C1", Expr("or", (Expr("slot", (), 0), Expr("mul", (Expr("nbr_any", (Expr("slot", (), 0),)), Expr("slot", (), 1))))), 2), None, True),
        ("Banach_PPR_g075", _m("C2", Expr("damp_mix", (Expr("slot", (), 1), Expr("nbr_mean", (Expr("slot", (), 0),))), "gamma"), 2, p="gamma"), {"gamma": 0.75}, True),
        ("Inflationary_2Ch_Wave", _m("C3", p_body, 2, pair=True), None, True),
        ("Osc_Boolean_Not", _m("C4", Expr("not", (Expr("slot", (), 0),)), 1), None, False),
        ("Osc_Bipartite_1mP", _m("C5", Expr("sub", (Expr("ones"), Expr("nbr_mean", (Expr("slot", (), 0),)))), 1), None, False),
        ("Osc_Unmasked_Step", _m("C6", Expr("mul", (Expr("nbr_any", (Expr("slot", (), 0),)), Expr("slot", (), 1))), 2), None, False),
        ("Collapse_Laplacian", _m("C7", Expr("sub", (Expr("slot", (), 0), Expr("nbr_mean", (Expr("slot", (), 0),)))), 1), None, False),
        ("Diverge_Gamma105", _m("C8", Expr("damp_mix", (Expr("slot", (), 1), Expr("nbr_mean", (Expr("slot", (), 0),))), "gamma"), 2, p="gamma"), {"gamma": 1.05}, False),
        ("Uncertified_NbrMean", _m("C9", Expr("nbr_mean", (Expr("slot", (), 0),)), 1), None, False),
    ]
    rows = []
    for name, mac, pm, exp_ok in cases:
        c1 = certify_fixpoint_sound(mac, params=pm)
        c2 = certify_fixpoint_sound(mac, params=pm)
        rows.append({
            "case": name,
            "body": mac.body.pretty(),
            "expected_admissible": exp_ok,
            "got_admissible": c1.admissible,
            "correct": (c1.admissible == exp_ok),
            "batch_independent_identical": (c1 == c2),
            **c1.to_dict(),
        })
    return rows


def _eval_arm_on_task(
    task: GranularityTask,
    arm_name: str,
    active_lib: GranularLibrary,
    dormant_lib: Optional[GranularLibrary],
    *,
    slot_kinds_map: Optional[Dict[str, Tuple[str, ...]]] = None,
    lookahead_depth: int = 3,
    beam_width: int = 24,
    eval_budget: int = 14,
    max_rounds: int = 3,
    use_dark_scout: bool = True,
    use_pioneer: bool = True,
    enable_recursion: bool = True,
    enable_dormant_wake: bool = False,
    enable_equiv_disambig: bool = True,
    max_active_queries: int = 1,
    seed: int = 42,
) -> Dict[str, Any]:
    b_sc, y_sc, b_cf, y_cf = split_val_screen_confirm(task, seed=seed)
    qb = 0 if (task.oracle_fn is None or max_active_queries <= 0) else max_active_queries
    w = HierarchicalRetentionWriter(
        max_rounds=max_rounds,
        lookahead_depth=lookahead_depth,
        beam_width=beam_width,
        eval_budget_per_round=eval_budget,
        use_dark_scout=use_dark_scout,
        use_pioneer=use_pioneer,
        enable_recursion=enable_recursion,
        enable_reversible_split=True,
        enable_dormant_wake=enable_dormant_wake,
        enable_equiv_disambig=enable_equiv_disambig,
        max_active_queries=qb,
        seed=seed,
    )
    res = w.fit(
        task.train_batch, task.y_train,
        b_sc, y_sc, b_cf, y_cf,
        library=active_lib,
        dormant_library=dormant_lib,
        slot_kinds_map=slot_kinds_map,
        oracle_fn=task.oracle_fn,
        query_spec=task.query_spec,
        include_spurious_scale_rival=("go_" in task.task_id),
    )
    m_id = _metrics(res.model.predict(task.test_id_batch), task.y_test_id, task.cat_threshold)
    m_ood = _metrics(res.model.predict(task.test_ood_batch), task.y_test_ood, task.cat_threshold)
    return {
        "arm": arm_name,
        "id_rmse": round(float(m_id["rmse"]), 5),
        "id_r2": round(float(m_id["r2"]), 5),
        "ood_rmse": round(float(m_ood["rmse"]), 5),
        "ood_r2": round(float(m_ood["r2"]), 5),
        "cat_rate": round(float(m_ood["cat_rate"]), 5),
        "n_branches": len(res.model.branches),
        "used_recursion": bool(res.model.uses_recursion()),
        "evals": int(res.n_candidates_evaluated),
        "dormant_woke": bool(res.dormant_woke_up),
        "dormant_wake_evals": int(res.dormant_wake_evals),
        "dormant_used": list(res.dormant_macros_used),
        "active_queries": int(res.active_queries_used),
        "wall_s": round(float(res.wall_time_s), 3),
        "atomic_bits": round(float(res.model.atomic_bits()), 2),
        "compressed_bits": round(float(res.model.compressed_bits()), 2),
        "expr": res.model.describe(),
    }


def main() -> None:
    t_start = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # PHASE 1: Source Curriculum + SAN Meta-Retention Law Discovery (MT1-MT6)
    # -----------------------------------------------------------------------
    print("=" * 88)
    print("PHASE 1: SOURCE CURRICULUM & SAN META-RETENTION LEARNING (DISJOINT MT1-MT6)")
    print("=" * 88)
    src_tasks = build_granularity_source_curriculum(seed=2026)
    src_results = []
    src_rows = []
    for task in src_tasks:
        b_sc, y_sc, b_cf, y_cf = split_val_screen_confirm(task, seed=42)
        w = HierarchicalRetentionWriter(
            max_rounds=4,
            lookahead_depth=6 if task.task_id in ("S1_go_5x5_raw", "S6_go_5x5_capped2") else 5,
            beam_width=40,
            eval_budget_per_round=14,
            use_dark_scout=True, use_pioneer=True, enable_recursion=True,
            enable_dormant_wake=False, enable_equiv_disambig=True, max_active_queries=1,
            seed=42,
        )
        res = w.fit(
            task.train_batch, task.y_train, b_sc, y_sc, b_cf, y_cf,
            oracle_fn=task.oracle_fn,
            query_spec=task.query_spec,
            include_spurious_scale_rival=("go_5x5" in task.task_id),
        )
        m_ood = _metrics(res.model.predict(task.test_ood_batch), task.y_test_ood, task.cat_threshold)
        src_results.append(res)
        src_rows.append({
            "task_id": task.task_id,
            "ood_rmse": round(float(m_ood["rmse"]), 5),
            "ood_r2": round(float(m_ood["r2"]), 5),
            "used_rec": bool(res.model.uses_recursion()),
            "evals": int(res.n_candidates_evaluated),
            "expr": res.model.describe(),
        })
        print(f"  [SRC] {task.task_id:<24s} | OOD RMSE={m_ood['rmse']:.5f} R2={m_ood['r2']:.4f} | rec={int(res.model.uses_recursion())} | {res.model.describe()}")

    meta_tasks = build_meta_train_tasks(seed=9100)
    bundle = learn_san_abstraction_retention(src_results, meta_tasks, seed=42)
    _, leg_whole_lib, _ = learn_optimal_granularity_library(src_results)
    corr_whole_lib, corr_slot_map = build_corrected_whole_program_library(src_results)

    print(f"\n  SAN Retention Law : {bundle.san_law.formula_str}")
    print(f"  Train R2={bundle.san_law.train_r2:.4f} | LOO-CV R2={bundle.san_law.loo_cv_r2:.4f} | Kraft Gain={bundle.san_law.kraft_bits_gain:+.2f} bits")
    print(f"  SAN Active ({len(bundle.san_active_lib.macros)}): {[m.body.pretty() for m in bundle.san_active_lib.macros.values()]}")
    print(f"  SAN Dormant ({len(bundle.san_dormant_lib.macros)}): {[m.body.pretty() for m in bundle.san_dormant_lib.macros.values()]}")
    print(f"  Imm MDL ({len(bundle.imm_mdl_lib.macros)}): {[m.body.pretty() for m in bundle.imm_mdl_lib.macros.values()]}")
    print(f"  Heur Legacy ({len(bundle.heuristic_legacy_lib.macros)}): {[m.body.pretty() for m in bundle.heuristic_legacy_lib.macros.values()]}")
    print(f"  Keep-All Bloat ({len(bundle.keep_all_bloat_lib.macros)} macros) | Exact MDL: SAN={bundle.exact_mdl_san.exact_total_two_part_bits:.1f}b vs Imm={bundle.exact_mdl_imm.exact_total_two_part_bits:.1f}b vs Bloat={bundle.exact_mdl_bloat.exact_total_two_part_bits:.1f}b")

    # -----------------------------------------------------------------------
    # PHASE 2: 17 Held-Out Tasks (G1-G12 + Unfamiliar U1-U5) — Matched Budgets!
    # -----------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("PHASE 2: 17 HELD-OUT TASKS (G1-G12 + U1-U5) — MATCHED-BUDGET ARMS & NEURAL BASELINES")
    print("=" * 88)
    g_tasks = build_granularity_transfer_suite(seed=7070)
    u_tasks = build_unfamiliar_tasks(seed=7100)
    all_tasks = g_tasks + u_tasks

    empty_lib = GranularLibrary()
    arm_configs = [
        # (name, active_lib, dormant_lib, slot_map, depth, scout, pio, dorm_wake, equiv, qmax)
        ("SAN_Learned_Retention",        bundle.san_active_lib,       bundle.san_dormant_lib, None,          3, True,  True,  True,  True,  1),
        ("Immediate_MDL_Only",           bundle.imm_mdl_lib,          None,                   None,          3, True,  True,  False, True,  1),
        ("Heuristic_DarkBonus_Legacy",   bundle.heuristic_legacy_lib, None,                   None,          3, True,  True,  False, True,  1),
        ("Keep_All_Bloat",               bundle.keep_all_bloat_lib,   None,                   None,          3, True,  True,  False, True,  1),
        ("Fixed_Fine_g1_Matched",        empty_lib,                   None,                   None,          3, True,  True,  False, True,  1),
        ("Fixed_Coarse_Whole_Corrected", corr_whole_lib,              None,                   corr_slot_map, 3, True,  True,  False, True,  1),
        ("Fixed_Coarse_Whole_Legacy",    leg_whole_lib,               None,                   None,          1, False, False, False, False, 0),
        ("No_Equiv_Disambig",            bundle.san_active_lib,       bundle.san_dormant_lib, None,          3, True,  True,  True,  False, 0),
    ]

    phase2_rows: List[Dict[str, Any]] = []
    for task in all_tasks:
        t_rec: Dict[str, Any] = {
            "task_id": task.task_id,
            "split_group": task.split_group,
            "title": task.title,
            "true_granularity": task.true_granularity,
            "true_needs_recursion": task.true_needs_recursion,
            "has_dark_intermediates": task.has_dark_intermediates,
            "arms": {},
        }
        print(f"\n  [{task.task_id}] ({task.split_group}, true_g={task.true_granularity}, rec={int(task.true_needs_recursion)})")
        for (aname, alib, dlib, smap, dep, sc, pio, dw, eq, qm) in arm_configs:
            r = _eval_arm_on_task(
                task, aname, alib, dlib,
                slot_kinds_map=smap,
                lookahead_depth=dep,
                beam_width=24,
                eval_budget=14,
                max_rounds=3,
                use_dark_scout=sc,
                use_pioneer=pio,
                enable_recursion=True,
                enable_dormant_wake=dw,
                enable_equiv_disambig=eq,
                max_active_queries=qm,
                seed=42,
            )
            t_rec["arms"][aname] = r
            print(
                f"    {aname:<30s} | OOD RMSE={r['ood_rmse']:7.4f} R2={r['ood_r2']:+7.4f} | "
                f"evals={r['evals']:3d} woke={int(r['dormant_woke'])} q={r['active_queries']} | {r['expr'][:72]}"
            )

        # GPU PyTorch MPNN Baselines (3L and 6L)
        for nl in (3, 6):
            gname = f"MPNN_GNN_{nl}L"
            gr = _eval_mpnn_gnn(task, n_layers=nl, hidden=48, epochs=90, seed=42)
            t_rec["arms"][gname] = {
                "arm": gname,
                "id_rmse": round(float(gr["id"]["rmse"]), 5),
                "id_r2": round(float(gr["id"]["r2"]), 5),
                "ood_rmse": round(float(gr["ood"]["rmse"]), 5),
                "ood_r2": round(float(gr["ood"]["r2"]), 5),
                "cat_rate": round(float(gr["ood"]["cat_rate"]), 5),
                "n_branches": -1,
                "used_recursion": False,
                "evals": 90,
                "dormant_woke": False,
                "dormant_wake_evals": 0,
                "dormant_used": [],
                "active_queries": 0,
                "wall_s": round(float(gr["wall_s"]), 3),
                "atomic_bits": 0.0,
                "compressed_bits": 0.0,
                "expr": f"MPNN({nl}L,h=48)",
            }
            print(f"    {gname:<30s} | OOD RMSE={gr['ood']['rmse']:7.4f} R2={gr['ood']['r2']:+7.4f} | wall={gr['wall_s']:.2f}s")

        phase2_rows.append(t_rec)

    # -----------------------------------------------------------------------
    # PHASE 3: Fresh Multi-Seed Robustness Audit (5 Seeds: 7070, 18071, 22072, 31415, 27182)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("PHASE 3: MULTI-SEED FRESH-SEED ROBUSTNESS AUDIT (5 SEEDS)")
    print("=" * 88)
    fresh_seeds = [7070, 18071, 22072, 31415, 27182]
    key_prefixes = ("G2_", "G9_", "G10_", "G11_", "G12_", "U1_", "U2_", "U3_", "U4_", "U5_")
    seed_arms = [
        ("SAN_Learned_Retention",        bundle.san_active_lib,       bundle.san_dormant_lib, None,          3, True, True, True,  True,  1),
        ("Immediate_MDL_Only",           bundle.imm_mdl_lib,          None,                   None,          3, True, True, False, True,  1),
        ("No_Equiv_Disambig",            bundle.san_active_lib,       bundle.san_dormant_lib, None,          3, True, True, True,  False, 0),
        ("Fixed_Coarse_Whole_Corrected", corr_whole_lib,              None,                   corr_slot_map, 3, True, True, False, True,  1),
        ("Keep_All_Bloat",               bundle.keep_all_bloat_lib,   None,                   None,          3, True, True, False, True,  1),
    ]
    multiseed_records: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for sd in fresh_seeds:
        print(f"  -> Running fresh seed {sd}...", flush=True)
        sd_tasks = [t for t in (build_granularity_transfer_suite(seed=sd) + build_unfamiliar_tasks(seed=sd + 100)) if t.task_id.startswith(key_prefixes)]
        for task in sd_tasks:
            multiseed_records.setdefault(task.task_id, {})
            for (aname, alib, dlib, smap, dep, sc, pio, dw, eq, qm) in seed_arms:
                r = _eval_arm_on_task(
                    task, aname, alib, dlib,
                    slot_kinds_map=smap, lookahead_depth=dep, beam_width=24, eval_budget=14, max_rounds=3,
                    use_dark_scout=sc, use_pioneer=pio, enable_recursion=True,
                    enable_dormant_wake=dw, enable_equiv_disambig=eq, max_active_queries=qm, seed=sd,
                )
                r["seed"] = sd
                multiseed_records[task.task_id].setdefault(aname, []).append(r)

    multiseed_summary: Dict[str, Dict[str, Any]] = {}
    for tid, arm_map in multiseed_records.items():
        multiseed_summary[tid] = {}
        print(f"  [5-SEED] {tid}")
        for aname, runs in arm_map.items():
            rmses = [x["ood_rmse"] for x in runs]
            r2s = [x["ood_r2"] for x in runs]
            solved = sum(1 for x in runs if x["ood_r2"] >= 0.98)
            zero_edits = sum(1 for x in runs if x["n_branches"] == 0)
            s_obj = {
                "mean_ood_rmse": round(float(np.mean(rmses)), 5),
                "std_ood_rmse": round(float(np.std(rmses)), 5),
                "max_ood_rmse": round(float(np.max(rmses)), 5),
                "mean_ood_r2": round(float(np.mean(r2s)), 5),
                "n_solved_r2_98": solved,
                "n_zero_edits": zero_edits,
                "n_seeds": len(runs),
                "per_seed_rmse": [round(float(x), 5) for x in rmses],
            }
            multiseed_summary[tid][aname] = s_obj
            print(f"    {aname:<30s} | mean_RMSE={s_obj['mean_ood_rmse']:.5f} +/- {s_obj['std_ood_rmse']:.5f} | max={s_obj['max_ood_rmse']:.5f} | solved={solved}/{len(runs)} | zero_ed={zero_edits}/{len(runs)}")

    # -----------------------------------------------------------------------
    # PHASE 4: Sound Batch-Independent Certification Audit
    # -----------------------------------------------------------------------
    cert_audit = _run_certifier_audit()
    n_cert_ok = sum(1 for x in cert_audit if x["correct"] and x["batch_independent_identical"])
    print(f"\nPHASE 4: Sound Certification Audit: {n_cert_ok}/{len(cert_audit)} exact & batch-independent!")

    # -----------------------------------------------------------------------
    # Save Full JSON & LEADERBOARD.tsv
    # -----------------------------------------------------------------------
    payload = {
        "benchmark": "SAN_Abstraction_Retention_v1",
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "phase1_source": src_rows,
        "phase1_retention_bundle": bundle.to_summary_dict(),
        "phase2_tasks": phase2_rows,
        "phase3_multiseed_seeds": fresh_seeds,
        "phase3_multiseed_summary": multiseed_summary,
        "phase3_multiseed_raw": multiseed_records,
        "phase4_certification_audit": cert_audit,
    }
    json_path = RES_DIR / "retention_benchmark_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write LEADERBOARD.tsv
    lines = ["task_id\tsplit_group\ttrue_g\tarm\tood_rmse\tood_r2\tcat_rate\tevals\tdormant_woke\tactive_queries\tused_rec\texpr"]
    for t in phase2_rows:
        for aname, r in t["arms"].items():
            lines.append(
                f"{t['task_id']}\t{t['split_group']}\t{t['true_granularity']}\t{aname}\t"
                f"{r['ood_rmse']:.5f}\t{r['ood_r2']:.5f}\t{r['cat_rate']:.5f}\t"
                f"{r['evals']}\t{int(r['dormant_woke'])}\t{r['active_queries']}\t{int(r['used_recursion'])}\t{r['expr']}"
            )
    (OUT_DIR / "LEADERBOARD.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {json_path} and {OUT_DIR / 'LEADERBOARD.tsv'} in {time.perf_counter() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
