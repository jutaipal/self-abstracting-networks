"""Rapid Falsification Pilots for Learned Abstraction Retention & All 4 Review Findings.

Tests BEFORE running the full multi-seed benchmark:
  Pilot 1: Source corpus solving (`build_granularity_source_curriculum`) + SAN meta-retention law discovery on MT1-MT6
  Pilot 2: G9 fresh seeds 18071 & 22072 (general observational equivalence + 1 active query)
  Pilot 3: Hard Wall G12 (3-hop double-dark bridge) via learned Dormant hierarchical composition
  Pilot 4: Hard Wall G11 (triangle odd-cycle parity) & Unfamiliar U1-U3, U5
  Pilot 5: Corrected Whole-Program baseline (recursion + arity 4+ + matched budget) on G2, G5, U4
"""
from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np

PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from granularity_abstraction.granularity_tasks import (
    build_granularity_source_curriculum,
    build_granularity_transfer_suite,
)
from granularity_abstraction.granularity_learner import learn_optimal_granularity_library
from abstraction_retention.equivalence_and_whole import build_corrected_whole_program_library
from abstraction_retention.hierarchical_search import HierarchicalRetentionWriter
from abstraction_retention.retention_learner import learn_san_abstraction_retention
from abstraction_retention.unfamiliar_tasks import (
    build_meta_train_tasks,
    build_unfamiliar_tasks,
    split_val_screen_confirm,
)


def _ood_metrics(model, task):
    p = model.predict(task.test_ood_batch)
    rmse = float(np.sqrt(np.mean((p - task.y_test_ood) ** 2)))
    var = float(np.var(task.y_test_ood)) + 1e-12
    r2 = float(1.0 - np.mean((p - task.y_test_ood) ** 2) / var)
    return rmse, r2


def _get_task(tasks, prefix: str):
    for t in tasks:
        if t.task_id.startswith(prefix):
            return t
    raise KeyError(prefix)


def main():
    t0 = time.perf_counter()
    print("=" * 84)
    print("PILOT 1: Source Corpus Solving & SAN Meta-Retention Law Discovery (MT1-MT6)")
    print("=" * 84)
    src_tasks = build_granularity_source_curriculum(seed=2026)
    src_results = []
    for ti, task in enumerate(src_tasks):
        b_sc, y_sc, b_cf, y_cf = split_val_screen_confirm(task)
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
            task.train_batch, task.y_train,
            b_sc, y_sc,
            b_cf, y_cf,
            oracle_fn=task.oracle_fn,
            include_spurious_scale_rival=("go_5x5" in task.task_id),
        )
        rmse, r2 = _ood_metrics(res.model, task)
        src_results.append(res)
        print(f"  [SRC] {task.task_id:<28s} | OOD RMSE={rmse:.4f} R2={r2:.4f} | evals={res.n_candidates_evaluated:3d} | {res.model.describe()}")

    meta_tasks = build_meta_train_tasks(seed=9100)
    bundle = learn_san_abstraction_retention(src_results, meta_tasks, seed=42)
    print("\n  --- SAN-LEARNED SYMBOLIC RETENTION LAW (from disjoint MT1-MT6) ---")
    print(f"  Formula  : {bundle.san_law.formula_str}")
    print(f"  Train R2 : {bundle.san_law.train_r2:.4f} | LOO-CV R2: {bundle.san_law.loo_cv_r2:.4f} | Kraft Gain: {bundle.san_law.kraft_bits_gain:+.2f} bits")
    print(f"  Exact MDL (SAN Active) : {bundle.exact_mdl_san.to_dict()}")
    print(f"  Exact MDL (Imm MDL)    : {bundle.exact_mdl_imm.to_dict()}")
    print(f"  Exact MDL (Keep-All)   : {bundle.exact_mdl_bloat.to_dict()}")
    print("\n  Candidate Retention Partition:")
    for rec in sorted(bundle.records, key=lambda r: (-r.san_predicted_utility, -r.meta_future_utility)):
        print(
            f"    [{rec.tier.upper():<7s}] g={rec.macro.granularity:2d} slots={rec.macro.n_slots} "
            f"imm={rec.imm_mdl_gain_bits:+6.1f}b | U_meta={rec.meta_future_utility:+.3f} | "
            f"V_SAN={rec.san_predicted_utility:+.3f} | cert={rec.macro.convergence_mode:<28s} | {rec.macro.body.pretty()}"
        )

    print("\n" + "=" * 84)
    print("PILOT 2: Review Finding #1 — G9 Fresh Seeds 18071 & 22072 (Sum vs Mean)")
    print("=" * 84)
    for g9_seed in (7070, 18071, 22072):
        task_g9 = _get_task(build_granularity_transfer_suite(seed=g9_seed), "G9_")
        b_sc, y_sc, b_cf, y_cf = split_val_screen_confirm(task_g9)
        for arm, eq_flag, q_max in (("No_Equiv_Disambig", False, 0), ("SAN_Learned_Retention", True, 1)):
            w = HierarchicalRetentionWriter(
                max_rounds=4, lookahead_depth=3, beam_width=24, eval_budget_per_round=20,
                use_dark_scout=True, use_pioneer=True, enable_recursion=True,
                enable_dormant_wake=True, enable_equiv_disambig=eq_flag, max_active_queries=q_max,
                seed=g9_seed,
            )
            res = w.fit(
                task_g9.train_batch, task_g9.y_train,
                b_sc, y_sc, b_cf, y_cf,
                library=bundle.san_active_lib,
                dormant_library=bundle.san_dormant_lib,
                oracle_fn=task_g9.oracle_fn,
            )
            rmse, r2 = _ood_metrics(res.model, task_g9)
            print(f"  G9 seed={g9_seed:5d} | {arm:<22s} | OOD RMSE={rmse:.5f} R2={r2:.5f} | q={res.active_queries_used} | {res.model.describe()}")

    print("\n" + "=" * 84)
    print("PILOT 3 & 4: Hard Walls G12 (3-hop), G11 (Triangle Parity), & Unfamiliar U1-U3, U5")
    print("=" * 84)
    g_tasks = build_granularity_transfer_suite(seed=7070)
    u_tasks = build_unfamiliar_tasks(seed=7100)
    hard_tasks = [
        _get_task(g_tasks, "G12_"),
        _get_task(g_tasks, "G11_"),
        _get_task(u_tasks, "U1_"),
        _get_task(u_tasks, "U2_"),
        _get_task(u_tasks, "U3_"),
        _get_task(u_tasks, "U5_"),
    ]
    for task in hard_tasks:
        b_sc, y_sc, b_cf, y_cf = split_val_screen_confirm(task)
        for arm, alib, dlib, dwake in (
            ("Immediate_MDL_Only", bundle.imm_mdl_lib, None, False),
            ("SAN_Learned_Retention", bundle.san_active_lib, bundle.san_dormant_lib, True),
        ):
            w = HierarchicalRetentionWriter(
                max_rounds=4, lookahead_depth=3, beam_width=24, eval_budget_per_round=20,
                use_dark_scout=True, use_pioneer=True, enable_recursion=True,
                enable_dormant_wake=dwake, enable_equiv_disambig=True, max_active_queries=1,
                seed=42,
            )
            res = w.fit(
                task.train_batch, task.y_train,
                b_sc, y_sc, b_cf, y_cf,
                library=alib,
                dormant_library=dlib,
                oracle_fn=task.oracle_fn,
            )
            rmse, r2 = _ood_metrics(res.model, task)
            print(
                f"  {task.task_id:<28s} | {arm:<22s} | OOD RMSE={rmse:.4f} R2={r2:.4f} | "
                f"woke={str(res.dormant_woke_up):<5s} q={res.active_queries_used} evals={res.n_candidates_evaluated:3d} | {res.model.describe()}"
            )

    print("\n" + "=" * 84)
    print("PILOT 5: Review Finding #2 — Corrected Whole-Program Baseline (Recursion + Arity 4+ + Matched Budget)")
    print("=" * 84)
    _, leg_whole, _ = learn_optimal_granularity_library(src_results)
    corr_whole, corr_slots = build_corrected_whole_program_library(src_results)
    print(f"  Legacy Whole macros    : {[(m.macro_id, m.n_slots, m.origin, m.body.pretty()) for m in leg_whole.macros.values()]}")
    print(f"  Corrected Whole macros : {[(m.macro_id, m.n_slots, m.origin, m.body.pretty()) for m in corr_whole.macros.values() if m.origin != 'whole_program_helper']}")
    for task in (_get_task(g_tasks, "G2_"), _get_task(g_tasks, "G5_"), _get_task(u_tasks, "U4_")):
        b_sc, y_sc, b_cf, y_cf = split_val_screen_confirm(task)
        for arm, wlib, skmap, d_depth, d_scout, d_pio in (
            ("Legacy_Crippled_Whole", leg_whole, None, 1, False, False),
            ("Corrected_Matched_Whole", corr_whole, corr_slots, 3, True, True),
            ("SAN_Learned_Retention", bundle.san_active_lib, None, 3, True, True),
        ):
            w = HierarchicalRetentionWriter(
                max_rounds=4, lookahead_depth=d_depth, beam_width=24, eval_budget_per_round=20,
                use_dark_scout=d_scout, use_pioneer=d_pio, enable_recursion=True,
                enable_dormant_wake=(arm == "SAN_Learned_Retention"), enable_equiv_disambig=True, max_active_queries=1,
                seed=42,
            )
            res = w.fit(
                task.train_batch, task.y_train,
                b_sc, y_sc, b_cf, y_cf,
                library=wlib,
                dormant_library=(bundle.san_dormant_lib if arm == "SAN_Learned_Retention" else None),
                slot_kinds_map=skmap,
                oracle_fn=task.oracle_fn,
            )
            rmse, r2 = _ood_metrics(res.model, task)
            print(
                f"  {task.task_id:<28s} | {arm:<24s} | OOD RMSE={rmse:.4f} R2={r2:.4f} | "
                f"evals={res.n_candidates_evaluated:3d} | {res.model.describe()}"
            )

    print(f"\nTotal pilot runtime: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
