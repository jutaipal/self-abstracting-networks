#!/usr/bin/env python3
"""Controlled Factorial GPU Benchmark: Learning the Language vs Search Strategy vs Compute vs Hypersphere.

Evaluates 6 strictly controlled arms across 5 independent seeds on NVIDIA RTX 3060 CUDA:
  1. FixedLang_Uniform_1x        : Level-0 base language, uniform search, 1x GPU budget (256/round)
  2. FixedLang_HighCompute_6x    : Level-0 base language, uniform search, 6x GPU budget (1536/round)
  3. FixedLang_LearnedSearch_1x  : Level-0 base language, learned conditional policy pi(op|psi), 1x budget
  4. LearnedLang_Uniform_1x      : Self-abstracted recursive language L* (L0->L1->L2->L3), uniform search, 1x
  5. HASA_Full_LangAndSearch_1x  : BOTH recursive language L* AND learned policy pi + hypersphere + alternatives
  6. Abl_NoHypersphere_1x        : Same as HASA_Full but with Graph Hypersphere Subtraction disabled

Tests transfer on 6 genuinely unseen families (larger unseen topologies V=48..64):
  - U1_unseen_4hop_go_reach      (deep recursive 4-hop Go reachability on 7x7 board)
  - U2_unseen_damped_biharmonic  (multi-term biharmonic PDE + contrast on 64-node unseen topology)
  - U3_unseen_masked_wave_cross  (unseen cross-domain Go reach x PDE Laplacian product)
  - U4_unseen_pointwise_nonrec   (negative control: recursion & graph ops are WRONG!)
  - U5_pure_noise_null           (strict null: tests 0% FD rate under parallel GPU trials!)
  - U6_unseen_alien_max_spread   (honest boundary: alien 2-hop NBR_MAX spread unseen in curriculum)

Also logs exact GPU vs CPU throughput and reversible promotion/demotion/inline-expand verification!
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from graph_lang import LanguageLibrary, make_arg_program
from gpu_executor import (
    GraphDatasetSplit,
    benchmark_gpu_vs_cpu_throughput,
    eval_single_program,
    resolve_device,
)
from hasa_lang_learner import (
    HASAGraphProgramSolver,
    LanguageLearner,
    SearchPolicyLearner,
    TaskSolveResult,
)
from tasks import (
    TRAIN_STAGE1_TASKS,
    TRAIN_STAGE2_TASKS,
    UNSEEN_TRANSFER_TASKS,
    build_graph_task,
)


def train_curriculum_for_seed(
    seed: int,
    device: torch.device,
    *,
    enable_hypersphere: bool = True,
) -> Tuple[LanguageLibrary, SearchPolicyLearner, SearchPolicyLearner, Dict[str, Any]]:
    """Run Stage 1 (T1–T3) -> promote L1 -> Stage 2 (T4–T6) -> promote L2/L3.

    Returns:
      - `lib_learned`: recursively self-abstracted language (Level 0 + 1 + 2 + 3)
      - `policy_full`: conditional search policy trained over `lib_learned`
      - `policy_fixed`: conditional search policy trained strictly over Level-0 `FixedLang`
      - `curriculum_audit`: detailed promotion, reversibility, and training accuracy record
    """
    lib_learned = LanguageLibrary()
    policy_full = SearchPolicyLearner(enabled=True)
    lang_learner = LanguageLearner(max_primitives=10, min_net_mdl_saving_bits=1.0)
    solver = HASAGraphProgramSolver(
        device=device,
        candidates_per_round=256,
        max_rounds=4,
        enable_hypersphere=enable_hypersphere,
        seed=seed,
    )

    # Also train a matched-experience search policy strictly on FixedLang (for Arm 3: FixedLang_LearnedSearch_1x!)
    lib_fixed = LanguageLibrary()
    policy_fixed = SearchPolicyLearner(enabled=True)
    for idx, tname in enumerate(TRAIN_STAGE1_TASKS + TRAIN_STAGE2_TASKS):
        tb = build_graph_task(tname, seed=seed * 10 + idx)
        sr_fx = solver.solve(tb, lib_fixed, policy_fixed, seed_offset=idx)
        policy_fixed.record_solution(sr_fx.context_vec, sr_fx.best_model.terms, lib_fixed)

    # Stage 1 on evolving library
    s1_res: List[TaskSolveResult] = []
    for idx, tname in enumerate(TRAIN_STAGE1_TASKS):
        tb = build_graph_task(tname, seed=seed * 10 + idx)
        sr = solver.solve(tb, lib_learned, policy_full, seed_offset=idx)
        s1_res.append(sr)
        policy_full.record_solution(sr.context_vec, sr.best_model.terms, lib_learned)
    prom1 = lang_learner.abstract_and_promote(lib_learned, s1_res, max_new_primitives=3)

    # Stage 2 on evolving library (now equipped with Stage-1 primitives -> builds Level-2 & Level-3!)
    s2_res: List[TaskSolveResult] = []
    for idx, tname in enumerate(TRAIN_STAGE2_TASKS):
        tb = build_graph_task(tname, seed=seed * 10 + 10 + idx)
        sr = solver.solve(tb, lib_learned, policy_full, seed_offset=100 + idx)
        s2_res.append(sr)
        policy_full.record_solution(sr.context_vec, sr.best_model.terms, lib_learned)
    prom2 = lang_learner.abstract_and_promote(lib_learned, s1_res + s2_res, max_new_primitives=4)

    # Verify exact semantic reversibility (inline_expand & demote/rollback)
    rev_max_diff = 0.0
    demote_max_diff = 0.0
    if lib_learned.primitives:
        tb_chk = build_graph_task("U1_unseen_4hop_go_reach", seed=seed * 10 + 99)
        sp_chk = GraphDatasetSplit.from_numpy(tb_chk.A_te[:4], tb_chk.X_te[:4], tb_chk.y_te[:4], device)
        top_p = sorted(lib_learned.primitives.values(), key=lambda p: p.level, reverse=True)[0]
        o1 = eval_single_program(top_p.body, sp_chk, lib_learned)
        o2 = eval_single_program(lib_learned.inline_expand(top_p.body), sp_chk, LanguageLibrary())
        rev_max_diff = float(torch.max(torch.abs(o1 - o2)).item())

        # Test reversible demote() on a clone
        lib_tmp = lib_learned.clone()
        lib_tmp.checkpoint("before_demote")
        inlined_progs = lib_tmp.demote(top_p.name, archived_programs=[top_p.body])
        o3 = eval_single_program(inlined_progs[0], sp_chk, lib_tmp)
        demote_max_diff = float(torch.max(torch.abs(o1 - o3)).item())
        lib_tmp.rollback("before_demote")
        assert top_p.name in lib_tmp.primitives

    audit = {
        "seed": seed,
        "enable_hypersphere": enable_hypersphere,
        "n_primitives": len(lib_learned.primitives),
        "max_level": lib_learned.max_level(),
        "promoted_stage1": [p.to_dict() for p in prom1],
        "promoted_stage2": [p.to_dict() for p in prom2],
        "stage1_train_rmse": {r.task_name: round(r.test_rmse, 4) for r in s1_res},
        "stage2_train_rmse": {r.task_name: round(r.test_rmse, 4) for r in s2_res},
        "reversibility_inline_max_diff": rev_max_diff,
        "reversibility_demote_max_diff": demote_max_diff,
    }
    return lib_learned, policy_full, policy_fixed, audit


def main() -> None:
    t0 = time.perf_counter()
    dev = resolve_device(prefer_cuda=True)
    seeds = [42, 43, 44, 45, 46]
    arms = [
        "FixedLang_Uniform_1x",
        "FixedLang_HighCompute_6x",
        "FixedLang_LearnedSearch_1x",
        "LearnedLang_Uniform_1x",
        "HASA_Full_LangAndSearch_1x",
        "Abl_NoHypersphere_1x",
    ]
    print(f"Running Controlled Graph-Language GPU Benchmark on {dev} ({len(seeds)} seeds x {len(arms)} arms x {len(UNSEEN_TRANSFER_TASKS)} unseen tasks)...")

    all_runs: List[Dict[str, Any]] = []
    curriculum_audits: List[Dict[str, Any]] = []
    throughput_info: Dict[str, Any] = {}

    for s_idx, sd in enumerate(seeds):
        ts = time.perf_counter()
        lib_hs, pol_full_hs, pol_fixed_hs, aud_hs = train_curriculum_for_seed(sd, dev, enable_hypersphere=True)
        lib_nohs, pol_full_nohs, _, aud_nohs = train_curriculum_for_seed(sd, dev, enable_hypersphere=False)
        curriculum_audits.append({"seed": sd, "with_hypersphere": aud_hs, "no_hypersphere": aud_nohs})

        if s_idx == 0:
            tb_tp = build_graph_task("U1_unseen_4hop_go_reach", seed=sd * 100 + 1)
            sol_tp = HASAGraphProgramSolver(device=dev, candidates_per_round=512, seed=sd)
            cands_tp = sol_tp._generate_candidate_batch(
                [make_arg_program(c, 3) for c in range(3)],
                lib_hs,
                pol_full_hs.op_weights(np.zeros(10), lib_hs),
                512,
                np.random.default_rng(sd),
                arity=3,
                seen_l0_keys=set(),
            )
            throughput_info = benchmark_gpu_vs_cpu_throughput(cands_tp, tb_tp.A_tr, tb_tp.X_tr, tb_tp.y_tr, lib_hs)
            print(f"  GPU vs CPU throughput (512 subroutines, 24x49 Go boards): {throughput_info}")

        lib_empty = LanguageLibrary()
        pol_unif = SearchPolicyLearner(enabled=False)

        arm_configs = {
            "FixedLang_Uniform_1x":       (lib_empty, pol_unif,     256,  True),
            "FixedLang_HighCompute_6x":   (lib_empty, pol_unif,     1536, True),
            "FixedLang_LearnedSearch_1x": (lib_empty, pol_fixed_hs, 256,  True),
            "LearnedLang_Uniform_1x":     (lib_hs,    pol_unif,     256,  True),
            "HASA_Full_LangAndSearch_1x": (lib_hs,    pol_full_hs,  256,  True),
            "Abl_NoHypersphere_1x":       (lib_nohs,  pol_full_nohs,256,  False),
        }

        for tidx, tname in enumerate(UNSEEN_TRANSFER_TASKS):
            tb = build_graph_task(tname, seed=sd * 100 + 200 + tidx)
            for arm in arms:
                lib_a, pol_a, b_a, hs_a = arm_configs[arm]
                sol = HASAGraphProgramSolver(
                    device=dev,
                    candidates_per_round=b_a,
                    max_rounds=4,
                    enable_hypersphere=hs_a,
                    seed=sd,
                )
                sr = sol.solve(tb, lib_a, pol_a, seed_offset=200 + tidx)
                rec = sr.to_summary_dict()
                rec["arm"] = arm
                rec["seed"] = sd
                rec["library_size"] = len(lib_a.primitives)
                rec["library_max_level"] = lib_a.max_level()
                all_runs.append(rec)

        print(f"  Finished seed {sd} (L_max={lib_hs.max_level()}, |L|={len(lib_hs.primitives)}) in {time.perf_counter() - ts:.1f}s")

    # Aggregate summary & LEADERBOARD.tsv
    summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    tsv_rows: List[List[str]] = [[
        "task", "arm", "n_seeds",
        "test_rmse_mean", "test_rmse_sd", "test_r2_mean", "test_cat_pct",
        "code_bits_mean", "n_terms_mean", "max_level_used", "n_alts_mean",
        "gpu_evals_mean", "hs_zeroed_pct", "wall_s_mean",
    ]]

    for tname in UNSEEN_TRANSFER_TASKS:
        summary[tname] = {}
        print(f"\n=== {tname} ===")
        print(
            f"{'Arm':<27} | {'Test_RMSE':>11} | {'Test_R2':>7} | {'Cat%':>6} | "
            f"{'Bits':>5} | {'#Trm':>4} | {'MaxL':>4} | {'HS_Z%':>5} | {'Evals':>5}"
        )
        print("-" * 102)
        for arm in arms:
            sub = [r for r in all_runs if r["task"] == tname and r["arm"] == arm]
            def _ms(vals):
                arr = np.asarray(vals, dtype=np.float64)
                return float(np.mean(arr)), float(np.std(arr))

            rm, rs = _ms([r["test_rmse"] for r in sub])
            r2m, _ = _ms([r["test_r2"] for r in sub])
            cm, _ = _ms([r["test_cat_pct"] for r in sub])
            bm, _ = _ms([r["program_code_bits"] for r in sub])
            tm, _ = _ms([r["n_terms"] for r in sub])
            lm, _ = _ms([r["max_primitive_level_used"] for r in sub])
            am, _ = _ms([r["n_alternatives"] for r in sub])
            em, _ = _ms([r["n_gpu_candidates_evaluated"] for r in sub])
            hm, _ = _ms([100.0 * r["hypersphere_zeroed_frac"] for r in sub])
            wm, _ = _ms([r["wall_seconds"] for r in sub])

            agg = {
                "n_seeds": len(sub),
                "test_rmse_mean": round(rm, 4), "test_rmse_sd": round(rs, 4),
                "test_r2_mean": round(r2m, 4), "test_cat_pct": round(cm, 2),
                "code_bits_mean": round(bm, 2), "n_terms_mean": round(tm, 2),
                "max_level_used": round(lm, 2), "n_alts_mean": round(am, 2),
                "gpu_evals_mean": round(em, 1), "hs_zeroed_pct": round(hm, 1),
                "wall_s_mean": round(wm, 4),
            }
            summary[tname][arm] = agg
            print(
                f"{arm:<27} | {rm:5.3f}±{rs:4.3f} | {r2m:7.3f} | {cm:5.1f}% | "
                f"{bm:5.1f} | {tm:4.1f} | {lm:4.1f} | {hm:4.1f}% | {em:5.0f}"
            )
            tsv_rows.append([
                tname, arm, str(len(sub)),
                f"{rm:.4f}", f"{rs:.4f}", f"{r2m:.4f}", f"{cm:.2f}",
                f"{bm:.2f}", f"{tm:.2f}", f"{lm:.2f}", f"{am:.2f}",
                f"{em:.1f}", f"{hm:.1f}", f"{wm:.4f}",
            ])

    out_dir = THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "device": str(dev),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "seeds": seeds,
            "arms": arms,
            "unseen_tasks": UNSEEN_TRANSFER_TASKS,
            "throughput_gpu_vs_cpu": throughput_info,
            "wall_seconds": round(time.perf_counter() - t0, 2),
        },
        "curriculum_audits": curriculum_audits,
        "summary": summary,
        "runs": all_runs,
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (out_dir / "LEADERBOARD.tsv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, delimiter="\t").writerows(tsv_rows)
    print(f"\nSaved results to {out_dir} in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
