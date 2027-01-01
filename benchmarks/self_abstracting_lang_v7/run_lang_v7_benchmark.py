"""Unified LangV7 GPU Benchmark Runner (`run_lang_v7_benchmark.py`).

Ordered Easy -> Medium -> Harder as requested:
  1. EASY   (Wall 3): Adaptive Arm Elimination + 3-Way Kraft Cascade + Macro-Library Promotion
                      in 3 x 60 Heterogeneous Polymorphic Online Streams (`F_setup = 0`).
  2. MEDIUM (Wall 1): Differentiable Projected-Adam 2-Register Nonlinear AST `FIXPOINT` with
                      Live GPU Block-JVP Spectral-Radius Barrier on Off-Grid PDEs.
  3. HARDER (Wall 2): Real-World Binary Scientific Classification (MoleculeNet BACE & BBBP,
                      Bernoulli/Logistic Kraft-MDL, 5 Murcko Splits, 0.0% Shuffled Null FD) +
                      Sparse Edge-Index GPU Kernel at Macromolecular V=256 Contact Scale.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

_THIS_DIR = Path(__file__).resolve().parent
_V6_DIR = _THIS_DIR.parent / "self_abstracting_lang_v6"
_V5_DIR = _THIS_DIR.parent / "self_abstracting_lang_v5"
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from polymorphic_online_v7 import run_easy_polymorphic_v7_benchmark
from diff_fixpoint_v7 import run_medium_diff_fixpoint_v7_benchmark
from mol_cls_sparse_v7 import run_hard_binary_moleculenet_benchmark, run_sparse_256node_scaling_benchmark


def main() -> None:
    t0 = time.perf_counter()
    device = resolve_device(prefer_cuda=True)

    print(f"=== [1/3 EASY] Adaptive Pruning + 3-Way Kraft Cascade Polymorphic Online ({device}) ===", flush=True)
    easy_w3 = run_easy_polymorphic_v7_benchmark(device)
    for mode, s in easy_w3.items():
        print(f"  {mode:26s} | Solve={s['mean_solve_rate']:.3f} | Rounds={s['mean_round_curve']} | NullFD={s['mean_null_fd_rate']:.3f} | Macros={s['mean_promoted_macros']:.0f} (hits={s['mean_macro_hits']:.0f}) | ByDom={s['solve_by_domain']}", flush=True)

    print("\n=== [2/3 MEDIUM] Differentiable Projected-Adam 2-Reg Nonlinear AST FIXPOINT (Off-Grid PDEs) ===", flush=True)
    med_w1 = run_medium_diff_fixpoint_v7_benchmark(device, seeds=(42, 43, 44, 45, 46))
    for arm, s in med_w1["arm_summary"].items():
        print(f"  {arm:30s} | Solve={s['solve_rate_all']:.3f} | NullFD={s['null_fd_rate']:.3f} | NRMSE={s['mean_nrmse_non_null']:.4f} | RefAcc={s['refinement_accept_rate']:.2f} | ms={s['mean_wall_ms']:.1f}", flush=True)
    for tn, td in med_w1["task_summary"].items():
        print(f"    {tn:28s} | V6_Disc={td['LangV6_Discrete_2RegAST']['solve_rate']:.2f} ({td['LangV6_Discrete_2RegAST']['mean_nrmse']:.4f}) | V7_Diff={td['LangV7_DiffProjected_2RegAST']['solve_rate']:.2f} ({td['LangV7_DiffProjected_2RegAST']['mean_nrmse']:.4f})", flush=True)

    print("\n=== [3/3 HARDER] Binary Scientific Classification (BACE & BBBP) + Sparse V=256 Scaling ===", flush=True)
    hard_cls: Dict[str, Any] = {}
    for ds in ("BACE", "BBBP"):
        rds = run_hard_binary_moleculenet_benchmark(ds, device, seeds=(42, 43, 44, 45, 46))
        hard_cls[ds] = rds
        print(f"\n  [{ds}: {rds['n_molecules']} mols (pos={rds['pos_rate']:.2f}), {rds['n_unique_scaffolds']} scaf., NullFD={rds['shuffled_real_mol_null_fd_rate']:.3f}, Modes={rds['mdl_mode_counts']}]", flush=True)
        for arm, s in rds["summary"].items():
            print(f"    {arm:30s} | AUROC={s['auroc_mean']:.4f}±{s['auroc_std']:.3f} | AUPRC={s['auprc_mean']:.4f} | Brier={s['brier_mean']:.4f} | ms={s['wall_ms_mean']:.1f}", flush=True)
        print("    Seed-42 Top V7 Binary Crystal Terms:", rds["sample_seed42_crystal"]["exprs"][:5], flush=True)

    hard_sparse = run_sparse_256node_scaling_benchmark(device, seeds=(42, 43, 44, 45, 46))
    print(f"\n  [Sparse Edge-Index GPU @ V=256]: EquivErr={hard_sparse['sparse_vs_dense_max_err']:.2e} | MemReduce={hard_sparse['memory_reduction_factor']}x | Solve={hard_sparse['signal_solve_rate_256n']:.3f} (NRMSE={hard_sparse['mean_signal_nrmse_256n']:.4f}) | NullFD={hard_sparse['null_fd_rate_256n']:.3f} | ms={hard_sparse['mean_wall_ms_256n']:.1f}", flush=True)

    out_dir = _THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": str(device),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "easy_polymorphic_v7": easy_w3,
        "medium_diff_fixpoint_v7": med_w1,
        "hard_binary_moleculenet_v7": hard_cls,
        "hard_sparse_256node_v7": hard_sparse,
    }
    with open(out_dir / "lang_v7_benchmark.json", "w") as f:
        json.dump(payload, f, indent=2)

    lines = ["Section\tArm\tMetric1\tMetric2\tNullFD\tNotes"]
    for mode, s in easy_w3.items():
        lines.append(f"Easy_PolymorphicV7\t{mode}\tSolve={s['mean_solve_rate']:.4f}\tWPDE={s['solve_by_domain']['node_weighted_pde']:.4f}\t{s['mean_null_fd_rate']:.4f}\tMacros={s['mean_promoted_macros']:.0f};Hits={s['mean_macro_hits']:.0f}")
    for arm, s in med_w1["arm_summary"].items():
        lines.append(f"Medium_DiffProjectedAST\t{arm}\tSolve={s['solve_rate_all']:.4f}\tNRMSE={s['mean_nrmse_non_null']:.4f}\t{s['null_fd_rate']:.4f}\tRefAcc={s['refinement_accept_rate']:.2f}")
    for ds, rds in hard_cls.items():
        for arm, s in rds["summary"].items():
            lines.append(f"Hard_BinaryCls_{ds}\t{arm}\tAUROC={s['auroc_mean']:.4f}\tAUPRC={s['auprc_mean']:.4f}\t{rds['shuffled_real_mol_null_fd_rate']:.4f}\tBrier={s['brier_mean']:.4f};Modes={rds['mdl_mode_counts']}")
    lines.append(f"Hard_Sparse256\tSparseEdgeIndexGPU\tSolve={hard_sparse['signal_solve_rate_256n']:.4f}\tNRMSE={hard_sparse['mean_signal_nrmse_256n']:.4f}\t{hard_sparse['null_fd_rate_256n']:.4f}\tMemReduce={hard_sparse['memory_reduction_factor']}x")
    with open(out_dir / "LEADERBOARD.tsv", "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nDone in {payload['total_wall_s']:.1f}s -> Saved results/lang_v7_benchmark.json & LEADERBOARD.tsv", flush=True)


if __name__ == "__main__":
    main()
