"""Unified LangV5 Benchmark Runner (`run_lang_v5_benchmark.py`).

Executes all three walls from `self-abstracting-lang-v4/OPEN_WALLS.md`:
  - Wall 1: Contractivity-Certified Compiler-Synthesized AST `FIXPOINT(body_ast)`
  - Wall 2: Higher-Order Molecular Graph Language (APSP + Safe Ratios) across 3 Real
            MoleculeNet Datasets (ESOL 1,128 mols, FreeSolv 642 mols, Lipophilicity 4,200 mols)
  - Wall 3: Domain-Polymorphic Zero-Setup Lifelong Online Agent (3 x 60 heterogeneous tasks)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

_THIS_DIR = Path(__file__).resolve().parent
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from certified_fixpoint_v5 import run_wall1_certified_fixpoint_benchmark
from mol_lang_v5 import run_single_moleculenet_benchmark
from polymorphic_online_v5 import run_wall3_polymorphic_stream_benchmark


def main() -> None:
    t0 = time.perf_counter()
    device = resolve_device(prefer_cuda=True)

    print(f"=== WALL 1: Contractivity-Certified Compiler-Synthesized AST FIXPOINT ({device}) ===", flush=True)
    w1 = run_wall1_certified_fixpoint_benchmark(device, seeds=(42, 43, 44, 45, 46))
    for arm, s in w1["arm_summary"].items():
        print(f"  {arm:28s} | Solve={s['solve_rate_all']:.3f} | NullFD={s['null_fd_rate']:.3f} | NRMSE={s['mean_nrmse_non_null']:.3f} | PruneUnst={s['mean_distractor_prune_rate']:.2f} | ms={s['mean_wall_ms']:.1f}", flush=True)
    for tn, d in w1["task_summary"].items():
        print(f"    {tn:30s} | V4={d['LangV4_FixedTemplates']['solve_rate']:.2f} ({d['LangV4_FixedTemplates']['mean_nrmse']:.3f}) | V5={d['LangV5_CertifiedASTFixpoint']['solve_rate']:.2f} ({d['LangV5_CertifiedASTFixpoint']['mean_nrmse']:.3f})", flush=True)

    print("\n=== WALL 2: Higher-Order Molecular Graph Language Across 3 Real MoleculeNet Datasets ===", flush=True)
    w2: Dict[str, Any] = {}
    for ds in ("ESOL", "FreeSolv", "Lipophilicity"):
        res_ds = run_single_moleculenet_benchmark(ds, device, seeds=(42, 43, 44, 45, 46))
        w2[ds] = res_ds
        print(f"\n  [{ds}: {res_ds['n_molecules']} mols, {res_ds['n_unique_scaffolds']} Murcko scaffolds, NullFD={res_ds['shuffled_real_mol_null_fd_rate']:.3f}]", flush=True)
        for arm, s in res_ds["summary"].items():
            print(f"    {arm:30s} | MAE={s['mae_mean']:.4f} | RMSE={s['rmse_mean']:.4f} | R2={s['r2_mean']:.4f} | Rho={s['spearman_mean']:.4f} | Cat={s['catast_mean']:.4f} | ms={s['wall_ms_mean']:.1f}", flush=True)
        print("    Seed-42 Top V5 Crystal Terms:", res_ds["sample_seed42_crystal"]["exprs"][:5], flush=True)

    print("\n=== WALL 3: Domain-Polymorphic Zero-Setup Lifelong Online Stream (3 x 60 Heterogeneous Tasks) ===", flush=True)
    w3 = run_wall3_polymorphic_stream_benchmark(device)
    for mode, s in w3.items():
        print(f"  {mode:26s} | Solve={s['mean_solve_rate']:.3f} | Rounds={s['mean_round_curve']} | NullFD={s['mean_null_fd_rate']:.3f} | Work={s['mean_total_work']:.0f} | ByDom={s['solve_by_domain']}", flush=True)

    out_dir = _THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": str(device),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "wall1_certified_fixpoint": w1,
        "wall2_moleculenet_v5": w2,
        "wall3_polymorphic_online": w3,
    }
    with open(out_dir / "lang_v5_benchmark.json", "w") as f:
        json.dump(payload, f, indent=2)

    # Write LEADERBOARD.tsv
    lines = ["Section\tArm\tMetric1\tMetric2\tNullFD\tNotes"]
    for arm, s in w1["arm_summary"].items():
        lines.append(f"Wall1_CertifiedASTFixpoint\t{arm}\tSolve={s['solve_rate_all']:.4f}\tNRMSE={s['mean_nrmse_non_null']:.4f}\t{s['null_fd_rate']:.4f}\tUnstablePrune={s['mean_distractor_prune_rate']:.2f}")
    for ds, rds in w2.items():
        for arm, s in rds["summary"].items():
            lines.append(f"Wall2_MolNet_{ds}\t{arm}\tRMSE={s['rmse_mean']:.4f}\tR2={s['r2_mean']:.4f}\t{rds['shuffled_real_mol_null_fd_rate']:.4f}\tRho={s['spearman_mean']:.4f};Cat={s['catast_mean']:.4f};ms={s['wall_ms_mean']:.1f}")
    for mode, s in w3.items():
        lines.append(f"Wall3_PolymorphicOnline\t{mode}\tSolve={s['mean_solve_rate']:.4f}\tR5={s['mean_round_curve'][-1]:.4f}\t{s['mean_null_fd_rate']:.4f}\tWork={s['mean_total_work']:.0f};F_setup=0")
    with open(out_dir / "LEADERBOARD.tsv", "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nDone in {payload['total_wall_s']:.1f}s -> Saved results/lang_v5_benchmark.json & LEADERBOARD.tsv", flush=True)


if __name__ == "__main__":
    main()
