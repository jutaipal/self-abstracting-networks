"""Unified LangV6 GPU Benchmark Runner (`run_lang_v6_benchmark.py`).

Executes all three walls from `self-abstracting-lang-v5/OPEN_WALLS.md`:
  - Wall 1: 12-Ch Local Electronic/Ionization Molecular Language + 3-Way Total-MDL Selector
            across Lipophilicity (4,198 drugs), ESOL (1,128 mols), and FreeSolv (642 mols)
  - Wall 2: Block-Jacobian Certified 2-Register Nonlinear AST `FIXPOINT(body_u, body_v)` Synthesis
            (Gray-Scott cubic uv^2, FitzHugh-Nagumo excitable-inhibitory, Weighted coupled PDE)
  - Wall 3: Low-Rank 4-Dim + Kraft-Penalized Anytime Escalation in 3 x 60 Polymorphic Online Streams
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

_THIS_DIR = Path(__file__).resolve().parent
_V5_DIR = _THIS_DIR.parent / "self_abstracting_lang_v5"
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_executor import resolve_device
from mol_lang_v6 import run_moleculenet_v6_benchmark
from multi_reg_fixpoint_v6 import run_wall2_multireg_fixpoint_benchmark
from polymorphic_online_v6 import run_wall3_polymorphic_v6_benchmark


def main() -> None:
    t0 = time.perf_counter()
    device = resolve_device(prefer_cuda=True)

    print(f"=== WALL 2 (GPU): Block-Jacobian Certified 2-Register Nonlinear AST FIXPOINT ({device}) ===", flush=True)
    w2 = run_wall2_multireg_fixpoint_benchmark(device, seeds=(42, 43, 44, 45, 46))
    for arm, s in w2["arm_summary"].items():
        print(f"  {arm:28s} | Solve={s['solve_rate_all']:.3f} | NullFD={s['null_fd_rate']:.3f} | NRMSE={s['mean_nrmse_non_null']:.3f} | PruneUnst={s['mean_distractor_prune_rate']:.2f} | ms={s['mean_wall_ms']:.1f}", flush=True)
    for tn, d in w2["task_summary"].items():
        print(f"    {tn:28s} | V5_1Reg={d['LangV5_1Reg_CertifiedAST']['solve_rate']:.2f} ({d['LangV5_1Reg_CertifiedAST']['mean_nrmse']:.3f}) | V6_2Reg={d['LangV6_2Reg_SynthesizedAST']['solve_rate']:.2f} ({d['LangV6_2Reg_SynthesizedAST']['mean_nrmse']:.3f})", flush=True)

    print("\n=== WALL 1 (GPU): 12-Ch Electronic/Ionization Molecular IR + 3-Way Total-MDL (5,968 Real Mols) ===", flush=True)
    w1: Dict[str, Any] = {}
    for ds in ("Lipophilicity", "ESOL", "FreeSolv"):
        res_ds = run_moleculenet_v6_benchmark(ds, device, seeds=(42, 43, 44, 45, 46))
        w1[ds] = res_ds
        print(f"\n  [{ds}: {res_ds['n_molecules']} mols, {res_ds['n_unique_scaffolds']} scaf., NullFD={res_ds['shuffled_real_mol_null_fd_rate']:.3f}, Modes={res_ds['mdl_mode_counts']}]", flush=True)
        for arm, s in res_ds["summary"].items():
            print(f"    {arm:28s} | MAE={s['mae_mean']:.4f} | RMSE={s['rmse_mean']:.4f} | R2={s['r2_mean']:.4f} | Rho={s['spearman_mean']:.4f} | Cat={s['catast_mean']:.4f} | ms={s['wall_ms_mean']:.1f}", flush=True)
        print("    Seed-42 Top V6 Crystal Terms:", res_ds["sample_seed42_crystal"]["exprs"][:5], flush=True)

    print("\n=== WALL 3 (GPU): Low-Rank 4-Dim + Anytime Escalation Polymorphic Online Stream (3 x 60 Tasks) ===", flush=True)
    w3 = run_wall3_polymorphic_v6_benchmark(device)
    for mode, s in w3.items():
        print(f"  {mode:26s} | Solve={s['mean_solve_rate']:.3f} | Rounds={s['mean_round_curve']} | NullFD={s['mean_null_fd_rate']:.3f} | Esc={s['mean_wpde_escalation_rate']:.2f} | ByDom={s['solve_by_domain']}", flush=True)

    out_dir = _THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": str(device),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "wall1_moleculenet_v6": w1,
        "wall2_multireg_fixpoint": w2,
        "wall3_polymorphic_v6": w3,
    }
    with open(out_dir / "lang_v6_benchmark.json", "w") as f:
        json.dump(payload, f, indent=2)

    lines = ["Section\tArm\tMetric1\tMetric2\tNullFD\tNotes"]
    for ds, rds in w1.items():
        for arm, s in rds["summary"].items():
            lines.append(f"Wall1_MolNetV6_{ds}\t{arm}\tRMSE={s['rmse_mean']:.4f}\tR2={s['r2_mean']:.4f}\t{rds['shuffled_real_mol_null_fd_rate']:.4f}\tRho={s['spearman_mean']:.4f};Cat={s['catast_mean']:.4f};Modes={rds['mdl_mode_counts']}")
    for arm, s in w2["arm_summary"].items():
        lines.append(f"Wall2_2RegASTFixpoint\t{arm}\tSolve={s['solve_rate_all']:.4f}\tNRMSE={s['mean_nrmse_non_null']:.4f}\t{s['null_fd_rate']:.4f}\tPruneUnst={s['mean_distractor_prune_rate']:.2f}")
    for mode, s in w3.items():
        lines.append(f"Wall3_PolymorphicV6\t{mode}\tSolve={s['mean_solve_rate']:.4f}\tWPDE={s['solve_by_domain']['node_weighted_pde']:.4f}\t{s['mean_null_fd_rate']:.4f}\tR5={s['mean_round_curve'][-1]:.4f};Esc={s['mean_wpde_escalation_rate']:.2f}")
    with open(out_dir / "LEADERBOARD.tsv", "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nDone in {payload['total_wall_s']:.1f}s -> Saved results/lang_v6_benchmark.json & LEADERBOARD.tsv", flush=True)


if __name__ == "__main__":
    main()
