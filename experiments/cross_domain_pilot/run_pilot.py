"""Main Runner for the Broad 5-Domain SAN Cross-Domain Pilot (Phase 2).

Runs all 5 domains (10 micro-benchmarks) sequentially with 3 seeds each, saving
immutable per-domain JSONs and a combined summary JSON in `results/cross_domain_pilot/`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.cross_domain_pilot.astronomy import build_astronomy_tasks
from experiments.cross_domain_pilot.chess_task import build_chess_tasks
from experiments.cross_domain_pilot.go_task import build_go_tasks
from experiments.cross_domain_pilot.harness import run_task_benchmark
from experiments.cross_domain_pilot.physics import build_physics_tasks
from experiments.cross_domain_pilot.quantum import build_quantum_tasks

BUILDERS = {
    "physics": build_physics_tasks,
    "quantum": build_quantum_tasks,
    "astronomy": build_astronomy_tasks,
    "chess": build_chess_tasks,
    "go": build_go_tasks,
}


def _brief_line(res: dict) -> str:
    s = res["summary"]
    tt = res["task_type"]
    tid = res["task_id"]
    if tt == "regression":
        h0 = s["H0_Additive_Ridge"]["id"]["rmse"]
        bb = s["f_BB_MLP"]["id"]["rmse"]
        san = s["SAN_Default_ASA"]["id"]["rmse"]
        san_ood = s["SAN_Default_ASA"]["ood"]["rmse"]
        bb_ood = s["f_BB_MLP"]["ood"]["rmse"]
        rbb0 = s["H0_Additive_Ridge"]["rbb"]["rbb_var_frac_remaining"]
        rbb1 = s["SAN_Default_ASA"]["rbb"]["rbb_var_frac_remaining"]
        n_rules = s["SAN_Default_ASA"]["n_active_rules"]
        null_fd = s["Null_Permuted_Control"]["total_false_discoveries"]
        extra = ""
        if "f_BB_CNN" in s:
            extra = f" | CNN={s['f_BB_CNN']['id']['rmse']:.3f}"
        return (
            f"[{tid}] ID RMSE: H0={h0:.3f} | SAN={san:.3f} ({n_rules:.1f}r) | MLP={bb:.3f}{extra} "
            f"|| OOD RMSE: SAN={san_ood:.3f} vs MLP={bb_ood:.3f} "
            f"|| r_BB: {rbb0:.3f}->{rbb1:.3f} | NullFD={null_fd} ({res['wall_seconds']:.1f}s)"
        )
    else:
        h0 = s["H0_Additive_Ridge"]["id"]["auroc"]
        bb = s["f_BB_MLP"]["id"]["auroc"]
        san = s["SAN_Default_ASA"]["id"]["auroc"]
        san_ood = s["SAN_Default_ASA"]["ood"]["auroc"]
        bb_ood = s["f_BB_MLP"]["ood"]["auroc"]
        n_rules = s["SAN_Default_ASA"]["n_active_rules"]
        null_fd = s["Null_Permuted_Control"]["total_false_discoveries"]
        extra = ""
        if "f_BB_CNN" in s:
            extra = f" | CNN={s['f_BB_CNN']['id']['auroc']:.3f}"
        return (
            f"[{tid}] ID AUROC: H0={h0:.3f} | SAN={san:.3f} ({n_rules:.1f}r) | MLP={bb:.3f}{extra} "
            f"|| OOD AUROC: SAN={san_ood:.3f} vs MLP={bb_ood:.3f} "
            f"|| NullFD={null_fd} ({res['wall_seconds']:.1f}s)"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=["physics", "quantum", "astronomy", "chess", "go"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    ap.add_argument("--max-rounds", type=int, default=16)
    args = ap.parse_args()

    out_dir = ROOT / "results" / "cross_domain_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    t_start = time.perf_counter()
    for dom in args.domains:
        print(f"\n=== Domain: {dom.upper()} ===", flush=True)
        t_d = time.perf_counter()
        tasks = BUILDERS[dom](seed=2026)
        dom_results = []
        for task in tasks:
            print(f"  Running {task.task_id} (N_tr={len(task.y_train)}, d={task.X_train.shape[1]}, type={task.task_type})...", flush=True)
            res = run_task_benchmark(task, seeds=args.seeds, san_max_rounds=args.max_rounds)
            print("   ", _brief_line(res), flush=True)
            dom_results.append(res)
            all_results.append(res)
        dom_path = out_dir / f"{dom}_results.json"
        with open(dom_path, "w", encoding="utf-8") as f:
            json.dump({"domain": dom, "wall_seconds": round(time.perf_counter() - t_d, 2), "tasks": dom_results}, f, indent=2)
        print(f"  Saved {dom_path}", flush=True)

    # Load all existing domain JSONs if running a subset, or write combined summary
    combined_path = out_dir / "pilot_all_domains_summary.json"
    summary_payload = {
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "seeds": args.seeds,
        "domains": args.domains,
        "tasks": [
            {k: v for k, v in r.items() if k != "per_seed"}
            for r in all_results
        ],
    }
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"\nALL DONE in {summary_payload['total_wall_seconds']:.1f}s -> {combined_path}", flush=True)


if __name__ == "__main__":
    main()
