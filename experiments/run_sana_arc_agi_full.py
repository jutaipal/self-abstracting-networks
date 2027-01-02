"""
experiments/run_sana_arc_agi_full.py
====================================
Evaluates SANA's Zero-LLM, Zero-NN, Pure Two-Language MDL solver
(`san/recursive_universal/arc_mdl_solver.py`) on ALL 400 official public
ARC-AGI training tasks AND ALL 400 official public ARC-AGI evaluation tasks
(800 tasks total, strict untouched held-out test-grid verification!).
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.recursive_universal.arc_mdl_solver import synthesize_sana_arc_program


def eval_split(split_name: str, folder: pathlib.Path):
    t0 = time.time()
    files = sorted(folder.glob("*.json"))
    admitted = 0
    solved = []
    failed_admitted = []
    for p in files:
        task = json.loads(p.read_text())
        train_pairs = [(np.array(x["input"], dtype=int), np.array(x["output"], dtype=int)) for x in task["train"]]
        test_pairs = [(np.array(x["input"], dtype=int), np.array(x["output"], dtype=int)) for x in task["test"]]
        prog = synthesize_sana_arc_program(train_pairs)
        if prog is not None:
            admitted += 1
            pname, fn = prog
            ok = all(
                (pred := fn(inp)).shape == out.shape and np.array_equal(pred, out)
                for inp, out in test_pairs
            )
            if ok:
                solved.append({"task": p.name, "program": pname})
            else:
                failed_admitted.append({"task": p.name, "program": pname})
    dt = round(time.time() - t0, 2)
    prec = round(len(solved) / max(admitted, 1), 4)
    print(
        f"ARC-AGI {split_name:10s} ({len(files)} tasks, {dt:5.1f}s CPU): "
        f"Admitted={admitted:3d} | Held-out EXACT solved={len(solved):3d}/{len(files)} ({100*len(solved)/len(files):.1f}%) "
        f"| Precision when admitted={100*prec:.1f}% ({len(solved)}/{admitted})"
    )
    return {
        "n_tasks": len(files),
        "n_admitted": admitted,
        "n_heldout_solved": len(solved),
        "solve_rate_pct": round(100.0 * len(solved) / len(files), 2),
        "precision_when_admitted_pct": round(100.0 * prec, 2),
        "elapsed_sec": dt,
        "solved_sample": solved[:25],
        "failed_admitted_count": len(failed_admitted),
    }


def main() -> None:
    base = pathlib.Path("/tmp/arc_agi_cache/ARC-AGI-master/data")
    res = {
        "training_400": eval_split("training", base / "training"),
        "evaluation_400": eval_split("evaluation", base / "evaluation"),
    }
    out_path = ROOT / "results" / "sana_arc_agi_800_benchmark.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
