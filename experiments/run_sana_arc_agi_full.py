"""
experiments/run_sana_arc_agi_full.py
====================================
Evaluates SANA v2's Zero-LLM, Zero-NN, Pure Recursive Two-Language MDL solver
(`san/recursive_universal/arc_mdl_solver.py`) on ALL 400 official public
ARC-AGI training tasks AND ALL 400 official public ARC-AGI evaluation tasks
(800 tasks total, strict untouched held-out test-grid verification, 16-core parallel!).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import pathlib
import sys
import time
from collections import Counter

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.recursive_universal.arc_mdl_solver import synthesize_sana_arc_program


def _eval_one(path_str: str):
    p = pathlib.Path(path_str)
    task = json.loads(p.read_text())
    train_pairs = [(np.array(x["input"], dtype=int), np.array(x["output"], dtype=int)) for x in task["train"]]
    test_pairs = [(np.array(x["input"], dtype=int), np.array(x["output"], dtype=int)) for x in task["test"]]
    prog = synthesize_sana_arc_program(train_pairs)
    if prog is None:
        return (p.name, False, False, None)
    pname, fn = prog
    ok = True
    for inp, out in test_pairs:
        try:
            pred = fn(inp)
            if pred is None or pred.shape != out.shape or not np.array_equal(pred, out):
                ok = False
                break
        except Exception:
            ok = False
            break
    return (p.name, True, ok, pname)


def eval_split(split_name: str, folder: pathlib.Path, n_workers: int = 16):
    t0 = time.time()
    files = sorted(folder.glob("*.json"))
    ctx = mp.get_context("fork")
    with ctx.Pool(n_workers) as pool:
        results = pool.map(_eval_one, [str(p) for p in files])
    admitted = 0
    solved = []
    failed_admitted = []
    for name, adm, ok, pname in results:
        if adm:
            admitted += 1
            if ok:
                solved.append({"task": name, "program": pname})
            else:
                failed_admitted.append({"task": name, "program": pname})
    dt = round(time.time() - t0, 2)
    prec = round(len(solved) / max(admitted, 1), 4)
    fam = Counter(x["program"].split("(")[0].split("[")[0] for x in solved)
    print(
        f"ARC-AGI {split_name:10s} ({len(files)} tasks, {dt:5.1f}s wall/{n_workers}c): "
        f"Admitted={admitted:3d} | Held-out EXACT solved={len(solved):3d}/{len(files)} ({100*len(solved)/len(files):.1f}%) "
        f"| Precision when admitted={100*prec:.1f}% ({len(solved)}/{admitted})"
    )
    print("  Top solved families:", fam.most_common(12))
    return {
        "n_tasks": len(files),
        "n_admitted": admitted,
        "n_heldout_solved": len(solved),
        "solve_rate_pct": round(100.0 * len(solved) / len(files), 2),
        "precision_when_admitted_pct": round(100.0 * prec, 2),
        "elapsed_sec": dt,
        "top_families": dict(fam.most_common(15)),
        "solved_sample": solved[:30],
        "failed_admitted_sample": failed_admitted[:15],
        "failed_admitted_count": len(failed_admitted),
    }


def main() -> None:
    base = pathlib.Path("/tmp/arc_agi_cache/ARC-AGI-master/data")
    only_train = "--train-only" in sys.argv
    res = {"training_400": eval_split("training", base / "training")}
    if not only_train:
        res["evaluation_400"] = eval_split("evaluation", base / "evaluation")
        out_path = ROOT / "results" / "sana_arc_agi_800_benchmark.json"
        out_path.write_text(json.dumps(res, indent=2))
        print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
