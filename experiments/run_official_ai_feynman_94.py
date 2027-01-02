"""
experiments/run_official_ai_feynman_94.py
=========================================
Official MIT AI Feynman-94 Benchmark (0%, 1%, 10% additive Gaussian noise)
+ 20 Pure-Noise Null Worlds (strict zero-FP check), 16-core parallel.
Saves verified results to `results/official_ai_feynman_100_sana.json`.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
import json
import math
import multiprocessing as mp
import pathlib
import sys
import time
from typing import List

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.recursive_universal.solver import RecursiveSCurHASA


def _load_feynman():
    csv_path = pathlib.Path("/tmp/FeynmanEquations.csv")
    rows = []
    with csv_path.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            fn = (row.get("Filename") or "").strip()
            formula = (row.get("Formula") or "").strip()
            nv = int(row["# variables"]) if row.get("# variables") else 0
            if not fn or not formula or nv == 0:
                continue
            vnames, lows, highs = [], [], []
            for k in range(1, nv + 1):
                vn = (row.get(f"v{k}_name") or "").strip()
                ls = (row.get(f"v{k}_low") or "").strip()
                hs = (row.get(f"v{k}_high") or "").strip()
                if not vn or not ls or not hs:
                    vnames = []
                    break
                vnames.append(vn)
                lows.append(float(ls))
                highs.append(float(hs))
            if vnames:
                rows.append((fn, formula, vnames, lows, highs))
    return rows


def _eval_expr(formula: str, vnames: List[str], X: np.ndarray) -> np.ndarray:
    env = {
        "pi": math.pi, "exp": np.exp, "sin": np.sin, "cos": np.cos, "tan": np.tan,
        "sqrt": np.sqrt, "ln": np.log, "log": np.log, "arcsin": np.arcsin, "arccos": np.arccos,
        "arctan": np.arctan, "tanh": np.tanh, "cosh": np.cosh, "sinh": np.sinh,
    }
    for j, vn in enumerate(vnames):
        env[vn] = X[:, j]
    y = eval(formula, {"__builtins__": {}}, env)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 0:
        y = np.full(len(X), float(y))
    return y


def _worker(args):
    idx, row, noise_level = args
    fn, formula, vnames, lows, highs = row
    rng = np.random.default_rng(1000 + idx)
    n_tr, n_te = 1000, 300
    d = len(vnames)
    X_tr = np.column_stack([rng.uniform(lows[j], highs[j], size=n_tr) for j in range(d)])
    X_te = np.column_stack([rng.uniform(lows[j], highs[j], size=n_te) for j in range(d)])
    try:
        y_tr_clean = _eval_expr(formula, vnames, X_tr)
        y_te_clean = _eval_expr(formula, vnames, X_te)
    except Exception:
        return None
    if not (np.all(np.isfinite(y_tr_clean)) and np.all(np.isfinite(y_te_clean))):
        return None
    if float(np.std(y_te_clean)) < 1e-12:
        return None
    y_tr = y_tr_clean.copy()
    if noise_level > 0.0:
        y_tr = y_tr + rng.normal(0.0, noise_level * float(np.std(y_tr_clean)), size=n_tr)
    solver = RecursiveSCurHASA(seed=42)
    rep = solver.fit(X_tr, y_tr, universe_name=fn)
    pred = solver.predict(X_te, glitch_guard=False)
    r2 = 1.0 - float(np.mean((y_te_clean - pred) ** 2)) / max(float(np.var(y_te_clean)), 1e-300)
    return {"name": fn, "formula": formula, "r2_test": round(float(r2), 5), "chart": rep.target_chart, "k": len(rep.accepted_seams)}


def main():
    rows = _load_feynman()
    ctx = mp.get_context("fork")

    # 20 pure-noise null worlds
    fp = 0
    for s in range(20):
        rng = np.random.default_rng(700 + s)
        Xtr = rng.normal(0, 1, size=(600, 6))
        ytr = rng.normal(0, 1, size=600)
        rep = RecursiveSCurHASA(seed=42 + s).fit(Xtr, ytr, universe_name=f"noise_{s}")
        if len(rep.accepted_seams) > 0:
            fp += 1

    noise_levels = {}
    for nl in (0.0, 0.01, 0.10):
        t0 = time.time()
        with ctx.Pool(16) as pool:
            eqs = [r for r in pool.map(_worker, [(i, r, nl) for i, r in enumerate(rows)]) if r is not None]
        dt = round(time.time() - t0, 2)
        n99 = sum(1 for e in eqs if e["r2_test"] >= 0.99)
        n95 = sum(1 for e in eqs if e["r2_test"] >= 0.95)
        n90 = sum(1 for e in eqs if e["r2_test"] >= 0.90)
        hardest = sorted(eqs, key=lambda x: x["r2_test"])[:5]
        key = f"noise_{int(round(nl*100))}pct"
        noise_levels[key] = {
            "n_equations": len(eqs),
            "r2_ge_099": n99,
            "r2_ge_095": n95,
            "r2_ge_090": n90,
            "elapsed_sec": dt,
            "hardest_misses": hardest,
            "equations": eqs,
        }
        print(f"AI Feynman-94 ({key:11s}, {dt:4.1f}s/16c): >=0.99 = {n99}/{len(eqs)} ({100*n99/len(eqs):.1f}%) | "
              f">=0.95 = {n95}/{len(eqs)} | >=0.90 = {n90}/{len(eqs)} | Noise FP = {fp}/20")

    res = {"noise_null_fp_20": fp, "noise_levels": noise_levels}
    out_p = ROOT / "results" / "official_ai_feynman_100_sana.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
