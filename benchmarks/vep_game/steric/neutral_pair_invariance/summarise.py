"""Aggregate the comparison: mean +- sd over seeds, baseline vs each penalty weight."""
import csv
import sys
from collections import defaultdict

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/clutter-bench/compare_results.tsv"
rows = list(csv.DictReader(open(path), delimiter="\t"))
keys = ["seq_r", "snv_r", "snv_slope", "neut_rms", "flank_rms", "distant_rms", "null_causal_e"]
g = defaultdict(list)
for r in rows:
    g[(r["model"], float(r["lam"]))].append(r)

print("%-26s %5s %3s %s" % ("model", "lam", "n", " ".join("%14s" % k for k in keys)))
base = {}
for (m, lam), rs in sorted(g.items()):
    vals = {k: np.array([float(r[k]) for r in rs if r[k] not in ("", "None")]) for k in keys}
    if lam == 0.0:
        base[m] = {k: v.mean() for k, v in vals.items()}
    cells = []
    for k in keys:
        v = vals[k]
        cells.append("%7.4f±%.3f" % (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0))
    print("%-26s %5.1f %3d %s" % (m, lam, len(rs), " ".join("%14s" % c for c in cells)))

print("\nchange vs lam=0 (same model, same seeds)")
for (m, lam), rs in sorted(g.items()):
    if lam == 0.0 or m not in base:
        continue
    out = []
    for k in keys:
        v = np.array([float(r[k]) for r in rs if r[k] not in ("", "None")]).mean()
        b = base[m][k]
        out.append("%s %+.1f%%" % (k, 100.0 * (v - b) / abs(b) if b else float("nan")))
    print("  %-26s lam=%-4.1f %s" % (m, lam, "  ".join(out)))

# paired per-seed test on the clutter metrics
print("\npaired per-seed differences (lam vs 0), neut_rms and null_causal_e")
for m in sorted({k[0] for k in g}):
    b = {r["seed"]: r for r in g[(m, 0.0)]}
    for lam in sorted({k[1] for k in g if k[0] == m and k[1] > 0}):
        d_n, d_e = [], []
        for r in g[(m, lam)]:
            if r["seed"] in b:
                d_n.append(float(r["neut_rms"]) - float(b[r["seed"]]["neut_rms"]))
                d_e.append(float(r["null_causal_e"]) - float(b[r["seed"]]["null_causal_e"]))
        print("  %-26s lam=%-4.1f neut %s | null/causal %s"
              % (m, lam, " ".join("%+.4f" % x for x in d_n), " ".join("%+.4f" % x for x in d_e)))
