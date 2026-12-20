"""Seed means and paired contrasts for the saved experiments."""
import csv
import sys
import numpy as np


def summary(path):
    with open(path) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    primary = "spectral" if "spectral" in methods else "conditional_add"
    for case in dict.fromkeys(r["case"] for r in rows):
        group = [r for r in rows if r["case"] == case]
        keys = ("excess_mse", "weak_skill", "crossed", "added")
        scores = {}
        for r in group:
            k = (int(r["seed"]), r["method"])
            if k in scores:
                raise ValueError(f"Repeated record {k}")
            scores[k] = [float(r[i]) for i in keys]
        seeds = sorted({s for s, m in scores})
        print(case, len(seeds), "seeds", *keys)
        by_method = {}
        for m in methods:
            by_method[m] = np.array([scores[s,m] for s in seeds])
            print(f"{m:18}", *(f"{v:8.5f}" for v in by_method[m].mean(axis=0)))
        if len(seeds)>1:
            for m in ("free", "random", "spectral_free", "free_add", "wide", "simple"):
                if m not in methods:
                    continue
                d = (by_method[primary] - by_method[m])[:, :2]
                print(primary, "minus", m, "MSE and skill differences", d.mean(0),
                      "SE", d.std(0, ddof=1)/np.sqrt(len(d)),
                      "strict wins", (d * [-1,1] > 0).sum(0))


if __name__ == "__main__":
    for path in sys.argv[1:] or ("results.tsv","replication.tsv","confirmation.tsv"):
        summary(path)
