"""Summarise paired cases. Each mean is over seeds."""
import csv
import sys
import numpy as np


def table(path):
    with open(path) as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    if not rows:
        raise ValueError("Empty results")
    cols = [k for k in rows[0] if k not in ("seed","case","rule")]
    print(path, *cols)
    for case in dict.fromkeys(r["case"] for r in rows):
        group = [r for r in rows if r["case"]==case]
        seeds = sorted({int(r["seed"]) for r in group})
        print(case,len(seeds))
        for rule in dict.fromkeys(r["rule"] for r in group):
            sub = [r for r in group if r["rule"]==rule]
            if sorted(int(r["seed"]) for r in sub)!=seeds:
                raise ValueError("Unpaired records")
            print(f"{rule:15}",*(f"{np.mean([float(r[k]) for r in sub]):.5f}" for k in cols))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        table(path)
