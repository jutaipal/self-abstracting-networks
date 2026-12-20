"""Fresh-seed check of fixed-angle discovery after inspecting replication.tsv."""
import argparse
import csv
from pathlib import Path

import numpy as np

from discovery import discover
from pilot import problem
from revision import fit, unit

CASES = ("dominant_variant", "missing_aligned", "distinct", "wrong", "permuted")
METHODS = ("free", "wide", "fixed", "random", "spectral", "simple")


def run(seed, case, n=768):
    x, y, mu, a, _, alt, effect = problem(seed, case, n)
    train = (x[:n], y[:n], a)
    test = x[2*n:]
    rng = np.random.default_rng(seed+10000)
    for name in METHODS:
        if name in ("free", "fixed"):
            model = fit(*train, mode=name, steps=24)
        elif name == "wide":
            extra = rng.standard_normal(a.shape[0])
            model = fit(x[:n], y[:n], np.column_stack((a,extra)), mode="free", steps=24)
        else:
            model = discover(*train, (x[n:2*n], y[n:2*n]), mode="fixed",
                             random_seed=seed+10000 if name == "random" else None,
                             conditional=name != "simple")
        pred = model.predict(test)
        delta = model.predict(alt)-pred
        anchors = unit((x[:n]-model.mean) @ a)
        w = unit((x[:n]-model.mean) @ model.transform @ model.w)
        yield dict(seed=seed, case=case, method=name, n=n,
                   excess_mse=np.mean((pred-mu[2*n:])**2),
                   weak_skill=1-np.sum((delta-effect)**2)/np.sum(effect**2),
                   crossed=int(w[:, 1] @ anchors[:, 0] > w[:, 1] @ anchors[:, 1]),
                   added=int(model.added), proposal=model.proposal, selection_gain=model.gain)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=701)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--n", type=int, default=768, help="rows per split")
    parser.add_argument("--out", type=Path, default=Path("new_confirmation.tsv"))
    args = parser.parse_args()
    if args.n < 64 or args.seeds < 1:
        parser.error("Use at least 64 rows per split and one seed")
    with args.out.open("x", newline="") as f:
        writer = None
        for seed in range(args.first, args.first+args.seeds):
            for case in CASES:
                for row in run(seed, case, args.n):
                    if writer is None:
                        writer = csv.DictWriter(f, row.keys(), delimiter="\t", lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
            f.flush()
            print(seed, flush=True)
