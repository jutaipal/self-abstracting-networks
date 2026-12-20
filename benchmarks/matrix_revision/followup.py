"""Disjoint-seed replication with no candidate bank supplied to discovery."""
import csv
from pathlib import Path

import numpy as np

from discovery import discover
from pilot import problem
from revision import fit, unit

CASES = ("distinct", "dominant_variant", "missing_aligned", "wrong", "permuted")
METHODS = ("free", "adaptive", "random", "spectral", "spectral_residual",
           "spectral_free", "spectral_fixed")


def run(seed, case, n=768):
    x, y, mu, a, _, alt, effect = problem(seed, case, n)
    train = (x[:n], y[:n], a)
    test = x[2*n:]
    for name in METHODS:
        if name in ("free", "adaptive"):
            model = fit(*train, mode=name)
        else:
            model = discover(*train, (x[n:2*n], y[n:2*n]),
                             mode={"spectral_free":"free", "spectral_fixed":"fixed"}.get(name,"adaptive"),
                             random_seed=seed+10000 if name == "random" else None,
                             conditional=name != "spectral_residual")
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
    with Path("replication.tsv").open("x", newline="") as f:
        writer = None
        for seed in range(601,611):
            for case in CASES:
                for row in run(seed, case):
                    if writer is None:
                        writer = csv.DictWriter(f, row.keys(), delimiter="\t", lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
            f.flush()
            print(seed, flush=True)
