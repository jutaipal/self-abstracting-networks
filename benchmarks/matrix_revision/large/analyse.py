"""Audit and summarise the supplied 21 December Mac run without modifying it."""
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEYS = ["seed", "p", "n", "ratio", "perm"]
METHODS = ["raw_ridge", "learned_ridge", "same_evidence",
           "independent_evidence", "independent_strict"]


def main():
    with zipfile.ZipFile(HERE / "matrix_large.zip") as z:
        assert z.testzip() is None
        cfg = json.loads(z.read("config.json"))
        raw = pd.read_csv(z.open("raw.tsv"), sep="\t")
        assert (HERE / "run.py").read_bytes() == z.read("run.py")
    assert len(cfg["jobs"]) == 864
    assert len(raw) == 4320
    assert not raw.duplicated(KEYS + ["method"]).any()
    assert set(map(tuple, raw[KEYS].drop_duplicates().values)) == set(map(tuple, cfg["jobs"]))
    assert (raw.groupby(KEYS).method.apply(lambda x: sorted(x) == sorted(METHODS))).all()
    assert np.isfinite(raw.select_dtypes("number")).all().all()
    assert raw.recovered.between(0, 3).all() and (raw[["mse", "decoy", "seconds"]] >= 0).all().all()
    raw["relative_mse"] = raw.mse / (.3 * raw.ratio)**2
    fields = ["mse", "relative_mse", "net", "recovered", "decoy", "seconds"]
    group = raw.groupby(["p", "n", "ratio", "perm", "method"])[fields]
    means = group.mean().join(group.size().rename("seeds"))
    means.to_csv(HERE / "means.tsv", sep="\t")
    for perm in (0, 1):
        subset = raw[raw.perm == perm]
        a = subset.groupby(["p", "n", "method"])[fields].mean()
        a.to_csv(HERE / ("null_means.tsv" if perm else "signal_means.tsv"), sep="\t")
    # Compare on identical data within a job. When averaging the three ratios,
    # first average within each seed to avoid overstating precision.
    rng = np.random.default_rng(15491)
    draws = rng.integers(12, size=(10000, 12))
    results = []
    for (p, n, perm), sub in raw.groupby(["p", "n", "perm"]):
        for label, block in [("all", sub), *[(str(r), sub[sub.ratio == r]) for r in sorted(sub.ratio.unique())]]:
            w = block.pivot(index=["seed", "ratio"], columns="method", values=fields)
            for method in ["independent_evidence", "independent_strict"]:
                for comparator in METHODS:
                    if method == comparator:
                        continue
                    for field in fields:
                        d = (w[field][method] - w[field][comparator]).groupby("seed").mean().values
                        assert len(d) == 12
                        low, high = np.quantile(d[draws].mean(axis=1), [.025, .975])
                        results.append(dict(p=p, n=n, ratio=label, perm=perm, method=method,
                                            minus=comparator, metric=field, delta=d.mean(),
                                            lo=low, hi=high, positive=(d > 0).sum(),
                                            negative=(d < 0).sum()))
    pd.DataFrame(results).to_csv(HERE / "paired.tsv.gz", sep="\t", index=False,
                                 compression={"method": "gzip", "mtime": 0})
    log = (HERE / "matrix-large.log").read_text()
    assert "864/864" in log and "large_results/matrix_large.zip" in log
    print("SHA256", hashlib.sha256((HERE/"matrix_large.zip").read_bytes()).hexdigest())
    print("864 jobs, 4320 fits, all finite. 12 seeds in every case. Mac warnings:", log.count("RuntimeWarning:"))
    print("Head fit time (sum of recorded seconds, excludes shared exploration):", raw.seconds.sum())
    print(means.loc[2048, 512, 1000, 0].to_string())


if __name__ == "__main__":
    main()
