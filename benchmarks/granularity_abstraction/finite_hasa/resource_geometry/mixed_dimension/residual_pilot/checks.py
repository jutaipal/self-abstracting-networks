"""Small independent checks. From this directory run with the upstream checkout and 'pooled'."""
import csv
import sys
from pathlib import Path
import numpy as np
import pilot_layers as p
import reuse

if not p.POOLED:
    raise ValueError("Expected pooled as the second argument")
up = p.upstream(sys.argv[1])


def saved(folder, seed, case, method, target):
    with (Path(folder)/"estimates.tsv").open() as f:
        return next(r for r in csv.DictReader(f, delimiter="\t")
                    if (int(r["seed"]), r["case"], r["method"], int(r["target"]))
                    == (seed, case, method, target))


for seed, case in [(82001, "nested"), (82001, "matched"), (82001, "rare")]:
    tr, va, te, truth = p.data(seed, case)
    orig, _ = p.predict(tr, va, te, seed, up)
    other, _ = p.predict(tr, va, -te[::-1], seed, up)
    for name, (cuts, out) in orig.items():
        assert other[name][0] == cuts
        for d in np.unique(truth):
            row = saved("pooled", seed, case, name, d)
            assert row["cuts"] == ",".join(map(str, cuts))
            assert row["individual_estimates"] == ",".join(f"{v:.8g}" for v in out[truth == d])
        if name != "chords":  # train-neighbour chords do not have sign symmetry
            np.testing.assert_array_equal(other[name][1][::-1], out)
    print(seed, case, "archived estimates reproduced, proposals stable under test replacement")

for case in ("nested", "cross"):
    tr, va, te, truth = p.data(83001, case)
    u = p.basis(tr)
    proposals, _ = p.predict(tr, va, tr[:4], 83001, up)
    for base in reuse.BASES:
        cuts = proposals[base][0]
        a = reuse.membership(te, u, cuts)
        rules = reuse.revise(va, u, cuts)
        mapping = {r[0]:r[2] for r in rules}
        mapping[0] = 0
        observed = np.array([mapping[i] for i in a])
        for d in np.unique(truth):
            row = saved("reuse", 83001, case, base+"/reuse", d)
            assert row["individual_estimates"] == ",".join(map(str, observed[truth == d]))
    print(83001, case, "archived reuse estimates reproduced")

# Is the peak restriction itself needed to obtain the proposed gaps?
with open("pooled/profiles.tsv") as f:
    gaps = {}
    for r in csv.DictReader(f, delimiter="\t"):
        k = int(r["seed"]), r["case"]
        gaps.setdefault(k, [])
        if float(r["training_gap"]) >= np.log(1.5) and r["fraction"] != "NA":
            gaps[k].append(int(r["rank"]))
with open("pooled/estimates.tsv") as f:
    peaks = {(int(r["seed"]), r["case"]):r["cuts"] for r in csv.DictReader(f, delimiter="\t")
             if r["method"] == "peaks"}
assert len(peaks) == len(gaps) == 72
print("Same 1.5-fold gaps with/without peak restriction",
      sum(",".join(map(str, v)) == peaks[k] for k, v in gaps.items()), "of", len(peaks))

with open("reuse/estimates.tsv") as f:
    arms = {(r["seed"], r["case"], r["method"], r["target"]): r["individual_estimates"]
            for r in csv.DictReader(f, delimiter="\t")}
pairs = [(values, arms[s, c, "both+mix/reuse", d]) for (s, c, m, d), values in arms.items()
         if m == "peaks+mix/reuse"]
print("Same estimate vectors without Layer Cake in reuse", sum(a == b for a, b in pairs),
      "of", len(pairs))
