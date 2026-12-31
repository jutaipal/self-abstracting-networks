"""Score the archived out-of-sample predictions, without rerunning discovery."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np


def score(folder):
    scores, cuts = defaultdict(list), defaultdict(list)
    with open(Path(folder) / "estimates.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = (row["case"], row["method"], int(row["target"]))
            values = np.fromstring(row["individual_estimates"], sep=",")
            assert len(values) == 64
            scores[key].append(values)
            cuts[key].append(row["cuts"])
    with open(Path(folder) / "scores.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(("case", "method", "target", "median_incl_unknown0", "exact_pct",
                    "within25_pct", "unknown_pct", "seeds_with_multiple_positive_outputs",
                    "exact_pct_by_seed", "cuts_by_seed"))
        for (case, method, target), vals in scores.items():
            x = np.stack(vals)
            assert x.shape == (8, 64)
            exact = (x == target).mean(1)*100
            split = sum(len(np.unique(row[row > 0])) > 1 for row in x)
            w.writerow((case, method, target, f"{np.median(x):.4g}", f"{exact.mean():.2f}",
                        f"{100*np.mean(abs(x/target-1) <= .25):.2f}", f"{100*np.mean(x == 0):.2f}",
                        split if method != "chords" else "NA", ",".join(f"{a:.2f}" for a in exact),
                        "|".join(cuts[case, method, target])))
    for case in dict.fromkeys(k[0] for k in scores):
        for method in dict.fromkeys(k[1] for k in scores):
            data = [(k[2], np.stack(v)) for k, v in scores.items() if k[:2] == (case, method)]
            truth = np.array([t for t, x in data])[:, None, None]
            y = np.stack([x for t, x in data])
            pct = (y == truth).mean((1, 2))*100
            print(f"{case:7} {method:10} {pct.mean():5.1f} "
                  f"{100*np.mean(abs(y/truth-1)<=.25):5.1f} {100*np.mean(y==0):5.1f}",
                  " ".join(f"{a:5.1f}" for a in pct))


if __name__ == "__main__":
    print("case    method     exact  ±25%     ?  exact by latent dimension (%)")
    score(sys.argv[1])
