"""Paired comparisons, including losses of old selections and both ablations."""
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest


def counts(records, method):
    z = Counter(r[method] for r in records)
    false = sum(r[method] not in ("unresolved",r["truth"]) and r["truth"]!="both" for r in records)
    return dict(calls=z, incorrect_inclusion=false)


def main():
    output = {}
    for split,n in [("original",672),("fresh",672),("nulls",768)]:
        with open(split+".tsv") as f:
            records = list(csv.DictReader(f,delimiter="\t"))
        assert len(records)==n
        table = {}
        for kind,truth,amp in sorted(set((r["kind"],r["truth"],r["amp"]) for r in records)):
            group = [r for r in records if (r["kind"],r["truth"],r["amp"])==(kind,truth,amp)]
            assert len({r["seed"] for r in group})==len(group)
            category = {method:counts(group,method) for method in ("old","new","bits_only","blocks_only")}
            if truth!="common":
                win = sum(r["new"]==truth and r["old"]!=truth for r in group)
                lost = sum(r["old"]==truth and r["new"]!=truth for r in group)
                category.update(gained=win,lost=lost,
                    paired_two_sided=binomtest(win,win+lost).pvalue if win+lost else 1.)
            for method in ("old","new"):
                gains = np.array([float(r[method+"_gain"]) for r in group])
                category[method].update(mean_test_mse_gain=float(gains.mean()),
                                         harmed=int(sum(gains<0)),improved=int(sum(gains>0)))
            table["_".join([kind,truth,amp])] = category
        output[split] = table
    Path("summary.json").write_text(json.dumps(output,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
