"""Read sealed per-panel scores. Statistical unit = full independent panel."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest
from vc_trial import MODE


def ci(x, seed=7113):
    x = np.asarray(x, dtype=float)
    ids = np.random.default_rng(seed).integers(0, len(x), (10000,len(x)))
    return np.r_[x.mean(), np.quantile(x[ids].mean(1), [.025,.975])]


def report(path):
    groups = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f,delimiter="\t"):
            key = (r["mode"],float(r["scale"]),int(r["n"]),r["arm"])
            groups[key].append(r)
    primary = (MODE,.35,600)
    out = path.with_suffix(".summary.tsv")
    def get(k, metric):
        return np.array([float(r[metric]) if r[metric] else np.nan for r in groups[k]])
    with out.open("w") as f:
        metrics = ["top2","shortlist","kept","both","exact","fp","fwer","signed","r2","clean_mse",
                   "hurt","catastrophic","severity","native_parent_r2"]
        writer=csv.writer(f,delimiter="\t",lineterminator="\n")
        writer.writerow(["mode","scale","n","arm","panels",*metrics,"fwer_lo","fwer_hi"])
        for k, rows in groups.items():
            assert len(rows)==len({r["seed"] for r in rows})
            interval = binomtest(int(get(k,"fwer").sum()),len(rows)).proportion_ci()
            summary = [np.nanmean(get(k,m)) if np.isfinite(get(k,m)).any() else np.nan for m in metrics]
            writer.writerow([*k,len(rows),*[f"{x:.8g}" for x in summary], *interval])
    with path.with_suffix(".paired.tsv").open("w") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(["arm","minus","metric","mean","low","high"])
        for arm in ["parent_support","confirm_signed","train_fisher","confirm_fisher","uniform","eager2"]:
            a,b = (*primary,"ranked"), (*primary,arm)
            assert [r["seed"] for r in groups[a]] == [r["seed"] for r in groups[b]]
            for m in ["exact","r2","signed","clean_mse","catastrophic"]:
                other = "native_parent_r2" if arm=="parent_support" and m=="r2" else m
                w.writerow(["ranked",arm,other,*ci(get(a,m)-get(b,other))])

if __name__ == "__main__":
    report(Path("results/confirm.tsv"))
