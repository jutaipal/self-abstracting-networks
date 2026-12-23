"""Paired, seed-level contrasts. Repeated scenarios are never pooled."""
import csv,sys
from pathlib import Path
import numpy as np


def report(folder):
    data=list(csv.DictReader((folder/"raw.tsv").open(),delimiter="\t"))
    rng=np.random.default_rng(9605)
    rows=[]
    for n in (256,1024):
        for case in ("shallow","mixed","deep","weak"):
            sub=[r for r in data if r["n"]==str(n) and r["case"]==case]
            seeds=sorted({r["seed"] for r in sub})
            lookup={(r["arm"],r["seed"]):r for r in sub}
            indices=rng.integers(len(seeds),size=(10000,len(seeds)))
            for other in ("ridge","raw_gate","dual","all","path_gate","orthogonal"):
                for key in ("mse","net","hidden","private_half","decoy"):
                    d=np.array([float(lookup["dual_joint",s][key])-float(lookup[other,s][key]) for s in seeds])
                    lo,hi=np.quantile(d[indices].mean(1),[.025,.975])
                    rows.append(dict(n=n,case=case,minus=other,metric=key,delta=d.mean(),
                                     lower=lo,upper=hi,positive=int(sum(d>0)),negative=int(sum(d<0))))
    with (folder/"paired.tsv").open("w") as f:
        writer=csv.DictWriter(f,list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
if __name__=="__main__":report(Path(sys.argv[1]))
