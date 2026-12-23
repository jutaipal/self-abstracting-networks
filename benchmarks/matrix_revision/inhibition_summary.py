"""Means and paired differences. Do not combine dependent conditions."""
import csv
import sys
import numpy as np


def summary(path):
    with open(path) as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    columns = "mse weak_mse max_inward min_amp crossed faded reversed centre amplitude".split()
    print("Case and method",*columns)
    for case in dict.fromkeys(r["case"] for r in rows):
        group = [r for r in rows if r["case"]==case]
        print(case,"weak power",np.mean([float(r["power"]) for r in group]))
        values = {}
        seeds = sorted({int(r["seed"]) for r in group})
        for mode in dict.fromkeys(r["mode"] for r in group):
            g = sorted([r for r in group if r["mode"]==mode],key=lambda t: int(t["seed"]))
            if [int(r["seed"]) for r in g]!=seeds:
                raise ValueError("Unpaired seeds")
            v = np.array([[float(r[k]) for k in columns] for r in g])
            values[mode] = v
            print(f"{mode:12}",*(f"{n:.6f}" if j<2 else f"{n:.3f}" for j,n in enumerate(v.mean(0))))
        for mode in ("scalar","strength","similarity","joint"):
            d = (values["gated"]-values[mode])[:,:3]
            print("gated minus",mode,"mean",d.mean(0),"SE",d.std(0,ddof=1)/np.sqrt(len(d)),
                  "wins",(d<0).sum(0))


if __name__=="__main__":
    summary(sys.argv[1] if len(sys.argv)>1 else "inhibition_run.tsv")
