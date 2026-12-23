"""Report each condition and paired seed differences separately."""
import csv
import numpy as np


def summary():
    with open("inhibition_depth.tsv") as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    cols = ["mse","weak_mse","centre","amplitude","crossed","faded"]
    for depth in ("8","64"):
        for case in dict.fromkeys(r["case"] for r in rows):
            group = [r for r in rows if r["case"]==case and r["depth"]==depth]
            seeds = sorted(set(r["seed"] for r in group))
            print(depth,case,*cols)
            values = {}
            for m in dict.fromkeys(r["mode"] for r in group):
                sub = sorted((r for r in group if r["mode"]==m),key=lambda r:r["seed"])
                if [r["seed"] for r in sub]!=seeds:
                    raise ValueError("Unpaired records")
                v = np.array([[float(r[k]) for k in cols] for r in sub])
                values[m] = v
                print(f"{m:14}",*(f"{z:.6f}" for z in v.mean(0)))
            for m in ["scalar","gated","scalar_memory"]:
                d = (values["gated_memory"]-values[m])[:,:2]
                print("delta from",m,d.mean(0),"SE",d.std(0,ddof=1)/np.sqrt(len(seeds)),
                      "wins",(d<0).sum(0))


if __name__=="__main__":
    summary()
