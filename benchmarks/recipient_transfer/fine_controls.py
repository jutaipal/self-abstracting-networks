"""Exploratory follow-up on the prespecified finer lattice, after ordinary scoring."""
from pathlib import Path
from statistics import mean
import sys

from san.hasa.residual_transfer import rounded
from .prepare import PANELS, models, read, store
from .study import candidate


def run(out):
    targets = read(out/"targets.json.gz")
    results = {}
    for panel in PANELS:
        bills = read(out/(panel+"_bills.json.gz"))
        obs = mean(b["fine"]["online"]["bytes"] for b in bills.values())
        fixed = []
        for k,m in models(out,panel).items():
            p = targets[str(k)]["fine"][-1]["precision"]
            fixed.append((k,m,p,rounded(m,p)))
        draws = {}
        stats = {}
        for label,start in (("units",1),("weights",100)):
            lengths = []
            fallback = []
            for seed in range(start,start+99):
                d = draws[seed] = {}
                for k,m,p,target in fixed:
                    payload,bill = candidate(m,p,target,shuffle=seed)
                    d[k] = dict(bytes=len(payload),sha=bill["sha"])
                lengths.append(mean(q["bytes"] for q in d.values()))
                fallback.append(mean(min(q["bytes"],bills[str(k)]["fine"]["local"]["bytes"])
                                     for k,q in d.items()))
            rank = (1+sum(q<=obs for q in lengths))/100
            stats[label] = dict(mean=mean(lengths),minimum=min(lengths),maximum=max(lengths),p=rank,
                                fallback=mean(fallback),fallback_min=min(fallback))
        results[panel] = dict(observed=obs,**stats)
        store(out/(panel+"_fine_controls.json.gz"),draws)
        print(panel,obs,stats,flush=True)
    store(out/"fine_controls.json",results)


if __name__=="__main__":
    run(Path(sys.argv[1]))
