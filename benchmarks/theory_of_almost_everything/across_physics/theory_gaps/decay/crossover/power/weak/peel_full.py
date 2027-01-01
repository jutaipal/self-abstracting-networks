"""Exploratory extension after the locked evaluation. Do not change the primary rule."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from bench import (fresh, catalog, transfers, panels, PeelerComparison, evidence, label,
                   decide_from_prior, challenges)
from field_replay import record, encode
from san.hasa.innovation_response import _series
from tally import counts
from transfer import EDGES


def filtered(parts):
    # Use only training to estimate serial dependence for this ablation.
    s,d,x,y = parts[0]
    coeff = {}
    for a,b in EDGES:
        m = (s==a)&(d==b)
        r = _series([(x[m],y[m])])["rho"]
        if abs(r)>=.2:
            coeff[a,b] = r
    if not coeff:
        return parts
    out = []
    for s,d,x,y in parts:
        keep = np.ones(len(s),bool)
        u,v = x.copy(),y.copy()
        for (a,b),r in coeff.items():
            idx = np.flatnonzero((s==a)&(d==b))
            keep[idx[0]] = False
            u[idx[1:]] -= r*x[idx[:-1]]
            v[idx[1:]] -= r*y[idx[:-1]]
        out.append((s[keep],d[keep],u[keep],v[keep]))
    return out


def propose(peeler,parts,st):
    return {k:v["product"] for k,v in peeler.recover(parts,st).items()}


def main():
    reg,frames = catalog()
    results = []
    for i,keys in enumerate(transfers(reg,frames)):
        site = keys[0][0]
        p = panels([frames[k] for k in keys],"concurrent")
        peeler = PeelerComparison(p[0],evidence(p[:3]))
        with open(site+"_fresh.tsv") as f:
            for row,(key,data,_,_) in zip(csv.DictReader(f,delimiter="\t"),fresh(p,i),strict=True):
                assert key==(row["cohort"],int(row["seed"]),row["truth"],float(row["amp"]),row["kind"])
                dev = data[:3]
                st = evidence(dev)
                raw = propose(peeler,dev,st)
                if row["native"]!="skip":
                    assert row["native"]==label(raw)
                assert decide_from_prior(row["prior"],st,proposals=raw)==row["require_peel"]
                z = filtered(dev)
                alt = raw if z is dev else propose(peeler,z,st)
                results.append(dict(site=site,cohort=key[0],seed=key[1],truth=key[2],amp=key[3],
                    kind=key[4],prior=row["prior"],native=label(raw),filtered=label(alt),
                    require_peel=row["require_peel"],require_filtered=decide_from_prior(row["prior"],st,proposals=alt),
                    primary=row["primary"]))
        print(site,len(results),flush=True)
        if site=="ISCA":
            kind,seed,truth,data = next(v for v in challenges(p) if v[1:3]==(223018,"detector"))
            assert kind=="rotated"
            trace,_ = record(data)
            Path("remaining.json").write_text(json.dumps(trace,indent=1,default=encode,allow_nan=False)+"\n")
    all_rows = pd.DataFrame(results)
    all_rows.to_csv("peeler.tsv",sep="\t",index=False)
    scores = []
    for kind,x in [("combined",all_rows),*all_rows.groupby("kind")]:
        for amp,g in x.groupby("amp"):
            for method in ("prior","native","filtered","require_peel","require_filtered","primary"):
                scores.append(dict(kind=kind,amp=amp,method=method,**counts(g,method)))
    pd.DataFrame(scores).to_csv("peel_scores.tsv",sep="\t",index=False)


if __name__=="__main__":
    main()
