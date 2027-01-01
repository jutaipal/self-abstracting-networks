"""Paired outcome counts, including false terms, original targets and prediction costs."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

from tally import counts
from run_panels import SITES, ROOT

ARMS = ("baseline","raw","fixed_strict","adaptive_strict","fixed","adaptive","fixed_union",
        "strict","combined","mean16","repeat_union")


def load(version):
    x = pd.concat([pd.read_csv(f"{site}_{version}.tsv",sep="\t",float_precision="round_trip")
                   for site in SITES],ignore_index=True)
    assert len(x)==(8224 if version=="older" else 3264)
    assert x.notna().all().all()
    assert not x.duplicated(["site","cohort","seed","truth","kind","amp"]).any()
    if version!="older":
        assert x.seed.nunique()==1344 and x.truth.eq("common").sum()==1344
        assert x.groupby("seed").site.nunique().max()==1
        assert x.groupby("seed").kind.nunique().max()==1
        assert x.groupby("seed").truth.apply(lambda v:v.eq("common").sum()).eq(1).all()
    return x.rename(columns={"baseline":"prior"})


def write(name,rows):
    pd.DataFrame(rows).to_csv(name+".tsv",sep="\t",index=False,float_format="%.12g")


def run():
    totals,details,risks,targets,power,noise_orders,uncertainty = [],[],[],[],[],[],[]
    used = set()
    for version in ("older","archive","fresh"):
        x = load(version)
        assert used.isdisjoint(x.seed)
        used.update(x.seed)
        methods = ["prior",*(k for k in ARMS[1:] if k in x)]
        for amp,g in x.groupby("amp"):
            for k in methods:
                totals.append(dict(panel=version,amp=amp,method=k,**counts(g,k)))
            if version=="older":
                continue
            for k,score in (("combined","new_gain"),("repeat_union","repeated_gain")):
                delta = g[score]-g.gain
                risks.append(dict(panel=version,amp=amp,method=k,n=len(g),changed=sum(g.prior!=g[k]),
                                  better=sum(delta>1e-12),worse=sum(delta< -1e-12),mean_delta=delta.mean(),
                                  worst=delta.min(),best=delta.max()))
            if amp>0:
                a = g.assign(delta=(g.combined==g.truth).astype(int)-(g.prior==g.truth).astype(int))
                clusters = a.groupby(["site","kind","seed"]).delta.sum()
                rng = np.random.default_rng(24129)
                boot = sum(rng.choice(v.to_numpy(),(10000,len(v))).sum(axis=1)
                           for _,v in clusters.groupby(level=[0,1]))/len(g)
                lo,hi = np.quantile(boot,[.025,.975])
                uncertainty.append(dict(panel=version,amp=amp,n=len(g),seeds=len(clusters),
                                        delta=a.delta.mean(),lower=lo,upper=hi))
        for (site,amp,kind,truth),g in x.groupby(["site","amp","kind","truth"]):
            details.append(dict(panel=version,site=site,amp=amp,kind=kind,truth=truth,
                prior_exact=counts(g,"prior")["exact"],**counts(g,"combined")))
        if version=="older":
            continue
        misses = x[(x.amp==.15)&(x.prior!=x.truth)].copy()
        if version=="archive":
            assert len(misses)==181 and misses.seed.nunique()==121
            misses.to_csv("targets.tsv",index=False,sep="\t")
        for k in methods:
            ok = misses[misses[k]==misses.truth]
            targets.append(dict(panel=version,method=k,n=len(misses),seeds=misses.seed.nunique(),
                                recovered=len(ok),draws_with_recovery=ok.seed.nunique()))
        for kind,g in x[x.truth.eq("common")].groupby("kind"):
            # (0,0) is shared by the two comparisons. Count it just once.
            assert all(o[0]==o[3] for o in g.orders)
            orders = "".join(o[0]+o[1]+o[4] for o in g.orders)
            noise_orders.append(dict(panel=version,kind=kind,histories=len(orders),
                                     **{"lag"+k:orders.count(k) for k in "0124"}))
    archive = load("archive")
    fresh = load("fresh")
    assert (archive.seed+200000).equals(fresh.seed)
    assert archive[["site","truth","amp","kind"]].equals(fresh[["site","truth","amp","kind"]])
    for j in range(1,16):
        assert used.isdisjoint(set(archive.seed+j*1000000)|set(fresh.seed+j*1000000))
    old = pd.read_csv(ROOT/"information.tsv",sep="\t")
    for v in old.itertuples():
        mu = v.standardized_shift
        for bits in (16,12):
            z = norm.isf(2.**(-bits-1))
            for repeats in (1,16):
                shift = np.sqrt(repeats)*mu
                prob = norm.sf(z-shift)+norm.sf(z+shift)
                power.append(dict(site=v.site,term=v.term,bits=bits,repeats=repeats,
                                  threshold=z,shift=shift,ideal_power=prob))
    for name,rows in (("scores",totals),("by_condition",details),("forecasts",risks),("misses",targets),
                      ("power",power),("orders",noise_orders),("uncertainty",uncertainty)):
        write(name,rows)


if __name__=="__main__":
    run()
