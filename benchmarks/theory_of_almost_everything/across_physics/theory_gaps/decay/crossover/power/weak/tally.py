"""Summarize paired outcomes. Count loss at the trial and component level."""
import pandas as pd
import numpy as np
from bench import BITS, OLD

METHODS = ["prior","primary","guard_only","add_only","require_peel","native"]


def read(version):
    x = pd.concat([pd.read_csv(site+"_"+version+".tsv",sep="\t",float_precision="round_trip")
                   for site in ("FRME","GALL2","ISCA")],ignore_index=True)
    assert x.notna().all().all()
    assert not x.duplicated(["site","cohort","seed","truth","amp","kind"]).any()
    assert set(x.prior)<=set(BITS) and set(x.primary)<=set(BITS)
    assert (x.amp.eq(0)==x.truth.eq("common")).all()
    if version=="fresh":
        assert len(x)==3264 and x.balanced.sum()==612
        assert x.seed.nunique()==1344
        assert x.loc[x.balanced.eq(1)|(x.add_only!=x.prior),"native"].ne("skip").all()
        assert x.require_peel.ne("skip").all()
        assert x.loc[x.native.eq("skip"),"primary"].equals(x.loc[x.native.eq("skip"),"require_peel"])
        assert x.groupby("seed").site.nunique().max()==1
        assert x.groupby("seed").apply(lambda g: g.truth.eq("common").sum(),include_groups=False).eq(1).all()
    else:
        assert len(x)==8224 and x.truth.eq("common").sum()==4992
        misses = pd.read_csv(OLD/"misses.tsv",sep="\t").rename(columns={"set":"cohort"})
        check = x.merge(misses,on=["site","cohort","seed","truth","amp","kind"],validate="one_to_one")
        assert len(check)==30 and check.prior.eq(check.truth).all()
        print("Targeted strong ISCA retained",sum(check.primary==check.truth),"/",len(check))
        old = pd.read_csv(OLD/"final.tsv",sep="\t")
        for amp,g in x.groupby("amp"):
            prev = old[old.amp==amp]
            assert len(g)==sum(prev.n)
            assert sum(g.prior==g.truth.replace("common","unresolved"))==sum(prev.augmented_exact)
    return x


def counts(g,method):
    truth = g.truth.map(dict(BITS,common=0)).to_numpy()
    base = g.prior.map(BITS).to_numpy()
    assert set(g[method])<=set(BITS)
    call = g[method].map(BITS).to_numpy()
    wrong = (call&~truth)!=0
    result = dict(n=len(g),exact=sum(call==truth),
                  partial=sum((call!=0)&(call!=truth)&~wrong),wrong=sum(wrong),
                  unresolved=sum((call==0)&(truth!=0)),new_exact=sum((call==truth)&(base!=truth)),
                  lost_exact=sum((call!=truth)&(base==truth)),lost_true_term=sum((base&truth&~call)!=0),
                  new_false_term=sum((call&~truth&~base)!=0))
    assert result["n"]==sum(result[k] for k in ("exact","partial","wrong","unresolved"))
    return result


def tables(version,x):
    methods = METHODS[:4] if version=="history" else METHODS[:5]
    out,risks = [],[]
    for group,sub,arms in [("all",x,methods),("balanced",x[x.balanced==1],METHODS)]:
        for amp,g in sub.groupby("amp"):
            for method in arms:
                out.append(dict(version=version,group=group,amp=amp,method=method,**counts(g,method)))
            if group!="all":
                continue
            delta = g.gain-g.prior_gain
            changed = g.primary!=g.prior
            risks.append(dict(version=version,amp=amp,n=len(g),changed=sum(changed),
                              improved=sum(delta>1e-12),worse=sum(delta< -1e-12),
                              mean_delta=delta.mean(),min_delta=delta.min(),max_delta=delta.max()))
    return out,risks


def write(rows,name):
    pd.DataFrame(rows).to_csv(name+".tsv",sep="\t",index=False,float_format="%.12g")


def main():
    old,new = read("history"),read("fresh")
    assert set(old.seed).isdisjoint(new.seed)
    totals,risks,detail,by_site = [],[],[],[]
    for version,x in (("history",old),("fresh",new)):
        agg,forecast = tables(version,x)
        totals.extend(agg)
        risks.extend(forecast)
        for (site,amp),g in x.groupby(["site","amp"]):
            by_site.append(dict(version=version,site=site,amp=amp,prior_exact=counts(g,"prior")["exact"],
                                **counts(g,"primary")))
        for (site,cohort,amp,kind,truth),g in x.groupby(["site","cohort","amp","kind","truth"]):
            detail.append(dict(version=version,site=site,cohort=cohort,amp=amp,kind=kind,truth=truth,
                               prior_exact=counts(g,"prior")["exact"],**counts(g,"primary")))
    write(totals,"summary")
    write(detail,"conditions")
    write(by_site,"schedules")
    write(risks,"predictions")
    # Resample whole fresh draws within site and generator. The single and
    # joint alternatives on one Gaussian draw never separate in the bootstrap.
    intervals = []
    for amp in (.15,.55):
        for noise in ("gaussian","ar85","ar97","combined"):
            g = new[(new.amp==amp)&((new.kind==noise)|(noise=="combined"))].copy()
            g["delta"] = (g.primary==g.truth).astype(int)-(g.prior==g.truth).astype(int)
            clusters = g.groupby(["site","kind","seed"]).delta.sum()
            rng = np.random.default_rng(42707)
            draws = sum(rng.choice(a.to_numpy(),(10000,len(a))).sum(axis=1)
                        for _,a in clusters.groupby(level=[0,1]))/len(g)
            lo,hi = np.quantile(draws,[.025,.975])
            intervals.append(dict(amp=amp,kind=noise,n=len(g),seeds=len(clusters),
                    prior=sum(g.prior==g.truth),primary=sum(g.primary==g.truth),
                    gain=g.delta.mean(),lower=lo,upper=hi))
    write(intervals,"paired")


if __name__=="__main__":
    main()
