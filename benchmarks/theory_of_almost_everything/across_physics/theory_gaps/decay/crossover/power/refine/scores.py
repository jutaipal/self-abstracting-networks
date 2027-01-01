"""Compare complete paired records. Never pool alternate worlds as independent."""
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest


def load(folder):
    return pd.concat([pd.read_csv(Path(folder)/(s+".tsv"),sep="\t",keep_default_na=False).assign(site=s)
                      for s in ("FRME","GALL2","ISCA")],ignore_index=True)


def main():
    x = load(".")
    assert len(x)==5856 and not x.duplicated(["site","set","seed","truth","amp"]).any()
    targets = x[(x["set"]=="fresh")&(x.amp==.55)&(x.matched!=x.truth)]
    assert len(targets)==30 and targets.seed.nunique()==15 and set(targets.site)=={"ISCA"}
    targets.to_csv("misses.tsv",index=False,sep="\t")
    rows = []
    for (cohort,truth,amp,kind),g in x.groupby(["set","truth","amp","kind"]):
        r = dict(cohort=cohort,truth=truth,amp=amp,kind=kind,n=len(g))
        for name in ("matched","revised","time_only","strata_only","no_serial"):
            if truth=="common":
                r[name+"_fp"] = int((g[name]!="unresolved").sum())
            else:
                r[name+"_exact"] = int((g[name]==truth).sum())
                r[name+"_fp"] = int((~g[name].isin([truth,"unresolved"])).sum()) if truth!="both" else 0
        if truth!="common":
            ups = int(((g.revised==truth)&(g.matched!=truth)).sum())
            downs = int(((g.matched==truth)&(g.revised!=truth)).sum())
            r.update(gained=ups,lost=downs,paired_p=binomtest(ups,ups+downs).pvalue if ups+downs else 1.)
        r.update(new_fp=int(((g.revised!="unresolved")&(g.revised!=truth)&
                             (g.matched.isin(["unresolved",truth]))).sum()) if truth!="both" else 0,
                 partial=int(g.revised.isin(["source","detector"]).sum()) if truth=="both" else 0,
                 unresolved=int((g.revised=="unresolved").sum()),
                 matched_mean_gain=g.matched_gain.mean(),revised_mean_gain=g.gain.mean(),
                 harmed=int((g.gain<0).sum()),incrementally_worse=int((g.gain<g.matched_gain-1e-12).sum()))
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv("scores.tsv",index=False,sep="\t")
    print(df[["cohort","truth","amp","kind","n","matched_exact","revised_exact",
              "matched_fp","revised_fp","new_fp","gained","lost","harmed"]].to_string(index=False))


if __name__=="__main__":
    main()
