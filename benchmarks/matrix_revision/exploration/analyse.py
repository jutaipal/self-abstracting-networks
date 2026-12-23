"""Summarise paired independent seeds, never pool repeat conditions."""
import csv,sys
from pathlib import Path
import numpy as np
from pilot import tsv


def stats(folder):
    rows=list(csv.DictReader((folder/"raw.tsv").open(),delimiter="\t"))
    index={(r["case"],r["mode"],int(r["seed"])):r for r in rows}
    assert len(rows)==len(index)==1568
    cases=list(dict.fromkeys(r["case"] for r in rows))
    modes=list(dict.fromkeys(r["mode"] for r in rows))
    rng=np.random.default_rng(7331)
    sample=rng.integers(16,size=(10000,16))
    contrast=[]
    sample_size=[]
    equivalence=[]
    for case in cases:
        def series(mode,key):
            return np.array([float(index[case,mode,s][key]) for s in range(7101,7117)])
        metrics=["excess","r2","null_mse","parent_angle","seconds"]
        if case!="null120":metrics+=["hidden","net","half","angle"]
        for key in metrics:
            if key!="seconds":
                a,b=series("tangent",key),series("exact",key)
                equivalence.append(dict(case=case,metric=key,max_absolute=np.max(np.abs(a-b))))
        for mode in modes:
            if case not in ("rare","wide","perm","null120"):
                a,b,c=(series(mode,j) for j in ("net","hidden","excess"))
                ok=(a>=.75)&(b>=.75)&(c<=.002)
                sample_size.append(dict(case=case,mode=mode,success=ok.sum(),seeds=len(ok),
                                        positive=(a>0).sum(),worst_net=a.min(),median_net=np.median(a),
                                        worst_excess=c.max(),median_ms=np.median(series(mode,"seconds"))*1000))
            for target in ("tangent","split","anchor_low"):
                if target==mode:continue
                for key in metrics:
                    delta=series(target,key)-series(mode,key)
                    lo,hi=np.quantile(delta[sample].mean(axis=1),[.025,.975])
                    contrast.append(dict(case=case,mode=target,minus=mode,metric=key,mean=delta.mean(),
                                         lower=lo,upper=hi,se=delta.std(ddof=1)/4,positive=(delta>0).sum(),
                                         negative=(delta<0).sum()))
    for name,data in (("paired",contrast),("thresholds",sample_size),("agreement",equivalence)):
        (folder/(name+".tsv")).write_text(tsv(data))
    print(len(rows),"fits",len(contrast),"effect summaries")
if __name__=="__main__":
    stats(Path(sys.argv[1]))
