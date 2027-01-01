"""Simultaneous residuals. Distinct from forecasting future counts."""
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from lab_data import SOURCES


def calendar(t):
    days=t.astype(int)//86400
    a,count=np.unique(days,return_counts=True)
    keep=a[count==24]
    groups=[]
    for g in np.split(np.arange(len(keep)),np.where(np.diff(keep)!=1)[0]+1):
        if len(g):
            groups.extend(np.array_split(g,int(np.ceil(len(g)/8))))
    ids=np.where(np.isin(days,keep))[0].reshape(-1,24)
    assert (np.diff(t[ids],axis=1)==3600).all()
    return ids,groups


def correlation(x,y,groups,seed):
    """Shift by whole days independently in runs of up to eight complete days."""
    rng=np.random.default_rng(seed)
    denom=np.linalg.norm(x)*np.linalg.norm(y)
    assert denom>0
    obs=np.sum(x*y)
    trials=np.zeros(4095)
    for ix in groups:
        z=np.array([np.sum(x[ix]*np.roll(y[ix],j,axis=0)) for j in range(len(ix))])
        trials+=z[rng.integers(0,len(ix),size=len(trials))]
    p=(1+np.count_nonzero(abs(trials)>=abs(obs)-1.e-12*denom))/4096
    return dict(r=float(obs/denom),p=float(p),p15=float(min(1,15*p)))


def center(x):
    return x-x.mean(axis=1,keepdims=True)


def pairs(t,res):
    idx,groups=calendar(t)
    z=center(res[idx])
    dif=center(np.diff(z,axis=1))
    result={}
    for m,(i,j) in enumerate(itertools.combinations(range(z.shape[-1]),2)):
        result[SOURCES[i]+"_"+SOURCES[j]]={
            name:correlation(v[:,:,i],v[:,:,j],groups,56770+m)
            for name,v in [("within_day",z),("change",dif)]}
    return result


def controls(t):
    idx,groups=calendar(t)
    results=[]
    for seed in range(92600,92632):
        rng=np.random.default_rng(seed)
        # Match the measured day-by-hour matrices. Split the two series
        # before centering each complete day on its 24 hourly values.
        x,y=(center(v) for v in rng.normal(size=(2,len(idx),24)))
        null=correlation(x,y,groups,seed+100)
        positive=correlation(x,y+.25*x,groups,seed+100)
        results.append(dict(seed=seed,null=null,positive=positive))
    return results


def main():
    f=pd.read_csv("lab_predictions.tsv",sep="\t")
    t=f.origin.to_numpy()
    err=np.column_stack([f[k+"_y"]-f[k+"_aux"] for k in SOURCES])
    idx,groups=calendar(t)
    out=dict(n_days=len(idx),blocks=[len(ix) for ix in groups],pairs=pairs(t,err),controls=controls(t))
    for k,r in out["pairs"].items():
        print(k,*(f"{a['r']:.4f} ({a['p']:.4f})" for a in r.values()))
    for k in ["null","positive"]:
        print(k,sum(r[k]["p15"]<.05 for r in out["controls"]))
    print("complete days",len(idx))
    Path("lab_sync.json").write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
