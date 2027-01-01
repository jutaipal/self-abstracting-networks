"""Exhaustive oracle. Paths are replayed later without exposing unseen scores."""
import json
import sys
from pathlib import Path
from time import perf_counter_ns as clock
import numpy as np
from check_entry import save
from sieve_wave import (read,features,diagnostics,columns,fit_sc,baselines,
                        SEEDS,INTERVALS,ENDPOINTS,FAMILIES,label)


def rice(y,pred,unit):
    # Signed residual -> even nonnegative, odd negative. The k header is 4 bits.
    q=np.rint(y/unit).astype(np.int64)-np.rint(pred/unit).astype(np.int64)
    u=np.where(q>=0,2*q,-2*q-1)
    assert np.array_equal(np.where(u%2==0,u//2,-(u//2)-1),q)
    return min((int(4+len(y)*(k+1)+(u>>k).sum()),k) for k in range(16))


def score(y,p,unit,sigma,high):
    d=p-y
    bits,k=rice(y,p,unit)
    tail=y>=high
    return dict(n=len(y),sse=float(d@d),bias=float(d.mean()),extreme=int(np.sum(abs(d)>sigma)),
                peak=float(np.max(abs(d))),tail_n=int(tail.sum()),tail_sse=float(d[tail]@d[tail]),
                rice=bits,k=k)


def run(path,out):
    out.mkdir(exist_ok=True,parents=True)
    data,day,split,dates,ref=read(path,out)
    bank=split=="fit"
    parts,meta,_=features(data,bank)
    diagnostics(data,bank,parts,meta)
    timers=[]
    for rep in range(5):
        again,a,t=features(data,bank)
        assert a==meta
        for p,q in zip(parts,again): np.testing.assert_array_equal(p,q)
        timers.extend(dict(task="features",seed=rep,mask=k,ns=v) for k,v in t.items())
    meta.update(columns=[x.shape[1] for x in parts])
    (out/"geometry.json").write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    models={}
    for target,(gas,(nom,unit)) in enumerate(ENDPOINTS.items()):
        y=ref[:,target].copy()
        ix={s:(split==s)&np.isfinite(y) for s in INTERVALS}
        train=ix["fit"]
        cases=[(s,0) for s in SEEDS]+[(SEEDS[0],j) for j in (7,14,21,28)]
        rows=[]
        for seed,shift in cases:
            actual=y.copy()
            if shift:
                # Preserve within-period order modulo one wrap and any missing days.
                for m in ix.values():
                    actual[m]=np.roll(y[m],shift)
            sigma=float(actual[train].std())
            high=float(np.quantile(actual[train],.9))
            pred={}
            fits={}
            # Rotate the order of solver calls to reduce warm-cache advantage.
            for mask in np.random.default_rng(seed+shift).permutation(64).tolist():
                start=clock()
                p,m=fit_sc(columns(parts,mask),train,actual[train],day//7,seed)
                ns=clock()-start
                if not shift: timers.append(dict(task=gas,seed=seed,mask=mask,ns=ns))
                pred[mask]=p
                fits[mask]=m
            if not shift:
                pred.update(baselines(data,parts,train,actual[train],nom,seed))
                models[f"{gas}_{seed}"]=fits
            for mask,p in sorted(pred.items(),key=lambda x:str(x[0])):
                for s,take in ix.items():
                    rows.append(dict(gas=gas,seed=seed,shift=shift,mask=mask,split=s,
                            params=fits[mask]["bits"] if mask in fits else 0,
                            **score(actual[take],p[take],unit,sigma,high)))
            if not shift and seed==SEEDS[0]:
                # One paired row for every day with a complete sensor block.
                ordered=list(range(64))+["affine","ridge","trees"]
                save(out/f"{gas}_pred.tsv",[dict(day=dates[i],split=split[i],
                        **{str(k):float(pred[k][i]) for k in ordered}) for i in range(len(day))])
            print(gas,seed,shift,"done",flush=True)
        save(out/f"{gas}_scores.tsv",rows)
    save(out/"times.tsv",timers)
    (out/"terms.json").write_text(json.dumps(models,sort_keys=True,separators=(",",":"))+"\n")


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
