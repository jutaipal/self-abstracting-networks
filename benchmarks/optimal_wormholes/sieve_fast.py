"""Post hoc six-fit path with no full topology. Entire-day ablation and price measurements."""
import sys
from pathlib import Path
from time import perf_counter_ns as clock
from statistics import median
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from check_entry import save
from sieve_fit import rice
from sieve_search import price,raw_rows,ratings,rmse,promote
from sieve_wave import read,features,normalize,fit_sc,columns,enrich,ENDPOINTS,SEEDS

CHEAP=(0,1,2,4,8,16)


def contest(parts,train,screen,confirm,dev,week,seed,unit):
    """The caller redacts all final references. The screen sees six prices only."""
    candidate={}
    for mask in CHEAP:
        p,_=fit_sc(columns(parts,mask),train,dev[train],week,seed)
        candidate[mask]=p
    def compare(mask,idx):
        p=candidate[mask][idx]
        return (rice(dev[idx],p,unit)[0]+price(mask,"macro"),
                float(np.sum((dev[idx]-p)**2)),mask.bit_count(),mask)
    best=min(CHEAP,key=lambda m:compare(m,screen))
    c=compare(best,confirm)
    b=compare(0,confirm)
    keep=best if c[0]<b[0] and c[1]<b[1] else 0
    return best,keep,candidate[keep]


def attempted_upgrade(blocks,parts,peeler,train,screen,confirm,dev,week,seed,unit,prior):
    """From a cached G fit, pay for full annotation and the SC refit even on rejection."""
    start=clock()
    _,extra=enrich(peeler,blocks.mean(axis=1))
    top=normalize(extra.X_features,week<22)
    after=clock()
    full,_=fit_sc(columns(parts+[top],63),train,dev[train],week,seed)
    fitted=clock()
    checks=[]
    for idx in (screen,confirm):
        old=rice(dev[idx],prior[idx],unit)[0]+price(31,"macro")
        new=rice(dev[idx],full[idx],unit)[0]+price(63,"macro")
        checks.append(new<old and np.sum((dev[idx]-full[idx])**2)<np.sum((dev[idx]-prior[idx])**2))
    stop=clock()
    return dict(geometry=after-start,refit=fitted-after,decision=stop-fitted,total=stop-start,
                admitted=int(all(checks))),full


def run(path,out):
    blocks,day,split,dates,Y=read(path,out)
    fit=split=="fit"
    weeks=day//7
    assert np.array_equal(weeks<22,fit)
    lookup={(gas,seed):d for gas,seed,shift,d in raw_rows(out) if not shift}
    # The first path does not run any homology. Geometric annotation is timed separately.
    audit,record,times,shape=[],[],[],[]
    for i,(gas,(_,unit)) in enumerate(ENDPOINTS.items()):
        y=Y[:,i]
        dev=np.where((split=="test")|(split=="gap"),np.nan,y)
        tr,sc,cf=[(split==k)&np.isfinite(dev) for k in ("fit","screen","confirm")]
        test=(split=="test")&np.isfinite(y)
        for seed in SEEDS:
            start=clock()
            parts,peel,_=features(blocks,fit,full=False)
            best,keep,pred=contest(parts,tr,sc,cf,dev,weeks,seed,unit)
            stop=clock()
            d=lookup[gas,seed]
            keys=ratings(d,"screen","macro")
            optimal=min(keys,key=keys.get)
            assert best==min(CHEAP,key=keys.get) and keep==promote(d,best,0,"macro")
            assert np.isclose(np.sum((pred[test]-y[test])**2),d[keep,"test"].sse)
            audit.append(dict(gas=gas,seed=seed,best=best,kept=keep,oracle=optimal,
                gap=keys[best][0]-keys[optimal][0],test=rmse(d[keep,"test"])))
            times.append(dict(gas=gas,seed=seed,mode="six",geometry=0,refit=0,decision=0,
                              total=stop-start,admitted=int(keep!=0)))
            prior,_=fit_sc(columns(parts,31),tr,dev[tr],weeks,seed)
            cost,full=attempted_upgrade(blocks,parts,peel,tr,sc,cf,dev,weeks,seed,unit,prior)
            assert np.isclose(np.sum((full[test]-y[test])**2),d[63,"test"].sse)
            times.append(dict(gas=gas,seed=seed,mode="upgrade",**cost))
            assert all(np.isfinite(full))
            # Is the mean hiding information? Give the solver every time location.
            dense=normalize(blocks.reshape(len(blocks),-1),fit)
            _,_,vt=np.linalg.svd(dense[fit],full_matrices=False)
            compressed=normalize(dense@vt[:8].T,fit)
            for n,v in (("wave",dense),("PC8",compressed)):
                p,_=fit_sc(v,tr,dev[tr],weeks,seed)
                q=Ridge(alpha=10.).fit(v[tr],dev[tr]).predict(v)
                for k,z in (("SC",p),("ridge",q)):
                    shape.append(dict(gas=gas,seed=seed,method=n+"_"+k,
                        screen=float(np.sqrt(np.mean((z[sc]-dev[sc])**2))),
                        confirm=float(np.sqrt(np.mean((z[cf]-dev[cf])**2))),
                        test=float(np.sqrt(np.mean((z[test]-y[test])**2)))))
                    if seed==SEEDS[0]:
                        record.extend(dict(day=dt,gas=gas,method=n+"_"+k,pred=float(value))
                                      for dt,value in zip(dates[test],z[test]))
    for k,rows in [("direct",audit),("direct_times",times),("shape",shape),("shape_predictions",record)]:
        save(out/(k+".tsv"),rows)
    print("Screen cost ties",sum(r["gap"]==0 for r in audit),"of",len(audit))
    for k in ("six","upgrade"):
        sel=[r for r in times if r["mode"]==k]
        print(k,"median ms",[(n,round(median(r[n] for r in sel)/1e6,3)) for n in
                              ("geometry","refit","decision","total")])
        print(k,"retained",sum(r["admitted"] for r in sel),"of",len(sel))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
