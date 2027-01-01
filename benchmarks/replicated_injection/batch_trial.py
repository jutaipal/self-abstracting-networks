"""Frozen-target active labelling extension of the PWM500 CPU experiment."""
import csv
import json
import resource
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from data import Panel,check_splits
from batch_design import prepare,greedy,disagree
from pwm_predict import scan,bank
from pwm_trial import digest,evaluate
from gate import admit


def fit(z,filters,y,yv):
    n=len(y)
    va=slice(n,n+len(yv))
    base=np.broadcast_to(y.mean(0),(len(z),y.shape[1]))
    branches,_=bank(z,filters,y,base)
    names=[k for k in branches if k not in ("offset","residual")]
    grid=names[:5]
    best=min(grid,key=lambda k:np.mean((branches[k][va]-yv)**2))
    # Identical readout families and confirmation set for every acquisition.
    changes=np.stack([branches[k]-base for k in names],-1)
    guard=admit(yv,base[va],changes[va],permutations=199,seed=991,reserve=.1)
    fit={"admit":guard.apply(base,changes),"ridge":branches[best],"fixed":branches["sharp"]}
    return fit,dict(choices=dict(zip(names,guard.weights)),ridge=best,p=guard.permutation_p,lower=guard.lower)


def trial(jaspar,seed,dest,pilot):
    start=perf_counter()
    group=(192,512,192,512,2,32) if pilot else (768,4096,512,3072,8,256)
    n,pool_n,nv,nt,reps,k=group
    panel=Panel(jaspar,seed)
    x,_,y=panel.sample(n,1,"pairs")
    pool,_,y_pool=panel.sample(pool_n,71,"pairs")
    v,_,yv=panel.sample(nv,2,"pairs")
    test,mu,yt=panel.sample(nt,3,"pairs")
    b,a,delta=panel.probes(reps,"pairs")
    check_splits(x,pool,v,test,b)
    check_splits(x,pool,v,test,a)
    keys={min(q.tobytes(),(3-q[::-1]).tobytes()):i for i,q in enumerate(b)}
    assert all(keys.get(min(q.tobytes(),(3-q[::-1]).tobytes()),i)==i for i,q in enumerate(a))
    z=scan(np.concatenate([x,pool,v,test,b,a]),panel.filters)
    z0,zc,rest=np.split(z,[n,n+pool_n])
    meta=dict(seed=seed,group=group,hashes={name:digest(t) for name,t in zip(
           "x y pool y_pool v yv test mu yt b a delta scores".split(),(x,y,pool,y_pool,v,yv,test,mu,yt,b,a,delta,z))})
    timing={"generation_scan":perf_counter()-start}
    tic=perf_counter()
    prec,design=prepare(z0,zc)
    timing["prepare"]=perf_counter()-tic
    choices={}
    for policy in ("variance","gain"):
        tic=perf_counter()
        ids,trace=greedy(prec,design,k,criterion=policy)
        choices[policy]=ids
        meta[policy+"_trace"]=[trace[i].tolist() for i in (0,len(trace)//2,-1)]
        timing[policy]=perf_counter()-tic
    tic=perf_counter()
    choices["disagreement"]=disagree(z0,zc,y.astype(float),panel.filters,k)
    timing["disagreement"]=perf_counter()-tic
    choices.update(initial=np.array([],dtype=int),random=np.arange(k),random4=np.arange(4*k))
    rows=[]
    # No queried label is touched by the selector. Each arm reveals only its own rows.
    for key,ids in choices.items():
        tic=perf_counter()
        assert len(np.unique(ids))==len(ids)
        train_y=np.concatenate([y,y_pool[ids]]).astype(float)
        mat=np.concatenate([z0,zc[ids],rest])
        fits,info=fit(mat,panel.filters,train_y,yv.astype(float))
        meta[key]={"ids":ids.tolist(),**info}
        for arm,ans in fits.items():
            if not np.isfinite(ans).all():
                raise FloatingPointError(f"{seed} {arm}")
            metrics=evaluate(panel,mu,yt,delta,reps,ans[len(train_y)+nv:])
            rows.append(dict(seed=seed,policy=key,arm=arm,labels=len(train_y)+nv,
                             acquired=len(ids),lower=info["lower"],p=info["p"],**metrics))
        timing[key+"_eval"]=perf_counter()-tic
    timing["elapsed"]=perf_counter()-start
    timing["peak_KiB"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out=dest/str(seed)
    out.with_suffix(".times").write_text(json.dumps(timing,sort_keys=True,indent=1)+"\n")
    out.with_suffix(".json").write_text(json.dumps(meta,sort_keys=True,indent=1)+"\n")
    with out.with_suffix(".tsv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(seed,round(timing["elapsed"],3),flush=True)


if __name__=="__main__":
    dest=Path(sys.argv[2])
    dest.mkdir(parents=True,exist_ok=True)
    pilot="--pilot" in sys.argv
    for seed in ([60700] if pilot else range(60701,60725)):
        trial(sys.argv[1],seed,dest,pilot)
