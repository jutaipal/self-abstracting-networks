"""Native fresh PWM500 cohorts. Run as described in README.md."""
from time import perf_counter
from pathlib import Path
import json
import csv
import sys
import resource
import numpy as np
from data import Panel,check_splits,M
from pwm_predict import scan
from pwm_trial import evaluate,digest
from admission import fit,compete
from skill import audit


def trial(path,seed,out,pilot=False):
    t0=perf_counter()
    n,nv,nt,reps,epochs=(384,192,384,4,2) if pilot else (6144,2048,4096,16,12)
    pop=Panel(path,seed)
    train,_,y=pop.sample(n,1,"pairs")
    val,_,yv=pop.sample(nv,2,"pairs")
    test,mu,yt=pop.sample(nt,3,"pairs")
    b,a,delta=pop.probes(reps,"pairs")
    check_splits(train,val,test,b)
    check_splits(train,val,test,a)
    key=lambda seq:min(seq.tobytes(),(3-seq[::-1]).tobytes())
    old={key(seq):i for i,seq in enumerate(b)}
    assert all(old.get(key(seq),i)==i for i,seq in enumerate(a))
    x=np.concatenate([train,val,test,b,a])
    timing={"generate":perf_counter()-t0}
    tic=perf_counter()
    z=scan(x,pop.filters)
    timing["scan"]=perf_counter()-tic
    tic=perf_counter()
    u=compete(x,pop.filters,np.array([m.shape[1] for m in pop.mats]))
    timing["compete"]=perf_counter()-tic
    print(seed,"prepared",round(perf_counter()-t0,2),flush=True)
    info=dict(seed=seed,config=[n,nv,nt,reps,epochs],
              hashes={k:digest(v) for k,v in zip("x y yv mu yt delta filters z u".split(),
                         [x,y,yv,mu,yt,delta,pop.filters,z,u])})
    rows=[]
    y=y.astype(float)
    yv=yv.astype(float)
    rng=np.random.default_rng([seed,91927])
    for case,ys,vs in [("signal",y,yv),
                       ("permuted",rng.permutation(y,axis=0),rng.permutation(yv,axis=0)),
                       ("noise",rng.normal(size=y.shape),rng.normal(size=yv.shape))]:
        tic=perf_counter()
        outdict,meta=fit(x,z,u,pop.filters,ys,vs,seed,epochs)
        meta["hashes"]=[digest(ys),digest(vs)]
        info[case]=meta
        timing[case]=perf_counter()-tic
        # All policies are frozen before scoring.
        for name,full in outdict.items():
            pred=full[n+nv:]
            if not np.isfinite(pred).all():
                raise ArithmeticError("nonfinite prediction")
            metrics=evaluate(pop,mu,yt,delta,reps,pred)
            before,after=np.split(pred[nt:],2)
            stats=audit(delta.reshape(M,reps,-1).astype(float),(after-before).reshape(M,reps,-1),
                        (pop.kind==1)&(pop.rate<1/M),pop.kind==0)
            rec=meta.get(name,{})
            rows.append(dict(seed=seed,case=case,method=name,
                             switch=int(rec["switch"]) if "switch" in rec else "",
                             **stats,**metrics))
        print(seed,case,round(perf_counter()-t0,2),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    dest=out/str(seed)
    with dest.with_suffix(".tsv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    dest.with_suffix(".json").write_text(json.dumps(info,indent=1,sort_keys=True,allow_nan=False)+"\n")
    timing.update(total=perf_counter()-t0,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dest.with_suffix(".times").write_text(json.dumps(timing,indent=1,sort_keys=True)+"\n")


if __name__=="__main__":
    seed=int(sys.argv[2])
    trial(sys.argv[1],seed,Path(sys.argv[3]),seed==864000)
