"""Known parent, new target may be positive, negative or inactive."""
from pathlib import Path
from time import perf_counter
import csv
import sys
import numpy as np
from active import Adviser
from graph_trial import generate, HIDDEN, SIGMA, TASKS, V
from graph_writer import writer, Edit, packed

PRIOR=np.ones(3)/3
SIGN=np.array([.5,.5,0.])
CASES=("mix","out","input","drift")


def panel(case,seed):
    rng=np.random.default_rng([seed,311])
    feature=str(rng.choice(HIDDEN))
    amp=float(rng.uniform(.45,1.))
    true=Edit(case if case!="drift" else "mix",feature,amp)
    target=true if case!="drift" else Edit("mix",HIDDEN[(HIDDEN.index(feature)+1)%len(HIDDEN)],amp)
    signs=rng.permutation(np.arange(TASKS)%2)
    def sample(k,n,new):
        return generate(np.random.default_rng([seed,k]),n,new)
    def source(k,n):
        a,x=sample(k,TASKS*n,False)
        t=np.repeat(np.arange(TASKS),n)
        twin=true.pair(packed(a,x)).reshape(*x.shape,2)
        y=np.take_along_axis(twin,signs[t,None,None],axis=-1)[...,0]
        return a,x,y+np.random.default_rng([seed,k,90]).normal(scale=SIGMA,size=x.shape),t
    train,va=source(11,4),source(12,2)
    learned=writer(train,va,seed)
    # Separate query, reference for the look-ahead, and scoring pools.
    query,reference,test=(sample(k,12,True) for k in [13,14,15])
    allx=np.concatenate([train[1],va[1],query[1],reference[1],test[1]])
    assert len(allx)==len(np.unique(allx,axis=0))
    def matrix(graphs):
        delta=learned.worlds(*graphs).reshape(-1,2)
        return np.column_stack([delta,np.zeros(len(delta))])
    def gold(graphs):
        v=target.pair(packed(*graphs))
        return np.column_stack([v,np.zeros(len(v))])
    x,ref,te=map(matrix,[query,reference,test])
    y,truth=gold(query),gold(test)
    noise=np.random.default_rng([seed,95]).normal(scale=SIGMA,size=len(y))
    adviser=Adviser(x,ref,SIGMA)
    results=[]
    for state in range(3):
        def record(policy,idx,p):
            estimate=te@p
            err=np.abs(estimate-truth[:,state])
            cat=err>.30
            results.append([case,seed,learned.edit.site,learned.edit.feature,learned.gate,
                            state,policy,len(idx),",".join(map(str,idx)),*p,
                            (err**2).mean(),cat.mean(),err[cat].mean() if cat.any() else "",
                            int(p.argmax()==state) if len(idx) else ""])
        record("rollback",[],np.array([0.,0.,1.]))
        record("cold",[],PRIOR)
        record("always_active",[],SIGN)
        def reveal(i):
            return y[i,state]+noise[i]
        for policy in ("random","disagreement","sign_only","gain","binary"):
            rule="gain" if policy=="binary" else policy
            prior=SIGN if policy=="binary" else PRIOR
            # The first 24 rows in random are exactly one freshly sampled graph.
            budget=V if policy=="random" else 4
            idx=[]
            for j,p in adviser.measure(rule,prior,reveal,budget):
                idx.append(j)
                if len(idx) in (1,4,V):
                    record(policy,idx,p)
    return results


if __name__=="__main__":
    path=Path(sys.argv[1])
    pilot="--pilot" in sys.argv
    seeds=range(40101,40103) if pilot else range(41001,41129)
    with path.open("w",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow("case seed site feature gate state policy budget ids pplus pminus poff mse cat severity correct".split())
        start=perf_counter()
        for case in CASES:
            for seed in seeds:
                w.writerows(panel(case,seed))
                if seed%32==0:
                    f.flush()
                    print(case,seed,round(perf_counter()-start,2),flush=True)
        print("done",round(perf_counter()-start,2))
