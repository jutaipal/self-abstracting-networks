"""Post-hoc two-stage allocation. The decision routine sees a scalar channel."""
from functools import lru_cache
from collections import Counter
import numpy as np
from fit import save
from .rules import OUT,QUESTIONS,fit,cell_prior,tally,refutations,requirements
from .design import read
from .score import original,count_pairs


def screen(seed,root,ask):
    rng=np.random.default_rng([seed,root])
    x=np.full((22,12),-1)
    first=[root*4]+[int(j) for j in QUESTIONS if j//4==root]
    for i in range(22):
        for j in first:
            x[i,j]=ask(i,j)
    order=rng.permutation(22)
    selected={}
    for i in order:
        selected.setdefault(tuple(x[i,first]),int(i))
    all_rows=list(selected.values())
    remaining=[int(i) for i in order if i not in all_rows]
    fill={}
    for i in all_rows+remaining:
        extra=[0,4,8,1+5*int(rng.integers(3)),*map(int,QUESTIONS)]
        fill[i]=[int(j) for j in rng.permutation(extra) if x[i,j]<0]
    for i in all_rows:
        for j in fill[i]:
            x[i,j]=ask(i,j)
    return x,all_rows,[(i,j) for i in remaining for j in fill[i]]


def extra(x,query,ask):
    n=128-int((x>=0).sum())
    # Fill additional schedules in the fixed random order, reordering
    # cells of each remaining schedule by expected refutations.
    rows=sorted(set(i for i,j in query[:n]))
    slots=[(i,j) for i,j in query if i in rows]
    _,cal=cell_prior(x,slots)
    results={}
    for mode in ('random','off','on'):
        left=list(slots)
        prob=dict(zip(slots,cal['p'])) if mode=='on' else {ij:.5 for ij in left}
        y=x.copy()
        log=[]
        for _ in range(n):
            if mode=='random':
                chosen=left[0]
            else:
                current=fit(y)
                i=left[0][0]
                opts=[k for k in left if k[0]==i]
                variations=np.repeat(y[[i]],2*len(opts),axis=0)
                variations[np.arange(len(variations)),np.repeat([j for _,j in opts],2)]=np.tile([0,1],len(opts))
                count=(tally(variations)[1][:,current]>0).sum(1).reshape(-1,2)
                p=np.array([prob[q] for q in opts])
                chosen=opts[int(np.argmax(count[:,0]*(1-p)+count[:,1]*p))]
            left.remove(chosen)
            y[chosen]=ask(*chosen)
            log.append([*chosen,int(y[chosen])])
        assert (y>=0).sum()==128 and not count_pairs(y)
        results[mode]=dict(readings=log,error=error(tuple(fit(y))))
    return results


@lru_cache(None)
def reference():
    codes=read('model')['triples']
    req,inv=requirements()
    freq=np.bincount(inv.reshape(-1))
    return req,freq,np.isin(req,codes).all(1)


@lru_cache(None)
def error(clauses):
    req,freq,truth=reference()
    allowed=~refutations()[:,list(clauses)].any(1)
    pred=allowed[req].all(1)
    return [int(freq[truth&~pred].sum()),int(freq[~truth&pred].sum())]


def run():
    full=original()
    out=[]
    for seed in range(86601,86701):
        rng=np.random.default_rng(seed)
        null=full.copy().reshape(-1,3,4)
        for r in null:
            r[:,1:]=r[:,1:][:,rng.permutation(3)]
        for j in range(3):
            x,ids,more=screen(seed,j,lambda i,k:full[i,k])
            z,_,_=screen(seed,j,lambda i,k:null.reshape(-1,12)[i,k])
            assert not count_pairs(x)
            rec=dict(seed=seed,receiver=j,selected=ids,visible=x.tolist(),
                     cost=int((x>=0).sum()),error=error(tuple(fit(x))),null=error(tuple(fit(z))))
            rec.update(extra(x,more,lambda i,k:full[i,k]))
            out.append(rec)
    save(OUT/'screen.json',out)
    print(Counter((r['cost'],tuple(r['error'])) for r in out))
    print('null',sum(r['null']==[0,0] for r in out))
    for arm in ('random','off','on'):
        print(arm,Counter(tuple(r[arm]['error']) for r in out))


if __name__=='__main__':
    run()
