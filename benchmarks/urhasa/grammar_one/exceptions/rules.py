"""Induce universal implications on observable contrasts. No pair or world list."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import numpy as np
from incomplete.space import ARR,ORDER,requirements

OUT=Path(__file__).parent/'results'
EDGES=list(combinations(range(3),2))
LANG=[(body,h) for k in range(3) for body in combinations(range(12),k)
      for h in range(12) if h not in body]
HEAD=np.array([h for b,h in LANG])
LEFT,RIGHT=np.array([list(b)+[12]*(2-len(b)) for b,h in LANG]).T
QUESTIONS=np.array([i*4+j+1 for i in range(3) for j in range(3) if i!=j])


def features(x):
    t=x.reshape(-1,3,4)
    base=t[:,:,0]
    cross=t[:,:,1:]
    changed=np.where((base[:,:,None]<0)|(cross<0),-1,base[:,:,None]!=cross)
    equal=np.column_stack([np.where(np.minimum(base[:,i],base[:,j])<0,-1,base[:,i]==base[:,j])
                           for i,j in EDGES])
    return np.column_stack([changed.reshape(len(x),9),equal,np.ones(len(x),int)]).astype(np.int8)


def tally(x):
    # Count only fully witnessed implications and explicit counterexamples.
    f=features(x[:,ORDER].reshape(-1,12))
    fires=(f[:,LEFT]==1)&(f[:,RIGHT]==1)
    def counts(y):
        return (fires&(f[:,HEAD]==y)).reshape(len(x),6,-1).sum(1,dtype=np.int16)
    return counts(1),counts(0)


def fit(x):
    yes,no=tally(x)
    accepted=(yes.sum(0)>0)&(no.sum(0)==0)
    constant=np.r_[accepted[:12],False]
    accepted&=~constant[LEFT]&~constant[RIGHT]
    return np.flatnonzero(accepted)


@lru_cache(None)
def refutations():
    f=features(ARR)
    return (f[:,LEFT]==1)&(f[:,RIGHT]==1)&(f[:,HEAD]==0)


@lru_cache(None)
def extend(clauses):
    possible=~refutations()[:,list(clauses)].any(1)
    # All 2^20 four-operation tables, grouped only by relabeling their
    # induced triples. A triple need never have appeared in the sample.
    req,inv=requirements()
    valid=possible[req].all(1)
    return np.flatnonzero(possible),np.flatnonzero(valid[inv.reshape(-1)])


def acquire(x,mode,seed,measure):
    x=x.copy()
    n=len(x)
    rng=np.random.default_rng([seed,87])
    order=rng.random((n,len(QUESTIONS)))
    slots=list(zip(*np.nonzero(x[:,QUESTIONS]<0)))
    qs=[(i,QUESTIONS[j]) for i,j in slots]
    p=np.full(order.shape,.5)
    cal=None
    if mode=='on':
        # Only the prior for individual cells is needed, no combinatorial product.
        _,cal=cell_prior(x,qs)
        for ij,v in zip(slots,cal['p'],strict=True):
            p[ij]=v
    path=[]
    for step in range(5):
        chosen=fit(x)
        rec=dict(clauses=chosen.tolist(),reads=[])
        path.append(rec)
        if step==4:
            break
        i,j=np.nonzero(x[:,QUESTIONS]<0)
        if mode=='random':
            score=order[i,j]
        else:
            possible=np.repeat(x[i],2,axis=0)
            possible[np.arange(len(possible)),np.repeat(QUESTIONS[j],2)]=np.tile([0,1],len(i))
            _,failed=tally(possible)
            new=(failed[:,chosen]>0).sum(1).reshape(-1,2)
            score=(1-p[i,j])*new[:,0]+p[i,j]*new[:,1]+1.e-8*order[i,j]
        weights=np.full(order.shape,-np.inf)
        weights[i,j]=score
        for row,q in enumerate(weights.argmax(1)):
            cell=int(QUESTIONS[q])
            assert x[row,cell]<0
            value,integer=measure(row,cell)
            x[row,cell]=value
            rec['reads'].append([row,cell,integer,value])
    return dict(path=path,calibration=cal)


def cell_prior(x,questions):
    # Same visible-only fit as incomplete.space.prior. Skip enumerating the 2^88 joint states.
    from san.hasa.red_plenty import fit_kantorovich_continuous_mixer,apply_kantorovich_continuous_mixer
    alt=x[:,ORDER].reshape(-1,12)
    who=np.repeat(np.arange(len(x)),len(ORDER))
    pred=np.empty(x.shape)
    for k in range(12):
        common=(x[:,None,:]>=0)&(alt[None,:,:]>=0)
        common[:,:,k]=False
        same=common&(x[:,None,:]==alt[None,:,:])
        score=(2*same.sum(axis=2)-common.sum(axis=2)).astype(float)
        score[(np.arange(len(x))[:,None]==who[None,:])|(alt[:,k][None,:]<0)]=-np.inf
        weight=np.exp(score*.65)
        pred[:,k]=(.5+weight@np.maximum(alt[:,k],0))/(1+weight.sum(axis=1))
    r,c=np.nonzero(x>=0)
    mixer=fit_kantorovich_continuous_mixer(np.full(len(r),.5),pred[r,c],x[r,c],groups=r)
    p=np.array([pred[i,j] for i,j in questions])
    q=apply_kantorovich_continuous_mixer(mixer,np.full(len(questions),.5),p)
    return pred,dict(mixer=mixer.to_dict(),p=q.tolist())
