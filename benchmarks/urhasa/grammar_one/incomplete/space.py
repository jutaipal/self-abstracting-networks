"""Empirical subpanel constraints. Does not import the simulator or the target bank."""
from functools import lru_cache
from itertools import permutations,combinations
import numpy as np
from san.hasa.red_plenty import fit_kantorovich_continuous_mixer, apply_kantorovich_continuous_mixer


def offsets(n,order):
    return [j*(n+1)+c for j in order for c in [0,*[i+1 for i in order]]]


def projection(codes,n,order):
    out=np.zeros(len(codes),dtype=np.uint16)
    for bit,k in enumerate(offsets(n,order)):
        out|=(((codes>>k)&1)<<bit).astype(np.uint16)
    return out


P3=list(permutations(range(3)))
ORDER=np.array([offsets(3,p) for p in P3])
ALL=np.arange(4096,dtype=np.uint16)
ARR=((ALL[:,None]>>np.arange(12))&1).astype(np.int8)
ORBIT=np.min([projection(ALL,3,p) for p in P3],axis=0)
PAIRS=list(permutations(range(3),2))
PAIR=np.array([projection(ALL,3,p) for p in PAIRS]).T


@lru_cache(None)
def requirements():
    # A four-site table belongs exactly when all four restrictions occur
    # up to relabeling. Keep an inverse so the original tables are recoverable.
    codes=np.arange(1<<20,dtype=np.uint32)
    req=np.stack([ORBIT[projection(codes,4,sub)] for sub in combinations(range(4),3)],axis=1)
    req.sort(axis=1)
    return np.unique(req,axis=0,return_inverse=True)


def local_options(x,paired,drop=None):
    seen=set()
    for p in PAIRS:
        table=x[:,offsets(3,p)]
        ok=table.min(axis=1)>=0
        seen.update(map(int,table[ok]@(1<<np.arange(6))))
    if drop is not None:
        seen.discard(drop)
    possible=ALL[np.isin(PAIR,list(seen)).all(axis=1)] if paired else ALL
    return [possible[((row<0)|(ARR[possible]==row)).all(axis=1)] for row in x],sorted(seen)


def queries(x,paired):
    options,seen=local_options(x,paired)
    if any(len(v)==0 for v in options):
        return None,seen
    if paired:
        # When the only unresolved choice is one binary distinction,
        # any cell that differs separates the two remaining responses.
        if any(len(v)>2 for v in options):
            raise ValueError('more than two completions per panel')
        return [(i,int(np.flatnonzero(ARR[a[0]]!=ARR[a[1]])[0]))
                for i,a in enumerate(options) if len(a)==2],seen
    return list(zip(*np.nonzero(x<0))),seen


def worlds(x,paired,questions):
    m=len(questions)
    assert m<=16
    bits=((np.arange(1<<m)[:,None]>>np.arange(m))&1).astype(np.int8)
    if paired:
        options,_=local_options(x,paired)
        codes=np.tile([v[0] for v in options],(len(bits),1))
        for j,(i,k) in enumerate(questions):
            a=options[i]
            codes[:,i]=a[np.argsort(ARR[a,k])][bits[:,j]]
    else:
        codes=np.tile(np.maximum(x,0)@(1<<np.arange(12)),(len(bits),1))
        for j,(i,k) in enumerate(questions):
            codes[:,i]+=bits[:,j].astype(int)<<k
    return bits,codes


def labels(codes):
    # Discard impossible requirements, including ones needing more new
    # distinct triples than there are incomplete panels.
    req,inv=requirements()
    ids=ORBIT[codes]
    fixed=(ids==ids[0]).all(axis=0)
    valid=np.isin(req,np.unique(ids)).all(axis=1)
    known=np.isin(req,ids[0,fixed])
    distinct=np.ones_like(req,dtype=bool)
    distinct[:,1:]=req[:,1:]!=req[:,:-1]
    valid&=(distinct & ~known).sum(1)<=(~fixed).sum()
    support=np.flatnonzero(valid)
    keys,mapped=np.unique(req[support],return_inverse=True)
    presence=np.zeros((len(codes),len(keys)+1),dtype=bool)
    lookup=np.full(4096,len(keys))
    lookup[keys]=np.arange(len(keys))
    presence[np.arange(len(codes))[:,None],lookup[ids]]=True
    language=np.ones((len(codes),len(support)),dtype=bool)
    for subset in mapped.reshape(-1,4).T:
        language &= presence[:,subset]
    # The packed vector is a lossless language identifier, not a hash.
    _,first,lab=np.unique(np.packbits(language,axis=1),axis=0,return_index=True,return_inverse=True)
    families=[support[language[j]] for j in first]
    return lab.reshape(-1),families


def prior(x,qs,bits):
    # Cross-fit target cells of revealed schedules. Exclude the schedule
    # itself and all its relabelings before querying the nearest histories.
    alt=x[:,ORDER].reshape(-1,12)
    who=np.repeat(np.arange(len(x)),len(ORDER))
    pred=np.empty(x.shape)
    for k in range(12):
        common=(x[:,None,:]>=0)&(alt[None,:,:]>=0)
        common[:,:,k]=False
        same=common&(x[:,None,:]==alt[None,:,:])
        score=(2*same.sum(axis=2)-common.sum(axis=2)).astype(float)
        score[(np.arange(len(x))[:,None]==who[None,:])|(alt[:,k][None,:]<0)]=-np.inf
        # Exponential similarity with one fair pseudo-observation.
        weight=np.exp(score*.65)
        pred[:,k]=(.5+weight@np.maximum(alt[:,k],0))/(1+weight.sum(axis=1))
    r,c=np.nonzero(x>=0)
    fit=fit_kantorovich_continuous_mixer(np.full(len(r),.5),pred[r,c],x[r,c],groups=r)
    p=np.array([pred[i,k] for i,k in qs])
    q=apply_kantorovich_continuous_mixer(fit,np.full(len(qs),.5),p)
    mass=np.where(bits,q,1-q).prod(axis=1)
    assert mass.min()>0 and np.isclose(mass.sum(),1)
    return mass,dict(mixer=fit.to_dict(),p=q.tolist())
