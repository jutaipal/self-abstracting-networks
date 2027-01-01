"""Questions for detecting deletions or unexpected readings. No simulator inputs."""
from functools import lru_cache
from itertools import permutations,combinations
import json,sys
import numpy as np
from fit import save
from san.hasa.red_plenty import fit_kantorovich_continuous_mixer,apply_kantorovich_continuous_mixer
from sharing.plan import column,verify
from incomplete.space import offsets
from .rules import OUT


def read(key):
    return json.loads((OUT/(key+'.json')).read_text())


def sample():
    rec=read('locked')['experiments']['86201']
    x=np.array(rec['visible'])
    for step in rec['off']['path']:
        for i,j,y,b in step['reads']:
            x[i,j]=b
    return x


def contrasts(x):
    n={12:3,20:4}[x.shape[1]]
    t=x.reshape(len(x),n,n+1)
    i,j=np.array(list(permutations(range(t.shape[1]),2))).T
    return (t[:,i,0]==t[:,j,0]).astype(int),(t[:,i,0]!=t[:,i,1+j]).astype(int)


def prior(x,tables):
    eq,flip=contrasts(x)
    group=np.repeat(np.arange(len(x)),eq.shape[1])
    a,b=eq.flatten(),flip.flatten()
    # Leave out the whole schedule, including both orientations.
    same=(a[:,None]==a)&(group[:,None]!=group)
    pred=(.5+same@b)/(1+same.sum(1))
    m=fit_kantorovich_continuous_mixer(np.full(len(a),.5),pred,b,groups=group)
    raw=np.array([(.5+b[a==v].sum())/(1+(a==v).sum()) for v in (0,1)])
    p=apply_kantorovich_continuous_mixer(m,np.full(2,.5),raw)
    k,y=contrasts(tables)
    w=np.where(y,p[k],1-p[k]).prod(1)
    assert (w>0).all()
    return w/w.sum(),dict(mixer=m.to_dict(),conditional=p.tolist(),raw=raw.tolist())


def compress(tables):
    cols=[]
    for j,c in enumerate(tables.T):
        if not any((tables[:,i]==c).all() or (tables[:,i]!=c).all() for i in cols):
            cols.append(j)
    return cols


def reductions(tables):
    # Orbit IDs and support tests use just the learned response matrices.
    def proj(order):
        return tables[:,offsets(4,order)]@(1<<np.arange(len(order)*(len(order)+1)))
    orbit=np.minimum.reduce([proj(p) for p in permutations(range(4))])
    triples=np.column_stack([proj(p) for p in combinations(range(4),3)])
    for k in np.unique(orbit):
        keep=orbit!=k
        identical=all(set(col[keep])==set(col) for col in triples.T)
        yield int(k),~keep,identical


def actions(tables,weights,cols,positive,depth):
    rows=tables[:,cols]
    masks=list(map(column,rows.T))
    hit=column(positive)
    root=(1<<len(rows))-1
    @lru_cache(None)
    def mass(s):
        if s==0:
            return 0.
        low=s&-s
        return float(weights[low.bit_length()-1])+mass(s^low)
    @lru_cache(None)
    def opt(s,d):
        if not (s&hit) or not (s&~hit):
            return (0.,0.,-1,-1)
        if d==0:
            return None
        best=[float('inf'),float('inf')]
        take=[-1,-1]
        for j,m in enumerate(masks):
            a=s&m
            if not a or a==s:
                continue
            b=s^a
            if a.bit_count()<b.bit_count():
                a,b=b,a
            u=opt(a,d-1)
            if u is None:
                continue
            v=opt(b,d-1)
            if v is None:
                continue
            for arm in (0,1):
                z=u[arm]+v[arm]
                if z<best[arm]-1.e-13:
                    best[arm]=z
                    take[arm]=j
        if take[0]<0:
            return None
        return best[0]+s.bit_count(),best[1]+mass(s),*take
    value=opt(root,depth)
    assert value is not None and opt(root,depth-1) is None
    out={}
    for arm,key in enumerate(['off','on']):
        paths=[]
        for row,target in zip(rows,positive,strict=True):
            trace=[]
            s=root
            while (j:=opt(s,depth-len(trace))[2+arm])>=0:
                trace.append(cols[j])
                s &= masks[j] if row[j] else ~masks[j]
            assert bool(s&hit)==target and not ((s&hit) and (s&~hit))
            paths.append(trace)
        cost=np.array(list(map(len,paths)))
        assert cost.max()==depth
        assert np.isclose(cost.sum() if not arm else weights@cost,value[arm])
        out[key]=dict(paths=paths,mean=float(cost.mean()),positive=float(cost[positive].mean()),
                      max_positive=int(cost[positive].max()),weighted=float(weights@cost))
    opt.cache_clear()
    mass.cache_clear()
    return out


def design(binary):
    x=sample()
    codes=np.array(read('model')['tables'])
    tables=(codes[:,None]>>np.arange(20))&1
    w,mixer=prior(x,tables)
    cols=compress(tables)
    records=[]
    for k,pos,same in reductions(tables):
        worlds=[dict(row=r.tolist(),label=int(v)) for r,v in zip(tables[:,cols],pos,strict=True)]
        proof=verify(binary,cols,worlds)
        depth=proof[0][0]
        r=dict(key=k,indices=np.flatnonzero(pos).tolist(),same=same,proof=proof,
               worst=depth,fixed=proof[1][0])
        r.update(actions(tables,w,cols,pos,depth))
        records.append(r)
        print(k,int(pos.sum()),same,depth,proof[1][0],*[round(r[m]['mean'],3) for m in ('off','on')],flush=True)
    save(OUT/'deletions.json',dict(cols=cols,weights=w.tolist(),model=mixer,cases=records))


if __name__=='__main__':
    design(sys.argv[1])
