"""Open alternatives. The deployed tree branches only on signals from requested cells."""
from itertools import combinations
from functools import lru_cache
import subprocess,sys
import numpy as np
from fit import save
from .design import OUT,read


def freeze():
    codes=np.array(read('model')['tables'])
    weights=np.array(read('deletions')['weights'])
    matrix=(codes[:,None]>>np.arange(20))&1
    orders={}
    for arm,mass in [('off',np.ones(len(codes))),('on',weights)]:
        def grow(ids,todo):
            if not todo:
                assert len(ids)==1
                return True
            x=matrix[ids][:,todo]
            w=mass[ids]
            p=w@x/w.sum()
            prob=np.maximum(p,1-p)
            fixed=np.flatnonzero((x==x[0]).all(0))
            if len(fixed):
                j=fixed[0]
            else:
                # Score each answer by how many further cells would then be deterministic.
                forces=[]
                for value in (0,1):
                    proj=(x==value).astype(int)
                    count=proj.T@x
                    forces.append(((count==0)|(count==proj.sum(0)[:,None])).sum(1)-1)
                gain=(1-p)*forces[0]+p*forces[1]
                j=max(range(len(todo)),key=lambda k:(round(gain[k],12),round(prob[k],12),-todo[k]))
            q=todo[j]
            remaining=[k for k in todo if k!=q]
            children=[]
            for v in (0,1):
                left=ids[x[:,j]==v]
                children.append(grow(left,remaining) if len(left) else False)
            return [q,*children]
        orders[arm]=grow(np.arange(len(codes)),list(range(20)))
    save(OUT/'orders.json',orders)


def follow(tree,query):
    while type(tree) is list:
        tree=tree[1+query(tree[0])]
    return tree


def run(binary):
    codes=np.array(read('model')['tables'])
    text=' '.join(map(str,[len(codes),*codes]))
    output=subprocess.run([binary],input=text.encode(),stdout=subprocess.PIPE,check=True)
    proof=np.frombuffer(output.stdout,dtype=np.uint32)
    assert np.array_equal(np.flatnonzero(proof==0),codes)
    bits=np.array([i.bit_count() for i in range(1<<10)],dtype=np.uint8)
    lengths=bits[proof>>10]+bits[proof&1023]
    trees=read('orders')
    cases={'ordinary':codes}
    for n in (1,2):
        edits=np.array([sum(1<<j for j in idx) for idx in combinations(range(20),n)])
        cases[str(n)]=(codes[:,None]^edits).flatten()
    arrays=dict(shortest_mask=proof)
    stats=dict(histogram=np.bincount(lengths).tolist())
    for name,x in cases.items():
        cost=lengths[x].astype(int)
        bad=cost>0
        s=stats[name]=dict(total=len(x),outside=int(bad.sum()),certificates=np.bincount(cost).tolist())
        arrays[name+'_codes']=x
        for mode,tree in trees.items():
            def length(i):
                trace=[]
                def ask(j):
                    trace.append(j)
                    return (int(i)>>j)&1
                result=follow(tree,ask)
                assert result==bool(proof[i]==0) and len(trace)==len(set(trace))
                return len(trace)
            counts=np.array([length(i) for i in x])
            arrays[name+'_'+mode]=counts
            assert np.all(counts>=cost)
            s[mode]=describe(counts[bad] if bad.any() else counts)
        # Matched random baseline. Stop at the first incompatible prefix.
        rng=np.random.default_rng([86400,int(name) if name.isdigit() else 0])
        trials=[]
        for _ in range(32):
            order=rng.permutation(20)
            mask=0
            y=np.full(len(x),20)
            lookup=np.zeros(1<<20,bool)
            for d,j in enumerate(order,1):
                mask|=1<<int(j)
                lookup[codes&mask]=True
                y[~lookup[x&mask]]=np.minimum(y[~lookup[x&mask]],d)
                lookup[codes&mask]=False
            trials.append(y.astype(np.int8))
        arrays[name+'_random']=np.stack(trials)
        s['random']=describe(np.stack(trials)[:,bad].flatten() if bad.any() else np.ravel(trials))
        print(name,s['total'],s['outside'],s['certificates'],[s[m]['mean'] for m in ('off','on','random')])
    print('all witnesses',stats['histogram'])
    save(OUT/'anomalies.json',stats)
    np.savez_compressed(OUT/'certificates.npz',**arrays)


def describe(d):
    return dict(mean=float(d.mean()),maximum=int(d.max()),p90=float(np.quantile(d,.9)),
                by10=float((d<=10).mean()),histogram=np.bincount(d).tolist())


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        freeze()
    else:
        run(sys.argv[1])
