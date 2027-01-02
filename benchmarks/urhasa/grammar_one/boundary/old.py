"""Audit the predicted collisions against the actual old integer ledgers."""
import numpy as np
from fit import save
from .identify import PREV,OUT,read,prior
from intervene.discover import reader


def run():
    results={}
    fits=prior('fits')
    reference=prior('transfer')
    frozen=read('insufficiency')
    with np.load(PREV/'targets.npz') as t,np.load(PREV/'reference.npz') as extra:
        x,y=t['points'].T
        for bank,r in fits.items():
            if bank=='87101':
                continue
            observe=reader(r['fit'])
            integer=t[bank+'_sensor']
            decoded=np.array([[observe(q,z) for z in pair] for q,pair in enumerate(integer)])
            assert np.array_equal(decoded,np.tile([0,1],(20,1)))
            for seed,cert in frozen.items():
                # Withhold reference mechanism identity. Its entire observed
                # response can be appended identically to either target.
                known=reference[seed]['ref']
                assert len(known)==2
                ref=extra[seed+'_0'].reshape(-1)
                assert ref.size==640
                index={v:i for i,v in enumerate(y) if v==x[i]}
                clean=np.array([index[v] for v in y])
                counts=[]
                for j in range(3):
                    b=np.unpackbits(t[f'{bank}_{seed}_{j}'],axis=-1,count=20)
                    response=integer[np.arange(20),b]
                    changed=(response!=response[clean]).reshape(len(x),-1)
                    actual=np.where(changed.any(1),changed.argmax(1),-1)
                    for i in np.flatnonzero(x!=y):
                        p=cert[str(y[i])]
                        pos=p['origins'].index(x[i])-1
                        predicted=p['witnesses'][j][pos]
                        assert (-1 if predicted is None else predicted)==actual[i]
                    assert not changed[x==y].any()
                    counts.append(int(changed.any(1).sum()))
                unresolved=[i for i,v in enumerate(y) if not cert[str(v)]['clean_certified']]
                assert all(i in unresolved for i in np.flatnonzero(x!=y))
                results[bank+'_'+seed]=dict(separable=counts,unresolved=unresolved,
                    resolved_clean=len(x)-len(unresolved),reference=known)
    print('old mechanisms, separable',counts,'unresolved in union',len(unresolved))
    save(OUT/'old_check.json',results)


if __name__=='__main__':
    run()
