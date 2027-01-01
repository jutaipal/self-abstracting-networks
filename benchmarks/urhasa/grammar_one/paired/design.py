"""Plan extra three-site measurements conditional on the observed quartet alone."""
from collections import Counter
import json,sys
import numpy as np
from fit import save
from sharing.plan import verify
from exceptions.design import actions,compress,read as earlier
from exceptions.numerical import tree_from_paths
from .freeze import OUT


def read(k):
    return json.loads((OUT/(k+'.json')).read_text())


def signature(code):
    # Same effect of each intervention relative to the current baseline.
    return tuple(((code>>(5*i+1))&15)^(15*((code>>(5*i))&1)) for i in range(4))


def alternatives(y,codes,reset):
    origins=[z for z in codes if (z^y).bit_count() in (0,2)]
    assert len(set(map(signature,origins)))==len(origins)
    return [(z,t) for z in origins for t in codes
            if (signature(t)==signature(z) if reset else t==z)]


def random_cost(bits,cols,pos,rng):
    # First disagreement with each opposing world. The last such
    # elimination certifies a label. Remove constants in this baseline.
    axes=[j for j in cols if bits[:,j].min()!=bits[:,j].max()]
    order=np.argsort(rng.random((64,len(axes))),axis=1)
    r=bits[:,axes][:,order]
    def side(left,right):
        differs=left[:,None]!=right[None,:]
        assert differs.any(-1).all()
        return (1+differs.argmax(-1).max(1)).mean(1)
    cost=np.zeros(len(bits))
    cost[pos]=side(r[pos],r[~pos])
    cost[~pos]=side(r[~pos],r[pos])
    return cost.tolist()


def run(binary):
    codes=earlier('model')['tables']
    prior=dict(zip(codes,earlier('deletions')['weights'],strict=True))
    for reset in (False,True):
        plans=[]
        for y in codes:
            options=alternatives(y,codes,reset)
            current=[t for z,t in options]
            x=np.array(current)
            bits=(x[:,None]>>np.arange(20))&1
            pos=np.array([z!=y for z,t in options])
            rec=dict(y=y,worlds=options)
            if pos.any():
                cols=compress(bits)
                worlds=[dict(row=r.tolist(),label=int(v)) for r,v in zip(bits[:,cols],pos,strict=True)]
                proof=verify(binary,cols,worlds)
                weights=np.array([prior[t] for t in current])
                result=actions(bits,weights/weights.sum(),cols,pos,proof[0][0])
                rec.update(cols=cols,proof=proof,worst=proof[0][0],fixed=proof[1][0],
                           random=random_cost(bits,cols,pos,np.random.default_rng([y,86710,int(reset)])))
                for arm in ('off','on'):
                    trace=result[arm]['paths']
                    tree=tree_from_paths(trace,current,set(np.flatnonzero(pos)))
                    rec[arm]=dict(tree=tree,depth=list(map(len,trace)))
            else:
                blank=dict(tree=False,depth=[0]*len(options))
                rec.update(worst=0,fixed=0,random=[0]*len(options),off=blank,on=blank)
            plans.append(rec)
        key='reset' if reset else 'stable'
        print(key,len(plans),sum(len(p['worlds']) for p in plans),
              Counter((p['worst'],p['fixed']) for p in plans),flush=True)
        save(OUT/(key+'.json'),plans)


if __name__=='__main__':
    run(sys.argv[1])
