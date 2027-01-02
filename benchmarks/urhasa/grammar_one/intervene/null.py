"""Block permutation of actuator assignments and summary of actual discovery costs."""
from collections import Counter
import numpy as np
from fit import save
from .discover import read,OUT


def run():
    stats={}
    search=read('search')['devices']
    panels=read('interfaces')
    plans=read('plans')
    for mode in range(3):
        costs=[search[f'{seed}_{mode}_0']['runs'] for seed in panels]
        stats[mode]={key:float(np.mean([r[key]['total'] for r in costs]))
                     for key in costs[0] if key!='random'}
        stats[mode]['random']=float(np.mean([r['random'] for r in costs]))
        print(mode,stats[mode])
    perm={}
    with np.load(OUT/'targets.npz') as t:
        x,y=t['points'].T
        changed=x!=y
        for seed,panel in panels.items():
            home=panel['home']
            n=len(panel['transitions'][0])
            active=np.delete(np.arange(n),home)
            rng=np.random.default_rng([int(seed),87400])
            block=np.tile(np.arange(n),(1000,1))
            block[1:,active]=active[np.argsort(rng.random((999,len(active))),axis=1)]
            for reg in (0,1):
                key=f'{seed}_{reg}'
                cube=np.unpackbits(t['87102_'+key],axis=-1,count=20)
                # Each null replicate moves entire settings jointly for all
                # cases, questions and both directions. Preserve the home row.
                flag=np.zeros((len(block),len(x)),bool)
                for i,v in enumerate(y):
                    for s,q in plans[key][str(v)]['order']['off']:
                        flag[:,i]|=cube[i,block[:,s],q]!=(v>>q&1)
                tp=flag[:,changed].sum(1)
                fp=flag[:,~changed].sum(1)
                assert tp[0]==changed.sum() and fp[0]==0
                ba=(tp/changed.sum()+1-fp/(~changed).sum())*.5
                perm[key]=dict(hits=tp.tolist(),false=fp.tolist(),mean=float(ba[1:].mean()),
                               p=float(np.mean(ba>=ba[0])))
                print(key,perm[key]['mean'],perm[key]['p'])
    save(OUT/'controls.json',dict(search=stats,permutation=perm))


if __name__=='__main__':
    run()
