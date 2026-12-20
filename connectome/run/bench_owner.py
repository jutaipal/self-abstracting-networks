"""One-draw exact benchmark on known clique extensions. No recursive screening."""
import argparse,time,itertools,json
from pathlib import Path

import numpy as np
import extension_fast as old
import local_extension as le
import owner_counts as new

def run(animal, path, width, shuffled, reference, subset=0):
    a=np.load(Path('../data' if Path('../data').exists() else 'data')/(animal+'.npz'))['mat']>0
    e=[q for p in le.clique_seeds(a) for q in itertools.permutations(p)]
    for s in path:e=old.extend(a,e)[s]
    if subset:
        sets=sorted({tuple(sorted(p)) for p in e})
        pick=set(sets[:subset])
        e=[p for p in e if tuple(sorted(p)) in pick]
    mask=np.zeros_like(a)
    for p in e:mask[np.ix_(p,p)]=True
    if shuffled:a,_=old.shuffle(a,mask,np.random.default_rng(732),30*int(a.sum()))
    orders=le.parent_orders(e)
    t=time.perf_counter()
    h=new.deep_counts(a,e,orders,width)
    result=dict(animal=animal,path=path,width=width,shuffled=shuffled,ordered_parents=len(e),
                parents=len({tuple(sorted(p)) for p in e}),types=len(h),
                count=sum(h.values()),ownership_seconds=time.perf_counter()-t)
    if reference:
        t=time.perf_counter()
        r=old.deep_counts(a,e,orders,width)
        result['reference_seconds']=time.perf_counter()-t
        assert r==h
        result['exact']=True
        result['speedup']=result['reference_seconds']/result['ownership_seconds']
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--animal',choices=['worm','fly'],default='worm')
    p.add_argument('--path',type=int,nargs='*')
    p.add_argument('--width',type=int,choices=[1,2],default=2)
    p.add_argument('--shuffled',action='store_true')
    p.add_argument('--subset',type=int,default=0,help='pilot only: use first N parent sets')
    p.add_argument('--no-reference',action='store_true')
    a=p.parse_args()
    run(a.animal,a.path if a.path is not None else ([3,7] if a.animal=='worm' else [48,224]),
        a.width,a.shuffled,not a.no_reference,a.subset)
