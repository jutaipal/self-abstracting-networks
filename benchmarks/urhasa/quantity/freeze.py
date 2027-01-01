"""Discover programs on training data only. Record counterfactual fits and cost."""
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from san.hasa.urhasa.quantity import learn
from terrain import SEEDS, SEEN, rows, digest, VOCAB


def features(x):
    return np.stack([np.bincount(r,minlength=VOCAB) for r in x])


def ridge(x,y):
    a = features(x)
    centered = a-a.mean(0)
    b = np.eye(3)[y]
    coef = np.linalg.solve(centered.T@centered+np.eye(VOCAB),centered.T@b)
    return np.vstack([coef, b.mean(0)-a.mean(0)@coef])


def discover(seed):
    output = {}
    x,y,_ = rows(seed,'train')
    output['hash'] = digest(x,y)
    output['ridge'] = ridge(x,y).tolist()
    rng = np.random.default_rng([seed,317])
    group = np.arange(len(y)).reshape(-1,2,len(SEEN))
    i = np.arange(len(group))
    one = group[i,rng.integers(0,2,len(group))].ravel()
    both = group[rng.permutation(i)[:len(i)//2]].ravel()
    base = group[:,:,:4].ravel()

    def record(name,a,b,bridge=True):
        start = perf_counter()
        f,stats = learn(a,b,bridge=bridge)
        output[name] = dict(stats=stats,n=len(a),digest=digest(a,b),
                            seconds=perf_counter()-start,
                            program=f.describe() if f and bridge else None)
        return f

    writer = record('writer',x,y)
    direct = record('direct',x,y,False)
    for name,ix in [('one',one),('both',both),('ungrounded',base)]:
        xs = [x[j] for j in ix]
        record(name,xs,y[ix])
        record(name+'_direct',xs,y[ix],False)
    for name in ('first','null'):
        a,b,_ = rows(seed,'train',name)
        record(name,a,b)
        if name=='null':
            rng = np.random.default_rng([seed,518])
            shuffled = b[group].copy()
            flip = rng.integers(0,2,len(group)).astype(bool)
            shuffled[flip] = shuffled[flip,::-1]
            record('random_orientation',a,shuffled.ravel())
    output['max_rss_kib'] = resource.getrusage(0).ru_maxrss
    return output,writer,direct


if __name__=='__main__':
    for seed in SEEDS:
        record,_,_ = discover(seed)
        Path(f'results/{seed}_program.json').write_text(json.dumps(record,indent=1)+'\n')
        print(seed,[(k,v['stats']['solutions']) for k,v in record.items() if isinstance(v,dict)])
