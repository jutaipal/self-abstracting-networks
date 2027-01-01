"""Loss reporting and numerical baseline independent of program search."""
from itertools import product, permutations
import numpy as np


def direct(memory,points):
    # Bypass the writer completely. Independently compose SC's numeric fits.
    def apply(rec,x,y):
        total = 0
        for kind,args,w in rec['sc_specs']:
            k = round(w)
            if k:
                assert kind in ('lin','pair_prod')
                v = (x,y)[args[0]] if kind=='lin' else x*y
                total = total+k*v
        return total

    # Stored numerical records use 'learned'. The symbolic adapter and
    # independent source replay provide the same features under 'evidence'.
    records = memory['learned'] if 'learned' in memory else memory['evidence']
    if 'learned' in memory and 'evidence' in memory:
        def features(rows):
            return [(r['sc_specs'],r['accepted']) for r in rows]
        if features(records) != features(memory['evidence']):
            raise ValueError('conflicting source records')
    ops = [r for r in records if r['accepted']]
    out = list(points.T)
    for f in ops:
        for x,y in permutations(points.T,2):
            out.append(apply(f,x,y))
        for g in ops:
            for x,y,z in permutations(points.T):
                t = apply(g,x,y)
                out.extend([apply(f,t,z),apply(f,z,t)])
    return np.unique(np.stack(out),axis=0)


def metrics(p,truth,w):
    hits = (p*truth).sum(axis=1)
    high = p.max(axis=1)
    valid = high>0
    top = (abs(p-high[:,None])<1.e-12) & valid[:,None]
    exact = (top*truth).sum(1)/np.maximum(1,top.sum(1))
    n = (p>0).sum(axis=1)
    cert = n==1
    right = cert & (hits>0)
    # Rank-one prediction is allowed to abstain. For scoring only, add a
    # separate "none" class for abstentions and out-of-family targets.
    miss = ~truth.any(axis=1)
    err = ((p-truth)**2).sum(axis=1)+(miss!=~valid)
    loss = -np.log2(np.clip(hits+(miss&~valid),1.e-12,1.))
    curves = dict(exact=exact,unique=right,wrong_unique=cert&~right,
                  ambiguous=n>1,empty=n==0,confident_error=(high>=.9)*(1-exact),
                  candidates=n,truth_mass=hits,brier=err,bits=loss,
                  entropy=-np.sum(p*np.log2(np.maximum(p,1.e-30)),axis=1))
    return {name:float(w@v) for name,v in curves.items()}


def paired(delta):
    signs = np.array(list(product((-1,1),repeat=len(delta))))
    return dict(mean=float(np.mean(delta)),wins=int((delta>1.e-12).sum()),
                losses=int((delta< -1.e-12).sum()),
                p=float((abs(signs@delta)>=abs(delta.sum())-1.e-12).mean()),
                differences=delta.tolist())


def average(records):
    if isinstance(records[0],dict):
        return {k:average([row[k] for row in records]) for k in records[0]}
    return float(np.mean(records))
