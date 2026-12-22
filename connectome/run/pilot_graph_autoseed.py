"""Small paired comparison of neighbourhoods, not a significance test."""
from pathlib import Path
from collections import Counter
import itertools,json,time
import numpy as np
import extension_fast as fast
import local_extension as le
from overnight_counts import shoulders
from replay_autoseed import screen
from graph_autoseed import decode,key,classify
def pilot():
    data=np.load(Path('../data/fly.npz') if Path('../data/fly.npz').exists() else 'data/fly.npz')
    a=data['mat']>0
    seeds=list(le.clique_seeds(a))
    shared=sorted(set.intersection(*(set(p) for p in seeds)))
    mask=np.zeros_like(a)
    for p in seeds:mask[np.ix_(p,p)]=True
    steps=30*int(a.sum());rng=np.random.default_rng(731)
    hub,_=fast.shuffle(a,mask,rng,steps)
    h=fast.clique_counts(a,seeds,2)
    totals=Counter();draws=19
    for i in range(draws):
        b,_=fast.shuffle(hub,mask,rng,steps)
        totals.update(fast.clique_counts(b,seeds,2))
    scores={p:draws*v-totals[p] for p,v in h.items()}
    norm=le.normalizer(4,tuple(itertools.permutations(range(4))))
    old=set(le.local_peaks(scores,4,norm))
    sh=shoulders(scores,old,4,norm)
    start=time.perf_counter()
    new,extra,ties=screen((),scores)
    elapsed=time.perf_counter()-start
    patterns={p:(decode(p),(0,)*4+(2,)*len(p)) for p in h}
    assert (new,extra,ties)==classify(patterns,scores)
    print(json.dumps(dict(seed=731,draws=draws,steps=steps,cliques=seeds,shared=shared,
        labels=data['labels'][shared].tolist(),observed=len(h),unrooted=len({key(decode(p)) for p in h}),
        old_peaks=sorted(old),old_shoulders=sorted(sh),strict_peaks=sorted(new),
        strict_shoulders=sorted(extra),ties=sorted(ties),index_seconds=elapsed,
        counts=[[p,h[p],totals[p]] for p in sorted(h)])))
if __name__=='__main__':pilot()
