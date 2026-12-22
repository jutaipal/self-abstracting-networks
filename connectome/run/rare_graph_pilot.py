"""Disjoint graph components, compressed by exact multiplicity. Ranking pilot."""
import itertools,json
import numpy as np
from extension_fast import clique_counts
from graph_autoseed import decode
from replay_autoseed import screen
from excess_score import excess_numerator
from local_extension import normalizer,local_peaks
from overnight_counts import shoulders

def components():
    out=[]
    for pair in itertools.combinations_with_replacement((1,3,7,15),2):
        g=decode(pair)
        a=np.array([[(r>>i)&1 for i in range(6)] for r in g],bool)
        hist=clique_counts(a,[(0,1,2,3)],2)
        assert hist[pair]==1 and sum(hist.values())==3
        out.append((pair,hist))
    return out

def run(reps=32):
    blocks=components()
    keys=sorted(set().union(*(h for _,h in blocks)))
    matrix=np.array([[h.get(k,0) for k in keys] for _,h in blocks],np.int64)
    pairs=[p for p,h in blocks]
    norm=normalizer(4,tuple(itertools.permutations(range(4))))
    rows=[];draws=199
    for seed in range(9400,9400+reps):
        rng=np.random.default_rng(seed)
        noise=rng.poisson(3,size=(draws+1,len(blocks)))
        for mode,rare in [('separate',(7,7)),('adjacent',(1,7)),('two_rivals',(1,7)),('null',None)]:
            m=noise.copy()
            if rare:
                m[0,pairs.index((1,1))]+=300000
                m[0,pairs.index(rare)]+=30
                if mode=='two_rivals':m[0,pairs.index((1,3))]+=90
            h=m@matrix
            z=h*(draws+1)-h.sum(axis=0)
            s={p:excess_numerator(h[0,i],h[1:,i].sum(),draws) for i,p in enumerate(keys)}
            assert list(s.values())==z[0].tolist()
            old=set(local_peaks(s,4,norm))
            old_sh=shoulders(s,old,4,norm)
            new,sh,_=screen((),s)
            # Separate single-family max test across all observed and null keys.
            mx=z.max(axis=1)
            passed={p for p in keys if s[p]>0 and 20*int((mx>=s[p]).sum())<=draws+1}
            row=dict(seed=seed,mode=mode,observed=h[0].tolist(),null_sum=h[1:].sum(0).tolist(),
                     peak=sorted(new),shoulder=sorted(sh),legacy_peak=sorted(old),legacy_shoulder=sorted(old_sh),
                     gate=sorted(passed))
            rows.append(row)
    return dict(draws=draws,keys=keys,rows=rows)
if __name__=='__main__':print(json.dumps(run()))
