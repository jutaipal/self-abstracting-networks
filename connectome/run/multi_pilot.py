"""Paired disjoint component controls. Fixed max test across all keys."""
import argparse,json
import numpy as np
from multi_shoulder import diagnose,screen
from rare_graph_pilot import components

def run(first,reps,draws):
    blocks=components()
    pairs=[p for p,h in blocks]
    keys=sorted(set().union(*(h for _,h in blocks)))
    mat=np.array([[h.get(k,0) for k in keys] for _,h in blocks],np.int64)
    target=(1,7)
    for seed in range(first,first+reps):
        rng=np.random.default_rng(seed)
        noise=rng.poisson(3,size=(draws+1,len(blocks)))
        spill=rng.binomial(300000,0.0001,size=draws+1)
        partial=rng.binomial(spill,0.5)
        for mode in ('same','opposite','weak','common_only','null','spill','half_spill','matched_spill','matched_plus'):
            m=noise.copy()
            if mode!='null':
                m[0,pairs.index((1,1))]+=300000
                m[0,pairs.index((7,7) if mode=='opposite' else (1,3))]+=90
            if mode in ('same','opposite','matched_plus','weak'):
                m[0,pairs.index(target)]+=10 if mode=='weak' else 30
            if mode in ('spill','half_spill','matched_spill','matched_plus'):
                # A common mechanism generates rare-looking variants instead of exact copies.
                m[0,pairs.index((1,1))]-=spill[0]
                m[0,pairs.index(target)]+=spill[0]
                if mode!='spill':m[1:,pairs.index(target)]+=(partial if mode=='half_spill' else spill)[1:]
            h=m@mat
            z=h*(draws+1)-h.sum(axis=0)
            s=dict(zip(keys,z[0].tolist()))
            mx=z.max(axis=1)
            gate={p for p in keys if s[p]>0 and 20*int((mx>=s[p]).sum())<=draws+1}
            pk,sh,_=screen((),s)
            extra=diagnose((),s,gate)
            yield dict(seed=seed,mode=mode,draws=draws,gate=target in gate,
                original=target in gate and (target in pk or target in sh),
                rescued=any(e['path']==target for e in extra),any_extra=bool(extra),
                any_gate=bool(gate),target_z=s[target],rival_z=[s[(1,1)],s[(7,7) if mode=='opposite' else (1,3)]],
                target_observed=int(h[0,keys.index(target)]))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--first',type=int,default=12000);ap.add_argument('--seeds',type=int,default=128)
    ap.add_argument('--draws',type=int,default=199)
    a=ap.parse_args()
    if a.seeds<1 or a.draws<19:ap.error('need positive seeds and >=19 draws')
    for r in run(a.first,a.seeds,a.draws):print(json.dumps(r))
