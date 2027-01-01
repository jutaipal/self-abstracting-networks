"""Plan using only masked observations. No simulator or held-out values."""
from pathlib import Path
from itertools import product
import json,sys,subprocess
import numpy as np
from fit import save
from .space import local_options,queries,worlds,labels,prior,requirements

OUT=Path(__file__).parent/'results'


def solver(binary,n,lab,mass):
    lines=[str(n)]+[f'{l} {m:.17g}' for l,m in zip(lab,mass,strict=True)]
    out=subprocess.run([binary],input=('\n'.join(lines)+'\n').encode(),stdout=subprocess.PIPE,check=True)
    return np.frombuffer(out.stdout,dtype=np.int8).reshape(3**n,3)


def build(x,pair,binary):
    q,seen=queries(x,pair)
    if q is None:
        return dict(status='incompatible pair support',seen=seen),{}
    bits,assign=worlds(x,pair,q)
    lab,sets=labels(assign)
    mass,cal=prior(x,q,bits)
    # Unrestricted product of independently unresolved bits. A column
    # is needed by every fixed design iff its flip can change the language.
    index=np.arange(len(lab))
    keep=[k for k in range(len(q)) if np.any(lab!=lab[index^(1<<k)])]
    cols=bits[:,keep].astype(np.int32)
    projection=cols@(1<<np.arange(len(keep)))
    rlab=np.zeros(1<<len(keep),int)
    rlab[projection]=lab
    assert (rlab[projection]==lab).all()
    reduced=np.bincount(projection,weights=mass)
    policy=solver(binary,len(keep),rlab,reduced)
    seq=3**np.arange(len(keep))
    # Archive every reachable node in both trees. Other counterfactual
    # subproblems are needed during optimisation only.
    compact=np.full_like(policy,-1)
    raw=dict(labels=rlab.astype(np.int16),mass=reduced,paths=compact)
    # Compact dictionary of admissible four-site requirements.
    keys=np.unique(np.concatenate(sets))
    enc=np.array([np.isin(keys,v) for v in sets])
    raw.update(keys=keys.astype(np.int32),sets=np.packbits(enc,axis=1))
    m=int(policy[-1,0])
    totals=[]
    for col in (1,2):
        # Re-evaluate every leaf and every certified stop.
        steps=np.zeros(len(rlab),int)
        z=np.full(len(rlab),len(policy)-1)
        codes=np.arange(len(rlab))
        for _ in range(m):
            compact[z]=policy[z]
            alive=policy[z,0]>0
            j=policy[z[alive],col]
            assert np.all(j>=0)
            z[alive]-=(2-((codes[alive]>>j)&1))*seq[j]
            steps[alive]+=1
        compact[z]=policy[z]
        assert np.all(policy[z,0]==0) and steps.max()==m
        assert len(set(zip(z,rlab)))==len(set(z))
        totals.append(dict(uniform=float(steps.mean()),red=float(reduced@steps)))
    rec=dict(status='ready',choices=len(q),fixed=len(keep),worst=m,
             questions=[[int(i),int(k)] for i,k in q],essential=keep,
             classes=len(sets),costs=totals,calibration=cal,seen=seen)
    return rec,raw


def run(binary):
    for group in ('severe','schedule','scattered','control'):
        obs=json.loads((OUT/f'{group}_input.json').read_text())
        raw,records={},{}
        for name,r in obs.items():
            x=np.asarray(r['visible'])
            rec,arrays=build(x,r['pair'],binary)
            raw.update({name+'_'+k:v for k,v in arrays.items()})
            records[name]=rec
        save(OUT/f'{group}_plans.json',records)
        np.savez_compressed(OUT/f'{group}_plans.npz',**raw)
        from collections import Counter
        print(group,Counter((r.get('choices'),r.get('fixed'),r.get('worst')) for r in records.values()),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
