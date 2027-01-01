"""Four new arithmetic banks, each with its own independent triple calibrations."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
import data
from fit import save
from exceptions.fit_new import banks as previous
from sharing.learn import fit
from sharing.simulator import history

OUT=Path(__file__).parent/'results'


def banks():
    seen={tuple(sorted((a*c,b*c))) for _,abc in previous() for a,b,c in abc}
    available=[(a,b) for a,b in combinations(range(-16,17),2) if a*b and a!=-b
               and max(abs(a),abs(b))>=13 and (a,b) not in seen]
    rng=np.random.default_rng(86800)
    rng.shuffle(available)
    for seed in range(86801,86805):
        rows=[]
        for _ in range(4):
            a,b=available.pop()
            c=int(rng.choice([-1,1]))
            rows.append([a*c,b*c,c])
        yield seed,np.array(rows)


def triple(seed,abc):
    rng=np.random.default_rng([seed,118])
    rules=[]
    for a,b in zip(rng.permutation(3),rng.permutation(3)):
        leaves=list(map(int,rng.choice(3,2,replace=False)))
        rules.append([leaves+['u'+str(a)],leaves+['u'+str(b)]])
    first=data.legal(rules,1)
    ts=first+data.legal(rules,2)
    rng.shuffle(ts)
    x,_,_=data.history_design(seed,0,len(first),len(ts))
    return fit(data.fit_inputs(seed,abc),x,data.oracle(abc,ts,x),data.pools(seed,0)[0],seed)


def run():
    out={}
    for seed,abc in banks():
        samples,x,y,pools=history(seed,abc)
        full=fit(samples,x,y,pools[0],seed)
        local=[triple(seed*10+h,np.delete(abc,h,axis=0)) for h in range(4)]
        out[str(seed)]=dict(abc=abc.tolist(),full=full,local=local)
        print(seed,[[r['status'] for r in record['tests'].values()] for record in [full,*local]],flush=True)
    save(OUT/'fits.json',out)


if __name__=='__main__':
    run()
