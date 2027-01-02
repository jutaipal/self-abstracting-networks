"""Numerical calibration only. No intervention data."""
from itertools import combinations
from pathlib import Path
import numpy as np
from fit import save
from sharing.simulator import history
from sharing.learn import fit
from paired.freeze import banks as paired
from exceptions.fit_new import banks as old

OUT=Path(__file__).parent/'results'


def keys(seq):
    return {tuple(sorted((a*c,b*c))) for s,abc in seq for a,b,c in abc}


def banks():
    rng=np.random.default_rng(87100)
    excluded=keys(old()) | keys(paired())
    pool=[(a,b) for a,b in combinations(range(-16,17),2)
          if a*b and a!=-b and max(abs(a),abs(b))>=13 and (a,b) not in excluded]
    rng.shuffle(pool)
    for s in range(87101,87105):
        abc=[]
        for i in range(4):
            a,b=pool.pop()
            c=int(rng.choice([-1,1]))
            abc.append([a*c,b*c,c])
        yield s,np.array(abc)


def run():
    results={}
    for s,abc in banks():
        samples,x,y,pools=history(s,abc)
        rec=fit(samples,x,y,pools[0],s)
        print(s,[p['status'] for p in rec['tests'].values()],flush=True)
        results[s]=dict(abc=abc.tolist(),fit=rec)
    OUT.mkdir(exist_ok=True)
    save(OUT/'fits.json',results)


if __name__=='__main__':
    run()
