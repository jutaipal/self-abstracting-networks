"""SC and urH-ASA numerical readers. Training pulses use only three operations."""
from itertools import combinations
from pathlib import Path
import numpy as np
from fit import save
from sharing.learn import fit
from sharing.simulator import history,scalar
from sharing.check_blind import hidden
from paired.freeze import triple
from intervene.freeze import keys,banks as recent,paired,old

OUT=Path(__file__).parent/'results'


def banks():
    previous=keys(recent())|keys(paired())|keys(old())
    pool=[(a,b) for a,b in combinations(range(-16,17),2)
          if a*b and a!=-b and max(abs(a),abs(b))>=13 and (a,b) not in previous]
    rng=np.random.default_rng(88100)
    rng.shuffle(pool)
    for s in range(88101,88106):
        bank=[]
        for _ in range(3 if s==88101 else 4):
            a,b=pool.pop()
            c=int(rng.choice([-1,1]))
            bank.append((a*c,b*c,c))
        yield s,np.array(bank)


def pulse(abc,req,g,state,buttons,fallback):
    # Intervene on the ordinary device. Each active button sends one
    # toggle to its attached register before the single scalar readout.
    copy=list(state)
    for j in buttons:
        copy[g[j]]=1-copy[g[j]]
    return scalar(abc,req,g,copy,None,fallback)


def ordinary(seed,abc,record):
    rng=np.random.default_rng([seed,32])
    rows=[]
    for g,state in hidden(3):
        for i in range(3):
            req=record['tests']['u'+str(i)]
            j,k=sorted(set(range(3))-{i})
            order=[(),(j,),(k,),(j,k)]
            rows.append([i]+[pulse(abc,req,g,state,b,int(rng.integers(3))) for b in order])
    rng.shuffle(rows)
    return rows


def run():
    OUT.mkdir(exist_ok=True)
    fits={}
    for s,abc in banks():
        if len(abc)==3:
            r=triple(s,abc)
            save(OUT/'ordinary.json',ordinary(s,abc,r))
        else:
            samples,x,y,pools=history(s,abc)
            r=fit(samples,x,y,pools[0],s)
        fits[s]=dict(abc=abc.tolist(),fit=r)
        print(s,[t['status'] for t in r['tests'].values()],flush=True)
    save(OUT/'fits.json',fits)


if __name__=='__main__':
    run()
