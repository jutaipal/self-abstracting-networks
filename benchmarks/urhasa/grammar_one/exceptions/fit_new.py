"""Freeze independent urH-ASA and SC fits before the quartet interventions."""
from itertools import combinations
import numpy as np
from fit import save
from sharing.simulator import history
from sharing.learn import fit
from .rules import OUT


def banks():
    rng=np.random.default_rng(86400)
    choices=[(a,b) for a,b in combinations(range(-16,17),2) if a*b and a!=-b
             and 13<=max(abs(a),abs(b))<=16]
    rng.shuffle(choices)
    for s in range(86401,86409):
        abc=[]
        for _ in range(4):
            a,b=choices.pop()
            c=int(rng.choice([-1,1]))
            if rng.integers(2):
                a,b=b,a
            abc.append([a*c,b*c,c])
        yield s,np.array(abc)


def run():
    result={}
    for s,abc in banks():
        sample,x,y,pools=history(s,abc)
        record=fit(sample,x,y,pools[0],s)
        result[str(s)]=dict(coefficients=abc.tolist(),fit=record)
        print(s,[t['status'] for t in record['tests'].values()],flush=True)
    save(OUT/'frozen.json',result)


if __name__=='__main__':
    run()
