"""Build and freeze all experimental requests before scoring hidden responses."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import data
from fit import save
from induce import parse,source
from replicate import revise
from search import Catalogue
from .design import hypotheses,design

OUT = Path(__file__).parent/'results'


def banks(group):
    start,lo = {'primary':(85300,11),'replica':(85400,14)}[group]
    rng = np.random.default_rng(start)
    pool = [(a,b) for a,b in combinations(range(-lo-2,lo+3),2)
            if a*b and a!=-b and lo<=max(abs(a),abs(b))<=lo+2]
    rng.shuffle(pool)
    for s in range(start+1,start+9):
        pair = np.array([pool.pop() for _ in range(4)])
        for row in pair:
            rng.shuffle(row)
        yield s,np.column_stack([pair,np.ones(4,dtype=int)])*rng.choice([-1,1],(4,1))


def fit(bank,cat,x,y,points):
    expr,trace = parse(bank,x,y)
    grammar,aliases = revise(cat,expr)
    free,tied,known = hypotheses(cat,grammar,aliases['final'])
    plan = design(cat,free,tied,known,points)
    return dict(trace=trace,aliases=aliases,grammar=grammar,plan=plan)


def run(group):
    plans,raw = {},{}
    for s,abc in banks(group):
        bank = source(data.fit_inputs(s,abc),s)
        cat = Catalogue(bank,3)
        worlds = []
        for w in range(2):
            x,y,_,_ = data.past(s,w,abc)
            pools = data.pools(s,w)[:5]
            assert len(np.unique(pools.reshape(-1,3),axis=0))==320
            worlds.append(fit(bank,cat,x,y,pools[0]))
            raw.update({f'{s}_{w}_{k}':a for k,a in dict(x=x,y=y,pools=pools).items()})
        print(group,s,[(v['plan']['status'],v['plan'].get('disagreements')) for v in worlds],flush=True)
        plans[str(s)] = dict(source=bank,worlds=worlds)
    save(OUT/f'{group}_plans.json',plans)
    np.savez_compressed(OUT/f'{group}_history.npz',**raw)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for group in ('primary','replica'):
        run(group)
