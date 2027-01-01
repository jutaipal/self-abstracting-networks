"""Source data only. No composed task, no composition labels."""
from itertools import combinations
import numpy as np

CAL = tuple(range(84301, 84305))
TEST = tuple(range(84305, 84313))
N = 1536


def plan():
    rng = np.random.default_rng(84300)
    pool = [(a,b) for a,b in combinations([i for i in range(-7,8) if i],2) if a != -b]
    rng.shuffle(pool)
    for s in CAL+TEST:
        q = np.array([pool.pop() for _ in range(6)])
        for row in q:
            rng.shuffle(row)
        abc = np.column_stack((q,np.ones(6,dtype=int)))*rng.choice([-1,1],(6,1))
        p = rng.permutation(np.arange(1.,7.))**-1.5
        yield s,abc,p/p.sum()


def demonstrations(s,abc):
    rng = np.random.default_rng([s,11])
    for a,b,c in abc:
        x,y = rng.uniform(-3.,3.,(2,N))
        yield np.column_stack((x,y)), a*x+b*y+c*x*y
