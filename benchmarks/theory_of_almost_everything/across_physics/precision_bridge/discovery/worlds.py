"""Synthetic actuator experiments. Only this benchmark module knows the answer."""
from itertools import product
import numpy as np
from san.hasa.contradiction import Panel

FAMILIES = {"phase":7.4, "square":1.6}
SEEDS = list(range(74301,74309))


def response(family,x):
    if family=="phase":
        return np.sin(x/2)**2
    if family=="square":
        return x*x
    raise ValueError(family)


def settings(seed,family,k):
    # Index labels are arbitrary. The learner receives numeric columns only.
    gen = np.random.default_rng(seed)
    roles = gen.permutation(8)
    ids = tuple(sorted(map(int,roles[:k])))
    proxy = int(roles[2])
    def endpoints(n,alias):
        x = np.repeat(gen.uniform(.02,FAMILIES[family],n),8)
        # All columns equally balanced within each replicate group.
        z = gen.permuted(np.broadcast_to(np.arange(8)<4,(n,8,8)),axis=2)
        z = z.transpose(0,2,1).reshape(-1,8).astype(float)
        if alias:
            z[:,proxy] = z[:,ids[0]]
        y = response(family,x)*z[:,ids].prod(axis=1)
        i = gen.permutation(len(y))
        return Panel(x[i],z[i],y[i])
    d,c = endpoints(96,True),endpoints(36,False)
    alias = c.controls.copy()
    alias[:,proxy] = alias[:,ids[0]]
    tied = Panel(c.x,alias,c.y)
    bounds = np.array([(0.,FAMILIES[family])]+[(0.,1.)]*8)
    test = gen.uniform(*bounds.T,size=(256,9))
    assert not np.intersect1d(test[:,0],np.r_[d.x,c.x]).size
    assert not np.intersect1d(d.x,c.x).size
    return d,c,tied,bounds,ids,proxy,test


def worlds(ids):
    return list(product(["identity"] if len(ids)==1 else ["product","minimum"],
                        ["before","after"]))


def observe(family,ids,world,points):
    op,location = world
    x = points[:,0]
    zz = points[:,1:][:,ids]
    b = zz.min(axis=1) if op=="minimum" else zz.prod(axis=1)
    return response(family,b*x) if location=="before" else b*response(family,x)
