"""The generator owns the secrets. No solver or writer imports."""
from itertools import permutations, product, combinations_with_replacement
import numpy as np


def trials():
    return np.array([(i,j,side,*ports) for i,j in permutations(range(6),2)
                     for side in (0,1) for ports in permutations(range(3))])


def oracle(abc,tasks,points):
    # Independent, direct numerical evaluation with no expression builder.
    x,y,z = np.moveaxis(points[:,tasks[:,3:]],-1,0)
    a,b,c = abc[tasks[:,1]].T
    inner = a*x+b*y+c*x*y
    left,right = np.where(tasks[:,2],z,inner),np.where(tasks[:,2],inner,z)
    a,b,c = abc[tasks[:,0]].T
    return a*left+b*right+c*left*right


def coefficients(abc,tasks):
    # Each test law uses three distinct arguments exactly once. The eight cube
    # values uniquely recover the square-free coefficients by inclusion-exclusion.
    cube = np.array(list(product([0,1],repeat=3)))
    y = oracle(abc,tasks,cube)
    mask = (1<<np.arange(3)) @ cube.T
    y = y[np.argsort(mask)].copy()
    assert not y[0].any()
    for bit in (1,2,4):
        rows = np.flatnonzero(np.arange(8)&bit)
        y[rows] -= y[rows-bit]
    cols = []
    for d in (1,2,3):
        for ix in combinations_with_replacement(range(3),d):
            cols.append(y[sum(1<<i for i in ix)] if len(set(ix))==d else y[0])
    return np.stack(cols,axis=1)


def weights(p,tasks):
    out = {}
    reverse = np.empty_like(p)
    reverse[np.argsort(p)] = np.sort(p)[::-1]
    for name,q in [('stable',p),('uniform',np.ones(6)),('reversed',reverse)]:
        a = q[tasks[:,0]]*q[tasks[:,1]]
        out[name] = a/a.sum()
    return out


def experiments(seed):
    rng = np.random.default_rng([seed,22])
    values = rng.choice(33**3,8*64,replace=False)
    triples = np.array(np.unravel_index(values,(33,)*3)).T-16
    return triples.reshape(8,64,3)


def witnesses(seed):
    rng = np.random.default_rng([seed,91])
    return rng.integers(20,51,(32,5))*rng.choice([-1,1],(32,5))


def nested_truth(abc,tasks,points):
    first = oracle(abc,tasks,points[:,:3])
    # Reuse a genuine new operation as a subterm under an old one,
    # then under itself, on an independent set of large inputs.
    a,b,c = abc[0]
    z = points[:,3,None]
    context = a*first+b*z+c*first*z
    left,right = points[:,3,None], points[:,4,None]
    stack = np.stack([first,np.broadcast_to(left,first.shape),
                      np.broadcast_to(right,first.shape)],axis=-1)
    x,y,z = np.moveaxis(stack[:,np.arange(len(tasks))[:,None],tasks[:,3:]],-1,0)
    a,b,c = abc[tasks[:,1]].T
    inner = a*x+b*y+c*x*y
    left,right = np.where(tasks[:,2],z,inner),np.where(tasks[:,2],inner,z)
    a,b,c = abc[tasks[:,0]].T
    return first,context,a*left+b*right+c*left*right
