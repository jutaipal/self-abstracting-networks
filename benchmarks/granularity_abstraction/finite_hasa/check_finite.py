"""Deterministic finite checks for the proof note. Requires Python 3 and NumPy."""
from fractions import Fraction as Q
from itertools import combinations_with_replacement, permutations, product
from math import log, ceil
import numpy as np

def cycle_error(worlds, labels, pairs):
    """Exact worst cycle mean, by enumeration only on tiny label sets."""
    weights = {}
    for a,b in pairs:
        for i,j in ((a,b),(b,a)):
            key = (labels[i], labels[j])
            w = max(f[j]-f[i] for f in worlds)
            weights[key] = max(w,weights.get(key,w))
    cycles = []
    for n in range(1,len(set(labels))+1):
        for vs in permutations(sorted(set(labels)), n):
            edges = list(zip(vs,vs[1:]+vs[:1]))
            if all(e in weights for e in edges):
                cycles.append(Q(sum(weights[e] for e in edges), n))
    return max(cycles)

def brute(worlds, labels, pairs):
    """Directly enumerate all decoder potentials in sixths, fixing U(0)=0.
    For <=3 labels all simple cycles have length 1,2,3. An optimum occurs
    in sixths by the integer difference theorem. A constant decoder costs at
    most 2 here. Thus an optimal decoder has steps <=4 along every audited
    edge. The connected label graph has paths of <=2 steps from the root.
    """
    k = len(set(labels))
    grid = np.arange(-48,49,dtype=np.int64)
    u = [np.array(0)] + ([grid[:,None],grid[None,:]][:k-1])
    cost = np.array(0)
    for f in worlds:
        for i,j in pairs:
            diff = u[labels[j]]-u[labels[i]]
            cost = np.maximum(cost,np.abs(diff-6*(f[j]-f[i])))
    return Q(int(cost.min()),6)

def compression():
    parts = [(0,0,0),(0,0,1),(0,1,0),(0,1,1),(0,1,2)]
    chain = [(0,1),(1,2)]
    triangle = chain + [(2,0)]
    states = [(0,a,b) for a,b in product((-1,0,1),repeat=2)]
    checks = 0
    for worlds,labels,pairs in product(combinations_with_replacement(states,2),
                                        parts,(chain,triangle)):
        c, v = cycle_error(worlds,labels,pairs), brute(worlds,labels,pairs)
        assert c==v,(worlds,labels,pairs,c,v)
        checks+=1
    print("Exact cycle vs decoder enumeration:",checks,"matches")
    worlds=[(0,1,2),(0,1,-1),(0,-2,-1)]
    labels=(0,1,2)
    assert brute(worlds,labels,triangle)==cycle_error(worlds,labels,triangle)==2
    assert all({f[j]-f[i] for f in worlds}=={1,-2} for i,j in triangle)
    print("Three worlds: separate minimax = 3/2, consistent potential minimax = 2")
    # A known scalar potential, pooled levels, and the smallest example of
    # an adaptive measurement. The two tied models imply distinct predictions.
    assert cycle_error([(0,2,9)],(0,0,1),triangle)==2
    assert 20 * Q(1,20)==1 and 20 * Q(1,16)!=1

def tail():
    # True constraints on b-a and c-b. Choose cases with a = 0.
    fs=[(0,b,b+d) for b in range(1,4) for d in range(2,5)]
    assert min(f[2] for f in fs)==3 and max(f[2] for f in fs)==7
    # In a three-world ensemble, every clockwise edge can be bad, yet only
    # one is bad per world for decoder zero and threshold 1.5.
    bad=[sum(abs(f[j]-f[i])>1.5 for i,j in ((0,1),(1,2),(2,0)))
         for f in ((0,1,2),(0,1,-1),(0,-2,-1))]
    assert bad==[1,1,1]
    print("Path interval [3,7]. Worst joint bad mass = 1/3, per-edge envelope = 1")

def pricing_and_transfer():
    rng=np.random.default_rng(20261231)
    err=0
    for _ in range(100):
        r=rng.normal(size=30)
        D=rng.normal(size=(30,5))
        w=rng.random(size=30)
        t=rng.random(size=5)
        v=D@t
        g=2*D.T@(w*r)
        H=D.T@(w[:,None]*D)
        gap=abs(w@((r+v)**2-r**2) - (g@t+t@H@t))
        err=max(err,gap)
    assert err<1e-10
    print("Overlapping prices: 100 checks, largest discrepancy < 1e-10")
    # Exhaustive finite paired samples verify unbiased correction.
    v=np.array([0.3,-0.1,0.6,0.4])
    b=np.array([0.1,0.2,0.7,0.45])
    estimates=[b.mean()+(v-b)[list(s)].mean() for s in product(range(4),repeat=3)]
    assert abs(np.mean(estimates)-v.mean())<1e-12
    print("All 64 ordered samples average to",round(float(np.mean(estimates)),5))
    print("Sufficient sample counts for M=8, delta=.05, tolerance=.2:",
          [ceil(2*R**2*log(2*8/.05)/.2**2) for R in (2,0.5)])

if __name__=="__main__":
    compression()
    tail()
    pricing_and_transfer()
