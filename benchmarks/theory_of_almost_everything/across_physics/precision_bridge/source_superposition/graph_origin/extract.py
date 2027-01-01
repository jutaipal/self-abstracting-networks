"""Recover a nuisance action from local tables and its graph-wide annihilator.
This module sees no distances, target curves, path labels or intended signs.
"""
from fractions import Fraction
from itertools import product
from math import gcd,lcm
from san.hasa.urhasa import UrHASA


def run_term(expression,x,y):
    if isinstance(expression,int):
        return (x,y)[expression]
    name,u,v = expression
    assert name=="d"
    return (run_term(u,x,y)-run_term(v,x,y))%5


def translate(observed):
    target = [("d",(x,y),(x-y)%5) for x,y in product(range(5),repeat=2)]
    pair = UrHASA.discover(observed,target,right_values=range(5))
    direction = pair.forward
    # Resolve each operation only when every admissible dictionary agrees.
    slopes,terms = {},{}
    for name in direction.rules:
        term = direction.write((name,0,1))
        k = (run_term(term,0,1)+2)%5-2
        if not all(run_term(term,x,y)==(x+k*y)%5 for x,y in product(range(5),repeat=2)):
            raise ValueError("no additive unit-input lift")
        terms[name],slopes[name] = term,k
    return dict(terms=terms,slopes=slopes,labels=direction.source_values,
                maps=direction.correspondences,questions=direction.questions(),core=len(direction.core(2)))


def action(edges,slopes):
    nodes = sorted({v for e in edges for v,name in e})
    return [[sum(slopes[name] for v,name in e if v==node) for e in edges] for node in nodes]


def kernel(rows):
    """Exact RREF including disconnected layouts, independent of graph shape."""
    a = [[Fraction(x) for x in r] for r in rows]
    width = len(a[0])
    pivots = []
    for j in range(width):
        k = len(pivots)
        i = next((i for i in range(k,len(a)) if a[i][j]),None)
        if i is None:
            continue
        a[i],a[k] = a[k],a[i]
        a[k] = [x/a[k][j] for x in a[k]]
        for i in range(len(a)):
            if i!=k and a[i][j]:
                a[i] = [x-a[i][j]*v for x,v in zip(a[i],a[k])]
        pivots.append(j)
    basis = []
    for free in sorted(set(range(width))-set(pivots)):
        v = [Fraction(i==free) for i in range(width)]
        for i,j in enumerate(pivots):
            v[j] = -a[i][free]
        m = lcm(*(x.denominator for x in v))
        z = [int(m*x) for x in v]
        factor = gcd(*z)*(1 if next(i for i in z if i)>0 else -1)
        basis.append(tuple(i//factor for i in z))
    return basis


def derive(edges,translation):
    return kernel(action(edges,translation["slopes"]))
