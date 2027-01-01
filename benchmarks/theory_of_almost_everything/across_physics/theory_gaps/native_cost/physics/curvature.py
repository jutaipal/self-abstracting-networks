"""Exploratory follow-up allowing an arbitrary quadratic instrumental bias."""
from itertools import combinations
from functools import lru_cache
from pathlib import Path
from math import prod, lcm, gcd
import json
import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine

OUT=Path("out")
H=tuple(range(-9,10))


def weights(word):
    # Barycentric divided difference with unit total positive weight.
    den=[prod(x-y for y in word if x!=y) for x in word]
    raw=[lcm(*den)//j for j in den]
    w=[a//gcd(*raw) for a in raw]
    for degree in range(3):
        assert sum(t*x**degree for t,x in zip(w,word))==0
    assert sum(t*x**3 for t,x in zip(w,word))!=0
    return w,sum(t for t in w if t>0)


def main():
    data=np.loadtxt(OUT/"profiles.tsv",skiprows=1)
    table={h:data[data[:,0]==h,3] for h in H}
    def append(w,h):
        return w+(h,) if not w or w[-1]<h else None
    def score(w):
        if len(w)<4:
            return None
        a,d=weights(w)
        v=np.array(a)@np.stack([table[h] for h in w])/d
        low=min(.95*v.min(),1.05*v.min())
        high=max(.95*v.max(),1.05*v.max())
        return [0,low],[0,high]
    probes=Engine.probes((),{h:lambda w,h=h:append(w,h) for h in H},
                         {"third_difference":score},depth=4,limit=120000)
    p=Engine.design(["quadratic","phase"],probes,radius=30,max_readings=1)
    assert p.indices
    chosen=probes[p.indices[0]]
    x=chosen.word
    a,d=weights(x)
    # Cross-check every candidate with the determinant cofactor formula.
    ranked=[]
    for w in combinations(H,4):
        cof=np.array([(-1)**(i+1)*prod(s-r for r,s in combinations(w[:i]+w[i+1:],2))
                      for i in range(4)])
        v=cof@np.stack([table[h] for h in w])/cof[cof>0].sum()
        ranked.append((max(min(v),-max(v))*.95,w))
    assert abs(max(ranked)[0]-p.gap)<1.e-8
    # Confirm only after selection. Test independent geometries by height.
    from challenge import alternate
    grid=np.array([[alternate(cm,dx/1000,dt/1000) for cm in x]
                   for dx in range(-5,6) for dt in range(-20,21,5)])
    terms=grid*np.array(a)/d
    bounds=[]
    for lo,hi in [(terms.sum(axis=1).min(),terms.sum(axis=1).max()),
                  (terms.min(axis=0).sum(),terms.max(axis=0).sum())]:
        bounds.append([min(.95*lo,1.05*lo),max(.95*hi,1.05*hi)])
    z=dict(heights=x,numerators=a,denominator=d,n=len(ranked),passing=int(sum(z[0]>60 for z in ranked)),
           nominal=sum(c*table[h][4] for c,h in zip(a,x))/d,grid_gap=p.gap,
           finer_shared=bounds[0],finer_independent=bounds[1])
    print(json.dumps(z))
    (OUT/"curvature.json").write_text(json.dumps(z,indent=1)+"\n")


if __name__=="__main__":
    main()
