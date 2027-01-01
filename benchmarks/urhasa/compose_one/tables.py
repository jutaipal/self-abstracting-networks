"""Prediction-only numerical method. No task generator or target oracle."""
from dataclasses import dataclass
from itertools import combinations_with_replacement, permutations, product
import numpy as np

from san.hasa.red_plenty import apply_kantorovich_continuous_mixer

MON = [c for k in range(1,4) for c in combinations_with_replacement(range(3),k)]
GRID = np.indices((4,)*3).reshape(3,-1).T


def design(points):
    return np.column_stack([points[:,m].prod(axis=1) for m in MON])


def fitted(rec,x,y):
    # Only SC terms. No dependence on the known generator family.
    z = 0
    for name,args,w in rec['sc_specs']:
        if round(w):
            if name=='pair_prod':
                z += round(w)*(x,y)[args[0]]*(x,y)[args[1]]
            elif name=='lin':
                z += round(w)*(x,y)[args[0]]
            else:
                raise ValueError(name)
    return z


@dataclass
class Library:
    coeff: np.ndarray
    mass: np.ndarray
    paths: list

    def select(self,pool):
        pred = design(pool)@self.coeff.T
        return int(np.argmax(1+np.count_nonzero(np.diff(np.sort(pred,axis=1)),axis=1)))

    def outputs(self,point,mode):
        v = self.coeff@design(point[None,:])[0]
        if mode=='bit':
            return (v>0).astype(int)
        if mode=='clipped':
            return np.clip(v,-128,127)
        return v


def compose(library,freq,mode='random'):
    wide = mode=='wide'
    ops = library['learned']
    data,masses,origin = [],[],[]

    def ports(n):
        return list(product(range(3),repeat=n) if wide else permutations(range(3),n))

    def record(y,w,path):
        data.append(y)
        masses.append(w)
        origin.append(path)

    for i in range(3):
        record(GRID[:,i],1/3,[i])
    for i,f in enumerate(ops):
        if not f['accepted']:
            continue
        for a,b in ports(2):
            record(fitted(f,GRID[:,a],GRID[:,b]),freq[i]/len(ports(2)),[i,a,b])
        if mode=='retrieval':
            continue
        for j,g in enumerate(ops):
            if not g['accepted']:
                continue
            triples = ports(3)
            for a,b,c in triples:
                u = fitted(g,GRID[:,a],GRID[:,b])
                z = GRID[:,c]
                for k,(l,r) in enumerate(((u,z),(z,u))):
                    record(fitted(f,l,r),freq[i]*freq[j]/(2*len(triples)),[i,j,k,a,b,c])
    vals,loc = np.unique(np.asarray(data),axis=0,return_inverse=True)
    groups = [[] for _ in vals]
    for i,v in zip(loc.ravel(),origin):
        groups[i].append(v)
    mat = design(GRID)
    solution,_,rank,_ = np.linalg.lstsq(mat,vals.T,rcond=None)
    coeff = np.rint(solution.T).astype(np.int64)
    # The numerical inversion is accepted only after an exact integer replay.
    assert rank==len(MON) and np.array_equal(coeff@mat.T,vals)
    return Library(coeff,np.bincount(loc.ravel(),weights=masses),groups)


class Partition:
    """Precompute what to emit for any single answer, prior to observing it."""
    def __init__(self,values,mass,mixer=None):
        self.values = values
        _,self.groups,self.sizes = np.unique(values,return_inverse=True,return_counts=True)
        g = self.groups
        self.flat = 1/self.sizes[g]
        self.pop = mass/np.bincount(g,weights=mass)[g]
        self.weights = dict(off=self.flat,historical=self.pop)
        if mixer is not None:
            self.weights['on'] = apply_kantorovich_continuous_mixer(mixer,self.flat,self.pop)
        for v in self.weights.values():
            assert np.allclose(np.bincount(g,weights=v),1.)

    def answer(self,label,method):
        ids = np.flatnonzero(self.values==label)
        return ids,self.weights[method][ids]
