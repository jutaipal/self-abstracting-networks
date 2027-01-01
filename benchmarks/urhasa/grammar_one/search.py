"""Generic bounded closure. The training pipeline supplies all productions."""
from collections import defaultdict
from itertools import product
import numpy as np

from san.hasa.urhasa.writer import _splits
from san.hasa.red_plenty import apply_kantorovich_continuous_mixer
from induce import BUDGET,operators,powers,score_tree


def design(x,mon):
    return np.column_stack([x[:,ix].prod(1) for ix in mon])


class Catalogue:
    def __init__(self,bank,n):
        lang = self.lang = operators(bank)
        self.mon = powers(n)
        # A lattice unisolvent up to total degree BUDGET+1.
        grid = self.grid = np.array([x for x in product(range(BUDGET+2),repeat=n)
                                     if sum(x)<=BUDGET+1])
        layers = [list(range(n))]
        vals = [grid]
        self.sizes = [0]*n
        for cost in range(1,BUDGET+1):
            layer,blocks = [],[]
            for op in lang.ops:
                for split in _splits(cost-1,op.arity):
                    args = [layers[d] for d in split]
                    dims = tuple(map(len,args))
                    axes = np.indices(dims).reshape(op.arity,-1)
                    v = op.apply(*(vals[d][:,a] for d,a in zip(split,axes)))
                    layer.extend((op.name,*children) for children in product(*args))
                    blocks.append(v)
            self.sizes.extend([cost]*len(layer))
            layers.append(layer)
            vals.append(np.column_stack(blocks))
        self.trees = [t for layer in layers for t in layer]
        self.index = {t:i for i,t in enumerate(self.trees)}
        self.sizes = np.array(self.sizes)
        values = np.concatenate(vals,axis=1)
        uniq,ix,codes = np.unique(values.T,axis=0,return_index=True,return_inverse=True)
        self.codes = codes.ravel()
        self.first = ix
        self.count = len(ix)
        a = design(grid,self.mon)
        self.coeff = np.rint(np.linalg.solve(a,uniq.T)).astype(np.int64).T
        assert np.array_equal(self.coeff@a.T,uniq)
        self.lookup = {row.tobytes():i for i,row in enumerate(uniq)}
        self.by_term = {t:int(c) for t,c in zip(self.trees,self.codes)}

    def ids(self,rows):
        return np.array([self.lookup[v.tobytes()] for v in np.asarray(rows,dtype=np.int64)])

    def predict(self,x,ids=None):
        coeff = self.coeff if ids is None else self.coeff[ids]
        return design(x,self.mon)@coeff.T

    def grammar(self,g):
        raw = np.fromiter((score_tree(g,t) for t in self.trees),float,count=len(self.trees))
        return raw,np.bincount(self.codes,weights=raw,minlength=self.count)


def choose(cat,prior,pool):
    pred = cat.predict(pool,np.flatnonzero(prior))
    splits = np.count_nonzero(np.diff(np.sort(pred,axis=1)),axis=1)
    return int(np.argmax(splits))


class Response:
    """All predictions and ranks depend only on the input and models."""
    def __init__(self,outputs,prior,red=None):
        _,classes = np.unique(outputs,return_inverse=True)
        g = self.groups = classes.ravel()
        self.size = np.bincount(g,weights=(prior>0))
        mass = np.bincount(g,weights=prior)
        self.flat = (prior>0)/np.maximum(1,self.size[g])
        self.pop = prior/np.where(mass[g]>0,mass[g],1.)
        self.weights = dict(off=self.flat,frequency=self.pop)
        if red is not None:
            self.weights['on'] = apply_kantorovich_continuous_mixer(red,self.flat,self.pop)
        for p in self.weights.values():
            assert np.allclose(np.bincount(g,weights=p),(self.size>0))

    def calibration(self,ids):
        # Sufficient statistics for the exact Brier loss over hidden functions.
        p = np.stack([self.flat,self.pop])
        n = np.bincount(self.groups[ids],minlength=len(self.size))
        hit = p[:,ids].sum(1)
        abst = (self.size[self.groups[ids]]==0).sum()
        return ((p*n[self.groups])@p.T-hit[None,:]-hit[:,None]+len(ids)+abst)/len(ids)

    def score(self,ids,arm):
        # IDs supply the answer class and the scoring target. No re-fitting.
        p = self.weights[arm]
        g = self.groups
        q = g[ids]
        count = self.size[q]
        peak = np.zeros(len(self.size))
        np.maximum.at(peak,g,p)
        top = (p>0)&(abs(p-peak[g])<1.e-12)
        tied = np.bincount(g,weights=top)
        exact = top[ids]/np.maximum(1,tied[q])
        hit = p[ids]
        return dict(exact=exact,unique=(count==1)&(hit>0),wrong_unique=(count==1)&(hit==0),
                    empty=count==0,ambiguous=count>1,covered=hit>0,candidates=count,
                    brier=1+np.bincount(g,weights=p*p)[q]-2*hit+(count==0),
                    log_bits=-np.log2(np.maximum(hit,1.e-12)),
                    confident_error=(peak[q]>=.9)*(1-exact))
