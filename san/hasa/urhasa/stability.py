"""Block-robust code prices on a held-out portion of training history."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class BlockPrice:
    bits: tuple
    sse: tuple
    width: int

    @property
    def premium(self):
        return len(self.bits)*max(self.bits)-sum(self.bits)

    @property
    def worst_rmse(self):
        return (max(self.sse)/self.width)**.5

def measure(y,p,unit,blocks=4):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if (y.ndim!=1 or y.shape!=p.shape or not np.isfinite([y,p]).all()
        or not np.isfinite(unit) or unit<=0 or type(blocks)!=int or blocks<1
        or len(y)<blocks or len(y)%blocks):
        raise ValueError('need aligned finite equal-size blocks and positive precision')
    q=np.rint(y/unit)-np.rint(p/unit)
    if np.max(abs(q))>=2**60/len(y):raise OverflowError('Rice length')
    q=q.astype('int64').reshape(blocks,-1)
    a=np.where(q>=0,2*q,-2*q-1)
    bits=np.min([4+q.shape[1]*(1+k)+(a>>k).sum(1) for k in range(16)],axis=0)
    sse=((y-p).reshape(blocks,-1)**2).sum(1)
    return BlockPrice(tuple(map(int,bits)),tuple(map(float,sse)),q.shape[1])

def choose(rows,e,mode):
    """Same schema as the intrinsic trial plus held-training block diagnostics."""
    if mode not in ('native','mean','robust','strict','half'):
        raise ValueError(mode)
    def key(r):
        cost=r['native']+r['residual']
        if mode!='native':
            cost+=r['intrinsic']+sum(r['bits'])
            if mode in ('robust','strict'):cost+=r['premium']
            if mode=='half':cost+=r['premium']/2
        return cost,r['rmse'],r['seed']
    return min((r for r in rows if r['rmse']<=e and
        (mode!='strict' or r['worst']<=e)),key=key,default=None)
