"""Evaluator-only preprocessor. The model receives the remaining edges alone."""
from pathlib import Path
import numpy as np,pandas as pd,sys
PATTERNS={'descent':[(('LPT27','LPT49'),('DNa10',)),(('DNa10',),('b3 MN','i1 MN','i2 MN'))],
          'turn':[(('DNp03',),('DNa15','DNb01')),(('DNp03','DNa15','DNb01'),('b3 MN','i1 MN'))]}
def remove(base,work):
    ids=np.load(work/'lookup.npy')
    b=pd.read_feather(base/'body-ann.feather',columns=['bodyId','type']).set_index('bodyId').loc[ids]
    g=np.load(work/'edges.npz');i,j,w,n=[g[k] for k in ['i','j','w','n']]
    drop=np.zeros(len(i),bool)
    for paths in PATTERNS.values():
        for left,right in paths:
            l,r=b.type.isin(left).to_numpy(),b.type.isin(right).to_numpy()
            assert l.sum()==2*len(left) and r.sum()==2*len(right)
            drop|=(l[i]&r[j])|(l[j]&r[i])
    np.savez(work/'masked.npz',i=i[~drop],j=j[~drop],w=w[~drop],n=n)
    print('Both directions removed',drop.sum())
if __name__=='__main__':remove(*map(Path,sys.argv[1:]))
