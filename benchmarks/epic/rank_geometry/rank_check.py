"""Exact finite enumeration up to floating-point arithmetic. No competition data."""
import itertools as it
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

def metrics(y,p):
    keep=y>0
    ap=average_precision_score(keep,p) if keep.any() else 0.
    if keep.sum()<2 or np.ptp(y[keep])==0 or np.ptp(p[keep])==0:return ap,0.
    a,b=[rankdata(z[keep],method='dense') for z in (y,p)]
    return ap,np.corrcoef(a,b)[0,1]

def enumeration():
    # Independent {0,1,2,3} counts. Each row is a probability vector.
    x=np.array([-1.4,-.5,.3,.9])
    aligned=np.exp(x[:,None]*np.arange(4))
    aligned/=aligned.sum(1,keepdims=True)
    # Reverse only the conditional distribution of positive counts.
    rev=aligned[::-1,1:]
    conflict=np.column_stack((aligned[:,0],rev/rev.sum(1,keepdims=True)*(1-aligned[:,:1])))
    ys=np.array(list(it.product(range(4),repeat=4)))
    weights=np.stack([P[np.arange(4),ys].prod(1) for P in (aligned,conflict)])
    assert np.allclose(weights.sum(1),1)
    orders=np.array(list(it.permutations(range(4))))
    scores=np.array([weights@np.array([metrics(y,o) for y in ys]) for o in orders])
    assert np.allclose(scores[0,0],scores[:,0].max(0))
    assert scores[0,1,0]==scores[:,1,0].max() and scores[-1,1,1]==scores[:,1,1].max()
    for i,scenario in enumerate(['aligned','conflict']):
        for which,j in [('ascending',0),('descending',-1)]:
            print(scenario,which,*scores[j,i])
    print('checked',len(orders),'orders and',len(ys),'outcomes')

if __name__=='__main__':enumeration()
