"""Tree basis and cross-replicate shrinkage for arbitrary real feature matrices."""
import numpy as np
from scipy.linalg import solve_triangular

def tree(size, order=None):
    """Coarse sum then binary contrasts, grouped by depth and without truncation."""
    if size<1:
        raise ValueError('empty tree')
    order=np.arange(size) if order is None else np.asarray(order)
    if not np.array_equal(np.sort(order),np.arange(size)):
        raise ValueError('invalid permutation')
    cols=[np.ones(size)]
    depths=[0]
    nodes=[order]
    depth=1
    while nodes:
        children=[]
        for node in nodes:
            if len(node)<2:
                continue
            left,right=np.array_split(node,2)
            v=np.zeros(size)
            v[left]=1/len(left)
            v[right]=-1/len(right)
            cols.append(v)
            depths.append(depth)
            children.extend([left,right])
        nodes=children
        depth+=1
    return np.column_stack(cols),np.array(depths)

def whiten(gram,T):
    """Ordered Gram-Schmidt in a pilot metric, keeping every prefix span."""
    L=np.linalg.cholesky(T.T@gram@T)
    return solve_triangular(L,T.T,lower=True).T

def evidence(scores):
    """Return cross energy, noise energy of the mean and the mean's squared norm."""
    k=len(scores)
    if k<2:
        raise ValueError('need at least two replicates')
    mean=np.mean(scores,axis=0)
    total=mean@mean
    noise=np.sum((scores-mean)**2)/(k*(k-1))
    return float(total-noise),float(noise),float(total)

def replicate(gram,moments,T,groups):
    # Pilot features alone determine the metric. Each fresh fold supplies one score.
    U=whiten(gram,T)
    scores=moments@U
    weights=np.zeros(len(groups))
    log=[]
    for group in dict.fromkeys(groups):
        ix=np.asarray(groups)==group
        signal,noise,total=evidence(scores[:,ix])
        mult=max(0.,signal/total) if total>0 else 0.
        weights[ix]=mult
        log.append([group,int(ix.sum()),signal,noise,total,mult])
    return U@(weights*scores.mean(0)),log
