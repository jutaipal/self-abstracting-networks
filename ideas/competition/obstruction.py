"""A loss-relevant contrast erased across a run of co-firing layers."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def problem():
    # Half are inactive. Among active rows one in 16 carries the rare contrast.
    common = np.repeat([0.,0.,1.,2.],16)
    contrast = .5*((np.arange(64)%16==0)-1/16)*(common>0)
    u,v = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    general = np.outer(common,u)
    detail = np.outer(contrast,v)
    return general+detail,general-.8*detail,np.outer(u,u),np.outer(v,v)


def layers(x,matrices):
    h = [x]
    for w in matrices:
        h.append(np.maximum(h[-1]@w,0.))
    return h


def gradients(x,y,matrices):
    h = layers(x,matrices)
    err = (h[-1]-y)/len(x)
    result = []
    for i in reversed(range(len(matrices))):
        delta = err*(h[i+1]>0)
        result.append(h[i].T@delta)
        err = delta@matrices[i].T
    return result[::-1]


def bridge(x,y,matrices):
    """Use the measured residual and unused channel of each intermediate state."""
    h = layers(x,matrices)
    residual = y-h[-1]
    # The first singular term solves the present rank-one correction.
    a,s,b = np.linalg.svd(np.linalg.pinv(x)@residual)
    gain = s[0]**(1/len(matrices))
    route = [a[:,0]]
    for hidden in h[1:-1]:
        route.append(np.linalg.svd(hidden,full_matrices=False)[2][-1])
    route.append(b[0])
    return [w+gain*np.outer(route[i],route[i+1]) for i,w in enumerate(matrices)]


def residual_access(h,residual):
    return np.linalg.norm(h@(np.linalg.pinv(h)@residual))**2/np.linalg.norm(residual)**2


def steps_to_half(m,eps,rate=.1):
    """Normalised loss 0.5*(1-product(theta))^2, all factors equally initialised."""
    x = eps
    for step in range(2_000_001):
        if x**m>=.5:
            return step
        x += rate*(1-x**m)*x**(m-1)
    raise RuntimeError('iteration limit')


def run():
    x,y,p,q = problem()
    with (ROOT/'obstruction.tsv').open('w') as f:
        writer = csv.writer(f,delimiter='\t',lineterminator='\n')
        writer.writerow(['depth','source_access','end_access','max_gradient',
                         'baseline_error','bridge_error','partial_min_error',
                         'steps_from_0.1','steps_from_0.05'])
        for m in range(2,7):
            start = [p.copy() for _ in range(m)]
            h = layers(x,start)
            r = y-h[-1]
            baseline = np.mean(np.sum(r*r,axis=1))
            final = bridge(x,y,start)
            def risk(w):
                return np.mean(np.sum((y-layers(x,w)[-1])**2,axis=1))
            partial = min(risk([final[j] if mask>>j&1 else p for j in range(m)])
                          for mask in range(1,2**m-1))
            writer.writerow([m,residual_access(x,r),residual_access(h[-1],r),
                             max(np.linalg.norm(g) for g in gradients(x,y,start)),
                             baseline,risk(final),partial,
                             steps_to_half(m,.1),steps_to_half(m,.05)])


if __name__=='__main__':
    run()
