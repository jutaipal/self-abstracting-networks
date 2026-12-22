"""Run OPENBLAS_NUM_THREADS=1 python pilot.py > raw.tsv. NumPy only."""
import numpy as np
import csv, sys

def trial(seed, perm):
    rng = np.random.default_rng(seed)
    # Each example activates one family and one subtype. Subtype 7 is unseen.
    # Four families have a real exception for subtype 0.
    general = np.array([4,-4,3,-3,2,-2,1,-1])
    effect = np.array([1,-1,-1,1,0,0,0,0])
    def sample(n, transfer=False):
        g = rng.integers(8,size=n)
        v = np.full(n,7) if transfer else rng.integers(7,size=n)
        return g,v,rng.standard_normal((n,96)) / np.sqrt(96)
    def banks(g,v,d):
        return np.eye(8)[g], np.c_[np.eye(64)[8*g+v],d]
    def truth(g,v,d):
        return general[g]+effect[g]*(v==0)
    fit,val,test,novel = sample(256),sample(256),sample(4096),sample(4096,True)
    y,h = [truth(*x)+rng.normal(size=256) for x in (fit,val)]
    if perm:
        y,h = rng.permutation(y),rng.permutation(h)
    O,N = banks(*fit)
    # Gradient iteration for the least squares alignment, stable by trace bound.
    A,B = O.T@O,O.T@N
    T = np.zeros_like(B)
    for _ in range(256):
        T += (B-A@T)/np.trace(A)
    assert np.max(abs(A@T-B)) < 1e-5
    R = N-O@T
    old = np.linalg.solve(A+np.eye(8),O.T@y)
    assert np.allclose(np.c_[O,R]@np.r_[old,np.zeros(N.shape[1])], O@old)
    # Invertible block shear gives identical predictions for arbitrary weights.
    b = np.arange(N.shape[1])/100
    for U,V in (banks(*test),banks(*novel)):
        assert np.allclose(U@(old+T@b)+(V-U@T)@b,U@old+V@b)
    for name in ('old','new','concat','project','split','reflow'):
        def design(x):
            u,v = banks(*x)
            if name=='old': return u
            if name=='new': return v
            return np.c_[u,v-u@T if name in ('project','reflow') else v]
        X,Z = design(fit),design(val)
        gram,c = X.T@X,X.T@y
        grid = (.01,.1,1,10,100,1000)
        best = np.inf
        for a in grid:
            for r in (grid if name in ('split','reflow') else (a,)):
                penalty = np.full(len(c),float(a))
                penalty[8:] = r
                w = np.linalg.solve(gram+np.diag(penalty),c)
                loss = np.mean((Z@w-h)**2)
                if loss < best:
                    best,weights,aa,rr = loss,w,a,r
        def pred(x): return design(x)@weights
        def mse(x): return np.mean((pred(x)-truth(*x))**2)
        g,v,d = test
        delta = pred((g,v*0,d))-pred((g,v*0+1,d))
        rare = np.mean((delta[g<4]-effect[g[g<4]])**2)
        null = np.mean(delta[g>=4]**2)
        nuisance = np.mean((pred(test)-pred((g,v,-d)))**2)/4
        yield seed,perm,name,aa,rr,mse(test),mse(novel),rare,null,nuisance

if __name__=='__main__':
    out = csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
    out.writerow('seed perm method lambda1 lambda2 iid transfer rare null nuisance'.split())
    for seed in range(61001,61017):
        for perm in (0,1):
            out.writerows(trial(seed,perm))
