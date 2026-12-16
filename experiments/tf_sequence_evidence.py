"""Synthetic paired sequence/context evidence benchmark. No real biological data.
Run: OPENBLAS_NUM_THREADS=1 python tf_sequence_evidence.py
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.stats import t
from sklearn.linear_model import Lasso
from pathlib import Path
P=48; K=24; beta=np.r_[1.5/(np.arange(K)+1)**.12,np.zeros(P-K)]

def sample(rng,n,c,gamma,balanced=False):
    # fixed population scaling; correlated sequence motif-affinity proxies
    z=.8*rng.normal(size=(n,P))+.6*rng.normal(size=(n,12))[:,np.arange(P)%12]
    S=(np.maximum(z-.8,0)-.120207)/.3373
    p=np.full(P,.5) if balanced else .7/(np.arange(P)+1)**.85
    A=(rng.random((c,P))<p)*rng.uniform(.5,1.5,(c,P))
    signal=(S*beta)@A.T
    Y=signal+(S@gamma)[:,None]+rng.normal(0,2,(n,c))
    # remove intercepts for each context in the per-sequence coefficient estimate
    B=np.linalg.lstsq(S-S.mean(0),Y-Y.mean(0),rcond=None)[0].T
    return S,A,Y,signal,B

def diagonal(A,B,perm):
    x=A[:,perm]-A[:,perm].mean(0); y=B-B.mean(0); ss=(x*x).sum(0)
    w=np.divide((x*y).sum(0),ss,out=np.zeros(P),where=ss>1e-10)
    v=((y-x*w)**2).sum(0)/(len(A)-2)
    se=np.sqrt(np.divide(v,ss,out=np.full(P,np.inf),where=ss>1e-10))
    return w,2*t.sf(abs(w)/np.maximum(se,1e-12),len(A)-2)

def holm(p):
    keep=[]
    for i,j in enumerate(np.argsort(p)):
        if p[j]>.05/(len(p)-i):break
        keep.append(j)
    return np.array(keep,int)

def run(seed,c,case):
    rng=np.random.default_rng(seed);g=np.zeros(P)
    if case=='bias':g[K:]=rng.uniform(.25,.55,P-K)*rng.choice([-1,1],P-K)
    S,A,Y,F,B=sample(rng,192,c,g); Sv,Av,Yv,Fv,Bv=sample(rng,192,c,g)
    St,At,Yt,Ft,_=sample(rng,192,64,g); Sb,Ab,Yb,Fb,_=sample(rng,192,64,g,True)
    aa=np.r_[A,Av];bb=np.r_[B,Bv];models={};ident=np.arange(P)
    def add(name,w): models[name]=(w,bb.mean(0)-aa.mean(0)@w)
    for name,perm,validate in [('matched_all',ident,False),('matched_confirm',ident,True),('shuffled_confirm',rng.permutation(P),True)]:
        d,p=diagonal(A,B,perm);v,pv=diagonal(Av,Bv,perm);cand=np.flatnonzero(p<.10)
        keep=cand[holm(np.where(d[cand]*v[cand]>0,pv[cand]/2,1.0))] if validate else ident
        d,_=diagonal(aa,bb,perm);w=np.zeros((P,P));w[perm[keep],keep]=d[keep];add(name,w)
    add('sequence_only',np.zeros((P,P)))
    def fit(a,b,lam,mode):
        x=a-a.mean(0);z=b-b.mean(0)
        if mode=='ridge':return np.linalg.solve(x.T@x+lam*np.eye(P),x.T@z)
        return np.column_stack([Lasso(alpha=lam,max_iter=1500,tol=1e-4).fit(x,z[:,j]).coef_ for j in range(P)])
    for mode,grid in [('ridge',np.geomspace(.01,10,9)),('lasso',np.geomspace(.001,.1,9))]:
        losses=[]
        for lam in grid:
            w=fit(A,B,lam,mode);pr=Sv@(B.mean(0)+(Av-A.mean(0))@w).T
            losses.append(np.mean((Yv-pr)**2))
        add(mode+'_allpairs',fit(aa,bb,grid[np.argmin(losses)],mode))
    models['oracle']=(np.diag(beta),g)
    for name,(w,b) in models.items():
        d=np.diag(w);nz=abs(d[:K])>1e-8
        yield dict(seed=seed,contexts=c,case=case,method=name,exact=nz.sum(),tail=np.count_nonzero(nz[12:]),false=np.count_nonzero(abs(w)>1e-8)-nz.sum(),tail_accurate=np.mean(abs(d[12:24]-beta[12:24])<=.25*beta[12:24]),mse=np.mean((Yt-St@(b+At@w).T)**2),balanced_mse=np.mean((Yb-Sb@(b+Ab@w).T)**2),balanced_mechanism_mse=np.mean((Fb-Sb@(Ab@w).T)**2),tail_seen_both=np.sum((A[:,12:24].sum(0)>0)&(Av[:,12:24].sum(0)>0)))
if __name__=='__main__':
    out=Path(__file__).parent;rows=[]
    for c in [24,96]:
        for case in ['clean','bias']:
            for i in range(8):rows.extend(run(16122026+i,c,case))
            pd.DataFrame(rows).to_csv(out/'tf_sequence_runs.tsv',sep='\t',index=False)
    df=pd.DataFrame(rows);s=df.groupby(['contexts','case','method']).mean(numeric_only=True).drop(columns='seed');s.to_csv(out/'tf_sequence_summary.tsv',sep='\t');print(s.round(3).to_string())
