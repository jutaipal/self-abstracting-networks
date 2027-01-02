"""Exploratory robustness tests. See FOLLOWUP.md."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from core import Study,reduced

def spectrum(train,w,test):
    gram=sum(a*(x.T@x)/len(x) for a,(x,y) in zip(w,train))
    cov=sum(a*(x.T@y)/len(x) for a,(x,y) in zip(w,train))
    L=np.linalg.cholesky(gram+np.eye(len(gram)))
    U=np.linalg.solve(L,cov)
    a,d,b=np.linalg.svd(U,full_matrices=False)
    A=np.linalg.solve(L.T,a*d)
    x,y=test
    H=x@A
    contrib=np.sum(2*H*(y@b.T)-H**2,axis=0)/np.sum(y*y)
    v=np.cumsum(contrib)
    single,full=reduced(train,w)
    for j,B in [(0,single),(-1,full)]:
        np.testing.assert_allclose(v[j],1-np.sum((y-x@B)**2)/np.sum(y*y),atol=1e-11)
    return {str(r):v[r-1] for r in [1,2,4,8,16,32,64,128] if r<=len(v)}

def conditional(s,X,tr):
    # Remove depth and library complexity trends. The source now also sees
    # target QC. Use this only to probe confounding, never as a blinded predictor.
    R=[]
    for i,pair in enumerate(X):
        path=s.p/s.names[i]
        ind=np.load(path/'indices.npy',mmap_mode='r')
        ptr=np.load(path/'indptr.npy')
        assert np.all(np.diff(ptr)>0)
        detected=np.column_stack([np.add.reduceat(ind<s.n,ptr[:-1]),
             np.add.reduceat((ind>=s.n)&(ind<s.n+57000),ptr[:-1])]).astype(float)
        z=np.log1p(np.column_stack([s.depth[i],detected]))
        z=(z-z.mean(0))/z.std(0)
        u,v=np.triu_indices(z.shape[1])
        D=np.column_stack([np.ones(len(z)),z,z[:,u]*z[:,v]])
        Y=np.column_stack(pair)
        r=Y-D@np.linalg.lstsq(D,Y,rcond=None)[0]
        R.append(np.split(r,2,axis=1))
    w=s.weights(tr)
    scale=np.sqrt(np.tensordot(w,np.array([[np.mean(y*y,0) for y in R[i]] for i in tr]),axes=1))
    scale=np.maximum(scale,.1*np.median(scale,axis=1)[:,None])
    return [(x/scale[0],y/scale[1]) for x,y in R]

def diagnostics(s,save):
    rows=[]; curves=[]
    for strict in [0,1]:
        t=Study(s,'NE',strict)
        X,ix=t.panels('ends',[0,7])
        for m in (0,1):
            C=np.array([x[m].mean(0) for x in X])
            a,b=C[0],C[-1]
            u=np.linalg.norm(C-a,axis=1)
            v=np.linalg.norm(C-b,axis=1)
            for day,p,q in zip(t.days,u/(u+v),(C-a)@(b-a)/((b-a)@(b-a))):
                curves.append(dict(strict=strict,day=day,modality=['rna','atac'][m],ratio=p,projection=q))
    t=Study(s,'NE',0)
    for k,d in enumerate(t.times):
        tr,te=t.split(k)
        X,ix=t.panels(str(d),tr)
        for label,func in [('original',lambda:t.centred(tr,X)),('conditional',lambda:conditional(t,X,tr))]:
            R=func()
            for m in (0,1):
                S=spectrum([(R[i][m],R[i][1-m]) for i in tr],t.weights(tr),(R[k][m],R[k][1-m]))
                rows.append(dict(day=d,control=label,direction=['R_to_A','A_to_R'][m],**S))
    a=pd.DataFrame(rows)
    a.to_csv(save/'rank.tsv',index=False,sep='\t',float_format='%.10g')
    pd.DataFrame(curves).to_csv(save/'progress.tsv',index=False,sep='\t',float_format='%.10g')
    print(a.groupby(['control','direction']).mean().to_string())
    print('wins',a.assign(win=a['128']>a['1']).groupby(['control','direction']).win.sum())

def simulation(save):
    rows=[]
    for seed in range(24):
        rng=np.random.default_rng(29100+seed)
        for rank in [0,1,8]:
            # Same latent variables load on unrelated feature bases.
            A=rng.normal(size=(rank,32))/np.sqrt(8.)
            B=rng.normal(size=(rank,32))/np.sqrt(8.)
            def batch(n):
                z=rng.normal(size=(n,rank))
                return z@A+rng.normal(size=(n,32)),z@B+rng.normal(size=(n,32))
            r=spectrum([batch(1500)],[1],batch(1000))
            rows.append(dict(seed=seed,truth=rank,**r))
    a=pd.DataFrame(rows)
    print(a.groupby('truth').mean().to_string())
    a.to_csv(save/'simulation.tsv',index=False,sep='\t',float_format='%.10g')
if __name__=='__main__':
    root,save=map(Path,sys.argv[1:3])
    save.mkdir(parents=True,exist_ok=True)
    simulation(save)
    diagnostics(root,save)
