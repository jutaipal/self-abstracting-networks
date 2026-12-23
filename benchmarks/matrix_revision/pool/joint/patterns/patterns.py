"""Row is the known feature, column the additional feature."""
import numpy as np
import pandas as pd
from pathlib import Path
names='G P1 P2 P3 P4 U V'.split()
def stats(x):
    z=x-x.mean(0)
    co=x.T@x
    u=z/np.sqrt((z*z).sum(0)+1e-12)
    return np.divide(co,x.sum(0)[:,None],out=np.zeros_like(co),where=x.sum(0)[:,None]!=0),u.T@u

def loss(x,y,t,v):
    # One-hot cell counts, sums and test errors by matrix products
    def cells(a,b):
        return np.stack([i.T@(j*b[:,None]) for i in [1-a,a] for j in [1-a,a]])
    counts=cells(x,np.ones(len(x)))
    sums=cells(x,y)
    pred=(sums+1e-8*y.mean())/(counts+1e-8)
    err=(cells(t,v*v)-2*pred*cells(t,v)+pred**2*cells(t,np.ones(len(t)))).sum(0)/len(t)
    return np.diag(err)[:,None]-err

def manual(x,y,t,v,i,j):
    def mse(id):
        k=x[:,i]+2*x[:,id]; l=t[:,i]+2*t[:,id]
        return sum(((v[l==c]-y[k==c].mean())**2).sum() for c in np.unique(k))/len(l)
    return mse(i)-mse(j)

def trial(seed):
    g=np.random.default_rng(seed)
    n=4096
    a=g.random(n*2)<.4
    p=np.eye(4)[g.integers(4,size=n*2)]*a[:,None]
    u=g.integers(2,size=n*2)
    v=u^(g.random(n*2)<.2)
    x=np.column_stack((a,p,u,v))
    overlap=(g.random((n*2,4))<.5)*a[:,None]
    # Independent conditional copies with the same marginal P(P_i|G) as partitions
    copies=(g.random((n*2,4))<.25)*a[:,None]
    out={}
    for label,k in [('partition',p),('copies',copies),('overlap',overlap)]:
        z=x.copy()
        z[:,1:5]=k
        co,corr=stats(z[:n])
        out[label+'_coverage']=co
        out[label+'_corr']=corr
        # residual sibling correlations conditional on G (subtract group means)
        d=np.column_stack((1.-a[:n],a[:n]))
        residual=z[:n]-d@((d.T@z[:n])/d.sum(0)[:,None])
        out[label+'_residual_corr']=stats(residual)[1]
    e=g.normal(size=len(x))
    for label,y in dict(general=2*a+u+v+e,
                        contrast=2*a+u+v+1.2*(p[:,0]-p[:,1])+e,
                        one=2*a+u+e,
                        xor=2*a+(u^v)+e,
                        null=g.permutation(2*a+u+v+e)).items():
        delta=loss(x[:n],y[:n],x[n:],y[n:])
        if seed==32001:
            for i,j in [(0,1),(1,0),(5,6)]:
                np.testing.assert_allclose(delta[i,j],manual(x[:n],y[:n],x[n:],y[n:],i,j),atol=1e-8)
        out[label+'_gain']=delta
        # Conditional on G, average within-state gains using test frequencies.
        cond=np.zeros_like(delta)
        for state in [0,1]:
            tr=a[:n]==state
            te=a[n:]==state
            cond+=te.mean()*loss(x[:n][tr],y[:n][tr],x[n:][te],y[n:][te])
        out[label+'_given_G']=cond
    return out

if __name__=='__main__':
    rows=[]
    for seed in range(32001,32033):
        for name,mat in trial(seed).items():
            for i,a in enumerate(names):
                for j,b in enumerate(names):
                    if a!=b: rows.append((seed,name,a,b,mat[i,j]))
    df=pd.DataFrame(rows,columns=['seed','matrix','known','added','value'])
    means=df.groupby(['matrix','known','added']).value.agg(['mean','std']).reset_index()
    means.to_csv('patterns.tsv',sep='\t',index=False,float_format='%.7g')
    sub=df.query("(known=='G' and added=='P1') or (known=='P1' and added in ['G','P2']) or (known=='U' and added=='V') or (known=='V' and added=='U')")
    sub.to_csv('edges.tsv',sep='\t',index=False,float_format='%.7g')
    print(sub.pivot_table(index='matrix',columns=['known','added'],values='value').round(4))
