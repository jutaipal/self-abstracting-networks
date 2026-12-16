"""Correlated evidence and selective sharing in a Gaussian matrix-memory model."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.stats import norm
from pathlib import Path
from itertools import combinations
D=32; V=15
EDGES=[(3*l+i,3*(l+1)+j) for l in range(4) for i in range(3) for j in range(3)]+[(i,i+6) for i in range(9)]
E=len(EDGES); N=np.maximum(10,np.rint(2600*np.arange(1,E+1)**-1.25)); P=N/N.sum()
def unit(x): return x/max(np.linalg.norm(x),1e-12)
def top(m):
 u,s,v=np.linalg.svd(m,full_matrices=False);return u[:,0],v[0]
def lead(a):return np.linalg.eigh(a)[1][:,-1]
def holm(p):
 out=[]
 for i,j in enumerate(np.argsort(p)):
  if p[j]>.05/(len(p)-i):break
  out.append(j)
 return out

def query_test():
 # Eight correlated measurements, plus four independent measurements.
 rng=np.random.default_rng(99031);rows=[];d=64;m=12;reps=12000;lam=16.
 for rho in (0.,.5,.9,.99):
  C=np.eye(m);C[:8,:8]=rho;np.fill_diagonal(C,1)
  L=np.linalg.cholesky(C);x=rng.normal(size=(reps,m,d));x=np.einsum('ij,rjd->rid',L,x);x[:,:,0]+=np.sqrt(lam)
  for name,w in [('equal',np.ones(m)),('innovation_gls',np.linalg.solve(C,np.ones(m))),('independent_subset',np.r_[1.,np.zeros(7),np.ones(4)])]:
   q=np.einsum('m,rmd->rd',w,x);a=q[:,0]**2/(q*q).sum(1);eff=lam*w.sum()**2/(w@C@w)
   rows.append(dict(rho=rho,method=name,effective_lambda=eff,alignment=a.mean(),approx=eff/(eff+d)))
 return pd.DataFrame(rows)

def bases(A,weights,local=False):
 cov=np.zeros((V,D,D))
 for k,(i,j) in enumerate(EDGES):
  if local:
   u,v=top(A[k]);cov[i]+=weights[k]*np.outer(u,u);cov[j]+=weights[k]*np.outer(v,v)
  else:cov[i]+=weights[k]*A[k]@A[k].T;cov[j]+=weights[k]*A[k].T@A[k]
 return np.array([lead(c) for c in cov])
def update(A,U,w):
 cov=np.zeros((V,D,D))
 for k,(i,j) in enumerate(EDGES):
  a=A[k]@U[j];b=A[k].T@U[i];cov[i]+=w[k]*np.outer(a,a);cov[j]+=w[k]*np.outer(b,b)
 return np.array([lead(c) for c in cov])
def options(A,U,local):
 out=[]
 for k,(i,j) in enumerate(EDGES):
  u,v=U[i],U[j];out.append([local[k],np.outer(u,unit(A[k].T@u)),np.outer(unit(A[k]@v),v),np.outer(u,v)])
 return np.array(out)
def fit(A,B,mode,steps=20):
 local=np.array([np.outer(*top(m)) for m in A]);U=bases(A,N)
 if mode=='local':return local
 if mode=='pooled':steps=0
 if mode=='balanced': U=bases(A,np.sqrt(N))
 if mode=='selective':
  # Soft screening weights for exploration, not acceptance.
  for t in range(steps):
   opts=options(A,U,local);z=np.sqrt(N[:,None])*np.einsum('kijd,kjd->ki',opts,B)
   best=np.max(z[:,1:]**2,axis=1);own=z[:,0]**2
   w=1/(1+np.exp(np.clip((own-best-2)/4,-40,40)))
   w*=1/(1+np.exp(np.clip((4-best)/4,-40,40)))
   U=update(A,U,np.sqrt(N)*w)
 else:
  for t in range(steps):U=update(A,U,np.sqrt(N) if mode=='balanced' else N)
 opts=options(A,U,local);z=np.einsum('kijd,kjd->ki',opts,B);return opts[np.arange(E),np.argmax(abs(z),axis=1)]
def run(seed,case):
 rng=np.random.default_rng(seed);U=np.array([unit(x) for x in rng.normal(size=(V,D))]);T=np.zeros((E,D,D));priv=np.zeros(E,bool)
 for k,(i,j) in enumerate(EDGES[:36]):
  priv[k]=case=='unrelated' or (k in (11,19,27,34) if case=='clean' else k in (0,4,8,9,13,17,19,27,34))
  u=unit(rng.normal(size=D)) if priv[k] else U[i];v=unit(rng.normal(size=D)) if priv[k] else U[j];T[k]=np.outer(u,v)
 A,B,C=[T+rng.normal(size=T.shape)/np.sqrt(N[:,None,None]) for _ in range(3)]
 rows=[]
 for method in ('local','pooled','joint','balanced','selective'):
  Q=fit(A,B,method);amp=np.sum((A+B)*Q,axis=(1,2))/2;z=np.sqrt(N)*np.sum(C*Q,axis=(1,2))*np.sign(amp);sel=holm(norm.sf(z));pred=np.zeros_like(T);pred[sel]=Q[sel]*np.sum((A+B+C)[sel]*Q[sel],axis=(1,2))[:,None,None]/3
  tnorm=np.linalg.norm(T,axis=(1,2));pnorm=np.linalg.norm(pred,axis=(1,2));overlap=np.abs(np.sum(T*pred,axis=(1,2)))/np.maximum(tnorm*pnorm,1e-12);rec=(overlap>.6)&(pnorm>.25)&(tnorm>0)
  rows.append(dict(seed=seed,case=case,method=method,recovered=rec.sum(),tail=rec[18:36].sum(),private=rec[priv].sum(),private_total=priv.sum(),false=sum(tnorm[sel]==0),risk=np.sum(P*np.sum((T-pred)**2,axis=(1,2)))))
 return rows
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=40);p.add_argument('--seed',type=int,default=63100);p.add_argument('--out',default='runs.tsv');a=p.parse_args();root=Path(__file__).parent
 q=query_test();q.to_csv(root/'query.tsv',sep='\t',index=False);print(q.round(4).to_string(index=False),flush=True)
 rows=[]
 for case in ('clean','private_anchors','unrelated'):
  for seed in range(a.seed,a.seed+a.reps):rows+=run(seed,case)
  df=pd.DataFrame(rows);df.to_csv(root/a.out,sep='\t',index=False);s=df.groupby(['case','method']).mean(numeric_only=True).drop(columns='seed');s.to_csv(root/('summary_'+a.out),sep='\t');print(s.round(4).to_string(),flush=True)
