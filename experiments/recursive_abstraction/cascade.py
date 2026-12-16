"""Gaussian sequence model: recursive shared-factor discovery from moment memory.
No original observations required; exact Gaussian sample means simulated directly.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.stats import norm
import pandas as pd
from pathlib import Path
D=32; V=15
EDGES=[(3*l+i,3*(l+1)+j) for l in range(4) for i in range(3) for j in range(3)]
EDGES += [(i,i+6) for i in range(9)]
E=len(EDGES);P=np.arange(1,E+1,dtype=float)**-1.25;P/=P.sum()
N=np.maximum(10,np.rint(2600*np.arange(1,E+1)**-1.25)).astype(int)

def unit(x):return x/max(np.linalg.norm(x),1e-15)
def top(m):
 u,s,v=np.linalg.svd(m,full_matrices=False);return u[:,0],v[0]
def lead(a):return np.linalg.eigh(a)[1][:,-1]
def proposal(m,u=None,v=None):
 if u is None and v is None:u,v=top(m)
 elif v is None:v=unit(m.T@u)
 elif u is None:u=unit(m@v)
 return np.outer(u,v)
def score(m,p,n):return np.sqrt(n)*abs(np.sum(m*p))
def holm(p):
 out=[]
 for i,j in enumerate(np.argsort(p)):
  if p[j]>.05/(len(p)-i):break
  out.append(j)
 return out

def bases(ms,ps,active):
 cov=np.zeros((V,D,D));counts=np.zeros(V,int)
 for k in active:
  i,j=EDGES[k];u,v=top(ps[k]);w=max(0,np.sum(ms[k]*ps[k])**2-1/N[k])*N[k]
  cov[i]+=w*np.outer(u,u);cov[j]+=w*np.outer(v,v);counts[i]+=1;counts[j]+=1
 return [lead(cov[i]) if counts[i] else None for i in range(V)]
def propose_all(a,b,prev,U):
 out=[]
 for k,(i,j) in enumerate(EDGES):
  c=[prev[k],proposal(a[k])]
  if U[i] is not None:c.append(proposal(a[k],u=U[i]))
  if U[j] is not None:c.append(proposal(a[k],v=U[j]))
  if U[i] is not None and U[j] is not None:c.append(proposal(a[k],U[i],U[j]))
  out.append(max(c,key=lambda p:score(b[k],p,N[k])))
 return out

def evaluate(name,ps,a,b,c,truth,seed,case,rounds,rows):
 signs=np.array([np.sign(np.sum((a[k]+b[k])*ps[k])) for k in range(E)])
 z=np.array([np.sqrt(N[k])*np.sum(c[k]*ps[k])*signs[k] for k in range(E)])
 keep=holm(norm.sf(z));pred=np.zeros_like(truth)
 for k in keep:pred[k]=ps[k]*np.sum((a[k]+b[k]+c[k])/3*ps[k])
 true=np.linalg.norm(truth,axis=(1,2))>0;overlap=np.abs(np.sum(pred*truth,axis=(1,2)))/np.maximum(np.linalg.norm(pred,axis=(1,2))*np.linalg.norm(truth,axis=(1,2)),1e-15)
 found=(overlap>.6)&(np.linalg.norm(pred,axis=(1,2))>.25)&true
 rows.append(dict(seed=seed,case=case,method=name,rounds=rounds,confirmed=sum(true[keep]),false=sum(~true[keep]),recovered=sum(found),tail=sum(found[18:36]),risk=np.sum(P*np.sum((pred-truth)**2,axis=(1,2)))))

def run(seed,case,scale):
 rng=np.random.default_rng(seed); U=np.array([unit(x) for x in rng.normal(size=(V,D))]);truth=np.zeros((E,D,D))
 for k,(i,j) in enumerate(EDGES[:36]):
  private=case=='unrelated' or k in (11,19,27,34)
  truth[k]=scale*np.outer(unit(rng.normal(size=D)) if private else U[i],unit(rng.normal(size=D)) if private else U[j])
 a,b,c=[truth+rng.normal(size=truth.shape)/np.sqrt(N[:,None,None]) for _ in range(3)]
 rows=[];local=[proposal(m) for m in a];evaluate('local',local,a,b,c,truth,seed,case,0,rows)
 ps=local
 for step in range(1,6):
  active=[k for k in range(E) if score(b[k],ps[k],N[k])>3.0]
  u=bases(a,ps,active);ps=propose_all(a,b,ps,u)
  evaluate('cascade',ps,a,b,c,truth,seed,case,step,rows)
 cov=np.zeros((V,D,D))
 for k,(i,j) in enumerate(EDGES):cov[i]+=N[k]*a[k]@a[k].T;cov[j]+=N[k]*a[k].T@a[k]
 u=[lead(q) for q in cov];ps=propose_all(a,b,local,u);evaluate('pooled',ps,a,b,c,truth,seed,case,1,rows)
 for step in range(15):
  cov=np.zeros((V,D,D))
  for k,(i,j) in enumerate(EDGES):
   l=a[k]@u[j];r=a[k].T@u[i];cov[i]+=N[k]*np.outer(l,l);cov[j]+=N[k]*np.outer(r,r)
  u=[lead(q) for q in cov]
 ps=propose_all(a,b,local,u);evaluate('joint_als',ps,a,b,c,truth,seed,case,15,rows)
 return rows
if __name__=='__main__':
 rows=[]
 for scale in (.8,1.,1.2):
  for case in ('shared','unrelated'):
   for seed in range(14200,14240):
    for r in run(seed,case,scale):r['scale']=scale;rows.append(r)
 df=pd.DataFrame(rows);p=Path(__file__).parent;df.to_csv(p/'runs.tsv',sep='\t',index=False);s=df.groupby(['scale','case','method','rounds']).mean(numeric_only=True).drop(columns='seed');s.to_csv(p/'summary.tsv',sep='\t');print(s.round(4).to_string())
