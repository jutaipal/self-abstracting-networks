"""Continuous feature directions from compressed moments, IID supplied gates."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.optimize import minimize
from pathlib import Path
D=16; J=7; P=np.array([.62,.12,.08,.06,.05,.04,.03]); SD=np.array([5.,.65,.65,.65,.65,.65,.65]); RANK=8

def sample(r,n,B):
 g=r.choice(J,n,p=P);x=r.normal(size=(n,D));y=np.einsum('ni,nij,nj->n',x,B[g],x)-np.trace(B[g],axis1=1,axis2=2)+r.normal(size=n)*SD[g];return x,g,y

def mem(data):
 x,g,y=data;out=[]
 for j in range(J):
  a=x[g==j];b=y[g==j];out.append((len(a),b.sum(),b@b,a.T@a,a.T@(a*b[:,None])))
 return out

def pool(a,b):return [tuple(x+y for x,y in zip(u,v)) for u,v in zip(a,b)]
def matrix(m):
 n,s,ss,G,H=m;return (H-s/n*G)/(2*n)
def candidates(m):
 out=[]
 for j,mm in enumerate(m):
  ev,U=np.linalg.eigh(matrix(mm));out.extend((j,U[:,k],ev[k]) for k in range(D))
 return out

def rank(c,m,kind):
 def score(z):
  n,s,ss,*_=m[z[0]];return abs(z[2])*np.sqrt(n)/(np.sqrt(max(ss/n-(s/n)**2,1e-9)) if kind=='evidence' else 1)
 return sorted(c,key=score,reverse=True)
def estimate(c,m):
 B=np.zeros((J,D,D))
 for j,u,_ in c:B[j]+=(u@matrix(m[j])@u)*np.outer(u,u)
 return B

def rawfit(c,data):
 x,g,y=data;B=np.zeros((J,D,D))
 for j in range(J):
  U=np.array([u for k,u,_ in c if k==j]).T
  if not U.size:continue
  F=(x[g==j]@U)**2-1;w=np.linalg.lstsq(F,y[g==j],rcond=None)[0];B[j]=(U*w)@U.T
 return B

def risk(B,T):return 2*np.sum(P[:,None,None]*(B-T)**2)
def val(B,data):
 x,g,y=data;z=np.einsum('ni,nij,nj->n',x,B[g],x)-np.trace(B[g],axis1=1,axis2=2);return np.mean((y-z)**2)

def neural(tr,va,seed,weighted=False,init=None):
 # Signed quadratic units, two per gate; joint gradient optimization with L-BFGS.
 r=np.random.default_rng(seed);w=r.normal(0,.08,(J,2,D));sign=np.array([1.,-1.]);x,g,y=tr
 if init is not None:
  for j in range(J):
   e,v=np.linalg.eigh(init[j]);w[j,0]=v[:,-1]*np.sqrt(max(e[-1],0));w[j,1]=v[:,0]*np.sqrt(max(-e[0],0))
 blocks=[(x[g==j],y[g==j]) for j in range(J)];weights=1/SD**2 if weighted else np.ones(J)
 def mat(w):return np.einsum('jki,k,jkl->jil',w.reshape(J,2,D),sign,w.reshape(J,2,D))
 best=[val(mat(w),va),w.copy()]
 def fun(z):
  w=z.reshape(J,2,D);grad=np.zeros_like(w);loss=0.
  for j,(a,b) in enumerate(blocks):
   v=a@w[j].T;err=(v*v-(w[j]*w[j]).sum(1))@sign-b;loss+=weights[j]*(err@err);grad[j]=4*weights[j]*sign[:,None]*((err[:,None]*v).T@a-err.sum()*w[j])
  return loss/len(y),grad.ravel()/len(y)
 def cb(z):
  v=val(mat(z),va)
  if v<best[0]:best[:]=[v,z.copy()]
 minimize(fun,w.ravel(),jac=True,method='L-BFGS-B',callback=cb,options={'maxiter':120,'ftol':1e-10});return mat(best[1])

def trial(seed,n=6000):
 r=np.random.default_rng(seed);T=np.zeros((J,D,D))
 for j in range(J):
  U=np.linalg.qr(r.normal(size=(D,2)))[0];T[j]=1.4*np.outer(U[:,0],U[:,0])
  if j==0:T[j]-=1.1*np.outer(U[:,1],U[:,1])
 tr,va,te=[sample(r,k,T) for k in (n,n,12000)];a,b=mem(tr),mem(va);ab=pool(a,b);c=candidates(a);models={}
 for kind in ('loss','evidence'):
  sel=rank(c,a,kind)[:RANK];models['memory_'+kind]=estimate(sel,ab);models['raw_'+kind]=rawfit(sel,tuple(np.concatenate([u,v]) for u,v in zip(tr,va)))
 sel=[]
 for j in range(J):sel+=sorted([z for z in c if z[0]==j],key=lambda z:abs(z[2]),reverse=True)[:2 if j==0 else 1]
 models['spectral_known_ranks']=estimate(sel,ab)
 models['neural']=neural(tr,va,seed);models['neural_weighted']=neural(tr,va,seed,True);models['spectral_then_neural']=neural(tr,va,seed,init=models['memory_evidence'])
 out=[]
 for name,B in models.items():
  rec=[]
  for j in range(J):
   e,u=np.linalg.eigh(B[j]);et,ut=np.linalg.eigh(T[j]);rec.append(float((u[:,-1]@ut[:,-1])**2) if e[-1]>.1 else 0.)
  out.append(dict(seed=seed,method=name,excess=risk(B,T),test_mse=val(B,te),rare_recovered=sum(z>.8 for z in rec[1:]),mean_rare_overlap=np.mean(rec[1:])))
 return out
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=8);p.add_argument('--n',type=int,default=6000);a=p.parse_args();rows=[]
 for i in range(a.reps):
  rows+=trial(35100+i,a.n);pd.DataFrame(rows).to_csv(Path(__file__).with_name('runs.tsv'),sep='\t',index=False);print(i,flush=True)
 s=pd.DataFrame(rows).groupby('method').mean(numeric_only=True).drop(columns='seed');s.to_csv(Path(__file__).with_name('summary.tsv'),sep='\t');print(s.round(4))
