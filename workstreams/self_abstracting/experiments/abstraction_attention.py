"""Overlapping abstraction attention vs flat and static dictionary pursuit.
Gate templates are predefined, not discovered. Softmax and additive refits use identical supports.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.special import expit
from scipy.optimize import least_squares
from itertools import combinations,product
import csv,sys
from pathlib import Path
D=6; C=16; B=((np.arange(C)[:,None]>>np.arange(4))&1)
G=np.array([np.ones(C,bool)]+[np.all(B[:,cols]==pat,axis=1) for k in (1,2) for cols in combinations(range(4),k) for pat in product((0,1),repeat=k)]+list(np.eye(C,dtype=bool)))
def atoms(ids,dyn):
 return np.array([(g,v,q,s) for g in ids for v in range(D) for q,s in ([(-1,0)]+([(q,s) for q in range(D) if q!=v for s in (-1,1)] if dyn else []))],int)
def design(x,c,A,G):
 g,v,q,s=A.T; j=q>=0; h=np.ones((len(x),len(A)));h[:,j]=expit(2*x[:,q[j]]*s[j]);return x[:,v]*h*G[g[:,None],c].T

def data(rng,task,noise):
 w=rng.choice([-1.,1.],5)*[.9,1.3,1.1,1.8,1.5];ex=rng.choice(C,2,replace=False);loc=rng.integers(D,size=C);lw=rng.normal(size=C)
 def make(n,ns):
  c=np.repeat(np.arange(C),n);x=rng.normal(size=(len(c),D));b=B[c];y=w[0]*x[:,0]
  if task=='local':y=lw[c]*x[np.arange(len(c)),loc[c]]
  else:
   a=b[:,0]==1 if task!='parity' else (b[:,0]^b[:,1]^b[:,2])==1
   d=b[:,1]==0 if task!='parity' else (b[:,1]^b[:,2]^b[:,3])==0
   y+=w[1]*a*x[:,1]*(1 if task=='static' else expit(3*(x[:,2]-.5)))+w[2]*d*x[:,3]*(expit(-3*(x[:,4]+.4)) if task=='gated' else 1)
   if task!='parity':y+=w[3]*(c==ex[0])*x[:,5]+w[4]*(c==ex[1])*x[:,4]
  return x,c,y+rng.normal(0,ns,len(y))
 return [make(n,ns) for n,ns in [(16,noise),(20,noise),(120,0.)]]

def pursuit(tr,va,te,A,groups):
 x,c,y=tr; xx,cc,z=va;xt,ct,t=te;X=design(x,c,A,groups);V=design(xx,cc,A,groups);norm=np.linalg.norm(X,axis=0).clip(1e-8);X/=norm;V/=norm
 best=(np.mean(z*z),np.mean(t*t),A[:0],np.empty(0));cost=np.log2(len(A))+.5*np.log2(len(y))+2*(A[:,2]>=0)
 for penalty in (.2,1.):
  R=X.copy();res=y.copy();sel=[]
  for k in range(18):
   den=np.einsum('ij,ij->j',R,R);score=(R.T@res)**2/np.maximum(den,1e-12)-penalty*cost*max(res@res/len(y),.03);score[den<1e-8]=-np.inf;score[sel]=-np.inf;j=int(np.argmax(score))
   if score[j]<0:break
   sel.append(j);q=R[:,j]/np.sqrt(den[j]);R-=np.outer(q,q@R);res-=q*(q@res)
   w=np.linalg.lstsq(X[:,sel],y,rcond=1e-8)[0];err=np.mean((V[:,sel]@w-z)**2)
   if err<best[0]:
    ww=w/norm[sel];best=(err,np.mean((design(xt,ct,A[sel],groups)@ww-t)**2),A[sel],ww)
 return best

def refit(tr,va,te,A,w,mode):
 if not len(A):return np.mean(va[2]**2),np.mean(te[2]**2),0
 g,v,q,s=A.T;k=len(A);j=np.flatnonzero(q>=0);m=len(j);soft=mode in ('softmax','level_softmax'); levels=G[g].sum(1)
 def pred(p,d):
  x,c,y=d;h=G[g[:,None],c].T.astype(float)
  if m:h[:,j]*=expit(x[:,q[j]]*s[j]*np.exp(p[k:k+m])+p[k+m:k+2*m])
  if soft:
   h*=np.exp(p[k+2*m:])
   if mode=='softmax':h/=1+h.sum(1,keepdims=True)
   else:
    for lev in np.unique(levels):
     z=levels==lev;h[:,z]/=1+h[:,z].sum(1,keepdims=True)
  return (x[:,v]*p[:k]*h).sum(1)
 p=np.r_[w*(2 if soft else 1),np.full(m,np.log(2.)),np.zeros(m),np.zeros(k) if soft else []]
 lo=np.r_[np.full(k,-40.),np.full(m,-2.),np.full(m,-5.),np.full(k,-5.) if soft else []];hi=np.r_[np.full(k,40.),np.full(m,3.),np.full(m,5.),np.full(k,5.) if soft else []];p=np.clip(p,lo+1e-6,hi-1e-6)
 best=(np.mean((pred(p,va)-va[2])**2),np.mean((pred(p,te)-te[2])**2),len(p))
 for reg in (.05,1.):
  r=least_squares(lambda z:np.r_[pred(z,tr)-tr[2],np.sqrt(reg)*(z-p)],p,bounds=(lo,hi),max_nfev=35);a=(np.mean((pred(r.x,va)-va[2])**2),np.mean((pred(r.x,te)-te[2])**2),len(p));best=min(best,a,key=lambda a:a[0])
 return best

def run(seed,task,noise):
 rng=np.random.default_rng(seed);tr,va,te=data(rng,task,noise);rows=[];choices=[]
 def record(name,r):rows.append((seed,task,noise,name,np.sqrt(r[0]),np.sqrt(r[1]),r[2]))
 for name,ids,dyn,groups in [('flat',np.arange(len(G)-C,len(G)),True,G),('static',np.arange(len(G)),False,G),('additive',np.arange(len(G)),True,G),('wrong',np.arange(len(G)),True,G[:,rng.permutation(C)])]:
  r=pursuit(tr,va,te,atoms(ids,dyn),groups);a=(r[0],r[1],len(r[2]));record(name,a)
  if name!='wrong':choices.append(a)
  if name=='additive':
   for mode in ('learned_additive','softmax','level_softmax'):
    a=refit(tr,va,te,r[2],r[3],mode);record(mode,a);choices.append(a)
 record('adaptive',min(choices,key=lambda a:a[0]));return rows
if __name__=='__main__':
 with Path(__file__).with_suffix('.tsv').open('w') as f:
  w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow('seed task noise method val_rmse test_rmse coefficients'.split())
  for seed in range(int(sys.argv[1]) if len(sys.argv)>1 else 8):
   for task in ('static','gated','local','parity'):
    for noise in (.3,1.2):w.writerows(run(seed,task,noise));f.flush()
   print(seed,flush=True)
