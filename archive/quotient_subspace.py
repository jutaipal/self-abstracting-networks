"""Algebraic quotient of contextual quadratic graphs. Train/validation/test separated.
All directions charged at d parameters (conservative, ignores orthogonal gauge).
Residual hinge dictionary fixed; no true residual identities given to optimiser.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np, pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
DOUT='/mnt/data/quotient_subspace.tsv'

def phi(x):
 d=x.shape[1];i,j=np.triu_indices(d);return x[:,i]*x[:,j]*np.where(i==j,1,np.sqrt(2))
def mat(c,d):
 i,j=np.triu_indices(d);q=np.zeros((d,d));q[i,j]=c/np.where(i==j,1,np.sqrt(2));q[j,i]=q[i,j];return q
def hinges(x):return np.maximum(np.c_[x,-x]-1.5,0)
def solve(A,y,alpha=1.):
 P=np.eye(A.shape[1])*alpha;P[0,0]=1e-8
 return np.linalg.solve(A.T@A+P,A.T@y)
def basis(x,U,kind):
 if kind=='linear':return np.c_[np.ones(len(x)),x]
 if kind=='dense':return np.c_[np.ones(len(x)),x,phi(x)]
 return np.c_[np.ones(len(x)),x,phi(x@U)]
def top(Q,r):
 e,v=np.linalg.eigh(Q);return v[:,np.argsort(np.abs(e))[-r:]]
def make(seed,kind,noise):
 rng=np.random.default_rng(seed);d=12;G=4
 if kind=='real':
  a=load_diabetes();x=a.data[:,np.arange(10)!=1];g=(a.data[:,1]>0).astype(int);y=a.target;G=2
  tr,te=train_test_split(np.arange(len(y)),test_size=.25,random_state=seed,stratify=g);tr,va=train_test_split(tr,test_size=.27,random_state=seed+100,stratify=g[tr]);rare=np.zeros(len(y),bool)
 else:
  x=rng.normal(size=(5200,d));g=rng.integers(G,size=len(x));q=[];U=np.linalg.qr(rng.normal(size=(d,2)))[0];U2=np.linalg.qr(rng.normal(size=(d,2)))[0] if kind=="mixed" else None;y=np.zeros(len(x));rare=np.zeros(len(x),bool)
  for j in range(G):
   V=U if kind=='shared' or (kind=='mixed' and j<2) else (U2 if kind=='mixed' else np.linalg.qr(rng.normal(size=(d,2)))[0]);z=x@V; mask=g==j
   y[mask]=(1.2*z[:,0]**2-.8*z[:,1]**2+(j-1.5)*.8*z[:,0]*z[:,1]+.3*z[:,0])[mask]
   r=np.maximum(x[:,(j+4)%d]-1.5,0);y[mask]+=3*r[mask];rare|=mask&(r>0)
  tr=np.arange(360);va=np.arange(360,720);te=np.arange(720,len(x));y[:720]+=rng.normal(0,noise,720)
 xm=x[tr].mean(0);xs=x[tr].std(0);ym=y[tr].mean();ys=y[tr].std();return (x-xm)/xs,g,(y-ym)/ys,tr,va,te,rare,ys,G,rng

def run(seed,kind,noise):
 x,g,y,tr,va,te,rare,ys,G,rng=make(seed,kind,noise);d=x.shape[1];H=hinges(x); Q=[]
 for j in range(G):
  ix=tr[g[tr]==j];B=basis(x[ix],None,'dense');coef=solve(np.c_[B,H[ix]],y[ix],5.);Q.append(mat(coef[1+d: B.shape[1]],d))
 joint=sum(q@q for q in Q);random=np.linalg.qr(rng.normal(size=(d,d)))[0];rows=[]
 for method in ['linear','dense','prune','independent','random_shared','quotient_shared']:
  candidates=[]
  for rank in ([0] if method in ('linear','dense') else ([2,4,8,16,32] if method=='prune' else [1,2,3,4,6])):
   for nr in [0,1,2,4]:
    p=0; pred=np.zeros(len(x)); selected=[]
    for j in range(G):
     ix=tr[g[tr]==j];mask=g==j
     if method=='prune':
      ii,jj=np.triu_indices(d); sel=np.argsort(np.abs(Q[j][ii,jj]))[-rank:]; B=np.c_[np.ones(len(x)),x,phi(x)[:,sel]]
     elif method in ('linear','dense'): B=basis(x,None,method)
     else:
      U=top(Q[j],rank) if method=='independent' else (random[:,:rank] if method=='random_shared' else top(joint,rank)); B=basis(x,U,'lowrank')
     # Greedy residual recruitment after joint fit; select only on training observations.
     chosen=[]
     for _ in range(nr):
      A=np.c_[B,H[:,chosen]];c=solve(A[ix],y[ix],2.);r=y[ix]-A[ix]@c
      score=np.abs(H[ix].T@r)/np.sqrt((H[ix]**2).sum(0)+1e-8);score[chosen]=-1;chosen.append(int(np.argmax(score)))
     A=np.c_[B,H[:,chosen]];c=solve(A[ix],y[ix],2.);pred[mask]=A[mask]@c;p+=len(c)+len(chosen) # residual index charged as parameter proxy
     if method=='prune':p+=rank # selected monomial identities
     if method=='independent':p+=d*rank
     selected.append(chosen)
    if method in ('quotient_shared','random_shared'):p+=d*rank
    val=np.mean((pred[va]-y[va])**2);rmse=np.sqrt(np.mean((pred[te]-y[te])**2))*ys;rr=te[rare[te]];rareerr=np.sqrt(np.mean((pred[rr]-y[rr])**2))*ys if len(rr) else np.nan
    candidates.append((val,p,rank,nr,rmse,rareerr))
  for lam in [0.,.0003,.001,.003]:
   v,p,r,n,rm,rareerr=min(candidates,key=lambda t:t[0]+lam*t[1]);rows.append((kind,noise,seed,method,lam,p,r,n,v,rm,rareerr))
 return rows
if __name__=='__main__':
 rows=[]
 for seed in range(10):
  for k,n in [('shared',.3),('shared',1.5),('distinct',.3),('real',0.)]:rows+=run(seed,k,n)
  print(seed,flush=True)
 df=pd.DataFrame(rows,columns='dataset noise seed method lambda parameters rank residuals_per_context val_mse rmse rare_rmse'.split());df.to_csv(DOUT,sep='\t',index=False)
 print(df[df['lambda']==.001].groupby(['dataset','noise','method'])[['rmse','parameters','rank','rare_rmse']].mean().round(3).to_string())
