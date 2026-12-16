"""IID supplied-context statistical-memory attention pilot.
All predictors use the same polynomial function family. Attention is a hard
context lookup followed by contraction with learned shared primitives, NOT a transformer.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np, pandas as pd
from scipy.stats import t
from scipy.optimize import minimize
from pathlib import Path
import argparse
D=16; J=24; R=3
I,K=np.triu_indices(D); Q=len(I); F=D+Q
MUL=np.where(I==K,1/np.sqrt(2),1.)
ALPHAS=np.r_[0.1,1,3,10,30,100,300,1000,3000,10000]
def unit(v):return v/max(np.linalg.norm(v),1e-12)
def poly(x):return np.column_stack([x,(x[:,I]*x[:,K]-(I==K))*MUL])
def direction(u,f):
 w=np.zeros(F)
 if f==0:w[:D]=u
 else:w[D:]=np.where(I==K,1.,np.sqrt(2))*u[I]*u[K]
 return w

def generator(seed,case):
 r=np.random.default_rng(seed); U=np.linalg.qr(r.normal(size=(D,R)))[0]; truth=np.zeros((J,2,F)); kind=np.full((J,2),'null',dtype='U8')
 for j in range(J):
  for f in range(2):
   k='shared' if j<6 else r.choice(['shared','private','null'],p=[.55,.20,.25])
   if case=='unrelated' and k!='null':k='private'
   if case=='null':k='null'
   if k!='null':
    u=U[:,(j+f)%R] if k=='shared' else unit(r.normal(size=D))
    truth[j,f]=direction(u,f)*r.choice([-1.,1.])*1.25
   kind[j,f]=k
 p=np.arange(1,J+1,dtype=float)**(-1.3 if case!='uniform' else 0);p/=p.sum()
 sd=np.r_[5.,3.5,2.5,1.8,np.full(J-4,.65)] if case!='homogeneous' else np.ones(J)
 return r,truth,kind,p,sd,U

def sample(r,n,p,sd,truth):
 g=r.choice(J,n,p=p); out=[]
 for j in range(J):
  x=r.normal(size=(sum(g==j),D)); Z=poly(x); y=Z@truth[j].sum(0)+r.normal(size=len(x))*sd[j];out.append((Z,y))
 return out

def stats(data):return [(Z.T@Z,Z.T@y,float(y@y),len(y)) for Z,y in data]
# Compact input polynomial moments: equal monomial products share a raw moment.
# Memory stores degree <=4 moments implicitly using a fixed linear transform.
# Here retain the exact full Gram (simpler, no moment compression claim).
def pool(*ss):return [tuple(sum(q) for q in zip(*v)) for v in zip(*ss)]
def coeff(s,W):
 if W.shape[1]==0:return np.empty(0)
 G,h,_,_=s;return np.linalg.lstsq(W.T@G@W,W.T@h,rcond=1e-9)[0]
def sse(s,w):G,h,yy,n=s;return yy-2*h@w+w@G@w

def project_fit(s,W):return W@coeff(s,W)
def fitted(st,bank):return np.array([project_fit(s,w) for s,w in zip(st,bank)])
def mse(st,w):return sum(sse(s,v) for s,v in zip(st,w))/sum(s[3] for s in st)

def get_u(v,f,U=None):
 if f==0:return unit(v[:D] if U is None else U@(U.T@v[:D]))
 B=np.zeros((D,D)); B[I,K]=v[D:]/np.where(I==K,1.,np.sqrt(2));B[K,I]=B[I,K]
 if U is not None:B=U.T@B@U
 e,w=np.linalg.eigh(B);q=w[:,np.argmax(abs(e))];return q if U is None else U@q

def ridge(s,a):G,h,_,_=s;return np.linalg.solve(G+a*np.eye(F),h)
def proposals(A,U=None):
 # modest shrinkage before spectral extraction, identical for all local queries
 return np.array([[direction(get_u(ridge(s,max(3.,.08*s[3])),f,U),f) for f in range(2)] for s in A])

def restricted_proposals(A,U):
 # Strict memory access bottleneck: use only compressed G and h, not dense regression.
 r=U.shape[1];cols=[direction(U[:,i],0) for i in range(r)]
 for i in range(r):
  for j in range(i,r):
   if i==j:cols.append(direction(U[:,i],1))
   else:
    u,v=U[:,i],U[:,j];cols.append((direction((u+v)/np.sqrt(2),1)-direction((u-v)/np.sqrt(2),1))/np.sqrt(2))
 W=np.column_stack(cols);np.testing.assert_allclose(W.T@W,np.eye(W.shape[1]),atol=1e-10)
 out=[]
 for G,h,yy,n in A:
  w=W@np.linalg.solve(W.T@G@W+max(3.,.08*n)*np.eye(W.shape[1]),W.T@h)
  out.append([direction(get_u(w,f,U),f) for f in range(2)])
 return np.array(out)

def local_score(s,w):
 G,h,yy,n=s;v=w@G@w;gain=(w@h)**2/max(v,1e-12);return gain/max((yy-gain)/max(n-1,1),1e-12)
def learn_basis(A,B,local):
 cov=np.zeros((D,D));
 for j in range(J):
  for f in range(2):
   w=local[j,f];u=get_u(w,f); # sign immaterial for subspace
   evidence=local_score(B[j],w)
   # balanced confidence-weighting: no single abundant context can dominate
   cov+=min(max(evidence-2,0),25)*np.outer(u,u)
 return np.linalg.eigh(cov)[1][:,-R:]

def bank_for(local,shared,B):
 # compare out-of-sample evidence per direction; tie favours shared
 use=np.array([[local_score(B[j],shared[j,f])>=local_score(B[j],local[j,f])-1 for f in range(2)] for j in range(J)])
 return np.where(use[:,:,None],shared,local),use

def confirm(C,bank,propose_stat,mode,use=None):
 # Family tests conditional on other candidate. Fixed discovery directions.
 # Nominal t tests; under model misspecification approximate, null exactly calibrated.
 p=np.ones((J,2));
 for j in range(J):
  G,h,yy,n=C[j];W=bank[j].T;M=W.T@G@W;b=coeff(C[j],W);df=n-2
  if df<5:continue
  var=max((yy-b@(W.T@h))/df,1e-12)*np.diag(np.linalg.pinv(M,rcond=1e-9));sg=np.sign(coeff(propose_stat[j],W));p[j]=t.sf(sg*b/np.sqrt(np.maximum(var,1e-15)),df)
 if mode=='holm':
  keep=np.zeros(J*2,bool);a=p.ravel()
  for i,k in enumerate(np.argsort(a)):
   if a[k]>.05/(len(a)-i):break
   keep[k]=True
  return keep.reshape(J,2)
 elif mode=='weighted':
  # weights for fixed candidate codes: 80% shared, 20% private, two slots/gate.
  return p<=.05*np.where(use,.8,.2)/(2*J)
 elif mode=='naive':return p<.05
 raise ValueError(mode)

def select_bank(bank,keep):return [bank[j,keep[j]].T for j in range(J)]

def dense(A,B,ALL,adaptive=False):
 # Same full memory and same gate lookup; global ridge or per-context tuned ridge.
 # reuse per-context eigendecomp for all ridge penalties
 grid=[]
 for G,h,yy,n in A:
  e,U=np.linalg.eigh(G);grid.append((U@((U.T@h)[:,None]/(np.maximum(e,0)[:,None]+ALPHAS))).T)
 if adaptive:
  return np.array([ridge(z,ALPHAS[min(range(len(ALPHAS)),key=lambda i:sse(b,w[i]))]) for b,z,w in zip(B,ALL,grid)])
 a=min(range(len(ALPHAS)),key=lambda i:mse(B,np.array([w[i] for w in grid])))
 return np.array([ridge(s,ALPHAS[a]) for s in ALL])

def holistic(A,B,ALL,seed,width=6,weighted=False):
 # Common bank of linear and square units, dense gate-specific coefficients.
 # Fit all units and gate coefficients jointly by gradient descent on exact SSE.
 r=np.random.default_rng(seed);N=sum(s[3] for s in A)
 G=np.stack([s[0] for s in A]);h=np.stack([s[1] for s in A]);yy=np.array([s[2] for s in A]);n=np.array([s[3] for s in A]);weights=1/np.maximum(yy/n,.2) if weighted else np.ones(J)
 def unpack(z):return z[:width*D].reshape(width,D),z[width*D:2*width*D].reshape(width,D),z[2*width*D:].reshape(J,2,width)
 def pred(z):
  u,v,c=unpack(z);q=v[:,I]*v[:,K]*np.where(I==K,1.,np.sqrt(2));return np.column_stack([c[:,0]@u,c[:,1]@q])
 def fun(z):
  u,v,c=unpack(z);q=v[:,I]*v[:,K]*np.where(I==K,1.,np.sqrt(2));w=np.column_stack([c[:,0]@u,c[:,1]@q]);gw=np.einsum('jik,jk->ji',G,w);d=2*(gw-h)*weights[:,None]/N
  loss=np.sum(weights*(yy-2*np.sum(h*w,1)+np.sum(w*gw,1)))/N
  du=c[:,0].T@d[:,:D];dc=np.stack([d[:,:D]@u.T,d[:,D:]@q.T],axis=1);dq=c[:,1].T@d[:,D:]
  mat=np.zeros((width,D,D));mat[:,I,K]=dq/np.where(I==K,1.,np.sqrt(2));mat[:,K,I]=mat[:,I,K];dv=2*np.einsum('kij,kj->ki',mat,v)
  return loss,np.r_[du.ravel(),dv.ravel(),dc.ravel()]
 best=[np.inf,None]
 def cb(z):
  v=mse(B,pred(z))
  if v<best[0]:best[:]=[v,z.copy()]
 for _ in range(2):
  z=np.r_[r.normal(0,.3,2*width*D),r.normal(0,.15,J*2*width)];cb(z);minimize(fun,z,jac=True,method='L-BFGS-B',callback=cb,options={'maxiter':300,'ftol':1e-10})
 # Refit gate coefficients only on ALL, with learned directions frozen; tune ridge
 # on B for final head, same data budget as other methods.
 u,v,c=unpack(best[1]);W=np.zeros((F,2*width));W[:D,:width]=u.T;W[D:,width:]=(v[:,I]*v[:,K]*np.where(I==K,1.,np.sqrt(2))).T
 # normalize columns so penalty does not depend on unit scaling
 W/=np.maximum(np.linalg.norm(W,axis=0),1e-12)
 def head(s,a):g,h,_,_=s;return W@np.linalg.solve(W.T@g@W+a*np.eye(2*width),W.T@h)
 alphas=[.1,1,3,10,30,100,300];a=min(alphas,key=lambda a:mse(B,np.array([head(s,a) for s in A])))
 return np.array([head(s,a) for s in ALL])

def evaluate(seed,case,models,truth,kind,p,test,alignment):
 rows=[]; active=kind!='null';tail=(np.arange(J)[:,None]>=12)&active
 for name,w,slots in models:
  # Measure predicted component in each orthonormal polynomial family, not exact formula match.
  vv=np.stack([np.pad(w[:,:D],((0,0),(0,Q))),np.pad(w[:,D:],((0,0),(D,0)))],axis=1)
  norm=np.linalg.norm(vv,axis=2);tn=np.linalg.norm(truth,axis=2);proj=(vv*truth).sum(2)/np.maximum(tn**2,1e-15)
  overlap=(vv*truth).sum(2)/np.maximum(norm*tn,1e-15)
  found=active&(proj>.5)&(proj<1.5)&(overlap>.7)
  false=(~active)&(norm>.3)
  err=np.sum((w-truth.sum(1))**2,axis=1)
  rows.append(dict(seed=seed,case=case,method=name,true=found.sum(),total=active.sum(),linear=found[:,0].sum(),linear_total=active[:,0].sum(),nonlinear=found[:,1].sum(),nonlinear_total=active[:,1].sum(),tail=found[tail].sum(),tail_total=tail.sum(),private=found[kind=='private'].sum(),private_total=(kind=='private').sum(),false=false.sum(),false_any=int(false.any()),risk=p@err,test=mse(test,w),slots=slots,basis_alignment=alignment))
 return rows

def trial(seed,case,n,neural=True):
 r,T,kind,p,sd,U=generator(seed,case)
 raw=[sample(r,n,p,sd,T) for _ in range(3)];te=stats(sample(r,12000,p,sd,T))
 # Raw features-first reference: fit directions before discarding the rows.
 A,B,C=map(stats,raw);ALL=pool(A,B,C);AB=pool(A,B)
 local=proposals(A);basis=learn_basis(A,B,local);shared=proposals(A,basis);adapt,use=bank_for(local,shared,B)
 keep=confirm(C,adapt,AB,'weighted',use);raw_w=fitted(ALL,select_bank(adapt,keep))
 # Persist exact empirical memory, delete original observations and all derived directions.
 memory=[[(g.copy(),h.copy(),yy,nn) for g,h,yy,nn in s] for s in (A,B,C)]
 del raw,A,B,C,ALL,AB,local,basis,shared,adapt,use,keep
 A,B,C=memory;AB=pool(A,B);ALL=pool(A,B,C)
 local=proposals(A);basis=learn_basis(A,B,local);shared=proposals(A,basis);adapt,use=bank_for(local,shared,B)
 models=[]
 models.append(('full_ridge',dense(A,B,ALL),J*F));models.append(('local_ridge',dense(A,B,ALL,True),J*F))
 if case!='null' and neural:
  models.append(('holistic',holistic(A,B,ALL,seed),2*6*(D+J)))
  models.append(('holistic_weighted',holistic(A,B,ALL,seed,weighted=True),2*6*(D+J)))
 for tag,b in [('narrow',local),('shared',shared),('adaptive',adapt)]:
  models.append((tag+'_unconfirmed',fitted(ALL,select_bank(b,np.ones((J,2),bool))),2*J))
  k=confirm(C,b,AB,'holm');models.append((tag+'_confirmed',fitted(ALL,select_bank(b,k)),int(k.sum())))
 strict=restricted_proposals(A,basis);strict_adapt,strict_use=bank_for(local,strict,B)
 for tag,b in [('strict_shared',strict),('strict_adaptive',strict_adapt)]:
  models.append((tag+'_unconfirmed',fitted(ALL,select_bank(b,np.ones((J,2),bool))),2*J))
  k=confirm(C,b,AB,'holm');models.append((tag+'_confirmed',fitted(ALL,select_bank(b,k)),int(k.sum())))
 k=confirm(C,strict_adapt,AB,'weighted',strict_use);models.append(('strict_weighted',fitted(ALL,select_bank(strict_adapt,k)),int(k.sum())))
 k=confirm(C,adapt,AB,'weighted',use);w=fitted(ALL,select_bank(adapt,k));np.testing.assert_allclose(raw_w,w,rtol=1e-11,atol=1e-11)
 models.append(('adaptive_weighted',w,int(k.sum())));models.append(('features_first',raw_w,int(k.sum())))
 # Naive same-memory significance after searching directions; deliberately invalid test.
 k=confirm(A,local,A,'naive');models.append(('narrow_reused',fitted(ALL,select_bank(local,k)),int(k.sum())))
 return evaluate(seed,case,models,T,kind,p,te,np.linalg.norm(U.T@basis)**2/R)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=8);p.add_argument('--n',type=int,default=10000);p.add_argument('--seed',type=int,default=18100);p.add_argument('--cases',nargs='+',default=['shared','uniform','homogeneous','unrelated','null']);p.add_argument('--out',default='runs.tsv');p.add_argument('--no-neural',action='store_true');a=p.parse_args();rows=[];root=Path(__file__).parent
 for case in a.cases:
  for seed in range(a.seed,a.seed+a.reps):
   rows+=trial(seed,case,a.n,not a.no_neural);pd.DataFrame(rows).to_csv(root/a.out,sep='\t',index=False);print(case,seed,flush=True)
  s=pd.DataFrame(rows).groupby(['case','method']).mean(numeric_only=True).drop(columns='seed');s.to_csv(root/('summary_'+a.out),sep='\t');print(s.round(4).to_string(),flush=True)
