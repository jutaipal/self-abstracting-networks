"""Residual-guided discovery of arbitrary overlapping context sets.
Uses the same data and primitive bank as abstraction_attention.py.
Proposals sorted by local residual slopes; exact joint gains after orthogonal projection.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from abstraction_attention import *
from scipy.special import gammaln
A=atoms([0],True); ALL=atoms(np.arange(len(G)),True)

def search(tr,va,te,penalty,discover=True):
 x,c,y=tr; xx,cc,z=va;xt,ct,t=te;n=len(y)
 F=design(x,c,A,G);V=design(xx,cc,A,G);T=design(xt,ct,A,G)
 X=design(x,c,ALL,G); norms=np.linalg.norm(X,axis=0).clip(1e-8);X/=norms
 R=X.copy();res=y.copy();basis=np.empty((n,0));S=[];SV=[];ST=[];best=(np.mean(z*z),np.mean(t*t),0,0,0);new=0;bits=0
 # conditional code for known groups vs arbitrary new membership sets
 basecost=np.log2(len(ALL))+.5*np.log2(n)+2*(ALL[:,2]>=0)
 sums=np.stack([(F[c==i]**2).sum(0) for i in range(C)])
 code=lambda k:(gammaln(C+1)-gammaln(k+1)-gammaln(C-k+1))/np.log(2)+np.log2(C+1)
 for step in range(18):
  scale=max(res@res/n,.03)*penalty; den=np.einsum('ij,ij->j',R,R);g=(R.T@res)**2/np.maximum(den,1e-12)-scale*basecost;g[den<1e-8]=-np.inf; j=int(np.argmax(g)); a=ALL[j];k,v,q,s=a;mask=G[k];f=F[:,np.flatnonzero(np.all(A[:,1:]==a[1:],axis=1))[0]]*mask[c]
  vf=design(xx,cc,a[None,:],G)[:,0];tf=design(xt,ct,a[None,:],G)[:,0];chosen=(g[j],f,vf,tf,False,basecost[j])
  if discover:
   h=np.stack([F[c==i].T@res[c==i] for i in range(C)]);slopes=h/np.maximum(sums,1e-8);order=np.argsort(slopes,axis=0);cand=[]
   # For each primitive, positive and negative threshold sets. Rank approximately,
   # then evaluate the best 64 with exact residualized gain.
   for inds in (order,order[::-1]):
    hs=np.cumsum(np.take_along_axis(h,inds,axis=0),axis=0);ds=np.cumsum(np.take_along_axis(sums,inds,axis=0),axis=0)
    costs=np.log2(len(A))+.5*np.log2(n)+code(np.arange(1,C+1))[:,None]+2*(A[:,2]>=0)
    gs=hs**2/np.maximum(ds,1e-8)-scale*costs
    for p in np.argpartition(gs.ravel(),-32)[-32:]:
     i,jj=np.unravel_index(p,gs.shape);m=np.zeros(C,bool);m[inds[:i+1,jj]]=True;cand.append((m,jj,costs[i,jj]))
   for m,jj,fee in cand:
    if np.any(np.all(G==m,axis=1)):continue
    f1=F[:,jj]*m[c];r=f1-basis@(basis.T@f1);d=r@r;gain=(r@res)**2/max(d,1e-12)-scale*fee
    if gain>chosen[0]:chosen=(gain,f1,V[:,jj]*m[cc],T[:,jj]*m[ct],True,fee)
  gain,f,vf,tf,isnew,fee=chosen
  if gain<0:break
  r=f-basis@(basis.T@f);d=np.linalg.norm(r)
  if d<1e-8:break
  q=r/d;basis=np.column_stack([basis,q]);res-=q*(q@res);R-=np.outer(q,q@R);S.append(f);SV.append(vf);ST.append(tf);new+=isnew;bits+=fee
  w=np.linalg.lstsq(np.array(S).T,y,rcond=1e-8)[0];err=np.mean((np.array(SV).T@w-z)**2)
  if err<best[0]:best=(err,np.mean((np.array(ST).T@w-t)**2),len(S),new,bits)
 return best
if __name__=='__main__':
 with Path(__file__).with_suffix('.tsv').open('w') as f:
  w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow('seed task noise method val_rmse test_rmse atoms new_groups code_proxy'.split())
  for seed in range(8):
   for task in ('static','gated','local','parity'):
    for noise in (.3,1.2):
     tr,va,te=data(np.random.default_rng(seed),task,noise)
     for m,flag in [('fixed',False),('discovered',True)]:
      a=min((search(tr,va,te,p,flag) for p in (.2,1.)),key=lambda a:a[0]);w.writerow((seed,task,noise,m,np.sqrt(a[0]),np.sqrt(a[1]),*a[2:]));f.flush()
   print(seed,flush=True)
