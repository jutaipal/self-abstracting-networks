"""Independent-evidence test of residual-guided attention group proposals.
Two folds propose membership sets independently. Score a proposal on the
opposite fold using the coefficient fitted on the proposing fold. Refit
accepted atoms on all training data. Adaptive reuse of folds is NOT an
independent final test; separate validation selects penalty and method.
"""
from discover_attention_groups import *

def stable(tr,va,te,penalty,mode):
 x,c,y=tr; xx,cc,z=va;xt,ct,t=te;n=len(y)
 F=design(x,c,A,G);V=design(xx,cc,A,G);T=design(xt,ct,A,G)
 X=design(x,c,ALL,G);X/=np.linalg.norm(X,axis=0).clip(1e-8)
 R=X.copy();res=y.copy();basis=np.empty((n,0));S=[];SV=[];ST=[]
 best=(np.mean(z*z),np.mean(t*t),0,0,0.);new=0;bits=0.
 basecost=np.log2(len(ALL))+.5*np.log2(n)+2*(ALL[:,2]>=0)
 code=lambda k:(gammaln(C+1)-gammaln(k+1)-gammaln(C-k+1))/np.log(2)+np.log2(C+1)
 costs=np.log2(len(A))+.5*np.log2(n)+code(np.arange(1,C+1))[:,None]+2*(A[:,2]>=0)
 folds=np.arange(n)%2; foldm=[folds==i for i in range(2)]
 FF=[F[m] for m in foldm];CC=[c[m] for m in foldm]
 sums=[np.stack([(f[cs==i]**2).sum(0) for i in range(C)]) for f,cs in zip(FF,CC)]
 for step in range(18):
  scale=max(res@res/n,.03)*penalty
  den=np.einsum('ij,ij->j',R,R);g=(R.T@res)**2/np.maximum(den,1e-12)-scale*basecost;g[den<1e-8]=-np.inf
  j=int(np.argmax(g));a=ALL[j];k,v,q,s=a;mask=G[k];jj=np.flatnonzero(np.all(A[:,1:]==a[1:],axis=1))[0]
  chosen=(g[j],F[:,jj]*mask[c],V[:,jj]*mask[cc],T[:,jj]*mask[ct],False,basecost[j])
  # Residualise selected features separately on each fold. A fold may have
  # contributed to previous selections, so this is a stability heuristic.
  Q=[];rr=[]
  for m in foldm:
   if S:
    Z=np.array(S).T[m];u,s,v=np.linalg.svd(Z,full_matrices=False);b=u[:,s>1e-8]
   else:b=np.empty((m.sum(),0))
   Q.append(b);rr.append(y[m]-b@(b.T@y[m]))
  for i,m in enumerate(foldm):
   h=np.stack([FF[i][CC[i]==k].T@rr[i][CC[i]==k] for k in range(C)])
   order=np.argsort(h/np.maximum(sums[i],1e-8),axis=0)
   for inds in (order,order[::-1]):
    hs=np.cumsum(np.take_along_axis(h,inds,axis=0),axis=0);ds=np.cumsum(np.take_along_axis(sums[i],inds,axis=0),axis=0)
    gs=hs**2/np.maximum(ds,1e-8)-.5*scale*costs
    for p in np.argpartition(gs.ravel(),-32)[-32:]:
     k,jj=np.unravel_index(p,gs.shape);mask=np.zeros(C,bool);mask[inds[:k+1,jj]]=True
     if np.any(np.all(G==mask,axis=1)):continue
     f=F[:,jj]*mask[c];r=f-basis@(basis.T@f);d=r@r;gain=(r@res)**2/max(d,1e-12)
     aa=[];dd=[]
     for m,b,e in zip(foldm,Q,rr):
      v=f[m];v=v-b@(b.T@v);aa.append(v@e);dd.append(v@v)
     if min(dd)<1e-8:continue
     beta=aa[i]/dd[i];other=1-i;rep=2*(2*beta*aa[other]-beta**2*dd[other])
     # score both statistical fit and replication, not just apparent fit.
     score=(min(gain,rep) if mode=='strict' else .5*(gain+max(0.,rep)))-scale*costs[k,jj]
     if rep<=0:continue
     if score>chosen[0]:chosen=(score,f,V[:,jj]*mask[cc],T[:,jj]*mask[ct],True,costs[k,jj])
  score,f,vf,tf,isnew,fee=chosen
  if score<0:break
  r=f-basis@(basis.T@f);d=np.linalg.norm(r)
  if d<1e-8:break
  q=r/d;basis=np.column_stack([basis,q]);res-=q*(q@res);R-=np.outer(q,q@R);S.append(f);SV.append(vf);ST.append(tf);new+=isnew;bits+=fee
  w=np.linalg.lstsq(np.array(S).T,y,rcond=1e-8)[0];err=np.mean((np.array(SV).T@w-z)**2)
  if err<best[0]:best=(err,np.mean((np.array(ST).T@w-t)**2),len(S),new,bits)
 return best

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=8);a=p.parse_args()
 with Path(__file__).with_suffix('.tsv').open('a' if a.start else 'w') as f:
  w=csv.writer(f,delimiter='\t',lineterminator='\n');
  if not a.start:w.writerow('seed task noise method val_rmse test_rmse atoms new_groups code_proxy'.split())
  for seed in range(a.start,a.end):
   for task in ('static','gated','local','parity'):
    for noise in (.3,1.2):
     tr,va,te=data(np.random.default_rng(seed),task,noise)
     for mode in ('strict','hybrid'):
      b=min((stable(tr,va,te,p,mode) for p in (.2,1.)),key=lambda b:b[0]);w.writerow((seed,task,noise,mode,np.sqrt(b[0]),np.sqrt(b[1]),*b[2:]));f.flush()
   print(seed,flush=True)
