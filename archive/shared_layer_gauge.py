import numpy as np
import csv
rows=[]
for seed in range(10):
 rng=np.random.default_rng(seed); d=12; r=3; p=6
 U=np.linalg.qr(rng.normal(size=(d,r)))[0]; C=rng.normal(size=(p,r)); Q=np.einsum('ik,ok,jk->oij',U,C,U)
 W=np.concatenate([np.eye(d),np.array([(np.eye(d)[i]+np.eye(d)[j])/np.sqrt(2) for i in range(d) for j in range(i+1,d)])]); m=len(W)
 D=np.einsum('ni,nj->ijn',W,W).reshape(d*d,m); c=np.linalg.lstsq(D,Q.reshape(p,-1).T,rcond=None)[0]
 x=rng.normal(size=(4096,d)); y=np.einsum('ni,oij,nj->no',x,Q,x)
 for noise in (0,.01,.05):
  cn=c+noise*np.linalg.norm(c)/np.sqrt(c.size)*rng.normal(size=c.shape)
  A=np.einsum('ki,ko,kj->oij',W,cn,W); teacher=(x@W.T)**2@cn
  # common active subspace from all outputs, no rank supplied to solver
  s,V=np.linalg.eigh(np.einsum('oij,ojk->ik',A,A)); V=V[:,::-1]
  for k in range(1,d+1):
   B=V[:,:k]; local=np.einsum('ia,oij,jb->oab',B,A,B); z=x@B
   pred=np.einsum('ni,oij,nj->no',z,local,z)
   # full symmetric quadratic readout; cross products included in count
   rows.append([seed,noise,k,m*(d+p),d*k+p*k*(k+1)//2,np.linalg.norm(pred-teacher)/np.linalg.norm(teacher),np.linalg.norm(pred-y)/np.linalg.norm(y)])
with open('/mnt/data/shared_layer_gauge.tsv','w') as f:
 w=csv.writer(f,delimiter='\t'); w.writerow(['seed','noise','rank','original_dense_params','collapsed_params','teacher_nrmse','true_nrmse']); w.writerows(rows)
for noise in (0,.01,.05):
 a=np.array([r[-2:] for r in rows if r[1]==noise and r[2]==3]); print(noise,a.mean(0))
 for tol in (.02,.08):
  best=[next(r for r in rows if r[0]==seed and r[1]==noise and r[-2]<=tol) for seed in range(10)]; print(tol,np.mean([r[2] for r in best]))
