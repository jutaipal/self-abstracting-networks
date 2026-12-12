import numpy as np
import csv
from scipy.linalg import null_space
# A layered polynomial neural graph: hidden square neurons compute
# (a_i x)^2. An invertible change of basis diagonalizes the quadratic
# form represented at its boundary, then unsupported dimensions collapse.
# Test both exact cancellation and noisy perturbation of the teacher.
rows=[]
for seed in range(10):
 rng=np.random.default_rng(seed); d=12; r=2; m=48
 U=np.linalg.qr(rng.normal(size=(d,r)))[0]; Q=U@np.diag([1.,-.7])@U.T
 # Dense particular representation via a redundant random frame.
 W=rng.normal(size=(m,d)); W/=np.linalg.norm(W,axis=1,keepdims=True)
 # use a full symmetric spanning frame instead, so exact reconstruction possible
 W=np.concatenate([np.eye(d),np.array([(np.eye(d)[i]+np.eye(d)[j])/np.sqrt(2) for i in range(d) for j in range(i+1,d)])]); m=len(W)
 D=np.einsum('ni,nj->ijn',W,W).reshape(d*d,m)
 c=np.linalg.lstsq(D,Q.ravel(),rcond=None)[0]
 x=rng.normal(size=(4096,d)); y=np.einsum('ni,ij,nj->n',x,Q,x)
 for noise in (0,.01,.05):
  cn=c+noise*np.linalg.norm(c)/np.sqrt(m)*rng.normal(size=m)
  A=W.T@np.diag(cn)@W
  # Orthogonal gauge: x -> V.T x; A -> V.T A V; inverse V.
  s,V=np.linalg.eigh(A); ix=np.argsort(-abs(s)); s=s[ix]; V=V[:,ix]
  teacher=(x@W.T)**2@cn
  for k in (2,4,12):
   pred=(x@V[:,:k])**2@s[:k]
   rows.append([seed,noise,k,m*(d+1),k*(d+1),np.linalg.norm(pred-teacher)/np.linalg.norm(teacher),np.linalg.norm(pred-y)/np.linalg.norm(y)])
with open('/mnt/data/layer_gauge.tsv','w') as f:
 w=csv.writer(f,delimiter='\t'); w.writerow(['seed','noise','rank','original_dense_params','collapsed_params','teacher_nrmse','true_nrmse']); w.writerows(rows)
for noise in (0,.01,.05):
 for k in (2,4,12):
  a=np.array([r[-2:] for r in rows if r[1]==noise and r[2]==k]); print(noise,k,a.mean(0))
