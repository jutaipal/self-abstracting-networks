import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error
import csv
# A layered ReLU circuit; candidate set definitions are its preactivation thresholds.
# Fit only teacher responses on supported inputs, never test labels.
rows=[]
for seed in range(5):
 r=np.random.default_rng(seed); d=6; n=600
 a=r.normal(size=(2,d)); a/=np.linalg.norm(a,axis=1)[:,None]
 # redundant noisy neurons, plus unrelated ones
 W=np.vstack([a[0]+.06*r.normal(size=(12,d)),a[1]+.06*r.normal(size=(12,d)),r.normal(size=(12,d))]); b=np.r_[np.full(12,.2),np.full(12,-.2),r.normal(size=12)]; c=np.r_[np.full(12,1/12),np.full(12,-.8/12),.015*r.normal(size=12)]
 X=r.uniform(-1,1,(n,d)); T=r.uniform(-1,1,(4000,d)); relu=lambda x:np.maximum(x,0)
 teacher=lambda x:relu(x@W.T+b)@c
 truth=lambda x:relu(x@a.T+np.array([.2,-.2]))@np.array([1,-.8])
 y=teacher(X); yt=truth(T)
 # finite layer cake with piecewise linear soft set membership, exact on bounded activations
 delta=.25; K=64
 def features(x):
  z=x@W.T+b; return np.clip((z[:,:,None]-delta*np.arange(K))/delta,0,1).reshape(len(x),-1)
 F=features(X); Ft=features(T); coeff=np.repeat(c*delta,K)
 exact=np.max(np.abs(F@coeff-y)); assert exact<1e-10
 # Collapse consecutive soft sets with equal weights (each run becomes a clipped ramp, 2 ReLUs, or one if final interval).
 for alpha in [.0001,.001,.003]:
  fit=Lasso(alpha=alpha,max_iter=3000,tol=1e-5).fit(F[:400],y[:400]); v=fit.coef_.reshape(len(W),K)
  # reconstruct each soft interval as difference of two ReLUs; telescope adjacent intervals
  h=np.c_[v[:,0],np.diff(v,axis=1),-v[:,-1]]/delta
  pred=relu(T@W.T+b) # explicit reconstruction
  z=T@W.T+b; out=(relu(z[:,:,None]-delta*np.arange(K+1))*h).sum((1,2))+fit.intercept_
  assert np.max(np.abs(out-fit.predict(Ft)))<1e-9
  rows.append([seed,alpha,exact,np.count_nonzero(abs(h)>1e-10),np.sqrt(np.mean((out-yt)**2)),np.sqrt(np.mean((teacher(T)-yt)**2)),np.sqrt(np.mean((fit.predict(F[400:])-y[400:])**2))])
with open('/mnt/data/layercake_test.tsv','w') as f:
 w=csv.writer(f,delimiter='\t');w.writerow(['seed','alpha','projection_max_error','reconstructed_relu_count','test_rmse','teacher_rmse','validation_fidelity_rmse']);w.writerows(rows)
for a in [.0001,.001,.003]:
 z=np.array([x[3:] for x in rows if x[1]==a]);print(a,z.mean(0))
