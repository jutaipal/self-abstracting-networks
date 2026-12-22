import numpy as np
import csv
from pathlib import Path
rows=[]
for seed in range(8):
 g=np.random.default_rng(seed); d=8; k=4
 W0=np.eye(d)[:,:k]; b0=np.array([10.,3.,1.,.5]); x=g.normal(size=(512,d)); t=g.normal(size=(4096,d)); y=np.tanh(x@W0)@b0+g.normal(size=len(x))*.2; truth=np.tanh(t@W0)@b0
 for method in ['random','ridge_init','varpro','frozen']:
  w=W0.copy(); b=g.normal(size=k) if method=='random' else np.linalg.solve(np.tanh(x@w).T@np.tanh(x@w)+.1*np.eye(k),np.tanh(x@w).T@y)
  for i in range(300):
   z=np.tanh(x@w)
   if method=='varpro': b=np.linalg.solve(z.T@z+.1*np.eye(k),z.T@y)
   r=z@b-y; dw=x.T@((r[:,None]*b)*(1-z*z))/len(x); db=z.T@r/len(x)
   if method!='frozen':w-=.01*dw
   if method not in ('varpro','frozen'):b-=.01*db
  if method=='varpro':
   z=np.tanh(x@w); b=np.linalg.solve(z.T@z+.1*np.eye(k),z.T@y)
  pred=np.tanh(t@w)@b; cos=(w*W0).sum(0)/np.linalg.norm(w,axis=0); rows.append((seed,method,np.mean((pred-truth)**2),cos[-1],np.linalg.norm(w-W0)))
with Path(__file__).with_name('results.tsv').open('w') as f:
 a=csv.writer(f,delimiter='\t');a.writerow(['seed','method','mse','weak_cos','drift']);a.writerows(rows)
for m in ['random','ridge_init','varpro','frozen']: print(m,np.mean([r[2:] for r in rows if r[1]==m],axis=0))
