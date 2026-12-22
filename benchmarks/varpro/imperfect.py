import numpy as np
import csv
from pathlib import Path
rows=[]
for seed in range(16,32):
 g=np.random.default_rng(seed); d=8;k=4
 w0=np.eye(d)[:,:k]; b0=np.array([10.,3.,1.,.5]); x=g.normal(size=(512,d)); t=g.normal(size=(4096,d)); truth=np.tanh(t@w0)@b0; y=np.tanh(x@w0)@b0+g.normal(size=len(x))*.2
 for case in ['imperfect','missing','permutation']:
  init=w0+.2*g.normal(size=w0.shape)
  if case=='missing':init[:,-1]=g.normal(size=d)*.3
  yy=g.permutation(y) if case=='permutation' else y
  random_b=g.normal(size=k)
  for method in ['random','ridge_init','varpro','frozen']:
   w=init.copy()
   def solve(z):return np.linalg.solve(z.T@z+.1*np.eye(k),z.T@yy)
   b=random_b.copy() if method=='random' else solve(np.tanh(x@w))
   for i in range(1000):
    z=np.tanh(x@w)
    if method=='varpro':b=solve(z)
    r=z@b-yy; dw=x.T@((r[:,None]*b)*(1-z*z))/len(x); db=z.T@r/len(x)
    if method!='frozen':w-=.01*dw
    if method not in ('varpro','frozen'):b-=.01*db
   if method=='varpro':b=solve(np.tanh(x@w))
   pred=np.tanh(t@w)@b; cos=np.abs(w0.T@w/np.linalg.norm(w,axis=0)); rows.append((seed,case,method,np.mean((pred-truth)**2),cos[-1,-1],cos[-1].max()))
with Path(__file__).with_name('imperfect.tsv').open('w') as f:
 a=csv.writer(f,delimiter='\t');a.writerow(['seed','case','method','mse','weak_slot_cos','weak_best_cos']);a.writerows(rows)
for c in ['imperfect','missing','permutation']:
 for m in ['random','ridge_init','varpro','frozen']:print(c,m,np.mean([r[3:] for r in rows if r[1:3]==(c,m)],axis=0))
