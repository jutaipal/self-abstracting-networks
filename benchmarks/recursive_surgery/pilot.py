import numpy as np
import csv
from pathlib import Path
# Catalogue-only pilot: noisy detectors, sparse effects.
rows=[]
for seed in range(32):
 g=np.random.default_rng(seed+51000); m=128; k=12
 w=np.zeros(m); w[:k]=np.r_[20,8,np.ones(k-2)]
 def data(n):
  f=(g.random((n,m))<.025).astype(float); z=f+g.normal(0,.12,f.shape); y=f@w+g.normal(0,.5,n); return z,f,y
 x,f,y=data(1024); v,h,t=data(4096); clean=h@w
 mu=x.mean(0); x-=mu; v-=mu
 for case in ('base','permutation'):
  yy=y.copy() if case=='base' else g.permutation(y); ym=yy.mean(); yy-=ym
  def fit(ids):
   a=x[:,ids]; return np.linalg.solve(a.T@a+np.eye(len(ids)),a.T@yy)
  order=np.argsort(-abs(x.T@yy)/np.linalg.norm(x,axis=0))
  for method in ('onepass','recursive','joint'):
   ids=[]; r=yy.copy()
   for j in range(k):
    score=abs(x.T@r)/np.linalg.norm(x,axis=0); score[ids]=-1
    ids.append(int(order[j] if method=='onepass' else score.argmax()))
    if method!='onepass':r=yy-x[:,ids]@fit(ids)
   if method=='joint':ids=list(range(m))
   b=fit(ids); pred=v[:,ids]@b+ym; coef=np.zeros(m);coef[ids]=b
   top=np.argsort(-abs(coef))[:k]
   rows.append((seed+51000,case,method,np.mean((pred-clean)**2),sum(top<k),sum((top>=2)&(top<k))))
with Path(__file__).with_name('results.tsv').open('w') as f:
 a=csv.writer(f,delimiter='\t');a.writerow(['seed','case','method','mse','top12_true','top12_weak']);a.writerows(rows)
for c in ('base','permutation'):
 for m in ('onepass','recursive','joint'):print(c,m,np.mean([r[3:] for r in rows if r[1:3]==(c,m)],axis=0))
