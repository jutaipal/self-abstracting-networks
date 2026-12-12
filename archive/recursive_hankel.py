"""Recursive multi-output spectral compression; NumPy only."""
import numpy as np
from itertools import product
import argparse

def run(seed):
 rng=np.random.default_rng(seed); k=3; d=2; m=6
 A=rng.normal(size=(2,k,d,d)); A*=.65/np.linalg.norm(A,axis=(2,3))[:,:,None,None]
 b=rng.normal(size=(2,k,d))*.5; a=rng.normal(size=(2,d))*.2
 C=rng.normal(size=(m,2,6)); C[:2,1]=0; C[4:,0]=0
 def oracle(words):
  z=np.broadcast_to(a,(len(words),2,d)).copy()
  for i in np.array(words).T: z=np.einsum('bji,bjil->bjl',z,A[:,i].transpose(1,0,2,3))+b[:,i].transpose(1,0,2)
  x,y=z[:,:,0],z[:,:,1]; v=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],axis=-1)
  return np.einsum('bji,mji->bm',v,C)
 words=[w for l in range(4) for w in product(range(k),repeat=l)]
 memory={}
 for l in range(8):
  w=list(product(range(k),repeat=l)); memory.update(zip(w,oracle(w)))
 val=[tuple(rng.integers(k,size=8)) for _ in range(400)]; vy=oracle(val)
 test=[tuple(rng.integers(k,size=13)) for _ in range(1000)]; ty=oracle(test)
 H=np.array([[memory[u+v] for v in words] for u in words]); Hc=np.array([[[memory[u+(i,)+v] for v in words] for u in words] for i in range(k)])
 def fit(ids):
  h=H[:,:,ids].reshape(len(words),-1); hc=Hc[:,:,:,ids].reshape(k,len(words),-1)
  U,s,V=np.linalg.svd(h,full_matrices=False); rmax=sum(s>s[0]*1e-10)
  for r in range(1,rmax+1):
   root=np.sqrt(s[:r]); P=U[:,:r]*root; R=root[:,None]*V[:r]; T=np.array([np.linalg.pinv(P)@g@np.linalg.pinv(R) for g in hc]); p=P[0]; q=R[:,:len(ids)]
   def pred(w,p=p,q=q,T=T):
    z=np.broadcast_to(p,(len(w),len(p))).copy()
    for i in np.array(w).T:z=np.einsum('bi,bij->bj',z,T[i])
    return z@q
   e=np.sqrt(np.mean((pred(val)-vy[:,ids])**2)/np.mean(vy[:,ids]**2))
   if e<=.001:break
  return (tuple(ids),r,k*r*r+r*(1+len(ids)),pred,e)
 cache={}
 def get(ids):
  ids=tuple(sorted(ids))
  if ids not in cache:cache[ids]=fit(ids)
  return cache[ids]
 def report(name,groups):
  pred=np.zeros_like(ty)
  for ids,r,c,p,e in groups:pred[:,ids]=p(test)
  err=np.sqrt(np.mean((pred-ty)**2)/np.mean(ty**2)); outer=lambda x:np.tanh(x[:,0]+x[:,2]*x[:,4])+np.sin(x[:,1]-x[:,3])+x[:,5]
  oe=np.sqrt(np.mean((outer(pred)-outer(ty))**2)/np.mean(outer(ty)**2))
  print(seed,name,sum(g[2] for g in groups),sum(g[1] for g in groups),err,oe,';'.join(','.join(map(str,g[0])) for g in groups),sep='\t')
 groups=[get([i]) for i in range(m)]; report('independent',groups)
 while True:
  opts=[]
  for i in range(len(groups)):
   for j in range(i+1,len(groups)):
    g=get(groups[i][0]+groups[j][0]); saving=groups[i][2]+groups[j][2]-g[2]
    if saving>0 and g[4]<=.001:opts.append((saving,i,j,g))
  if not opts:break
  _,i,j,g=max(opts,key=lambda x:x[0]);groups=[v for n,v in enumerate(groups) if n not in (i,j)]+[g]
 report('recursive',groups); report('global',[get(range(m))])
 # Overlapping proposals: all partitions, with candidate groups fitted on same memory.
 def partitions(xs):
  if not xs:yield [];return
  for p in partitions(xs[1:]):
   yield [[xs[0]]]+p
   for i in range(len(p)):yield p[:i]+[[xs[0]]+p[i]]+p[i+1:]
 best=min(([get(g) for g in p] for p in partitions(list(range(m)))),key=lambda gs:sum(g[2] for g in gs) if all(g[4]<=.001 for g in gs) else float('inf'))
 report('all_partitions',best)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);a=p.parse_args();print('seed\tmethod\tparameters\tstates\ttest_nrmse\touter_nrmse\tgroups')
 for s in range(a.seeds):run(s)
