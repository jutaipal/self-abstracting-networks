"""Data-free local spectral reconstruction from a sequence memory.
Only memory responses are used in model selection; fresh oracle calls are evaluation only.
"""
import numpy as np
from itertools import product
import argparse,csv

def run(seed,kind):
 rng=np.random.default_rng(seed); k=3; d=3
 A=rng.normal(size=(k,d,d)); A*=.7/np.linalg.norm(A,axis=(1,2))[:,None,None]
 b=rng.normal(size=(k,d))*.7; a=rng.normal(size=d)*.4
 c=rng.normal(size=d); Q=rng.normal(size=(d,d)); Q=(Q+Q.T)/2
 def f(s):
  z=a.copy()
  for i in s:
   z=z@A[i]+b[i]
   if kind=='nonlinear_transition': z=np.tanh(z)
  return float(z@c+z@Q@z)
 words=[w for l in range(4) for w in product(range(k),repeat=l)]
 mem={w:f(w) for l in range(8) for w in product(range(k),repeat=l)}
 val=list(dict.fromkeys(tuple(rng.integers(k,size=8)) for _ in range(500)))
 mem.update({w:f(w) for w in val})
 H=np.array([[mem[u+v] for v in words] for u in words]); U,S,V=np.linalg.svd(H,full_matrices=False)
 Hc=np.array([[[mem[u+(i,)+v] for v in words] for u in words] for i in range(k)])
 vr=np.array([mem[w] for w in val]); scale=np.sqrt(np.mean(vr**2))
 models=[]
 for rank in range(1,min(len(S),int(sum(S>S[0]*1e-11)))+1):
  root=np.sqrt(S[:rank]); P=U[:,:rank]*root; R=root[:,None]*V[:rank]
  T=np.array([np.linalg.pinv(P)@h@np.linalg.pinv(R) for h in Hc])
  def predict(words,T=T,p=P[0],q=R[:,0]):
   x=np.broadcast_to(p,(len(words),len(p))).copy()
   for i in np.array(words).T:x=np.einsum('bi,bij->bj',x,T[i])
   return x@q
  error=np.sqrt(np.mean((predict(val)-vr)**2))/scale
  models.append((rank,error,predict))
 eligible=[m for m in models if m[1]<=.01]; selected=eligible[0] if eligible else min(models,key=lambda m:m[1]); baseline=models[min(3,len(models)-1)]
 # Evaluation on independent longer sequences, never used in reconstruction.
 test=[tuple(rng.integers(k,size=12)) for _ in range(1500)]; y=np.array([f(w) for w in test]); context=rng.normal(size=len(test)); outer=lambda z:np.tanh(z+context)+.2*z
 def metrics(m):
  r,e,p=m; z=p(test); return r,k*r*r+2*r,e,np.sqrt(np.mean((z-y)**2)/np.mean(y*y)),np.sqrt(np.mean((outer(z)-outer(y))**2)/np.mean(outer(y)**2))
 return [(seed,kind,len(mem),name,*metrics(m)) for name,m in [('rank4',baseline),('adaptive',selected)]]
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);args=p.parse_args(); print('seed\tkind\tmemory_values\tmethod\trank\tparameters\tvalidation_nrmse\ttest_nrmse\touter_nrmse')
 for s in range(args.seeds):
  for kind in ['quadratic_readout','nonlinear_transition']:
   for row in run(s,kind):print(*row,sep='\t')
