import numpy as np
from itertools import product

def run(seed):
 r=np.random.default_rng(seed); d=3; k=4
 A=r.normal(size=(k,d,d))/np.sqrt(d); A/=1.5
 a=r.normal(size=d); b=r.normal(size=d)
 def f(s):
  z=a.copy()
  for c in s:z=z@A[c]
  return z@b
 words=[p for n in range(3) for p in product(range(k),repeat=n)]
 memory={u+v:f(u+v) for u in words for v in words}
 memory.update({u+(c,)+v:f(u+(c,)+v) for u in words for v in words for c in range(k)})
 # No oracle access during abstraction: only stored values.
 H=np.array([[memory[u+v] for v in words] for u in words]); U,S,V=np.linalg.svd(H,full_matrices=False)
 rank=np.sum(S>S[0]*1e-10); P=U[:,:rank]*np.sqrt(S[:rank]); Q=np.sqrt(S[:rank])[:,None]*V[:rank]
 T=np.array([np.linalg.pinv(P)@np.array([[memory[u+(c,)+v] for v in words] for u in words])@np.linalg.pinv(Q) for c in range(k)])
 def g(s):
  z=P[0].copy()
  for c in s:z=z@T[c]
  return z@Q[:,0]
 test=[tuple(r.integers(k,size=8)) for _ in range(1000)]
 y=np.array([f(s) for s in test]); err=lambda x: np.sqrt(np.mean((x-y)**2))/np.sqrt(np.mean(y*y))
 return seed,len(memory),rank,T.size+2*rank,err(np.array([memory.get(s,0) for s in test])),err(np.array([g(s) for s in test]))
if __name__=='__main__':
 print('seed\tstored_values\trank\tparameters\tmemory_nrmse\trealisation_nrmse')
 for i in range(10):print(*run(i),sep='\t')
