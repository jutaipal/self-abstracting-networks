import numpy as np
from itertools import product, combinations
import argparse

def run(seed, strength):
 rng=np.random.default_rng(seed); k=3; d=2
 A=rng.normal(size=(k,d,d))*.24; A[0]=np.diag([.71,.83]); b=rng.normal(size=(k,d))*.35;b[0]=0
 init=rng.normal(size=d)*.3; C=rng.normal(size=(6,3))
 def feat(z,degree):
  return np.column_stack([z[:,0]**i*z[:,1]**(n-i) for n in range(degree+1) for i in range(n+1)])
 def oracle(ws):
  z=np.tile(init,(len(ws),1))
  for a in np.array(ws,dtype=int).T:
   z=np.einsum('bi,bij->bj',z,A[a])+b[a];z=(1-strength)*z+strength*np.tanh(z)
  return feat(z,2)@C
 words=[w for n in range(5) for w in product(range(k),repeat=n)]
 mem={}
 for n in range(10):
  ws=list(product(range(k),repeat=n));mem.update(zip(ws,oracle(ws)))
 def hank(a=()):return np.array([[mem[u+a+v] for v in words] for u in words]).reshape(len(words),-1)
 H=hank(); U,s,V=np.linalg.svd(H,full_matrices=False)
 # Six-mode approximation fixed before experiment; this matches quadratic baseline.
 r=6; P=U[:,:r]*np.sqrt(s[:r]);R=np.sqrt(s[:r])[:,None]*V[:r];pi=np.linalg.pinv(P);ri=np.linalg.pinv(R)
 T=np.array([pi@hank((a,))@ri for a in range(k)]); q=R[:,:3];p=P[0]
 ev,E=np.linalg.eig(T[0]); candidates=[j for j in range(r) if abs(ev[j].imag)<1e-7 and abs(ev[j]-1)>.01]
 # Choose primitive pair using eigenvalue products only, not hidden states or test data.
 def score(pair):
  a,b=ev[list(pair)].real; target=np.array([a*a,a*b,b*b]); rest=[ev[j] for j in candidates if j not in pair]
  return sum(min(abs(t-v)**2 for v in rest) for t in target) if rest else np.inf
 if len(candidates)<3:return None
 roots=min(combinations(candidates,2),key=score); E0=E[:,roots].real; E0/=np.maximum(np.std(P@E0,axis=0),1e-10)
 Z=P@E0
 # Compare same-size PCA coordinates to spectral coordinates.
 def fit(M,degree):
  z=P@M; F=feat(z,degree); B=np.array([np.linalg.lstsq(F,P@t@M,rcond=1e-9)[0] for t in T]); W=np.linalg.lstsq(feat(z,2),P@q,rcond=1e-9)[0];return B,W
 B,W=fit(E0,2); M=np.eye(r)[:,1:3]; Bp,Wp=fit(M,2)
 test=[tuple(rng.integers(k,size=15)) for _ in range(1500)]; y=oracle(test); z=np.tile(p,(len(test),1)); x=np.tile(p@E0,(len(test),1)); xp=np.tile(p@M,(len(test),1))
 for a in np.array(test).T:
  z=np.einsum('bi,bij->bj',z,T[a]);x=np.einsum('bi,bij->bj',feat(np.clip(x,-30,30),2),B[a]);xp=np.einsum('bi,bij->bj',feat(np.clip(xp,-30,30),2),Bp[a])
 err=lambda v:np.linalg.norm(v-y)/np.linalg.norm(y)
 return [seed,strength,score(roots)**.5,132, B.size+W.size+2,err(z@q),err(feat(x,2)@W),err(feat(xp,2)@Wp)]
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);args=p.parse_args();print('seed\tstrength\tspectral_mismatch\tflat_values\tnested_values\tflat_nrmse\tnested_nrmse\tpca_nrmse')
 for strength in (0,.25,.5,1):
  for seed in range(args.seeds):
   row=run(seed,strength)
   if row is not None:print(*row,sep='\t',flush=True)
