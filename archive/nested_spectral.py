import numpy as np
from itertools import product
import argparse

def run(seed,degree):
 rng=np.random.default_rng(seed); k=3; d=2
 # One identifiable anchor transition; others mix the underlying coordinates.
 A=rng.normal(size=(k,d,d))*.22; A[0]=np.diag([.71,.83]); b=rng.normal(size=(k,d))*.35; b[0]=0
 init=rng.normal(size=d)*.3
 powers=[(i,n-i) for n in range(degree+1) for i in range(n+1)]
 C=rng.normal(size=(len(powers),3))
 def states(words):
  z=np.tile(init,(len(words),1))
  for i in np.array(words,dtype=int).T:z=np.einsum('bi,bij->bj',z,A[i])+b[i]
  return z
 def features(z,p):return np.prod(z[:,None,:]**np.array(p)[None,:,:],axis=2)
 def oracle(words):return features(states(words),powers)@C
 # Replay memory, complete short words; no access to true dynamics during fitting.
 words=[w for n in range(5) for w in product(range(k),repeat=n)]
 memory={}
 for n in range(10):
  ws=list(product(range(k),repeat=n));memory.update(zip(ws,oracle(ws)))
 H=np.array([[memory[u+v] for v in words] for u in words]).reshape(len(words),-1)
 U,s,V=np.linalg.svd(H,full_matrices=False);r=int(sum(s>s[0]*1e-11)); P=U[:,:r]*np.sqrt(s[:r]);R=np.sqrt(s[:r])[:,None]*V[:r]; pi=np.linalg.pinv(P);ri=np.linalg.pinv(R)
 T=np.array([pi@np.array([[memory[u+(a,)+v] for v in words] for u in words]).reshape(H.shape)@ri for a in range(k)])
 q=R[:,:3];p=P[0]
 # Discover primitive eigenfunctions: descending magnitudes, reject products of earlier roots.
 ev,E=np.linalg.eig(T[0]); assert max(abs(ev.imag))<1e-6
 ev=ev.real;E=E.real; order=np.argsort(-abs(ev)); roots=[]; exps={}
 for j in order:
  v=ev[j]
  if abs(v-1)<1e-7:continue
  opts=[e for e in product(range(7),repeat=len(roots)) if 2<=sum(e)<=6]
  match=next((e for e in opts if abs(np.prod(ev[roots]**np.array(e))-v)<1e-7),None)
  if match is None:roots.append(j)
 # Reconstruct all spectral modes from discovered primitive coordinates.
 Z=P@E[:,roots];scale=np.std(Z,axis=0); Z/=scale; E0=E[:,roots]/scale
 maxdegree=0
 for j in order:
  opts=[e for e in product(range(7),repeat=len(roots)) if sum(e)<=6]
  match=min(opts,key=lambda e:abs(np.prod(ev[roots]**np.array(e))-ev[j]));maxdegree=max(maxdegree,sum(match))
 # Recover transitions from replay-derived state coordinates, then readout.
 F=np.column_stack([np.ones(len(Z)),Z]); B=np.array([np.linalg.lstsq(F,P@t@E0,rcond=None)[0] for t in T]); pp=[e for e in product(range(maxdegree+1),repeat=len(roots)) if sum(e)<=maxdegree]; D=features(Z,pp); W=np.linalg.lstsq(D,P@q,rcond=None)[0]
 # Build product DAG recursively; reuse lower-order monomials (fixed multiplication primitive).
 def nested_features(z):
  cache={(0,)*len(roots):np.ones(len(z))}
  for e in sorted(pp,key=sum):
   if sum(e)==0:continue
   j=next(i for i,x in enumerate(e) if x); lower=list(e);lower[j]-=1;cache[e]=cache[tuple(lower)]*z[:,j]
  return np.column_stack([cache[e] for e in pp])
 test=[tuple(rng.integers(k,size=15)) for _ in range(1000)]; y=oracle(test); z=np.tile(p,(len(test),1)); x=np.tile(p@E0,(len(test),1))
 for a in np.array(test).T:
  z=np.einsum('bi,bij->bj',z,T[a]);x=np.einsum('bi,bij->bj',np.column_stack([np.ones(len(x)),x]),B[a])
 err=lambda t:np.linalg.norm(t-y)/np.linalg.norm(y)
 flat=k*r*r+r*4; nested=B.size+W.size+len(roots)
 print(seed,degree,r,len(roots),maxdegree,flat,nested,err(z@q),err(nested_features(x)@W),sep='\t',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);a=p.parse_args();print('seed\tdegree\tflat_states\tprimitive_states\trecovered_degree\tflat_values\tnested_values\tflat_nrmse\tnested_nrmse');
 for degree in (2,4):
  for seed in range(a.seeds):run(seed,degree)
