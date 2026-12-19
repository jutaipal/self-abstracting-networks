"""Conditional extension pilot: freeze parent embeddings, test maximum
incremental extension count against exchangeable hub randomisations.
Exploratory on adaptively selected biological parents."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
from frozen_extension import seeds,extend,frozen_shuffle
from source import circuit

def counts(a,emb):
 return {s:len({tuple(sorted(p)) for p in e}) for s,e in extend(a,emb).items()}

def test(a,emb,rng,draws,steps):
 mask=np.zeros_like(a)
 for p in emb:mask[np.ix_(p,p)]=True
 hub,ha=frozen_shuffle(a,mask,rng,steps)
 graphs=[a];accepted=[]
 for _ in range(draws):
  b,n=frozen_shuffle(hub,mask,rng,steps)
  graphs.append(b);accepted.append(n)
 cs=[counts(g,emb) for g in graphs]
 keys=sorted(set().union(*(c.keys() for c in cs)))
 if not keys:return None
 H=np.array([[c.get(s,0) for s in keys] for c in cs],dtype=float)
 mu=(H.sum(0)-H)/draws
 Z=H-mu  # Absolute background-subtracted excess; no fold change or variance division.
 # Symmetric eligibility; no observed-only screening.
 Z[:,H.max(0)<2]=-np.inf
 maxima=Z.max(1)
 if not np.isfinite(maxima[0]):return None
 j=int(np.argmax(Z[0]))
 return dict(signature=keys[j],observed=int(H[0,j]),expected=float(mu[0,j]),excess=float(Z[0,j]),p=float(np.mean(maxima>=maxima[0])),frozen=int(mask.sum()),hub_accepted=ha,accepted=accepted,tests=len(keys))

def main():
 p=argparse.ArgumentParser();p.add_argument('--draws',type=int,default=199);p.add_argument('--depth',type=int,default=20);p.add_argument('--seed',type=int,default=730);p.add_argument('--alpha',type=float,default=.05);p.add_argument('--swaps',type=int,default=30);args=p.parse_args()
 if args.draws<1 or args.depth<5 or args.swaps<1 or not 0<args.alpha<1:p.error('invalid parameters')
 a=circuit('worm','higher')[0]>0
 ss=seeds(a,4095)
 emb=[q for s in ss for q in itertools.permutations(s)]
 rng=np.random.default_rng(args.seed);rows=[]
 for k in range(5,args.depth+1):
  r=test(a,emb,rng,args.draws,args.swaps*int(a.sum()))
  if r is None:print('stop: no eligible extension');break
  # Bonferroni over predeclared maximum number of stages.
  r.update(k=k,threshold=args.alpha/(args.depth-4))
  r['pass']=r['excess']>0 and r['p']<=r['threshold']
  print(r,flush=True);rows.append(r)
  Path('incremental_results.json').write_text(json.dumps(dict(parameters=vars(args),rows=rows),indent=2))
  if not r['pass']:print('stop: no supported incremental extension');break
  emb=extend(a,emb)[r['signature']]
  print('minimum node image',min(len({q[i] for q in emb}) for i in range(k)),flush=True)
if __name__=='__main__':main()
