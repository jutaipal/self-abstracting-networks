"""Seed-anchored local maxima in graph extension space.
Neighbourhood: one directed edge toggle at fixed size, or deletion of
one of the two newly added vertices (seed vertices never changed).
Absolute conditional excess, symmetric max-statistic over both sizes.
Exploratory: adaptive parent selection not independently validated."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
from frozen_extension import seeds,extend,frozen_shuffle


def parent_orders(emb):
 # All compatible role assignments of one parent instance. The initial
 # clique supplies all permutations. Each extension retains every ordering
 # realising its canonical signature, including ties under exchange.
 p=emb[0]
 pos={v:i for i,v in enumerate(p)}
 return tuple(sorted({tuple(pos[v] for v in q) for q in emb
                      if set(q)==set(p) and set(q[:4])==set(p[:4])}))

def exchange(x,y,n):
 low=(1<<n)-1
 z=(y&low)|(((y>>(n+1))&low)<<n)
 w=(x&low)|((x>>n)<<(n+1))
 w|=((y>>(2*n+1))&1)<<n
 w|=((y>>n)&1)<<(2*n+1)
 return z,w

def normalizer(n,orders):
 from functools import lru_cache
 @lru_cache(None)
 def variants(s,m):
  fixed=s & ((1<<n)|(1<<(2*n+1))) if m>n else 0
  return tuple(fixed | sum(((s>>j)&1)<<i | ((s>>(j+m))&1)<<(i+m)
                           for i,j in enumerate(order)) for order in orders)
 @lru_cache(None)
 def normalize(path):
  if len(path)==1:return (min(variants(path[0],n)),)
  x,y=path
  pairs=[path,exchange(x,y,n)]
  return min((a,b) for u,v in pairs if u and v
             for a,b in zip(variants(u,n),variants(v,n+1)))
 return normalize

def canonical(path,n):
 # Fixed parent roles, useful for comparing the two growth orders.
 if len(path)==1:return path
 other=exchange(*path,n)
 return min(path,other) if all(other) else path

def enumerate_paths(a,emb,n,norm=None,width=2):
 if norm is None:norm=normalizer(n,parent_orders(emb))
 out={}
 # Every valid order is enumerated, so retain just the canonical keys.
 for s,e in extend(a,emb).items():
  if norm((s,))!=(s,):continue
  out[(s,)]=e
  if width==2:
   for t,f in extend(a,e).items():
    if norm((s,t))==(s,t):out[(s,t)]=f
 return out

def neighbours(path,n,norm=None):
 if norm is None:norm=lambda q:canonical(q,n)
 for i,s in enumerate(path):
  for bit in range(2*(n+i)):
   q=list(path);q[i]=s^(1<<bit)
   if not all(q):
    if len(q)==1:continue
    q=exchange(*q,n)
    if not all(q):continue
   yield norm(tuple(q))
 if len(path)==2:
  yield norm(path[:1])
  z,_=exchange(*path,n)
  if z:yield norm((z,))

def local_peaks(scores,n,norm=None):
 # Symmetrise deletion links before traversing equal-excess plateaus.
 adj={k:set() for k in scores if scores[k]>0}
 for k in adj:
  for q in neighbours(k,n,norm):
   if q in adj:
    adj[k].add(q)
    adj[q].add(k)
 remaining=set(adj);peaks=[]
 for root in sorted(adj,key=lambda k:(len(k),k)):
  if root not in remaining:continue
  remaining.remove(root);todo=[root];higher=False
  while todo:
   for y in adj[todo.pop()]:
    if scores[y]>scores[root]:higher=True
    elif scores[y]==scores[root] and y in remaining:
     remaining.remove(y);todo.append(y)
  if not higher:peaks.append(root)
 return peaks

def test(a,emb,rng,args):
 n=len(emb[0]);mask=np.zeros_like(a)
 for p in emb:mask[np.ix_(p,p)]=True
 hub,ha=frozen_shuffle(a,mask,rng,args.swaps*int(a.sum()))
 graphs=[a]
 for _ in range(args.draws):
  b,_=frozen_shuffle(hub,mask,rng,args.swaps*int(a.sum()));graphs.append(b)
 norm=normalizer(n,parent_orders(emb))
 width=min(2,args.depth-n)
 obs=enumerate_paths(a,emb,n,norm,width)
 def count(d):return {k:len({tuple(sorted(p)) for p in v}) for k,v in d.items()}
 cs=[count(obs)]+[count(enumerate_paths(g,emb,n,norm,width)) for g in graphs[1:]]
 keys=sorted(set().union(*(c.keys() for c in cs)))
 if not keys:return []
 H=np.array([[c.get(k,0) for k in keys] for c in cs],dtype=float)
 keep=H.max(0)>=2;H=H[:,keep];keys=[k for k,b in zip(keys,keep) if b]
 if not keys:return []
 # Integer numerator keeps equal excesses exactly tied.
 Z=H.astype(np.int64)*(args.draws+1)-H.sum(0,dtype=np.int64)
 maxima=Z.max(1);scores=dict(zip(keys,Z[0]))
 peaks=local_peaks(scores,n,norm)
 index={k:i for i,k in enumerate(keys)};rows=[]
 for k in sorted(peaks,key=lambda k:(-scores[k],k)):
  j=index[k];p=float(np.mean(maxima>=Z[0,j]))
  if k not in obs:continue
  rows.append((dict(path=k,observed=int(H[0,j]),expected=float(H[1:,j].mean()),excess=float(Z[0,j]/args.draws),p=p,hub_accepted=ha,tests=len(keys)),obs[k]))
 return rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--draws',type=int,default=199);p.add_argument('--depth',type=int,default=10);p.add_argument('--seed',type=int,default=731);p.add_argument('--alpha',type=float,default=.05);p.add_argument('--swaps',type=int,default=30);p.add_argument('--max-tests',type=int,default=10);args=p.parse_args()
 if min(args.draws,args.swaps,args.max_tests)<1 or args.depth<6 or not 0<args.alpha<1:p.error('invalid parameters')
 if 1/(args.draws+1)>args.alpha/args.max_tests:
  p.error('increase --draws: minimum attainable p exceeds alpha / max-tests')
 from source import circuit
 a=circuit('worm','higher')[0]>0
 ss=seeds(a,4095)
 if not ss:raise RuntimeError("no reciprocal four-node seed")
 queue=[((),[q for s in ss for q in itertools.permutations(s)])];rng=np.random.default_rng(args.seed);rows=[];tested=0
 while queue and tested<args.max_tests:
  path,emb=queue.pop(0);n=len(emb[0])
  if n>=args.depth:continue
  tested+=1
  for r,e in test(a,emb,rng,args):
   r.update(parent=path,k=len(e[0]),threshold=args.alpha/args.max_tests)
   r['pass']=r['p']<=r['threshold']
   r['mni']=min(len({q[i] for q in e}) for i in range(len(e[0])))
   rows.append(r);print(r,flush=True)
   if r['pass']:queue.append((path+r['path'],e))
  Path('local_extension_results.json').write_text(json.dumps(dict(parameters=vars(args),rows=rows,tested=tested,pending=len(queue)),indent=2))
 print('finished',tested,'parent tests;',len(queue),'pending',flush=True)
if __name__=='__main__':main()

