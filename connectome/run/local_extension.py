"""Seed-anchored local maxima in graph extension space.
Neighbourhood: one directed edge toggle at fixed size, or deletion of
one of the two newly added vertices (seed vertices never changed).
Absolute conditional excess, symmetric max-statistic over both sizes.
Exploratory: adaptive parent selection not independently validated."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
from frozen_extension import extend,frozen_shuffle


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

def enumerate_paths(a,emb,n,norm=None,width=2,kernel=extend):
 if norm is None:norm=normalizer(n,parent_orders(emb))
 out={}
 # Every valid order is enumerated, so retain just the canonical keys.
 for s,e in kernel(a,emb).items():
  if norm((s,))!=(s,):continue
  out[(s,)]=e
  if width==2:
   for t,f in kernel(a,e).items():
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

def counts(d):
 return {k:len({tuple(sorted(p)) for p in v}) for k,v in d.items()}

def null_count(rng):
 hub,mask,steps,shuffle,emb,n,norm,width,kernel,cliques,orders=_job
 b,_=shuffle(hub,mask,rng,steps)
 if cliques:
  from extension_fast import clique_counts
  return clique_counts(b,cliques,width)
 if orders is not None:
  from extension_fast import deep_counts
  return deep_counts(b,emb,orders,width)
 return counts(enumerate_paths(b,emb,n,norm,width,kernel))

def simulate(job,rng,draws,workers):
 # Linux fork shares the immutable graph and parent. Replay the same
 # proposal stream irrespective of worker count, including serial Python.
 import multiprocessing as mp,copy
 global _job
 _job=job
 try:
  if workers==1:return [null_count(rng) for _ in range(draws)]
  hub,_,steps=job[:3]
  m=int(hub.sum())
  states=[]
  for _ in range(draws):
   states.append(copy.deepcopy(rng))
   rng.integers(m,size=(steps,2))
  with mp.get_context('fork').Pool(min(draws,workers)) as pool:
   return pool.map(null_count,states,chunksize=1)
 finally:
  del _job

def clique_seeds(a):
 m=np.triu(a&a.T,1)
 for i,j in zip(*m.nonzero()):
  r=np.flatnonzero(m[i]&m[j])
  for u,v in zip(*m[np.ix_(r,r)].nonzero()):
   yield tuple(map(int,(i,j,r[u],r[v])))

def shared_input_seeds(a):
 # Code 602 has unique roles. Pair (i,j) is reciprocal, u drives both,
 # v drives only i. All other directed edges must be absent.
 for i,j in zip(*np.nonzero(a&a.T)):
  upstream=a[:,i]&~a[i]&~a[j]
  us=np.flatnonzero(upstream&a[:,j])
  vs=np.flatnonzero(upstream&~a[:,j])
  for u in us:
   for v in vs[~(a[u,vs]|a[vs,u])]:
    if u!=v:yield tuple(map(int,(i,u,j,v)))

def test(a,emb,rng,args):
 n=len(emb[0]);mask=np.zeros_like(a)
 for p in emb:mask[np.ix_(p,p)]=True
 shuffle,kernel=frozen_shuffle,extend
 if getattr(args,'engine','python')=='c':
  from extension_fast import shuffle,extend as kernel
 steps=args.swaps*int(a.sum())
 hub,ha=shuffle(a,mask,rng,steps)
 norm=normalizer(n,parent_orders(emb))
 width=min(2,args.depth-n)
 obs=enumerate_paths(a,emb,n,norm,width,kernel)
 cliques=None
 if n==4 and kernel is not extend and len(parent_orders(emb))==24:
  candidate=sorted({tuple(sorted(p)) for p in emb})
  if len(set(emb))==24*len(candidate):cliques=candidate
 orders=parent_orders(emb) if kernel is not extend and n<=15 else None
 job=(hub,mask,steps,shuffle,emb,n,norm,width,kernel,cliques,orders)
 if getattr(args,'checkpoint',None):
  from overnight_counts import screen
  result=screen(job,rng,args,obs,n,norm)
  for r,_ in result:r['hub_accepted']=ha
  return result
 cs=[counts(obs)]+simulate(job,rng,args.draws,getattr(args,'workers',1))
 keys=sorted(set().union(*(c.keys() for c in cs)))
 if not keys:return []
 H=np.array([[c.get(k,0) for k in keys] for c in cs],dtype=float)
 keep=H.max(0)>=2;H=H[:,keep];keys=[k for k,b in zip(keys,keep) if b]
 if not keys:return []
 # Integer numerator keeps equal excesses exactly tied.
 Z=H.astype(np.int64)*(args.draws+1)-H.sum(0,dtype=np.int64)
 # Pooled counts keep strata invariant to the observed row label.
 bins=np.digitize(H.mean(0),[1,4,16,64]) if getattr(args,'stratified',False) else np.zeros(len(keys),int)
 maxima={i:Z[:,bins==i].max(1) for i in np.unique(bins)}
 scores=dict(zip(keys,Z[0]))
 peaks=local_peaks(scores,n,norm)
 index={k:i for i,k in enumerate(keys)};rows=[]
 for k in sorted(peaks,key=lambda k:(-scores[k],k)):
  j=index[k];p=min(1.,len(maxima)*float(np.mean(maxima[bins[j]]>=Z[0,j])))
  if k not in obs:continue
  rows.append((dict(path=k,observed=int(H[0,j]),expected=float(H[1:,j].mean()),excess=float(Z[0,j]/args.draws),p=p,hub_accepted=ha,tests=len(keys),strata=len(maxima)),obs[k]))
 return rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--draws',type=int,default=199);p.add_argument('--depth',type=int,default=10);p.add_argument('--seed',type=int,default=731);p.add_argument('--alpha',type=float,default=.05);p.add_argument('--swaps',type=int,default=30);p.add_argument('--max-tests',type=int,default=10)
 p.add_argument('--engine',choices=['c','python'],default='c')
 p.add_argument('--workers',type=int,default=1)
 p.add_argument('--motif',type=int,choices=[4095,602],default=4095)
 p.add_argument('--animal',choices=['worm','fly'],default='worm')
 p.add_argument('--stage',default='higher')
 p.add_argument('--stratified',action='store_true')
 p.add_argument('--grow-shoulders',action='store_true')
 p.add_argument('--checkpoint',help='C stratified screen including singletons, cache directory')
 p.add_argument('--model',type=int,choices=range(8101,8107))
 p.add_argument('--output',default='local_extension_results.json')
 args=p.parse_args()
 if args.grow_shoulders and not args.checkpoint:p.error("shoulders require --checkpoint")
 if args.checkpoint and (not args.stratified or args.engine!='c' or args.depth>16):
  p.error('checkpoint requires --stratified, C and depth <=16')
 if args.model and (args.animal!='worm' or args.stage not in ('early','higher')):
  p.error('model requires a matched worm stage')
 if args.workers<1 or (args.engine=='c' and args.depth>33):p.error('invalid workers or depth')

 if min(args.draws,args.swaps,args.max_tests)<1 or args.depth<5 or not 0<args.alpha<1:p.error('invalid parameters')
 if (5 if args.stratified else 1)/(args.draws+1)>args.alpha/args.max_tests:
  p.error('increase --draws: minimum attainable p exceeds alpha / max-tests')
 from source import circuit
 a=circuit(args.animal,args.stage)[0]>0
 if args.model:
  w=np.abs(np.load('models/worm%d.npz'%args.model)[args.stage])
  if w.shape!=a.shape:raise ValueError('model stage shape mismatch')
  np.fill_diagonal(w,-np.inf)
  k=int(a.sum())
  a[:]=False
  a.flat[np.argpartition(w.ravel(),-k)[-k:]]=True
 ss=list(clique_seeds(a) if args.motif==4095 else shared_input_seeds(a))
 if not ss:
  print("no matching four-node seed")
  Path(args.output).write_text(json.dumps(dict(parameters=vars(args),rows=[],tested=0,pending=0,seed_sets=0)))
  return
 queue=[((),[q for s in ss for q in itertools.permutations(s)] if args.motif==4095 else ss)];rng=np.random.default_rng(args.seed);rows=[];tested=0
 print("nodes",len(a),"seed sets",len(ss),flush=True)
 while queue and tested<args.max_tests:
  path,emb=queue.pop(0);n=len(emb[0])
  if n>=args.depth:continue
  tested+=1
  for r,e in test(a,emb,rng,args):
   r.update(parent=path,k=len(e[0]),threshold=args.alpha/args.max_tests)
   r['pass']=r['p']<=r['threshold']
   r['mni']=min(len({q[i] for q in e}) for i in range(len(e[0])))
   rows.append(r);print(r,flush=True)
   if r['pass'] and r['k']<args.depth and (args.grow_shoulders or r.get('kind')!='shoulder'):queue.append((path+r['path'],e))
  Path(args.output).write_text(json.dumps(dict(parameters=vars(args),rows=rows,tested=tested,pending=len(queue),seed_sets=len(ss)),indent=2))
 print('finished',tested,'parent tests;',len(queue),'pending',flush=True)
if __name__=='__main__':main()

