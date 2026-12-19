"""Seed-anchored local maxima in graph extension space.
Neighbourhood: one directed edge toggle at fixed size, or deletion of
one of the two newly added vertices (seed vertices never changed).
Absolute conditional excess, symmetric max-statistic over both sizes.
Exploratory: adaptive parent selection not independently validated."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
from frozen_extension import seeds,extend,frozen_shuffle
from source import circuit

def canonical(path,n):
 if len(path)==1:return path
 x,y=path
 # Exchange the two new vertices, preserving all parent roles.
 low=(1<<n)-1
 a=y&low; b=(y>>(n+1))&low
 z=a|(b<<n)
 w=(x&low)|((x>>n)<< (n+1))
 w|=((y>>(2*n+1))&1)<<n
 w|=((y>>n)&1)<<(2*n+1)
 return min(path,(z,w)) if z else path

def enumerate_paths(a,emb,n):
 out={}
 for s,e in extend(a,emb).items():
  out[(s,)]=e
  for t,f in extend(a,e).items():
   key=canonical((s,t),n)
   if key!=(s,t):f=[p[:-2]+(p[-1],p[-2]) for p in f]
   out.setdefault(key,[]).extend(f)
 return out

def neighbours(path,n):
 for i,s in enumerate(path):
  for bit in range(2*(n+i)):
   q=list(path);q[i]=s^(1<<bit)
   if q[0]==0:continue
   if len(q)==2 and not q[1]:continue
   yield canonical(tuple(q),n)
 if len(path)==2:
  x,y=path;low=(1<<n)-1
  yield (x,)
  z=(y&low)|(((y>>(n+1))&low)<<n)
  if z:yield (z,)

def local_peaks(scores,n):
 # Equal-score connected plateaus are treated as a single local maximum.
 remaining=set(scores);peaks=[]
 while remaining:
  root=min(remaining);remaining.remove(root);todo=[root];plateau=[root];higher=False
  while todo:
   x=todo.pop()
   for y in neighbours(x,n):
    if y not in scores:continue
    if scores[y]>scores[root]:higher=True
    elif scores[y]==scores[root] and y in remaining:
     remaining.remove(y);todo.append(y);plateau.append(y)
  if not higher and scores[root]>0:peaks.append(min(plateau))
 return peaks

def test(a,emb,rng,args):
 n=len(emb[0]);mask=np.zeros_like(a)
 for p in emb:mask[np.ix_(p,p)]=True
 hub,ha=frozen_shuffle(a,mask,rng,args.swaps*int(a.sum()))
 graphs=[a]
 for _ in range(args.draws):
  b,_=frozen_shuffle(hub,mask,rng,args.swaps*int(a.sum()));graphs.append(b)
 obs=enumerate_paths(a,emb,n)
 def count(d):return {k:len({tuple(sorted(p)) for p in v}) for k,v in d.items()}
 cs=[count(obs)]+[count(enumerate_paths(g,emb,n)) for g in graphs[1:]]
 keys=sorted(set().union(*(c.keys() for c in cs)))
 if not keys:return []
 H=np.array([[c.get(k,0) for k in keys] for c in cs],dtype=float)
 keep=H.max(0)>=2;H=H[:,keep];keys=[k for k,b in zip(keys,keep) if b]
 if not keys:return []
 Z=H-(H.sum(0)-H)/args.draws
 maxima=Z.max(1);scores=dict(zip(keys,Z[0]))
 peaks=local_peaks(scores,n)
 dominated={p for k in keys if len(k)==2 for p in neighbours(k,n) if len(p)==1 and p in scores and scores[k]>=scores[p]}
 peaks=[k for k in peaks if k not in dominated]
 index={k:i for i,k in enumerate(keys)};rows=[]
 for k in sorted(peaks,key=lambda k:(-scores[k],k)):
  j=index[k];p=float(np.mean(maxima>=Z[0,j]))
  if k not in obs:continue
  rows.append((dict(path=k,observed=int(H[0,j]),expected=float(H[0,j]-Z[0,j]),excess=float(Z[0,j]),p=p,hub_accepted=ha,tests=len(keys)),obs[k]))
 return rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--draws',type=int,default=99);p.add_argument('--depth',type=int,default=10);p.add_argument('--seed',type=int,default=731);p.add_argument('--alpha',type=float,default=.05);p.add_argument('--swaps',type=int,default=30);p.add_argument('--max-tests',type=int,default=10);args=p.parse_args()
 if min(args.draws,args.swaps,args.max_tests)<1 or args.depth<6 or not 0<args.alpha<1:p.error('invalid parameters')
 a=circuit('worm','higher')[0]>0
 ss=seeds(a,4095);queue=[((),[q for s in ss for q in itertools.permutations(s)])];rng=np.random.default_rng(args.seed);rows=[];tested=0
 while queue and tested<args.max_tests:
  path,emb=queue.pop(0);n=len(emb[0])
  if n+2>args.depth:continue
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
