"""Exploratory frozen-seed recursive search, worm higher circuit.
Freeze all internal dyads of selected four-node seed instances.
Use the same deterministic extension beam on observed and null graphs.
No confirmatory p-values: seed and beam selected on observed data."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
from source import circuit
from conditional_screen import decode
from branch_null import randomise
def seeds(a,code):
 target=decode(code,4)
 # Fully reciprocal clique has a unique unordered representation.
 if code!=4095:raise ValueError('pilot supports reciprocal clique 4095 only')
 mutual=a&a.T
 return [p for p in itertools.combinations(range(len(a)),4) if mutual[np.ix_(p,p)].sum()==12]
def frozen_shuffle(a,mask,rng,steps):
 # Symmetric directed switches, preserving individual mutual degrees.
 b=a.copy();e=np.argwhere(b);accepted=0
 for i,j in rng.integers(len(e),size=(steps,2)):
  x,y=map(int,e[i]);z,w=map(int,e[j])
  if len({x,y,z,w})!=4 or b[x,w] or b[z,y]:continue
  if b[y,x]!=b[w,z] or b[w,x] or b[y,z]:continue
  if any(mask[u,v] for u,v in ((x,y),(z,w),(x,w),(z,y))):continue
  if b[y,x]:
   p=np.flatnonzero((e[:,0]==y)&(e[:,1]==x))[0]
   q=np.flatnonzero((e[:,0]==w)&(e[:,1]==z))[0]
   b[y,x]=b[w,z]=0;b[y,z]=b[w,x]=1;e[p,1]=z;e[q,1]=x
  b[x,y]=b[z,w]=0;b[x,w]=b[z,y]=1;e[i,1]=w;e[j,1]=y;accepted+=1
 assert np.array_equal(a[mask],b[mask])
 for axis in (0,1):np.testing.assert_array_equal(a.sum(axis),b.sum(axis))
 np.testing.assert_array_equal((a&a.T).sum(0),(b&b.T).sum(0))
 return b,accepted
def extend(a,embeddings):
 out={}
 for p in embeddings:
  candidates=np.flatnonzero(a[list(p)].any(0)|a[:,list(p)].any(1))
  for v in candidates:
   v=int(v)
   if v in p:continue
   # Seed vertices interchangeable initially; retain all 24 orderings.
   sig=sum(int(a[u,v])<<i | int(a[v,u])<<(i+len(p)) for i,u in enumerate(p))
   out.setdefault(sig,[]).append(p+(v,))
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('--draws',type=int,default=19);p.add_argument('--depth',type=int,default=10);p.add_argument('--beam',type=int,default=3);p.add_argument('--seed',type=int,default=729);args=p.parse_args()
 a=(circuit('worm','higher')[0]>0);ss=seeds(a,4095)
 if not ss:raise RuntimeError('no seed')
 mask=np.zeros_like(a)
 for s in ss:mask[np.ix_(s,s)]=True
 print('seed sets',ss,'frozen dyads',int(mask.sum()),flush=True)
 rng=np.random.default_rng(args.seed);graphs=[a]
 for i in range(args.draws):
  b,n=frozen_shuffle(a,mask,rng,30*int(a.sum()));graphs.append(b);print('null',i+1,'accepted',n,flush=True)
 initial=[q for s in ss for q in itertools.permutations(s)]
 beam=[((),[initial for g in graphs])];rows=[]
 for k in range(5,args.depth+1):
  candidates=[]
  for path,emb in beam:
   ex=[extend(g,e) for g,e in zip(graphs,emb)]
   for sig in ex[0]:
    es=[d.get(sig,[]) for d in ex]
    # Count distinct vertex sets, not permutations of the same set.
    counts=np.array([len({tuple(sorted(q)) for q in e}) for e in es])
    if counts[0]<2:continue
    mu=counts[1:].mean();score=(counts[0]-mu)/max(1,counts[1:].std())
    candidates.append((score,path+(sig,),es,counts))
  candidates.sort(key=lambda x:(-x[0],x[1]))
  beam=[];seen=set()
  for score,path,es,counts in candidates:
   key=frozenset(tuple(sorted(q)) for q in es[0])
   if key in seen:continue
   seen.add(key);beam.append((path,es))
   row=dict(k=k,path=path,observed=int(counts[0]),expected=float(counts[1:].mean()),score=float(score),counts=counts.tolist())
   rows.append(row);print(row,flush=True)
   if len(beam)>=args.beam:break
  Path('frozen_extension_results.json').write_text(json.dumps(dict(parameters=vars(args),seeds=ss,rows=rows),indent=2))
  if not beam:break
if __name__=='__main__':main()
