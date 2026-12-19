"""Conditional extension screen using existing null histograms.
For each rooted five-node motif, compare extension multiplicity per
rooted four-node parent. Symmetric leave-one-out max statistic.
This is a ratio-statistic test under the original graph null, NOT
a null conditioned on exact parent counts."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
def decode(code,k):
 a=np.zeros((k,k),dtype=np.uint8)
 for t,(i,j) in enumerate((i,j) for i in range(k) for j in range(k) if i!=j):a[i,j]=(int(code)>>t)&1
 return a
def encode(a,p):
 return sum(int(a[i,j])<<t for t,(i,j) in enumerate((i,j) for i in p for j in p if i!=j))
def parents(code,k):
 a=decode(code,k);out=set()
 for drop in range(2,k):
  p=[i for i in range(k) if i!=drop];seen={0}
  for _ in p:seen|={j for i in seen for j in p if a[i,j] or a[j,i]}
  if len(seen)==len(p):out.add(min(encode(a,(0,1)+q) for q in itertools.permutations(p[2:])))
 return out
def load(d):
 cfg=json.loads((d/'config.json').read_text())
 h=[np.load(d/'observed.npy')]
 for i in range(cfg['draws']):
  with np.load(d/f'draw_{i:04d}.npz') as z:h.append(z['h'])
 return cfg,np.stack(h)
def main():
 p=argparse.ArgumentParser();p.add_argument('child',type=Path);p.add_argument('parent',type=Path);args=p.parse_args()
 c,H=load(args.child);b,B=load(args.parent)
 for key in ('animal','stage','draws','seed','swaps','degree_only','graph_sha256'):assert c[key]==b[key],key
 assert c['k']==b['k']+1
 # All graphs enter selection symmetrically; process in bounded batches.
 maxima=np.full(len(H),-np.inf);top=[]
 for code in np.flatnonzero(H.max(0)>=10):
  for parent in parents(code,c['k']):
   den=B[:,parent].astype(float);num=H[:,code].astype(float)
   if den.max()<10:continue
   assert not np.any((den==0)&(num>0))
   # Stabilise sparse parent counts with a fixed pseudocount.
   r=num/(den+1)
   n=len(r)-1;mu=(r.sum()-r)/n
   sd=np.sqrt(np.maximum(((r*r).sum()-r*r)/n-mu*mu,0))
   z=(r-mu)/np.maximum(sd,0.01)
   maxima=np.maximum(maxima,z)
   top.append((float(z[0]),int(code),int(parent),int(num[0]),int(den[0]),float(r[0]),float(mu[0])))
 if not top:raise RuntimeError('no eligible extensions')
 rows=[dict(z=z,child=code,parent=parent,child_count=num,parent_count=den,ratio=r,expected_ratio=mu,maxT_p=float(np.mean(maxima>=z))) for z,code,parent,num,den,r,mu in sorted(top,reverse=True)[:30]]
 result=dict(global_p=float(np.mean(maxima>=maxima[0])),max_z=float(maxima[0]),extensions=rows)
 (args.child/'extension_screen.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
