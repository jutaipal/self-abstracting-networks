"""Greedy top-peak smoke test, three parent tests at alpha 0.05. True denotes shuffled control."""
import itertools
from types import SimpleNamespace
import numpy as np
import local_extension as le

def planted(copies=16):
 a=np.zeros((8*copies,8*copies),bool)
 emb=[]
 for i in range(0,len(a),8):
  a[i:i+4,i:i+4]=True
  emb.extend(itertools.permutations(range(i,i+4)))
  for x,y in [(0,4),(1,4),(4,2),(2,5),(5,3),(4,5),(5,4),(4,6),(5,6),(6,7),(7,4),(7,5),(7,6)]:
   a[i+x,i+y]=True
 np.fill_diagonal(a,False)
 return a,emb

def run(seed,control=False,noise_level="dense",*,engine="python",workers=1,draws=59,stratified=False):
 a,emb=planted()
 a=np.pad(a,((0,32),(0,32)))
 noise=np.random.default_rng(seed+1000)
 for i in range(16 if noise_level=="dense" else 4):
  if noise_level=="sparse":
   a[8*i+noise.integers(6,8),128+noise.integers(32)]=True
   continue
  a[8*i+noise.integers(4,8),128+noise.integers(32)]=True
  a[128+noise.integers(32),8*i+noise.integers(4,8)]=True
 rng=np.random.default_rng(seed)
 args=SimpleNamespace(draws=draws,depth=10,swaps=4,engine=engine,workers=workers,stratified=stratified)
 if control:
  mask=np.zeros_like(a)
  for p in emb:mask[np.ix_(p,p)]=True
  a,_=le.frozen_shuffle(a,mask,rng,20*int(a.sum()))
 sizes=[4]
 for _ in range(3):
  rows=le.test(a,emb,rng,args)
  if not rows:break
  r,emb=rows[0]
  print(seed,control,noise_level,r,flush=True)
  if r['p']>.05/3:break
  sizes.append(len(emb[0]))
  if sizes[-1]==8 and not control:
   found={tuple(sorted(p)) for p in emb}
   print("exact planted sets",len(found & {tuple(range(i,i+8)) for i in range(0,128,8)}),"of 16, total",len(found))
 return sizes

if __name__=='__main__':
 for seed in (731,732):
  for level in ("sparse","dense"):
   for c in (False,True):print(run(seed,c,level))
