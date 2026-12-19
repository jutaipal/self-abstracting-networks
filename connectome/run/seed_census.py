"""Unroot the directed-edge histograms to count every connected induced four-set once."""
import itertools
import numpy as np
from branch_shard import count
from extension_fast import shuffle

edges=list(itertools.permutations(range(4),2))
bits=np.arange(4096)[:,None]>>np.arange(12)&1
canonical=np.minimum.reduce([
 bits[:,[edges.index((p[i],p[j])) for i,j in edges]]@(1<<np.arange(12))
 for p in itertools.permutations(range(4))])
multiplicity=np.maximum(bits.sum(1),1)

def census(a):
 h=count(a,4,limit=10000000000).astype(np.int64)
 out=np.zeros_like(h)
 np.add.at(out,canonical,h)
 if np.any(out%multiplicity):raise RuntimeError('incomplete edge rooting')
 return out//multiplicity

def run():
 from source import circuit
 import csv
 rng=np.random.default_rng(731)
 with open('seed_census.tsv','w') as f:
  writer=csv.writer(f,delimiter='\t',lineterminator='\n')
  writer.writerow(['stage','model','code','observed','mean','excess']+['null'+str(i) for i in range(19)])
  for stage in ('early','higher','whole'):
   a=circuit('worm',stage)[0]>0
   for model in ([0] if stage=='whole' else [0,*range(8101,8107)]):
    b=a
    if model:
     w=np.abs(np.load('models/worm%d.npz'%model)[stage])
     np.fill_diagonal(w,-np.inf)
     b=np.zeros_like(a)
     k=int(a.sum())
     b.flat[np.argpartition(w.ravel(),-k)[-k:]]=True
    h=census(b)
    mask=np.zeros_like(b)
    steps=30*int(b.sum())
    hub,_=shuffle(b,mask,rng,steps)
    draws=np.array([census(shuffle(hub,mask,rng,steps)[0]) for _ in range(19)])
    for code in np.flatnonzero(h+draws.sum(0)):
     avg=draws[:,code].mean()
     writer.writerow([stage,model,code,h[code],avg,h[code]-avg,*draws[:,code]])
    print(stage,model,h.sum(),(h>=2).sum(),h[4095],flush=True)
if __name__=='__main__':run()
