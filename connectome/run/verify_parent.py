"""Conditional one-node follow-up of the previously selected whole-worm parent."""
import itertools,json
from types import SimpleNamespace
import numpy as np
import local_extension as le
import extension_fast as c
from source import circuit

def main():
 a=circuit('worm','whole')[0]>0
 seeds=[q for p in le.clique_seeds(a) for q in itertools.permutations(p)]
 emb=le.enumerate_paths(a,seeds,4,kernel=c.extend)[3,7]
 reference=le.counts(le.enumerate_paths(a,emb,6,width=1))
 if c.deep_counts(a,emb,le.parent_orders(emb),1)!=reference:
  raise AssertionError('seven-node count disagreement')
 args=SimpleNamespace(depth=7,draws=199,swaps=30,engine='c',workers=3,stratified=True)
 rows=[r for r,_ in le.test(a,emb,np.random.default_rng(732),args)]
 from collections import Counter
 support={}
 for r in rows:
  if r["path"]==(67,):
   hits=le.enumerate_paths(a,emb,6,kernel=c.extend,width=1)[67,]
   support["new_vertex"]=dict(Counter(p[-1] for p in hits))
   support["seed_sets"]=dict(Counter(str(tuple(sorted(p[:4]))) for p in hits))
 print(len(emb),len(reference),sum(reference.values()),len(rows),min(rows,key=lambda r:r['p']))
 with open('parent7.json','w') as f:
  json.dump(dict(seed=732,parent=[3,7],support_67=support,parameters=vars(args),rows=rows),f,indent=2)

if __name__=='__main__':main()
