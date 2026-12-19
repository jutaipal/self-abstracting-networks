import itertools,zipfile,json,collections
from pathlib import Path
import numpy as np
import local_extension as le, extension_fast as c
import sys
z=zipfile.ZipFile(sys.argv[1])
def hits(a,e,path):
 for k in path:
  e=[q for i in range(0,len(e),128) for q in c.extend(a,e[i:i+128]).get(k,())]
 return e
for animal in ['worm','fly']:
 a=np.load('../data/'+animal+'.npz')['mat']>0
 seeds=[q for p in le.clique_seeds(a) for q in itertools.permutations(p)]
 d=json.loads(z.read(animal+'_whole_4095_'+('8' if animal=='worm' else '6')+'_natural.json'))
 unique=collections.defaultdict(set)
 for r in d['rows']:
  if not r['pass']:continue
  e=hits(a,seeds,r['parent']+r['path'])
  sets=set(tuple(sorted(q)) for q in e)
  assert len(sets)==r['observed']
  shared=set.intersection(*(set(q) for q in sets))
  unique[r['k']].update(sets)
  print(animal,r['parent'],r['path'],len(sets),sorted(shared),flush=True)
 print({k:len(v) for k,v in unique.items()})
