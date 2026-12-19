import tempfile
import ctypes as ct, itertools as it, numpy as np, subprocess, time, json
from pathlib import Path
D=Path(__file__).parent
_build=tempfile.TemporaryDirectory()
_lib=str(Path(_build.name)/'branch_shard.so')
subprocess.run(['cc','-O3','-Wall','-Wextra','-Werror','-shared','-fPIC',str(D/'branch_shard.c'),'-o',_lib],check=True)
f=ct.CDLL(_lib).branch_counts
f.argtypes=[np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS'),ct.c_int,ct.c_int,np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS'),ct.c_uint64];f.restype=ct.c_int
def count(a,k,limit=3000000):
 a=np.asarray(a)
 if a.ndim!=2 or a.shape[0]!=a.shape[1] or not 1<=len(a)<=46340 or not np.all((a==0)|(a==1)) or np.any(np.diag(a)): raise ValueError("expected square binary loop-free adjacency")
 if not isinstance(k,(int,np.integer)) or not 2<=k<=5: raise ValueError("k must be 2..5")
 if not isinstance(limit,(int,np.integer)) or not 0<=limit<2**64-1: raise ValueError("invalid visit limit")
 a=np.ascontiguousarray(a,dtype=np.uint8);h=np.zeros(1<<(k*(k-1)),np.uint64);r=f(a,len(a),k,h,limit)
 if r: raise RuntimeError(f'count incomplete: {r}')
 return h
def reference(a,k):
 h=np.zeros(1<<(k*(k-1)),np.uint64)
 for u,v in zip(*np.where(a)):
  for extra in it.combinations(set(range(len(a)))-{u,v},k-2):
   p=(u,v)+extra;b=a[np.ix_(p,p)];seen={0}
   for _ in p:seen|={j for i in seen for j in range(k) if b[i,j] or b[j,i]}
   if len(seen)!=k:continue
   h[min(sum(int(a[x,y])<<i for i,(x,y) in enumerate((x,y) for x in q for y in q if x!=y)) for q in ((u,v)+e for e in it.permutations(extra)))]+=1
 return h
if __name__=='__main__':
 rng=np.random.default_rng(721)
 for _ in range(30):
  a=rng.random((7,7))<rng.uniform(.05,.8);np.fill_diagonal(a,False)
  for k in (3,4,5):np.testing.assert_array_equal(count(a,k),reference(a,k))
 print('90 reference comparisons passed',flush=True)
 rows=[]
 for animal,stage,labels in [('worm','sensory',['S']),('worm','higher',['I']),('fly','relay',['LN','PN','PN-somato']),('fly','higher',['KC','MBIN','MBON','MB-FBN','MB-FFN','CN'])]:
  z=np.load(D.parent/'data'/(animal+'.npz'));ix=np.isin(z['labels'],labels);a=z['mat'][np.ix_(ix,ix)]>0
  for k in (3,4,5):
   t=time.perf_counter();row=dict(animal=animal,stage=stage,k=k)
   try:
    h=count(a,k);row.update(occurrences=int(h.sum()),types=int(np.count_nonzero(h)))
   except RuntimeError as e:row['error']=str(e)
   row['seconds']=time.perf_counter()-t;rows.append(row);print(row,flush=True)
 (D/'branch_shard_results.json').write_text(json.dumps(rows,indent=2))
