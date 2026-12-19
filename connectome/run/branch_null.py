"""Exploratory exchangeable hub randomisation test; independent tasks from hub.
Run from connectome/run. No partial histograms are accepted."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse, ctypes as ct, subprocess, tempfile, json, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from branch_shard import count
from source import circuit
D=Path(__file__).parent
_build=tempfile.TemporaryDirectory()
lib=Path(_build.name)/'null.so'
subprocess.run(['cc','-O3','-Wall','-Wextra','-Werror','-shared','-fPIC',str(D/'branch_null.c'),'-o',str(lib)],check=True)
shuffle=ct.CDLL(str(lib)).shuffle
shuffle.argtypes=[np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS'),ct.c_int,ct.c_uint64,ct.c_uint64,ct.c_int]
shuffle.restype=ct.c_uint64
def randomise(a,seed,rec,steps):
 b=np.array(a,dtype=np.uint8,order='C',copy=True)
 accepted=shuffle(b,len(b),steps,seed,rec)
 if accepted==2**64-1:raise RuntimeError('shuffle failed')
 for axis in (0,1):np.testing.assert_array_equal(a.sum(axis),b.sum(axis))
 if rec:np.testing.assert_array_equal((a*a.T).sum(0),(b*b.T).sum(0))
 assert not np.diag(b).any()
 return b,int(accepted)
def job(a,seed,rec,steps,k,limit,path):
 if path.exists():
  with np.load(path) as z:return z['h'],int(z['accepted'])
 b,accepted=randomise(a,seed,rec,steps)
 h=count(b,k,limit)
 tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,h=h,accepted=accepted);tmp.replace(path)
 return h,accepted
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--animal',choices=['worm','fly'],default='worm')
 p.add_argument('--stage',choices=['early','higher'],default='higher')
 p.add_argument('--k',type=int,choices=[3,4,5],default=5)
 p.add_argument('--draws',type=int,default=19)
 p.add_argument('--workers',type=int,default=8)
 p.add_argument('--seed',type=int,default=728)
 p.add_argument('--swaps',type=int,default=30)
 p.add_argument('--limit',type=int,default=300000000)
 p.add_argument('--degree-only',action='store_true')
 args=p.parse_args()
 if min(args.draws,args.workers,args.swaps,args.limit)<1:p.error('positive parameters required')
 a=(circuit(args.animal,args.stage)[0]>0).astype(np.uint8)
 rec=int(not args.degree_only);steps=int(a.sum())*args.swaps
 config=dict(vars(args));config.pop('workers')
 config['graph_sha256']=hashlib.sha256(a.tobytes()).hexdigest()
 config['code_sha256']={name:hashlib.sha256((D/name).read_bytes()).hexdigest() for name in ('branch_null.py','branch_null.c','branch_shard.py','branch_shard.c')}
 key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
 out=D/'null_results'/key;out.mkdir(parents=True,exist_ok=True)
 (out/'config.json').write_text(json.dumps(config,indent=2))
 seeds=np.random.SeedSequence(args.seed).generate_state(args.draws+1,dtype=np.uint64)
 hub,accepted=randomise(a,int(seeds[0]),rec,steps)
 check,accepted2=randomise(a,int(seeds[0]),rec,steps)
 np.testing.assert_array_equal(hub,check);assert accepted==accepted2
 print('hub accepted',accepted,'of',steps,'output',out,flush=True)
 h0=count(a,args.k,args.limit);np.save(out/'observed.npy',h0)
 hs=[h0]+[None]*args.draws;accept=[None]*args.draws
 with ProcessPoolExecutor(max_workers=args.workers) as pool:
  futures={pool.submit(job,hub,int(s),rec,steps,args.k,args.limit,out/f'draw_{i:04d}.npz'):i for i,s in enumerate(seeds[1:])}
  for done,f in enumerate(as_completed(futures),1):
   i=futures[f];hs[i+1],accept[i]=f.result()
   print(f'{done}/{args.draws} accepted={accept[i]}',flush=True)
 # Symmetric leave-one-out max statistic across all observed/null graphs.
 H=np.stack(hs).astype(np.float64);keep=H.max(0)>=10;ids=np.flatnonzero(keep);H=H[:,keep]
 if not len(ids):raise RuntimeError('no eligible motifs')
 mu=(H.sum(0)-H)/args.draws
 sd=np.sqrt(np.maximum(((H*H).sum(0)-H*H)/args.draws-mu*mu,0))
 Z=(H-mu)/np.maximum(sd,1);maxima=Z.max(1)
 order=np.argsort(-Z[0])[:20]
 rows=[dict(code=int(ids[j]),count=int(H[0,j]),expected=float(mu[0,j]),z=float(Z[0,j]),maxT_p=float(np.mean(maxima>=Z[0,j]))) for j in order]
 result=dict(hub_accepted=accepted,accepted=accept,global_p=float(np.mean(maxima>=maxima[0])),max_z=float(maxima[0]),motifs=rows)
 (out/'summary.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
