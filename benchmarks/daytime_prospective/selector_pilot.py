#!/usr/bin/env python3
"""Fresh stress-test of the previously frozen conservative selector."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ.setdefault(key,'1')
import argparse,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'transfer_pilot'))
# In repository checkout sibling is primitive_transfer, not transfer_pilot.
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'primitive_transfer'))
from benchmark import generate,fit_methods,evaluate,aggregate,write_rows
from night import conservative_adaptive

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--first',type=int,default=68401);p.add_argument('--seeds',type=int,default=6);p.add_argument('--out',type=Path,default=Path('selector_results'));a=p.parse_args()
 rows=[]
 for seed in range(a.first,a.first+a.seeds):
  for cond in ('shared','mixed','unrelated'):
   D=generate(seed,cond,d=48,n=350,source_n=2000,nval=200,noise=2.5)
   methods=fit_methods(D);methods['conservative_adaptive']=conservative_adaptive(D,methods)
   rows.extend(evaluate(D,m) for m in methods.values())
   write_rows(a.out/'runs.tsv',rows)
   print(seed,cond,methods['adaptive'].notes,methods['conservative_adaptive'].notes,flush=True)
 write_rows(a.out/'means.tsv',aggregate(rows))
 (a.out/'manifest.json').write_text(json.dumps(dict(first=a.first,seeds=a.seeds,d=48,n=350,source_n=2000,nval=200,noise=2.5,replicas=1,conditions=['shared','mixed','unrelated'],note="Frozen selector from CPT001; no test selection."),indent=2)+'\n')
if __name__=='__main__':main()
