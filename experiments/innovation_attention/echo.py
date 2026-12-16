"""A null memory can amplify itself when repeatedly queried; independent confirmation control."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd
from scipy.stats import norm
from pathlib import Path
r=np.random.default_rng(41002);rows=[]
for d in (16,32,64):
 for rep in range(2000):
  A=r.normal(size=(d,d));B=r.normal(size=(d,d));u=r.normal(size=d);u/=np.linalg.norm(u)
  for step in range(9):
   v=A.T@u;v/=np.linalg.norm(v)
   za=u@A@v;zb=u@B@v
   if step in (0,1,2,4,8):rows.append(dict(d=d,rep=rep,step=step,reused_z=za,independent_z=zb,reused_false=za>norm.isf(.001),independent_false=zb>norm.isf(.001)))
   u=A@v;u/=np.linalg.norm(u)
f=pd.DataFrame(rows);f.to_csv(Path(__file__).with_name('echo_runs.tsv'),sep='\t',index=False);s=f.groupby(['d','step']).mean(numeric_only=True).drop(columns='rep');s.to_csv(Path(__file__).with_name('echo_summary.tsv'),sep='\t');print(s.round(4))
