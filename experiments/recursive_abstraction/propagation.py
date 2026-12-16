"""Test large-dimensional alignment recursion for an ideal Gaussian memory query."""
import numpy as np,pandas as pd
from pathlib import Path
rng=np.random.default_rng(25311);rows=[];reps=10000
for d in (32,256):
 for ratio in (.5,1,2,4):
  a=np.full(reps,.9);theory=.9
  for k in range(13):
   rows.append(dict(d=d,ratio=ratio,step=k,mean=a.mean(),median=np.median(a),theory=theory))
   z=(np.sqrt(d*ratio*a)+rng.normal(size=reps))**2
   a=z/(z+rng.chisquare(d-1,reps));theory=ratio*theory/(1+ratio*theory)
f=pd.DataFrame(rows);f.to_csv(Path(__file__).with_name('propagation.tsv'),sep='\t',index=False);print(f[(f.d==256)&f.step.isin([0,1,4,8,12])].round(4).to_string(index=False))
