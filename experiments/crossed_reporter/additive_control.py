"""Negative control: an OR availability structure with additive quantitative output."""
import context_or as c
import numpy as np,pandas as pd

def sig(s,a,m,idx):
 f=c.features(s,m)*c.amp;return f[:,:3].sum(1)[:,None]+f[:,3:]@c.gate(a)[:,idx].T
c.signal2=sig
# The true factorial contrast is zero, so normalized interaction error is undefined.
c.intervention=lambda *args:float('nan')
if __name__=='__main__':
 rows=[]
 for seed in range(20261230,20261233):
  rows+=c.trial(seed,.15,1500,0);pd.DataFrame(rows).to_csv('additive_runs.tsv',sep='\t',index=False)
 print(pd.DataFrame(rows).groupby('method').mean(numeric_only=True).round(3).to_string())
