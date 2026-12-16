"""Run one fresh replication setting at a time to permit checkpoints."""
import sys
import pandas as pd
from logic_groups import trial
case=sys.argv[1]
rows=[]
for seed in range(92800,92804):
    rows.extend(trial(seed,600,case))
    print(case,seed,flush=True)
f=pd.DataFrame(rows)
f.to_csv('fresh_'+case+'.tsv',sep='\t',index=False)
print(f.groupby('method')[['true','rare','false','exact_groups','signal_mse']].mean().round(4))
