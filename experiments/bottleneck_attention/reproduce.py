"""Reproduce the 872 reported evaluations with the fixed seed schedule."""
import pandas as pd
from benchmark import trial
from pathlib import Path
root=Path(__file__).parent
rows=[]
for case in ('shared','uniform','homogeneous','unrelated','null'):
    for seed in range(18400,18400+(20 if case=='null' else 8)):
        neural=(case=='shared' or (case!='null' and seed<18404))
        rows.extend(trial(seed,case,4000,neural))
        pd.DataFrame(rows).to_csv(root/'all_runs.tsv',sep='\t',index=False)
        print(case,seed,flush=True)
f=pd.DataFrame(rows);g=f.groupby(['case','method']);s=g.mean(numeric_only=True).drop(columns='seed');s.insert(0,'n',g.size());s.to_csv(root/'summary.tsv',sep='\t');print(s.round(4).to_string())
