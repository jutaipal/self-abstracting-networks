import pandas as pd
from rare_local_modes import trial
from pathlib import Path
if __name__=='__main__':
    rows=[]
    for dist in [4,6,8,10]:
        for rm in [.10,.20]:
            for seed in range(30):
                rows.extend(trial(20261215+seed,10000,100,2,2,dist=dist,rare_mutation=rm))
    df=pd.DataFrame(rows); p=Path(__file__).parent
    df.to_csv(p/'rare_local_modes_stress_runs.tsv',sep='\t',index=False)
    s=df.groupby(['dist','rare_mutation','method'])[['rare_recovered','rare_exact','common_recovered','off_mode','confirmed']].mean()
    s.to_csv(p/'rare_local_modes_stress_summary.tsv',sep='\t'); print(s['rare_recovered'].unstack().round(2).to_string())
