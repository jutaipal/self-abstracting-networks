import sys,pandas as pd
d=pd.concat([pd.read_csv(f,sep='\t') for f in sys.argv[1:]])
print(d.groupby(['task','lam','alpha','latency','wiring','lateral']).mean(numeric_only=True).drop(columns='seed').round(3).to_string())
print(d.groupby(['task','lam'])[['test30','test20']].agg(lambda v:v.isna().sum()))
