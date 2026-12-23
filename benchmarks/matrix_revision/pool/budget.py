from pool import trial,pd,np
from scipy.stats import t
from pathlib import Path
p=Path('budget_rows')
p.mkdir(exist_ok=True)
rows=[]
for seed in range(23001,23033):
    for case in ['aligned','aligned_common','aligned_perm','aligned_unrelated','shared']:
        f=p/f'{seed}_{case}.tsv'
        if not f.exists():
            methods=['local','local_half','agree_half','agree' if case=='shared' else 'cov']
            df=pd.DataFrame(trial(seed,192,case,methods,budget=True))
            assert set(df.method)==set(methods)
            tmp=f.with_suffix('.tmp')
            df.to_csv(tmp,sep='\t',index=False,float_format='%.9g')
            tmp.replace(f)
        rows.append(pd.read_csv(f,sep='\t'))
    print(seed,flush=True)
df=pd.concat(rows,ignore_index=True)
assert np.isfinite(df[['mse','false','coef']]).all().all()
df.to_csv('budget.tsv',sep='\t',index=False,float_format='%.9g')
df.groupby(['case','method']).mean().drop(columns=['seed','n']).to_csv('budget_means.tsv',sep='\t',float_format='%.6g')
results=[]
for case,block in df.groupby('case'):
    for label in ['false','weak','mse','private']:
        vals=block.pivot(index='seed',columns='method',values=label)
        for base in ['local_half','local']:
            v=vals['agree_half']-vals[base]
            if v.count():
                assert v.count()==32
                d=v.mean()
                h=t.ppf(.975,31)*v.sem()
                results.append([case,label,base,d,d-h,d+h])
pd.DataFrame(results,columns='case metric baseline delta lo hi'.split()).to_csv('budget_pairs.tsv',sep='\t',index=False,float_format='%.7g')
