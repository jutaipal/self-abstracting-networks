"""Run with OPENBLAS_NUM_THREADS=1 python confirm.py, resume by repeating."""
from pool import trial,pd
from pathlib import Path
out=Path('checkpoints')
out.mkdir(exist_ok=True)
controls=['local','agree','local_strict','agree_strict']
paths=[]
for case in ['shared','perm','unrelated','reverse','misspec','low','high']:
    n={'low':96,'high':384}.get(case,192)
    for seed in range(21001,21033):
        path=out/f'{case}_{seed}.tsv'
        paths.append(path)
        if path.exists(): continue
        df=pd.DataFrame(trial(seed,n,'shared' if n!=192 else case,None if case=='shared' else controls))
        tmp=path.with_suffix('.tmp')
        df.to_csv(tmp,sep='\t',index=False,float_format='%.9g')
        tmp.replace(path)
        print(case,seed,flush=True)
    df=pd.concat([pd.read_csv(p,sep='\t') for p in paths])
    df.to_csv('confirm.tsv',sep='\t',index=False,float_format='%.9g')
