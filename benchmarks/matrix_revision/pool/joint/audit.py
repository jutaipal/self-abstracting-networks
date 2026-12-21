"""Truth is used after fitting solely to diagnose loss of private responses."""
import joint as j
import numpy as np
import pandas as pd
saved=j.calibrate
def record(x,r,a,b):
    record.bank=np.stack([a,b],axis=-1)
    return saved(x,r,a,b)
j.calibrate=record
rows=[]
def audit(method,u,beta,b):
    if method not in ('joint','stack','local','subtract'): return
    for axes,weights,fit,bank in zip(u,beta,b,record.bank):
        # Frobenius-space best approximations via pseudoinverse, scoring only
        g=bank.reshape(-1,2)
        target=(axes*weights)@axes.T
        private=np.outer(axes[:,-1],axes[:,-1]).ravel()
        best=g@(np.linalg.pinv(g)@target.ravel())
        p=private@g@np.linalg.pinv(g)
        rows.append(dict(seed=seed,method=method,private_span=p@p,
            final_span=(private@fit.ravel())**2/(fit.ravel()@fit.ravel()+1e-12),
            oracle_error=2*np.sum((target.ravel()-best)**2),
            fitted_error=2*np.sum((target-fit)**2),
            oracle_effect=private@best,actual_effect=private@fit.ravel(),
            oracle_recovery=int((private@best-.3)**2<.045),
            fitted_recovery=int((private@fit.ravel()-.3)**2<.045)))
for seed in range(25001,25017):
    list(j.trial(seed,'shared',audit))
df=pd.DataFrame(rows).groupby(['seed','method']).mean()
df.to_csv('audit.tsv',sep='\t',float_format='%.8g')
print(df.groupby('method').mean().to_string())
