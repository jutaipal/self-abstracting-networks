from pool import pd,trial
import numpy as np
from scipy.stats import t
methods=['local','local_strict','agree','agree_strict','cov','cov_strict']
cases=['aligned','aligned_common','aligned_perm','aligned_unrelated']
def test(seed,case):
    return pd.DataFrame(trial(seed,192,case,methods))
rows=[]
for seed in range(22001,22017):
    for case in cases:
        rows.append(test(seed,case))
    print(seed,flush=True)
df=pd.concat(rows,ignore_index=True)
assert np.isfinite(df[['mse','false','coef']]).all().all()
pd.testing.assert_frame_equal(rows[0].drop(columns='ms'),test(22001,'aligned').drop(columns='ms'),check_exact=True)
df.to_csv('aligned.tsv',sep='\t',index=False,float_format='%.9g')
df.groupby(['case','method']).mean().drop(columns=['seed','n']).to_csv('aligned_means.tsv',sep='\t',float_format='%.6g')
for case in cases:
    for label in ['false','weak','mse']:
        vals=df.query('case==@case').pivot(index='seed',columns='method',values=label)
        for base in ['agree','local']:
            v=vals['cov']-vals[base]
            if v.count():
                print(case,label,base,v.mean(),t.ppf(.975,15)*v.sem())
