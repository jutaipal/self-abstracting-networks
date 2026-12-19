"""Regenerate aggregate evidence and verify the archived baselines."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(ROOT/(name+'.tsv'),sep='\t',keep_default_na=False,na_values=[''])


def summary():
    d = read('settle')
    s = read('sleep')
    s = s[(s.arm=='replay') & (s.gain>0)]
    np.testing.assert_allclose(d.mse64,s.risk,atol=1e-7)
    assert d.residual.max()<1e-10
    print('Equilibrium versus finite iterations')
    print(d.groupby('gain').agg({'wake_gap':'max','residual':'max','mse64':'mean',
                                 'mse':'mean','prediction_gap':'max','sort_s':'median','iter_s':'median'}))
    d = read('incidence')
    print('Calibrated static predictions')
    print(d[d.calibrated==1].groupby('arm')[['risk','rare']].mean())
    print('Recovered exact pairs')
    d = read('recover')
    print(d.groupby(['mode','source','code']).nested.sum().unstack())
    print(d[(d['mode']=='paired')&(d.source=='pred')][['original','risk','rules']].mean())
    d = read('recording')
    print(d.groupby(['signal','domain','method']).nested.agg(['sum','count']))
    d = read('probe')
    print(d.groupby('signal').nested.agg(['sum','count']))
    d = read('stress')
    print(d.groupby(['size','noise','null','rounds']).agg(
        hits=('nested','sum'),mse=('risk','mean'),rules=('rules','mean')))
    rows = []
    for dataset in ('joint','holdout','adaptive'):
        d = read(dataset)
        for (kind,n,noise),group in d.groupby(['kind','size','noise']):
            piv = group.pivot(index='seed',columns='method',values='risk')
            assert piv.shape==(24,4 if dataset=='adaptive' else 3) and not piv.isna().any().any()
            ids = np.random.default_rng(1741).integers(24,size=(10000,24))
            for method,m in group.groupby('method'):
                gain = (piv[method]-piv.joint).to_numpy()
                lo,hi = np.percentile(gain[ids].mean(1),[2.5,97.5])
                rows.append(dict(dataset=dataset,kind=kind,size=n,noise=noise,method=method,n=len(m),
                                 hits=int(m.nested.sum()) if kind not in ('null','independent','overlap') else '',
                                 rules=m.rules.mean(),risk=m.risk.mean(),rare=m.rare.mean(),
                                 joint_gain=gain.mean(),lo=lo,hi=hi))
    t = pd.DataFrame(rows)
    t.to_csv(ROOT/'joint_summary.tsv',sep='\t',index=False,float_format='%.9g')
    print(t.round(6).to_string(index=False))


if __name__=='__main__':
    summary()
