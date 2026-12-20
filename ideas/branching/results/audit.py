"""Recheck the archived primary tests independently of PyTorch."""
import zipfile, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

z=zipfile.ZipFile(Path(__file__).with_name('branch_results.zip'))
assert z.testzip() is None
sha=hashlib.sha256(z.read('branch_run.py')).hexdigest()
assert sha=='76fcea2e351336bc07a4f152cae7b064895831535a655d19301c3e81f89fcd5c'
m=json.loads(z.read('confirm/manifest.json'))
assert m['sha256']==sha
def table(name):
    return pd.read_csv(z.open('confirm/'+name+'.tsv'),sep='\t',float_precision='round_trip')
s=table('scores')
keys=['seed','rule','scale','width','method']
a=s.set_index(keys,verify_integrity=True)
assert len(a)==10800 and np.isfinite(a.values).all()
assert set(a.index)=={(i,*cell,arm) for i in range(31101,31201) for cell in m['cells'] for arm in m['methods']}
r=np.where(s.rule=='overlap',1/32,1/16)
np.testing.assert_allclose(s.mse,s.rare*r+s.common*(1-r),atol=3e-6)
s=s[s.rule.isin(['independent','nested'])]
draw=np.random.default_rng([31337,52,1987]).integers(100,size=(20000,100))
def block(scale,width,metric):
    return s[(s.scale==scale)&(s.width==width)].groupby(['seed','method'])[metric].mean().unstack()
p=table('primary')
ps=[]
for row in p.itertuples():
    def diff(scale,metric,width=128):
        b=block(scale,width,metric)
        return (b[row.reference]-b[row.candidate]).values
    x=diff(1,'mse')
    g=np.random.default_rng([31337,51,1987])
    hits=0
    for i in range(20):
        signs=g.integers(0,2,(5000,100),dtype=np.int8)*2-1
        hits+=np.sum(abs((signs*x).sum(1))>=abs(x.sum())-1e-12)
    ps.append((hits+1)/100001)
    np.testing.assert_allclose([x.mean(),*np.quantile(x[draw].mean(1),[.025,.975])],
                               [row.high_mse_reduction,row.high_mse_lo,row.high_mse_hi])
    for scale,metric,upper in [(1,'rare',row.high_rare_worsening_upper),(.45,'mse',row.low_mse_worsening_upper)]:
        np.testing.assert_allclose(-np.quantile(diff(scale,metric)[draw].mean(1),.00625),upper)
    wide=diff(1,'mse',256)
    w=table('dimensions').query("comparison=='wide_reduction'").iloc[row.Index]
    np.testing.assert_allclose([wide.mean(),*np.quantile(wide[draw].mean(1),[.025,.975])],[w.mse,w.mse_lo,w.mse_hi])
order=np.argsort(ps)
adj=np.maximum.accumulate(np.array(ps)[order]*np.arange(4,0,-1))[np.argsort(order)]
np.testing.assert_allclose(adj,p.holm)
assert np.array_equal(p.passes,(adj<.05)&(p.high_mse_reduction>0)&(p.low_mse_worsening_upper<.01)&(p.high_rare_worsening_upper<.05))
print('Verified',len(a),'scores and',sum(p.passes),'passes')
print(s.query('scale==1 and width==128').groupby(['rule','method'])[['mse','rare','effect_mse']].mean())
