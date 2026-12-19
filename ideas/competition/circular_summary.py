"""Paired, equal-weight comparisons. Bootstrap whole seeds, retaining all four scales."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent


def read(name):
    return pd.read_csv(here/(name+'.tsv'),sep='\t')


def summary(d):
    assert not d.duplicated(['seed','scale','step','arm']).any()
    rows = []
    for step in (0,32,64,256):
        data = d[d.step==step]
        base = data[data.arm=='ff'].set_index(['seed','scale']).risk
        for arm,group in data.groupby('arm'):
            g = group.set_index(['seed','scale']).sort_index()
            assert g.index.equals(base.sort_index().index)
            gain = base-g.risk
            by_seed = gain.groupby('seed').mean().to_numpy()
            rng = np.random.default_rng(541)
            lo,hi = np.percentile(rng.choice(by_seed,(10000,len(by_seed))).mean(1),[2.5,97.5])
            rows.append(dict(step=step,arm=arm,n=len(g),risk=g.risk.mean(),
                             rare=g.rare.mean(),cut=g.cut_risk.mean(),opened=g.opened.mean(),
                             wins=(gain>0).sum(),gain=gain.mean(),lo=lo,hi=hi))
    return pd.DataFrame(rows)


if __name__=='__main__':
    name = sys.argv[1] if len(sys.argv)>1 else 'circular'
    d = read(name)
    if name=='circular':
        d = pd.concat([d,read('release')],ignore_index=True)
        old = read('reroute')
        for step in [0,64,256]:
            before = old[old.method=='adam'+str(step)].set_index(['seed','scale']).risk
            after = d[(d.arm=='ff')&(d.step==step)].set_index(['seed','scale']).risk
            np.testing.assert_allclose(before.sort_index(),after.sort_index(),atol=1e-7)
    s = summary(d)
    s.to_csv(here/(name+'_summary.tsv'),sep='\t',index=False,float_format='%.9g')
    print(s[s.step!=64].round(5).to_string(index=False))
    print('Extra feedforward training, 512 updates',d[d.step==512].risk.mean())
    grid = read(name+'_frozen')
    print('Fixed gains, sorted by mean validation MSE')
    print(grid.groupby(['arm','gain','rounds'])[['valid','risk']].mean().sort_values('valid').head())
    sel = grid.loc[grid.groupby(['seed','scale']).valid.idxmin()]
    print('Per-network validation selection, feedback mandatory',sel.risk.mean())
    all_rows = pd.concat([grid,d[(d.step==0)&(d.arm=='ff')]],ignore_index=True)
    sel = all_rows.loc[all_rows.groupby(['seed','scale']).valid.idxmin()]
    print('Allow abstention',sel.risk.mean(),sel.arm.value_counts().to_dict())
