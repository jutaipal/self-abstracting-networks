"""Check the fresh evaluation against calibrated.py before analysing the guard."""
from circular_summary import here,read
import numpy as np
import pandas as pd


def report():
    index = ['seed','scale']
    data = read('guard')
    old = read('calibrated')
    ref = old[old.policy=='affine'].set_index(index).sort_index()
    rng = np.random.default_rng(1926)
    ids = rng.integers(32,size=(10000,32))
    rows = []
    for (policy,limit,guard),g in data.groupby(['policy','limit','guard']):
        g = g.set_index(index).sort_index()
        assert g.index.equals(ref.index)
        if not guard and (limit==3 or policy=='feedback'):
            tag = 'once' if limit==1 else policy
            prev = old[old.policy==tag].set_index(index).sort_index()
            np.testing.assert_allclose(g[['risk','rare']],prev[['risk','rare']],atol=1e-6)
        row = dict(policy=policy,limit=limit,guard=guard,off=(g.steps==0).sum(),
                   three=(g.steps==3).sum())
        for metric in ('risk','rare'):
            gain = ref[metric]-g[metric]
            block = gain.groupby('seed').mean().to_numpy()
            lo,hi = np.percentile(block[ids].mean(1),[2.5,97.5])
            row.update({metric:g[metric].mean(),metric+'_gain':gain.mean(),
                        metric+'_lo':lo,metric+'_hi':hi})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(here/'guard_summary.tsv',sep='\t',float_format='%.9g',index=False)
    print(table.round(5).to_string(index=False))


if __name__=='__main__':
    report()
