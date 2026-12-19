"""Paired comparison with unchanged replay gain. Bootstrap by seed."""
import numpy as np
import pandas as pd
from circular_summary import here,read


def report():
    d = read('sleep')
    raw = d[d.arm=='unchanged']
    assert not raw.duplicated(['seed','scale','gain']).any() and len(raw)==240
    assert raw.restore_gap.max()<1e-10
    stats = raw.assign(large=raw.peak_ratio>100,unsettled=raw.delta>1e-6,
                       capped_unsettled=raw.capped_delta>1e-6).groupby('gain').agg(
            large=('large','sum'),unsettled=('unsettled','sum'),
            capped_unsettled=('capped_unsettled','sum'),max_ratio=('peak_ratio','max'),
            saturated=('saturated','mean'),restore_gap=('restore_gap','max'))
    print(stats.to_string())
    stats.to_csv(here/'sleep_stability.tsv',sep='\t',float_format='%.9g')
    ids = np.random.default_rng(481).integers(12,size=(10000,12))
    rows = []
    for (arm,gain),df in d.groupby(['arm','gain']):
        row = dict(arm=arm,gain=gain)
        for metric in ('risk','rare'):
            pivot = d[d.arm==arm].pivot(index=['seed','scale'],columns='gain',values=metric)
            diff = pivot[.5]-pivot[gain]
            block = diff.groupby('seed').mean().to_numpy()
            lo,hi = np.percentile(block[ids].mean(1),[2.5,97.5])
            row.update({metric:df[metric].mean(),metric+'_gain':diff.mean(),
                        metric+'_lo':lo,metric+'_hi':hi})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(here/'sleep_summary.tsv',sep='\t',float_format='%.9g',index=False)
    print(table.round(6).to_string(index=False))


if __name__=='__main__':
    report()
