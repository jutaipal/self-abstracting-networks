from circular_summary import here,read
import numpy as np
import pandas as pd


def report():
    d = read('sleep_controls')
    stats = []
    ids = np.random.default_rng(124).integers(16,size=(10000,16))
    for calibrated,data in d.groupby('calibrated'):
        for ref in ['wake','release']:
            base = data[data.method==ref].set_index(['seed','scale'])
            for method,rows in data.groupby('method'):
                current = rows.set_index(['seed','scale'])
                assert len(current)==64 and current.index.equals(base.index)
                row = dict(calibrated=calibrated,reference=ref,method=method)
                for key in ('risk','rare'):
                    diff = (base[key]-current[key]).groupby('seed').mean().to_numpy()
                    lo,hi = np.percentile(diff[ids].mean(1),[2.5,97.5])
                    row.update({key:current[key].mean(),key+'_gain':diff.mean(),
                                key+'_lo':lo,key+'_hi':hi})
                stats.append(row)
    table = pd.DataFrame(stats)
    table.to_csv(here/'sleep_control_summary.tsv',sep='\t',float_format='%.9g',index=False)
    print(table.round(5).to_string(index=False))


if __name__=='__main__':
    report()
