"""Aggregate the replication, treating the four scales per seed as a block."""
import numpy as np
import pandas as pd
from circular_summary import read,here


def compare(df,reference):
    pivot = df.pivot(index=['seed','scale'],columns='policy',values='risk')
    assert pivot.shape==(128,9) and not pivot.isna().any().any()
    gain = pivot[reference].to_numpy()[:,None]-pivot
    assert (df.groupby('seed').scale.nunique()==4).all()
    seed = gain.groupby('seed').mean().to_numpy()
    ids = np.random.default_rng(922).integers(len(seed),size=(10000,len(seed)))
    lo,hi = np.percentile(seed[ids].mean(1),[2.5,97.5],axis=0)
    return pd.DataFrame(dict(reference=reference,risk=pivot.mean(),
                             rare=df.groupby('policy').rare.mean(),gain=gain.mean(),
                             lo=lo,hi=hi,wins=(gain>0).sum()))


if __name__=='__main__':
    data = read('choice')
    table = pd.concat([compare(data,r) for r in ('ff','feedback')])
    table.to_csv(here/'choice_summary.tsv',sep='\t',float_format='%.9g')
    print(table.round(5))
    print(data[data.policy=='feedback'].groupby(['active','steps']).size())
    print(data.groupby(['scale','policy']).risk.mean().unstack().round(4).to_string())
