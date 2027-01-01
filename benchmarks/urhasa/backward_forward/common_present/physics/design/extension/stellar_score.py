"""Descriptive holdout results. All velocity errors use km/s."""
from pathlib import Path
import json
import sys
import numpy as np
from design import read,save
from score import table


def run(data,out):
    f = json.loads((out/'stellar_forecasts.json').read_text())
    ids = f['ids']
    target = {r['id']:r for r in read(data/'targets.csv')}
    assert set(target)-set(ids)=={'WD 1544−377b'} and len(ids)==len(set(ids))==16
    assert not set(ids).intersection(r['id'] for r in read(data/'training.csv'))
    y = np.array([float(target[k]['v_kms']) for k in ids])
    models = {k:np.array(v) for k,v in f['velocity_kms'].items()}
    table(out/'stellar.csv',[dict(id=k,observed_kms=y[i],quoted_sd_kms=target[k]['sd_kms'],
          **{m:p[i] for m,p in models.items()}) for i,k in enumerate(ids)])
    seed,draws = 20270101,9999
    rng = np.random.default_rng(seed)
    report = dict(seed=seed,draws=draws)
    for label,mask in [('all',np.ones(len(ids),bool)),('sensitivity',np.array(ids)!='WD 1147+255')]:
        v = y[mask]
        # One row per system. Preserve the full response distribution within source.
        order = rng.permuted(np.tile(np.arange(len(v)),(draws,1)),axis=1)
        d = {k:abs(p[mask]-v) for k,p in models.items()}
        result = {}
        for k,values in d.items():
            p = models[k][mask]
            mae = values.mean()
            chance = np.abs(p-v[order]).mean(axis=1)
            result[k] = dict(n=len(v),mae=mae,median_error=np.median(values),worst=values.max(),
                             bias=np.mean(p-v),mape_pct=100*np.mean(values/v),
                             within_ten_pct=sum(values<=.1*v),fractional_rms=np.mean((values/v)**2)**.5,
                             paired_wins={b:sum(values<d[b]) for b in d if k!=b},
                             shuffle_p=(1+sum(chance<=mae+1e-10))/(draws+1),
                             shuffle_median=np.median(chance),
                             shuffle_95=np.quantile(chance,[.025,.975]))
        report[label] = result
    save(out/'stellar_scores.json',report)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
