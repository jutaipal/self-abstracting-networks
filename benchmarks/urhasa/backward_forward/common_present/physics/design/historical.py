"""Exploratory adequacy and held-out checks using only frozen numerical forecasts."""
from pathlib import Path
from itertools import combinations
import json
import sys
import numpy as np
from design import distance,read,save


def audit(src,out):
    forecasts = json.loads((out/'forecast.json').read_text())
    scores = json.loads((out/'recovery.json').read_text())
    proposed = json.loads((out/'proposal.json').read_text())
    data = read(src/'neutrons_train.csv')
    f = np.array(forecasts['frequency']['airy'])[:5]
    y = np.array([float(r['Hz']) for r in data])
    err = np.array([float(r['dHz']) for r in data])
    lookup = {tuple(line):k for k,line in enumerate(proposed['lines'])}
    ix = [lookup[int(r['i']),int(r['j'])] for r in data]
    np.testing.assert_allclose(f,np.array(proposed['baseline_Hz'])[ix],atol=1e-8)
    fit = {}
    models = {k:np.array(v)[:5] for k,v in forecasts['frequency'].items()}
    for label,s in zip(proposed['cases'],proposed['shift_Hz']):
        models[str(label)] = f + np.array(s)[ix]
    for name,mu in models.items():
        # Test all historical measurements jointly and allow any one to be bad.
        d = distance(f,y-mu,err)
        d1 = min(distance(f[list(t)],(y-mu)[list(t)],err[list(t)])
                 for t in combinations(range(5),4))
        fit[name] = dict(all=d,one_bad=d1,unadjusted=max(abs(y-mu)/err))
        assert d1<=d+1e-7
    # Predict the first height using only the model(s) identified by the second.
    lev = forecasts['scale']
    h = scores['scale']
    first = lev['choice']
    second, = [k for k in h if k.startswith('h') and k!=first]
    kept = h[first]['keep']['2']
    pred = [lev['scans'][second]['values'][lev['k'].index(k)] for k in kept]
    remaining = [i for i in range(5)
                 if i not in forecasts['triples'][forecasts['choice']['wkb']]['ix']]
    # Nominal physical predictions only. The test does not refit nuisance
    # parameters with the selected observations or claim independent data.
    line_errors = {k:(y[remaining]-v[remaining]) for k,v in models.items()}
    save(out/'historical.json',dict(fit=fit,first_height=first,held_height=second,k=kept,
        height_prediction_um=pred,observed_um=h[second]['observed'],
        remaining_ids=[data[i]['id'] for i in remaining],fixed_errors_Hz=line_errors))


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
