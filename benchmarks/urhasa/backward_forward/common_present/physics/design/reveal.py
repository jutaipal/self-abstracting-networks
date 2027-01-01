"""Join measured outcomes to frozen designs. No response enters the selector."""
from itertools import product, permutations
import json
from pathlib import Path
import sys

import numpy as np
from design import read,save


def report(src,extra,out):
    p = json.loads((out/'forecast.json').read_text())
    rows = read(src/'neutrons_train.csv')+read(src/'neutrons_targets.csv')
    assert [r['id'] for r in rows]==p['ids']
    y = np.array([float(r['Hz']) for r in rows])
    a = np.array(p['frequency']['airy'])
    triples = p['triples']
    def check(t,v):
        ix = t['ix']
        contrast = (v[ix]-a[ix])@t['weights']
        errors = {m:abs(contrast-f) for m,f in t['centers'].items()}
        return dict(ids=[p['ids'][k] for k in ix],observed=contrast,
                    errors=errors,keep={str(e):[m for m,r in errors.items() if r<=e]
                                      for e in (1,2,3)})
    cases = [check(t,y) for t in triples]
    controls = []
    for x,z in product(permutations(range(2)),permutations(range(2,5))):
        order = list(x+z)
        controls.append(dict(order=order,**check(triples[p['choice']['wkb']],y[order])))
    save(out/'permutations.json',controls)
    results = dict(neutrons=dict(triplets=cases,chosen=p['choice'],
                  as_close=sum(r['errors']['airy']<=controls[0]['errors']['airy'] for r in controls),
                  airy_allowed=sum('airy' in r['keep']['2'] for r in controls)))
    h = {'h'+r['level']:float(r['um']) for r in read(src/'heights_targets.csv')}
    line = dict(zip(p['ids'],y))
    def audit(observation,names,mus,sigma):
        errors = (observation-np.array(mus))/sigma
        return dict(observed=observation,standard_errors=errors,
                    keep={str(e):[m for m,r in zip(names,errors) if abs(r)<=e] for e in (1,2,3)})
    lev = p['scale']
    results['scale'] = {k:audit((h|line)[k],lev['k'],r['values'],r['error'])
                        for k,r in lev['scans'].items()}
    base = read(src/'clocks_train.csv')+read(src/'clocks_targets.csv')
    extra_rows = read(extra/'extra_targets.csv')
    measured = {r['id']:float(r['fraction'])*1e18 for r in base}
    measured.update({r['id']:float(r['value']) for r in extra_rows if not r['g_ref']})
    clock = p['clock']
    assert set(measured)==set(clock['sites'])
    results['clock'] = {k:audit(measured[k],clock['factors'],r['pred'],r['sigma'])
                        for k,r in clock['sites'].items()}
    results['gravity'] = {}
    for r in extra_rows:
        if not r['g_ref']:
            continue
        gap = float(r['value'])-float(r['g_ref'])
        # Error bar in the direction of the classical reference.
        sigma = np.hypot(float(r['error_minus' if gap>0 else 'error_plus']),
                         float(r['systematic']))
        results['gravity'][r['id']] = dict(dg=gap,error=sigma,ratio=gap/sigma)
    save(out/'recovery.json',results)


if __name__=='__main__':
    report(*map(Path,sys.argv[1:]))
