"""Generate all forecasts without any test responses. Run before score.py."""
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import ai_zeros

from compose import GAMMA, scales

H = 6.62607015e-34
MASS = 1.67492750056e-27
G_SITE = 9.804925
D = H / (2*np.pi*MASS)
POTENTIALS = (.5, 1., 1.5, 2., 3.)
SEED = 20270101


def load(path):
    with path.open() as stream:
        raw = list(csv.DictReader(stream))
    ids = [row['id'] for row in raw]
    assert len(set(ids)) == len(ids)
    return {k:np.array([row[k] for row in raw], dtype=str if k=='id' else float)
            for k in raw[0]}


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False,
                    default=lambda x: x.tolist())+'\n')


def safe_pair(data, kind, n_train, n_test):
    fit = load(data / (kind+'_train.csv'))
    blind = load(data / (kind+'_inputs.csv'))
    assert (len(fit['id']),len(blind['id'])) == (n_train,n_test)
    assert not set(fit['id']) & set(blind['id'])
    assert set(blind) == ({'id','i','j'} if kind=='neutrons' else
                          {'id','ref','T','dT','M','dM'})
    return fit,blind


def spectrum(p, cells):
    # z = ell*x, E = m*g*ell*lambda. Use Dirichlet walls, with upper
    # wall well outside the allowed region, including the shallowest well.
    top = 80. if p == .5 else 30.
    dx = top/cells
    x = dx*np.arange(1,cells)
    diagonal = dx**-2 + x**p
    off = np.full(cells-2, -.5/dx**2)
    return eigh_tridiagonal(diagonal, off, eigvals_only=True, select='i',
                             select_range=(0,7), lapack_driver='stebz')


def gaps(levels, fields):
    return levels[fields['j'].astype(int)-1]-levels[fields['i'].astype(int)-1]


def neutrons(data, fn):
    a,b = safe_pair(data,'neutrons',5,4)
    assert not set(zip(a['i'],a['j'])) & set(zip(b['i'][1:],b['j'][1:]))
    scale = fn(D=D,g=G_SITE)
    direct = (D**2/G_SITE)**(1/3)
    assert np.isclose(scale,direct,rtol=1e-12,atol=0)
    y = a['Hz']
    factor = MASS*G_SITE*scale/H
    lo = np.array([spectrum(p,4096) for p in POTENTIALS])
    hi = np.array([spectrum(p,8192) for p in POTENTIALS])
    levels = (4*hi-lo)/3
    train = np.stack([factor*gaps(row,a) for row in levels])
    test = np.stack([factor*gaps(row,b) for row in levels])
    loss = np.abs(train-y).mean(axis=1)
    best = int(loss.argmin())
    assert best == int(np.abs(train*direct/scale-y).mean(axis=1).argmin())
    assert best == int(np.abs(np.stack([factor*gaps(row,a) for row in hi])-y).mean(axis=1).argmin())
    p = POTENTIALS[best]
    # Independent closed form for the established uniform-field solution.
    length0 = (D**2/(2*G_SITE))**(1/3)
    roots = -ai_zeros(8)[0]
    airy = MASS*G_SITE*length0/H*roots
    err_hz = np.max(np.abs(levels[POTENTIALS.index(1.)]*factor-airy))
    assert err_hz < 1e-4
    pred = dict(selected=test[best], matched_no_tools=test[best]*direct/scale,
                standard_airy=gaps(airy,b))
    # Fit nuisance scale by least squares in Hz for all level-shape surrogates.
    def amplitude(x):
        return np.dot(x,y)/np.dot(x,x)
    def shape(e, shift=0):
        return lambda t:(t['j']+shift)**e-(t['i']+shift)**e
    powers = np.linspace(.1,2.5,2401)
    curves = np.stack([shape(e)(a) for e in powers])
    coef = (curves@y)/(curves**2).sum(axis=1)
    k = int(np.argmin(((curves*coef[:,None]-y)**2).mean(axis=1)))
    for name,f in [('free_box',shape(2)),('equal_steps',shape(1)),
                   ('empirical_power',shape(powers[k])),('semiclassical',shape(2/3,-.25)),
                   ('refit_airy',lambda t:gaps(airy,t))]:
        pred[name] = amplitude(f(a))*f(b)
    pred['constant'] = np.full(len(b['id']),np.mean(y))
    # State origin is fixed at the mirror. The turning point solves x^p=lambda.
    heights = dict(selected=scale*1e6*levels[best,:2]**(1/p),
                   standard_airy=length0*1e6*roots[:2])
    return dict(ids=b['id'], pred=pred, heights=heights, train_pred=train,
                powers=POTENTIALS, train_mae=loss, chosen_power=p,
                grid_change_Hz=np.max(np.abs(test[best]-factor*gaps(hi[best],b))),
                airy_check_Hz=err_hz, length_m=scale, fitted_empirical_power=powers[k],
                delete_one=[POTENTIALS[int(np.delete(abs(train-y),i,axis=1).mean(1).argmin())]
                            for i in range(len(y))])


def cv(stars, fs, skip=None):
    # K/G normalisation is absorbed by the fitted intercept. The unknown
    # multiplicative temperature response is fitted only on training stars.
    m, t, labels = stars['M'], stars['T']/1e4, stars['ref']
    y = np.log(stars['R'])
    candidates = []
    for gamma,cut,temp in product(GAMMA,(False,True),(False,True)):
        f = fs[gamma]
        def offset(M):
            ans = np.broadcast_to(np.log(f(K=1.,G=1.,M=M)),M.shape)
            if cut:
                ans = ans + 0.5*np.log1p(-(M/1.44)**(4/3))
            return ans
        baseline = offset(m)
        def design(T):
            return np.stack([np.ones(len(T))]+([np.log(T)] if temp else []),axis=1)
        x = design(t)
        keep = labels!=skip if skip is not None else np.ones(len(m),dtype=bool)
        def train(ix):
            return np.linalg.lstsq(x[ix], (y-baseline)[ix], rcond=None)[0]
        cv_pred = np.full(len(m), np.nan)
        for ref in np.unique(labels[keep]):
            train_idx = keep & (labels!=ref)
            val = keep & (labels==ref)
            cv_pred[val] = baseline[val]+x[val]@train(train_idx)
        score = 100*np.abs(np.expm1((cv_pred-y)[keep])).mean()
        candidates.append(dict(gamma=str(gamma),cutoff=cut,temperature=temp,
                               cv_mape=score,weights=train(keep),cv_R=np.exp(cv_pred[keep])))
    return candidates,int(np.argmin([q['cv_mape'] for q in candidates]))


def dwarf_forecast(model,fs,b):
    g = next(k for k in GAMMA if str(k)==model['gamma'])
    base = np.broadcast_to(fs[g](K=1.,G=1.,M=b['M']),b['M'].shape)
    if model['cutoff']:
        base = base*np.sqrt(1-(b['M']/1.44)**(4/3))
    co = model['weights']
    return base*np.exp(co[0])*(b['T']/1e4)**(co[1] if model['temperature'] else 0.)


def dwarfs(data,fs):
    a,b = safe_pair(data,'dwarfs',10,16)
    assert set(a['ref']) == set(range(2,10)) and set(b['ref']) == {1}
    assert a['ref'][0] == a['ref'][1] == 2
    candidates, chosen = cv(a,fs)
    # Independently coded polytrope family, with identical training and scoring.
    direct = {q:lambda K,G,M,g=float(q): (K/G)**(1/(3*g-4))*M**((g-2)/(3*g-4))
              for q in GAMMA}
    manual, manual_best = cv(a,direct)
    assert manual_best == chosen
    for one,two in zip(candidates, manual, strict=True):
        np.testing.assert_allclose(dwarf_forecast(one,fs,b),dwarf_forecast(two,direct,b),
                                   rtol=1e-12,atol=0)
    pred = dict(selected=dwarf_forecast(candidates[chosen],fs,b),
                matched_no_tools=dwarf_forecast(manual[manual_best],direct,b))
    for name, keep in [('no_temperature',lambda r:not r['temperature']),
                       ('no_cutoff',lambda r:not r['cutoff']),
                       ('degenerate_only',lambda r:r['gamma']=='5/3')]:
        model = min(filter(keep,candidates),key=lambda r:r['cv_mape'])
        pred[name] = dwarf_forecast(model,fs,b)
    def fitted(keys, slope=0.):
        def mat(t):
            return np.column_stack([np.ones(len(t['M']))]+[np.log(t[k]) for k in keys])
        log_y = np.log(a['R'])-slope*np.log(a['M'])
        return b['M']**slope*np.exp(mat(b)@np.linalg.lstsq(mat(a),log_y,rcond=None)[0])
    for name,keys in [('constant',[]),('mass',['M']),('temperature',['T']),
                      ('empirical_MT',['M','T'])]:
        pred[name]=fitted(keys)
    pred['fixed_density'] = fitted([],1/3)
    pred['nonrel_deg'] = fitted([],-1/3)
    pred['cold_Nauenberg'] = .0112*np.sqrt((1.44/b['M'])**(2/3)-(b['M']/1.44)**(2/3))
    dropped = {}
    for ref in np.unique(a['ref']):
        options, pick = cv(a,fs,ref)
        dropped[int(ref)] = dict(index=pick,pred=dwarf_forecast(options[pick],fs,b))
    return dict(ids=b['id'],pred=pred,chosen=chosen,candidates=candidates,omit_reference=dropped)


def run(data,out):
    fn,fs,log = scales()
    out.mkdir(parents=True,exist_ok=True)
    write(out/'translation.json',log)
    write(out/'neutrons.json',neutrons(data,fn))
    write(out/'dwarfs.json',dwarfs(data,fs))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
