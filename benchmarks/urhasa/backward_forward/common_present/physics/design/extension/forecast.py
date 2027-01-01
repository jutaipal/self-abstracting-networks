"""Predict unseen Rubidium positions and clock shifts. No scoring-file reads."""
import json
from pathlib import Path
import sys
from fractions import Fraction as Q
import numpy as np
from compose import bind,join
from design import save,scales,Language,Op,Writer,learn


def interpreter():
    # A common phase and antisymmetric reference error are nuisance modes.
    # The overall scale fixes the response of the wide channel to one.
    N = np.array([[1,1,1],[0,1,-1]])
    axis = np.cross(*N)
    assert np.array_equal(N@axis,[0,0])
    source = Language('invariant',[Op('excess',0,lambda:tuple(Q(int(k),int(axis[0])) for k in axis))])
    names = ['wide','top','bottom']
    terms = [Op(name,0,lambda j=i:tuple(Q(int(j==k)) for k in range(3)))
             for i,name in enumerate(names)]
    terms += [Op('half',1,lambda x:tuple(a/2 for a in x)),
              Op('add',2,lambda x,y:tuple(a+b for a,b in zip(x,y))),
              Op('sub',2,lambda x,y:tuple(a-b for a,b in zip(x,y)))]
    target = Language('readouts',terms)
    w = learn(source,target,symbols=lambda n:(),max_ops=6,budget=50000,rounds=2)
    assert not w.missing
    recipe = Writer.decode(w.encode(),source,target,symbols=lambda n:()).write(('excess',))
    def evaluate(t):
        k,*ch = t
        if k in names:
            return np.eye(3)[names.index(k)]
        return {'half':lambda x:x/2,'add':np.add,'sub':np.subtract}[k](*(evaluate(u) for u in ch))
    c = evaluate(recipe)
    np.testing.assert_array_equal(c,[1,-.5,-.5])
    return c,dict(coefficients=c,expression=recipe,packet=w.encode(),attempts=w.history[-1].attempts)


def phase(rx,plan,n=128):
    # Independent reimplementation of matter.py on the companion branch.
    # Uniform ring. Integrate radial coordinate analytically, height and time
    # by Gauss-Legendre. The two half-trajectories are mirror symmetric.
    a,b = join(plan)
    m = 1.44316060e-25
    hbar = 6.62607015e-34/(2*np.pi)
    v = 2*np.pi*hbar/(780.24e-9*m)
    x,w = np.polynomial.legendre.leggauss(n)
    q,weights = np.polynomial.legendre.leggauss(24)
    t = .41*(1+x)
    wide = 52*v*(.82-t)
    top = rx-9.81*t**2/2-26*v*t
    low = top-wide
    def action(z):
        d = (z[:,None]-q*.015)**2
        kernel = 1/(np.sqrt(.078**2+d)+np.sqrt(.068**2+d))
        return -.82*(6.67430e-11*1.25*m/hbar)*(w@(kernel@weights))
    def differential(p):
        return action(p)-action(p-.24)
    def probe(p):
        return 13*(differential(p+wide/26)-differential(p-wide/26))
    channels = {'large_interferometer':lambda:[differential(top)-differential(low)],
                'deflection_probes':lambda:[probe(top),probe(low)]}
    return np.array(channels[a]()+channels[b]())


def predict(src,out):
    out.mkdir(exist_ok=True,parents=True)
    info = json.loads((src/'settings.json').read_text())
    c,writer = interpreter()
    plan = bind('large_interferometer','deflection_probes')
    x = np.array(info['phase_positions_m'])
    models = np.array([phase(t,plan) for t in x])
    np.testing.assert_allclose(models,[phase(t,plan,192) for t in x],atol=2e-11,rtol=0)
    old = np.array(info['legacy'])
    np.testing.assert_allclose([phase(t,plan)@c for t in (.04,.09)],old[:,1],atol=1e-10,rtol=0)
    train = np.array(info['calibration'])
    used = np.isin(x,train[:,0])
    # Equal weight for each position, arithmetic means over repeated runs.
    y = np.array([np.mean(train[train[:,0]==k,2::2]@c) for k in x[used]])
    raw = models@c
    u = raw[used]
    shift = np.mean(y-u)
    ratio = u@y/(u@u)
    old_shift = np.mean(old[:,0]-old[:,1])
    methods = dict(nominal=raw,original_offset=raw+old_shift,
                   exact_offset=raw+shift,scale=raw*ratio,midpoint=np.zeros_like(x),
                   constant=np.full_like(x,y.mean()))
    ell,c2,recipes = scales()
    clocks = {}
    for r in info['clock']:
        if r['unit']=='alpha':
            continue
        pred = float(r['survey'])*1e18/c2
        err = np.hypot(float(r['clock_sd']),float(r['survey_sd']))*1e18/c2
        clocks[r['id']] = dict(pred_e18=pred,sigma_e18=err,sep_1pct=.01*pred/err)
    save(out/'forecasts.json',dict(position=x,calibration=used,channel_rad=models,
          coefficients=c,contrast_rad=methods,offset_rad=shift,legacy_offset_rad=old_shift,
          amplitude=ratio,clock=clocks,clock_scale=c2,sc=plan.to_dict(),writer=writer,
          scale_writer=recipes['clock']))


if __name__=='__main__':
    predict(*map(Path,sys.argv[1:]))
