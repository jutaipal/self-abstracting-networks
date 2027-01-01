"""Additional diagnostic. Fit one clock contrast, forecast two other labs.
Also compare different decompositions giving the same neutron frequencies.
"""
from pathlib import Path
import json
import sys
import numpy as np

from fit import G_SITE, D, load, write
from compose import bind, join, length


def forecast(data,out):
    a,b = [load(data/f'clocks_{k}.csv') for k in ('train','inputs')]
    assert set(b)=={'id','g','height_m'}
    plan = bind('field','signal')
    terms = {'field':{'g':(0,1,-2)},'signal':{'c':(0,1,-1)}}
    base, injection = join(plan)
    f,trace = length({**terms[base],**terms[injection]})
    c = 299792458.
    def scale(t):
        return t['height_m']/f(c=c,g=t['g'])
    # Signed algebra, positive observations in the convention higher minus lower.
    values = np.array([-2.,-1.,-.5,0.,.5,1.,2.])
    losses = np.abs(values*scale(a)[0]-a['fraction'][0])
    chosen = float(values[np.argmin(losses)])
    predicted = chosen*scale(b)
    direct = b['height_m']*b['g']/c**2
    np.testing.assert_allclose(predicted,direct,rtol=1e-13,atol=0)
    write(out/'clocks.json',dict(ids=b['id'],plan=plan.to_dict(),writer=trace,
          values=values,training_errors=losses,chosen=chosen,composed=predicted,
          gravity=direct,no_field=np.zeros(2),empirical=scale(b)*a['fraction'][0]/scale(a)[0]))

    # Nonidentifiability in the *absence* of independent constants. Change
    # the ratio hbar/m and acceleration together. No fitting to height data.
    fn,_ = length({'g':(0,1,-2),'D':(0,2,-1)})
    ell = fn(D=D,g=G_SITE)
    n = json.loads((out/'neutrons.json').read_text())
    assert n['chosen_power']==1.
    alternatives = []
    for k in (.5,1.,2.):
        new_ell = fn(D=D*k**2,g=G_SITE*k)
        # Energy/h = lambda*g*ell / (2*pi*D).
        freq_ratio = (G_SITE*k*new_ell/(D*k**2))/(G_SITE*ell/D)
        assert abs(freq_ratio-1.)<1e-12 and abs(new_ell/ell-k)<1e-12
        alternatives.append(dict(k=k,frequency_ratio=freq_ratio,
                            heights_um=np.array(n['heights']['selected'])*new_ell/ell))
    write(out/'alternatives.json',alternatives)


def assess(data,out):
    clock = json.loads((out/'clocks.json').read_text())
    t = load(data/'clocks_targets.csv')
    assert list(t['id'])==clock['ids']
    results = {}
    for method in ('composed','gravity','no_field','empirical'):
        delta = np.array(clock[method])-t['fraction']
        results[method] = dict(quoted_error_units=delta/t['sigma'],
                 absolute_percentage=100*abs(delta/t['fraction']))
    h = np.genfromtxt(data/'heights_targets.csv',delimiter=',',names=True)
    alternatives = json.loads((out/'alternatives.json').read_text())
    results['height_mae_um'] = {str(r['k']):np.mean(abs(np.array(r['heights_um'])-h['um']))
                                 for r in alternatives}
    write(out/'extra_scores.json',results)


if __name__=='__main__':
    action = {'forecast':forecast,'score':assess}[sys.argv[1]]
    action(Path(sys.argv[2]),Path(sys.argv[3]))
