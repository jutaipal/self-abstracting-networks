"""Compile an occupancy graph from a state list, then fit its numerical leashes.
Only synthetic dimensionless inputs. No experimental or sequence data.
"""
import csv
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
PAIRS = tuple(combinations(range(3), 2))
OPTIONS = tuple((i, j, scope) for i,j in PAIRS for scope in (-1,0,1))
SIGMA = .05
DELTA_SD = .25
PAIR_SD = 1.
EDIT_BITS = 4.   # screening preference, not a statistical guarantee
SEEDS = range(3100,3132)
WORLDS = ('shared','local','no_pair','unobserved','readout_shift')


class Graph:
    """A state term contributes to both the count and the normalizer.
    Scope -1 shares a term. Scope 0 or 1 specializes it. Capacity is two.
    """
    def __init__(self, rules):
        self.rules = tuple(rules)
        self.nodes = [((),-1), ((0,),-1), ((1,),-1), ((2,),-1)]
        self.nodes += [((i,j),c) for i,j,c in rules]
        self.S = np.array([[int(i in members) for i in range(3)]
                           for members,_ in self.nodes], float)
        self.counts = self.S.sum(axis=1)

    def write(self, x, context):
        # Compile the nodes onto a batch. No labels or fitted weights are used.
        phi = np.column_stack([np.prod(x[:,members], axis=1) *
                               ((c == -1) | (context == c))
                               for members,c in self.nodes])
        def run(theta, jac=False):
            # First three parameters are leashed log calibration shifts.
            # Each new joint state adds one nonnegative free coefficient.
            base = phi * np.exp(self.S @ theta[:3])
            weights = base.copy()
            weights[:,4:] *= theta[3:]
            z = weights.sum(axis=1)
            pred = (weights @ self.counts) / z
            if not jac:
                return pred
            influence = (self.counts - pred[:,None]) / z[:,None]
            return np.column_stack(((influence*weights) @ self.S,
                                    (influence*base)[:,4:]))
        return run

    def fit(self, x, c, y):
        run = self.write(x,c)
        sd = np.array([DELTA_SD]*3+[PAIR_SD]*len(self.rules))
        def residual(t):
            return np.r_[(run(t)-y)/SIGMA,t/sd]
        def jac(t):
            return np.vstack([run(t,True)/SIGMA,np.diag(1/sd)])
        # At exactly zero, SciPy TRF can take a tiny first step at the bound
        # and terminate on ftol without fitting the graph. Start in the interior.
        start = np.r_[np.zeros(3),np.full(len(self.rules),0.1)]
        result = least_squares(residual, start, jac=jac,
                               bounds=([-np.inf]*3+[0.]*len(self.rules), np.inf))
        if not result.success:
            raise RuntimeError(result.message)
        return result.x


def dataset(seed, world):
    # Truth is evaluated independently of Graph. Split before any model fitting.
    rng = np.random.default_rng(seed)
    scale = np.exp(rng.normal(0,.15,3))
    i,j = PAIRS[int(rng.integers(3))]
    k = int(rng.integers(2))
    scope = -1 if world == 'shared' else k
    has_pair = world in ('shared','local','unobserved','weak_local')
    truth = (i,j,scope) if has_pair else None
    splits = []
    for split,n in enumerate((48,24,512)):
        c = np.arange(n)%2
        x = np.exp(rng.uniform(-2., 1. if split<2 else 2., (n,3)))
        one = rng.integers(0,3,n)
        if world == 'unobserved' and split<2:
            x *= np.arange(3)[None,:] == one[:,None]
        u = x*scale
        s = u.sum(axis=1)
        strength = .08 if world == 'weak_local' else .85
        t = strength*u[:,i]*u[:,j]*((scope == -1) | (c == scope)) if has_pair else 0.
        mean = (s+2*t)/(1+s+t)
        # An omitted measurement offset can mimic a change in joint occupancy.
        if world == 'readout_shift':
            mean += .12*(c == k)
        y = mean + rng.normal(0,SIGMA,n)
        splits.append((x,c,y,mean))
    return truth,splits,k


def trial(seed, world):
    truth, ((x,c,y,_),(xv,cv,yv,_),(xt,ct,_,target)),_ = dataset(seed,world)
    menu = [Graph(())]+[Graph([op]) for op in OPTIONS]
    params = [g.fit(x,c,y) for g in menu]
    scores = np.array([np.sum((g.write(xv,cv)(w)-yv)**2)/(2*SIGMA**2*np.log(2))
                       + EDIT_BITS * len(g.rules) for g,w in zip(menu,params)])
    best = int(np.argmin(scores))
    shared = min([0]+[j+1 for j,o in enumerate(OPTIONS) if o[2]==-1],key=scores.__getitem__)
    full = Graph([o for o in OPTIONS if o[2]!=-1])
    all_params = full.fit(x,c,y)
    choice = menu[best].rules[0] if best else None
    def error(g,w):
        p = g.write(xt,ct)(w)
        return round(float(np.sqrt(np.mean((target-p)**2))),8)
    def label(rule):
        return 'none' if rule is None else '%d+%d@%d'%rule
    row = dict(world=world,seed=seed,truth=label(truth),selected=label(choice),
               exact=int(choice==truth),base=error(menu[0],params[0]),
               shared_only=error(menu[shared],params[shared]),
               scoped=error(menu[best],params[best]),all_pairs=error(full,all_params),
               validation_bits_saved=round(float(scores[0]-scores[best]),6),
               fitted_parameters=json.dumps(np.round(params[best],8).tolist()))
    return row


def verify():
    x = np.array([[1.,1.,0.],[1.,1.,0.],[.5,1.,2.]])
    c = np.array([0,1,0])
    base = Graph(()).write(x,c)
    edit = Graph([(0,1,0)]).write(x,c)
    np.testing.assert_allclose(base(np.zeros(3)),edit(np.zeros(4)),rtol=0,atol=1e-14)
    np.testing.assert_allclose(edit([0.,0.,0.,1.])[:2],[1,2/3])
    t = np.array([.2,-.3,.1,.6])
    numeric = np.column_stack([(edit(t+h)-edit(t-h))/2e-6 for h in np.eye(4)*1e-6])
    np.testing.assert_allclose(numeric,edit(t,True),atol=1e-8)
    truth, ((xt,ct,yt,_),_,_),_ = dataset(3100,'shared')
    assert Graph([truth]).fit(xt,ct,yt)[-1] > .1, 'solver stuck at the lower bound'
    assert trial(3100,'local') == trial(3100,'local')


if __name__ == '__main__':
    verify()
    rows = [trial(seed,w) for w in WORLDS for seed in SEEDS]
    with (HERE/'results.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for w in WORLDS:
        r = [row for row in rows if row['world']==w]
        print(w, sum(a['exact'] for a in r),'/',len(r),
              {k: round(float(np.mean([a[k] for a in r])),5)
               for k in ('base','shared_only','scoped','all_pairs')})
