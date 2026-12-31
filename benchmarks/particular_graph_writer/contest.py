"""Fresh replication. Does a rival measurement explanation help?
The extra option was designed after inspecting the first pilot.
"""
import csv
import json
import numpy as np
from scipy.optimize import least_squares
from pilot import Graph, OPTIONS, WORLDS, HERE, SIGMA, DELTA_SD, EDIT_BITS, dataset


class Readout(Graph):
    """An additive instrument shift in one context, preserving the state graph."""
    def __init__(self, scope):
        super().__init__(())
        self.scope = scope

    def write(self, x, c):
        parent = super().write(x,c)
        active = (c==self.scope).astype(float)
        def run(theta, jac=False):
            if jac:
                return np.column_stack([parent(theta[:3],True),active])
            return parent(theta[:3]) + active*theta[3]
        return run

    def fit(self,x,c,y):
        run = self.write(x,c)
        sd = np.array([DELTA_SD]*3+[.25])
        opt = least_squares(lambda t: np.r_[(run(t)-y)/SIGMA,t/sd], np.zeros(4),
                            jac=lambda t: np.vstack([run(t,True)/SIGMA,np.diag(1/sd)]))
        if not opt.success:
            raise RuntimeError(opt.message)
        return opt.x


def run(seed, world):
    truth, ((x,c,y,_),(xv,cv,yv,_),(xt,ct,_,target)), k = dataset(seed,world)
    menu = [Graph(())]+[Graph([o]) for o in OPTIONS]+[Readout(0),Readout(1)]
    names = ['none']+['%d+%d@%d'%o for o in OPTIONS]+['offset@0','offset@1']
    params = [g.fit(x,c,y) for g in menu]
    scores = np.array([np.sum((g.write(xv,cv)(w)-yv)**2)/(2*SIGMA**2*np.log(2))
                       + EDIT_BITS*int(i>0) for i,(g,w) in enumerate(zip(menu,params))])
    pair_best = int(np.argmin(scores[:-2]))
    best = int(np.argmin(scores))
    def error(i):
        p = menu[i].write(xt,ct)(params[i])
        return round(float(np.sqrt(np.mean((target-p)**2))),8)
    true_label = 'none' if truth is None else '%d+%d@%d'%truth
    if world == 'readout_shift':
        true_label = 'offset@%d'%k
    return dict(world=world,seed=seed,truth=true_label,without_readout=names[pair_best],
                selected=names[best],correct=int(true_label==names[best]),base=error(0),
                pairs_only=error(pair_best),extended=error(best),
                params=json.dumps(np.round(params[best],8).tolist()),
                validation_scores=json.dumps(np.round(scores,6).tolist()))


if __name__ == '__main__':
    rows = [run(seed,w) for w in WORLDS+('weak_local',) for seed in range(9100,9132)]
    with (HERE/'contest.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for w in WORLDS+('weak_local',):
        r = [a for a in rows if a['world']==w]
        print(w,'exact',sum(a['correct'] for a in r),
              'pair selections before/after',*[sum('+' in a[k] for a in r)
                                               for k in ('without_readout','selected')],
              {k:round(float(np.mean([a[k] for a in r])),5)
               for k in ('base','pairs_only','extended')})
