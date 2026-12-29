"""A frozen incumbent, an orthogonal residual critic and joint feature reassignment."""
import csv
from itertools import product
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr

N = 22
START = (0, 1, 2, 3)
METHODS = ('independent', 'one', 'two', 'top1', 'top4', 'matching')
CASES = ('path','broken','competing','residual_null','noise')


def population(case):
    theta = np.zeros(N)
    if case != 'noise':
        theta[:4] = [1.5, 1.2, .2, 1.1]
    if case in ('path','broken','competing'):
        theta[4] = .75
    if case == 'competing':
        theta[5] = .60
    return theta


def graph(case):
    shared = [(0,4), (1,5) if case in ('broken','competing') else (1,0,5), (2,1), (3,0)]
    return tuple(row + tuple(range(6+4*i, 10+4*i)) for i, row in enumerate(shared))


def paths(g, incoming, used=(), current=START):
    # Either retire the displaced coordinate or find another slot for it.
    for i, options in enumerate(g):
        if i in used or incoming not in options:
            continue
        trial = current[:i] + (incoming,) + current[i+1:]
        assert len(set(trial)) == len(START)
        yield trial
        yield from paths(g, current[i], used+(i,), trial)


@lru_cache(None)
def build(g):
    feasible = np.array([t for t in product(*g) if len(set(t))==4],dtype=int)
    sizes = (feasible != START).sum(axis=1)
    local = [feasible[sizes<=d] for d in (1,2)]
    mask = np.zeros((4,N),dtype=bool)
    for i, row in enumerate(g):
        mask[i,list(row)] = True
    per_entry = {j:list(paths(g, j)) for j in range(4,N)}
    return feasible, local, mask, per_entry


def fit(z, slots):
    # Orthogonal projection onto the union. Duplicate terms never count twice.
    w = np.zeros_like(z)
    w[list(slots)] = z[list(slots)]
    return w


def solvers(g,z):
    feasible, local, mask, per_entry = build(g)
    v = z**2
    candidates = np.where(mask,v,-np.inf)
    yield 'independent', candidates.argmax(axis=1)
    for name, tbl in zip(('one','two'),local):
        yield name, tbl[np.argmax(v[tbl].sum(axis=1))]
    residual = z-fit(z,START)
    order = 4 + np.argsort(-abs(residual[4:]),kind='stable')
    for name, count in [('top1',1),('top4',4)]:
        tbl = np.array([START] + [t for j in order[:count] for t in per_entry[j]])
        yield name, tbl[np.argmax(v[tbl].sum(axis=1))]
    _, best = linear_sum_assignment(-candidates)
    # Cross-check the exact empirical optimum by enumerating all assignments.
    assert abs(v[best].sum()-v[feasible].sum(axis=1).max()) < 1e-10
    yield 'matching', best


def evaluate(z, val, theta, slots):
    old, new = fit(z,START), fit(z,slots)
    d = new-old
    norm = np.linalg.norm(d)
    est = 2*(val-old) @ d - d @ d
    p = float(ndtr(-est*np.sqrt(128)/(2*norm))) if norm else 1.
    accept = p <= .05
    final = new if accept else old
    loss0 = (theta-old) @ (theta-old)
    loss1 = (theta-final) @ (theta-final)
    desired = 5 if theta[5] else 4
    correct = accept and set(slots)=={0,1,3,desired} and new[desired]>0
    strong = [j for j in START if theta[j] > 1.]
    lost = sum(1 for j in strong if final[j] <= 0 < old[j])
    return [int(len(set(slots))<4),round(p,9),int(accept),int(correct),
            int(accept and loss1>=loss0),lost,round(loss0,7),round(loss1,7),
            int(loss1-loss0>.25)]


def main():
    for case in CASES:
        th, g = population(case), graph(case)
        print(case, 'assignments',len(build(g)[0]), 'local options',*[len(a) for a in build(g)[1]])
        for name, slots in solvers(g, th):
            err = th-fit(th,slots)
            print(name, ''.join(chr(65+j) if j<4 else ('H' if j==4 else 'J') for j in slots),
                  round(err@err,4))
    for n in (16,128):
        with open(f'n{n}.csv','w',newline='') as f:
            out = csv.writer(f,lineterminator='\n')
            out.writerow('seed case method slots collapse p accept target harm lost old_mse new_mse severe'.split())
            for seed in range(31000,31256):
                e, e_val = np.random.default_rng(seed).normal(size=(2,N))
                for case in CASES:
                    theta, g = population(case), graph(case)
                    z, val = theta+e/np.sqrt(n), theta+e_val/np.sqrt(128)
                    for name, slots in solvers(g,z):
                        results = evaluate(z,val,theta,slots)
                        out.writerow([seed,case,name,'-'.join(map(str,slots)),*results])


if __name__ == '__main__':
    main()
