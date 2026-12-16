"""Population three-factor model: identical objective, distinct initialization/moves.
Known feature identities and noiseless coefficients. No statistical discovery claim.
"""
import numpy as np
import csv
from pathlib import Path

LAMBDA = .01
D = 64
NNULL = 16
SEEDS = np.arange(30800, 30820)
ETA = .2
STEPS = 6000
ALPHAS = (0., .5, 1., 1.3, 2.)


def loss(w, s):
    return .5*(s-np.prod(w, axis=-1))**2 + .5*LAMBDA*np.sum(w*w, axis=-1)


def fit(w, s):
    w = w.copy()
    for _ in range(STEPS):
        a,b,c = np.moveaxis(w,-1,0)
        residual = s-a*b*c
        gradient = LAMBDA*w-residual[...,None]*np.stack((b*c,a*c,a*b),axis=-1)
        w -= ETA*gradient
    return w


def oracle(s):
    # Globally, balanced factors minimize norm for fixed product by AM-GM.
    # For s>=0 an optimal product is nonnegative. The positive stationary
    # points of the balanced objective solve r^4 - s*r + lambda = 0.
    roots=np.roots([1.,0.,0.,-s,LAMBDA])
    candidates=[0.]+[float(r.real) for r in roots if abs(r.imag)<1e-9 and r.real>0]
    return min(candidates,key=lambda r: .5*(s-r**3)**2+1.5*LAMBDA*r*r)


def run():
    rows=[]
    for alpha in ALPHAS:
        s=np.r_[np.arange(1,D+1,dtype=float)**(-alpha),np.zeros(NNULL)]
        oracle_w=np.repeat(np.array([oracle(x) for x in s])[:,None],3,axis=1)
        oracle_loss=loss(oracle_w,s)
        favored=s>2*LAMBDA**.75
        assert np.array_equal(favored,np.prod(oracle_w,axis=-1)>1e-8)
        initial=np.stack([np.random.default_rng(int(seed)).uniform(.01,.03,(D+NNULL,3)) for seed in SEEDS])
        large=np.stack([np.random.default_rng(int(seed)+1000).uniform(.1,.3,(D+NNULL,3)) for seed in SEEDS])
        local=fit(initial,s)
        # Same population coefficients are available to all learners. Proposal
        # starts from the local fit, compares the ORIGINAL objective, then refits.
        t=LAMBDA**.25
        proposed=np.full_like(local,t)
        rewritten=np.where((loss(proposed,s)<loss(local,s))[...,None],proposed,local)
        models={'small_GD':local,'large_GD':fit(large,s),
                'finite_proposal_GD':fit(rewritten,s),
                'exact_oracle':np.broadcast_to(oracle_w,local.shape)}
        for name,w in models.items():
            active=np.prod(w,axis=-1)>1e-4
            gaps=np.sum(loss(w,s)-oracle_loss,axis=-1)
            assert gaps.min()>-1e-9
            for i,seed in enumerate(SEEDS):
                rows.append(dict(alpha=alpha,seed=int(seed),method=name,favored=int(favored.sum()),
                                 recovered=int((active[i]&favored).sum()),
                                 false_active=int((active[i]&~favored).sum()),
                                 objective_gap=float(gaps[i])))
    return rows


if __name__=='__main__':
    rows=run()
    root=Path(__file__).resolve().parent
    with (root/'runs.tsv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');writer.writeheader();writer.writerows(rows)
    print('alpha\tmethod\tfavored\trecovered\tfalse_active\tobjective_gap')
    for alpha in ALPHAS:
        for method in ('small_GD','large_GD','finite_proposal_GD','exact_oracle'):
            group=[r for r in rows if r['alpha']==alpha and r['method']==method]
            print(f"{alpha}\t{method}\t{group[0]['favored']}\t{np.mean([r['recovered'] for r in group]):.4f}\t{np.mean([r['false_active'] for r in group]):.4f}\t{np.mean([r['objective_gap'] for r in group]):.8f}")
