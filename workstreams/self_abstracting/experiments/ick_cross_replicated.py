"""Discover persistent contradiction subspaces from independent wake contexts.
Run: OPENBLAS_NUM_THREADS=1 python experiments/ick_cross_replicated.py > results/ick_cross_replicated.tsv
Residual of a frozen identity map; no supplied projector or true subspace.
"""
import argparse
import csv
import sys
import numpy as np

D = 24
RANKS = (1, 2, 3, 4, 6, 8, 12, 16)
RIDGES = (.01, .1, 1., 4.)


def orth(rng, n):
    return np.linalg.qr(rng.normal(size=(D, n)))[0]


def generate(seed, task, noise, n, k):
    rng = np.random.default_rng(seed)
    u, v = orth(rng, 3), orth(rng, 3)
    low = u @ np.diag([2.5, 2., 1.5]) @ v.T
    dense = rng.normal(size=(D, D)) * .45 / np.sqrt(D)
    truth = {'null': np.zeros((D, D)), 'rank3': low,
             'scalar': -.55*np.eye(D), 'mixed': low-.55*np.eye(D),
             'dense': dense}[task]
    batches = []
    for _ in range(k+2):
        nuisance = np.zeros_like(truth)
        if noise == 'context_dense':
            nuisance = rng.normal(size=(D, D)) * 1.1 / np.sqrt(D)
        if noise == 'context_rank1':
            nuisance = 6. * orth(rng, 1) @ orth(rng, 1).T
        x = rng.normal(size=(n, D))
        # y is the contradiction (target minus original frozen prediction).
        y = x @ (truth+nuisance) + rng.normal(size=(n,D))*.5
        batches.append((x, y))
    return truth, batches[:k], batches[k:]


def ridge(x, y, lam):
    return np.linalg.solve(x.T@x + len(x)*lam*np.eye(x.shape[1]), x.T@y)


def scalar(x, y):
    return np.sum(x*y)/np.sum(x*x)


def top_eigen(a):
    return np.linalg.eigh((a+a.T)/2)[1][:, ::-1]


def bases(maps, cross):
    """Off-diagonal products estimate shared signal covariance when context
    perturbations are independent and zero mean. May be indefinite at finite n."""
    m = np.mean(maps, axis=0)
    if not cross:
        u, _, vt = np.linalg.svd(m, full_matrices=False)
        return u, vt.T
    k = len(maps)
    s = np.sum(maps, axis=0)
    left = (s@s.T - sum(a@a.T for a in maps))/(k*(k-1))
    right = (s.T@s - sum(a.T@a for a in maps))/(k*(k-1))
    return top_eigen(left), top_eigen(right)


def candidates(train, mode):
    x, y = (np.concatenate(a) for a in zip(*train))
    eye = np.eye(D)
    yield 'zero', 0, np.zeros_like(eye)
    c = scalar(x, y)
    yield 'scalar', 1, c*eye
    for lam in RIDGES:
        yield f'dense_{lam}', D*D, ridge(x,y,lam)
    for calibration in (False, True):
        # Estimate local nuisance maps independently; remove scalar component
        # in the mixed family so full-rank scalar correction does not mask a subspace.
        maps = [ridge(a, b-(scalar(a,b)*a if calibration else 0), .1)
                for a,b in train]
        # Pooled SVD uses the same local estimates as the cross method.
        if mode == 'direct':
            maps = [ridge(x, y-(c*x if calibration else 0), .1)]
        u,v = bases(maps,mode == 'cross')
        for r in RANKS:
            a,b = u[:,:r], v[:,:r]
            # Joint least squares in rank-r x rank-r coordinates + optional scalar.
            z = x@a
            if calibration:
                # Solve joint linear system via Frisch-Waugh-Lovell.
                q = x@b
                coef_y = ridge(z,y@b,.01)
                coef_x = ridge(z,q,.01)
                cc = (np.sum(x*y)-np.sum(q*(z@coef_y)))/(np.sum(x*x)-np.sum(q*(z@coef_x)))
            else:
                cc = 0.
            m = a@ridge(z,(y-cc*x)@b,.01)@b.T+cc*eye
            # Dimension of unconstrained rank-r matrix; conservative if discovery is cheaper.
            yield f'{"scalar+" if calibration else ""}rank{r}', r*(2*D-r)+int(calibration), m


def score(m, val):
    return np.mean([np.mean((y-x@m)**2) for x,y in val])


def run(seeds):
    for seed in range(seeds):
        for n,k in [(48,4),(48,12),(192,4)]:
            for noise in ('iid','context_dense','context_rank1'):
                for task in ('null','rank3','scalar','mixed','dense'):
                    truth,train,val=generate(104729+seed,task,noise,n,k)
                    banks={s:list(candidates(train,s)) for s in ('pooled','cross','direct')}
                    for method in ('ridge_cv','direct_cv','direct_cost','pooled_cv','cross_cv','pooled_cost','cross_cost'):
                        pool=banks[method.split('_')[0] if not method.startswith('ridge') else 'pooled']
                        if method=='ridge_cv':
                            pool=[c for c in pool if c[0].startswith('dense') or c[0]=='zero']
                        def criterion(c):
                            return score(c[2],val)+(.5*c[1]/(k*n*D) if method.endswith('cost') else 0)
                        name,cost,m=min(pool,key=criterion)
                        yield dict(seed=seed,n=n,k=k,noise=noise,task=task,method=method,chosen=name,cost=cost,rmse=np.linalg.norm(m-truth)/np.sqrt(D),val=score(m,val))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=32);args=p.parse_args()
    rows=run(args.seeds);first=next(rows)
    w=csv.DictWriter(sys.stdout,fieldnames=list(first),delimiter='\t',lineterminator='\n');w.writeheader();w.writerow(first);w.writerows(rows)
