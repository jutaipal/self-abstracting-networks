"""Independent rows and paired synthetic response mechanisms for R018."""
from time import perf_counter_ns
import numpy as np
from sklearn.linear_model import MultiTaskLasso
from scipy.special import ndtr, ndtri
from matrix import geometry, split, prob, unit

D, K = 64, 12
CASES = ('shared', 'unrelated', 'competing', 'null', 'permuted')
LABELS = ('strong', 'rare', 'interaction', 'private', 'mixed')
CUT = ndtri(1-.05/12)


def design(rng, n):
    g = np.column_stack([np.ones(n), rng.normal(size=n)])
    a = rng.normal(size=(n,32))
    a[:, 16:] = .55*a[:, :16] + np.sqrt(1-.55**2)*a[:, 16:]
    a[:, :4] += .4*g[:, 1:]
    rare = ((rng.random((n,8)) < .04)-.04)/np.sqrt(.04*.96)
    # Independent jitter keeps even unobserved rare contrasts full rank.
    rare = (rare + .05*rng.normal(size=rare.shape))/np.sqrt(1+.05**2)
    x = np.column_stack([a, rare, a[:, :16]*a[:, 16:] - .55, rare*a[:, 8:16]])
    return g, x, rng.normal(size=(n,K)), rng.permutation(n)


def truth(seed, case):
    rng = np.random.default_rng([seed, 0])
    gen = rng.normal(size=(2,K))
    idx = rng.choice(32, 10, replace=False)
    ids = np.r_[idx[:6], rng.choice(np.arange(32,40), 2, False),
                rng.choice(np.arange(40,64), 2, False), idx[6:]]
    labels = np.zeros(D, dtype=int)
    labels[ids] = np.repeat(np.arange(1,6), [6,2,2,2,2])
    axis = unit(rng.normal(size=K), np)
    p = rng.normal(size=(14,K))
    p = unit(p-(p @ axis)[:,None]*axis, np)
    if case == 'competing':
        p[:] = p[0].copy()
    common = np.repeat([5.5,2.8,0.,5.], [6,4,2,2])
    private = np.repeat([0.,7.5,6.], [10,2,2])
    if case == 'competing':
        private *= 2
    profiles = common[:,None]*axis + private[:,None]*p
    if case == 'unrelated':
        profiles = unit(rng.normal(size=profiles.shape), np)*np.hypot(common,private)[:,None]
    beta = np.zeros((D,K))
    beta[ids] = profiles*rng.choice([-1,1], (14,1))/np.sqrt(512)
    if case == 'null':
        beta[:] = 0
    if case in ('permuted','null'):
        gen[:] = 0
        labels[:] = 0
    return gen, beta, labels, axis


def sample(seed, n, case):
    gen, beta, labels, axis = truth(seed,case)
    parts = []
    for i, size in enumerate([n,n,2048], 1):
        g, x, noise, order = design(np.random.default_rng([seed,i]), size)
        mean = g @ gen + x @ beta
        y = mean + noise
        if case == 'permuted':
            y = y[order]
            mean[:] = 0
        parts.append((g,x,y,mean))
    # First continuous covariate tags independent draws. Same seed across
    # cases and sample budgets is intentional, never count as replication.
    ids = np.concatenate([v[0][:,1] for v in parts])
    if len(np.unique(ids)) != len(ids):
        raise ValueError('repeated row identity')
    return parts, labels, axis, beta


def tune(g,x,y,kind):
    grid = ([0,.03,.1,.3,1,3,10,100,1e6] if kind=='ridge'
            else [0.5,1,2,3,3.5,4,4.5,5,6,8,12])
    losses = np.zeros(len(grid))

    def fit(h,r,c):
        n = len(h)
        if kind == 'ridge':
            return np.linalg.solve(h.T@h + n*c*np.eye(D), h.T@r)
        return MultiTaskLasso(alpha=c/np.sqrt(n), fit_intercept=False,
                              tol=1e-7, max_iter=5000).fit(h,r).coef_.T

    for fold in range(4):
        valid = np.arange(len(x))%4 == fold
        a,b,h,r,_,_ = geometry(g[~valid],x[~valid],y[~valid])
        for i,c in enumerate(grid):
            err = y[valid]-g[valid]@b-(x[valid]-g[valid]@a)@fit(h,r,c)
            losses[i] += (err**2).sum()
    c = grid[losses.argmin()]
    return c, fit, losses


def evaluate(seed,n,case,second=False):
    parts, labels, direction, beta = sample(seed,n,case)
    (g,x,y,_), (gc,xc,yc,_), (gt,xt,yt,mt) = parts
    ac,bc,hc,rc,dc,zc = geometry(gc,xc,yc)
    start = perf_counter_ns()
    a,b,h,r,d,z = geometry(g,x,y)
    prep = perf_counter_ns()-start
    raw = dict(z=z, zc=zc, d=d, dc=dc, labels=labels, beta=beta, axis=direction)
    rows = []
    methods = ('feature','ridge','group_lasso','row_eb','rrr','once','merge','recursive')
    if second:
        from second import nested
        methods += ('rrr2','once2','recursive2')
    for method in methods:
        start = perf_counter_ns()
        c = -1
        align = -1.
        if method == 'feature':
            score = z
        elif method in ('ridge','group_lasso'):
            c, fit, raw[method+'_cv'] = tune(g,x,y,method)
            score = fit(h,r,c)/d[:,None]
        elif method == 'row_eb':
            score = z * (.8*prob((z*z).sum(1), K, 4, .22))[:,None]
        elif method == 'rrr2':
            v = np.linalg.svd(h@(d[:,None]*z), full_matrices=False)[2][:2]
            score = (z@v.T)@v
        elif method in ('once2','recursive2'):
            score,u,v,gates,_,_,_ = nested(z,0 if method=='once2' else 3)
            raw[method+'_axis'] = u
            raw[method+'_second'] = v
            raw[method+'_gates'] = gates
            align = ((u@direction)**2+(v@direction)**2).mean()
        elif method == 'rrr':
            v = np.linalg.svd(h@(d[:,None]*z), full_matrices=False)[2][0]
            score = (z@v)[:,None]*v
        else:
            m,rem,gm,gr,u = split(z, 0 if method=='once' else 3)
            score = m*gm if method=='merge' else m*gm+rem*gr
            raw[method+'_axis'] = u
            raw[method+'_gates'] = np.column_stack([gm,gr])
            align = ((u@direction)**2).mean()
        coef = score*d[:,None]
        norm = np.linalg.norm(score, axis=1)
        chosen = np.argsort(-norm, kind='stable')[:12]
        v = np.divide(score,norm[:,None],out=np.zeros_like(score),where=norm[:,None]>0)
        elapsed = prep + perf_counter_ns()-start
        test = gt@b+(xt-gt@a)@coef
        evidence = (v*zc).sum(1)
        calls = np.zeros(D,dtype=bool)
        calls[chosen] = evidence[chosen] > CUT
        counts = np.bincount(labels[calls], minlength=6)
        weak = (labels==2)|(labels==3)
        shortlisted = np.zeros(D,dtype=bool)
        shortlisted[chosen] = norm[chosen]>0
        expected = ndtr((v*beta).sum(1)/dc-CUT)*shortlisted
        raw[method+'_scores'] = score
        raw[method+'_tests'] = np.column_stack([shortlisted,evidence,calls])
        rows.append(dict(seed=seed,n=n,case=case,method=method,
            weak=int(counts[2]+counts[3]), total=int(counts[1:].sum()),
            fp=int(counts[0]), fwer=int(counts[0]>0),
            **dict(zip(LABELS,counts[1:].tolist())),
            screen=int((weak & shortlisted).sum()), expected=float(expected[weak].sum()),
            risk=float(np.mean((mt-test)**2)), mse=float(np.mean((yt-test)**2)),
            alignment=float(align), tuning=float(c), fit_ns=elapsed))
    return rows,raw
