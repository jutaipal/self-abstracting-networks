"""CPU pilot. Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1."""
import argparse
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

N, K, BANK = 32, 7, 16
LR, RIDGE, PULL, LENGTH = .09, .012, .4, 36
STEPS = (1, 2, 3, 6, 10, 18, 32, 56, 100, 178, 316, 562, 1000)
# Each entry adds a single rank-one branch with zero initial output.
ARMS = dict(base=-1, start=0, random=56, svd=56, shake=56, project=56,
            shake_project=56, init=56, pull=56, shuffled=56, shake_pull=56,
            early=18, late=178, prior_start=0, fixed=56)
FOLLOW = dict(base=-1, start=0, mid=56, random=178, svd=178, project=178,
              shake=178, init=178, pull=178, shuffled=178, gate=178,
              gate_wrong=178, gate_init=178, gate_svd=178)
SCALE = np.sqrt(K*1.6)


def sparse(rng):
    v = np.zeros(N)
    v[rng.choice(N, K, replace=False)] = rng.choice([-1., 1.], K)
    return v


def neighbour(rng, v):
    w = v.copy()
    i, j = rng.choice(np.flatnonzero(v)), rng.choice(np.flatnonzero(v == 0))
    w[i], w[j] = 0, v[i]
    return w


def world(seed, count, kind):
    gen = np.random.default_rng
    rng, src, split, shuffle, init = map(gen, np.random.SeedSequence(seed).spawn(5))
    def factors():
        p = rng.normal(size=(N, 2))
        return np.linalg.qr(p-p.mean(0))[0]*np.sqrt(N)
    bulk = (rng.normal(size=(N, 1)) + rng.normal(size=N)
            + (factors()*[1., .8])@factors().T)
    x, y = sparse(rng), sparse(rng)
    block = 1.6*np.outer(x, y)
    if kind == 'weak':
        block *= .5 / 1.6
    truth = bulk + (0 if kind == 'null' else block)
    labels = truth + rng.normal(scale=.3, size=truth.shape)
    order = split.permutation(N*N).reshape(N, N)
    train, check, test = order < count, (order >= 512) & (order < 704), order >= 704
    assert count <= 512 and not (train & check | train & test | check & test).any()
    if kind == 'perm':
        # Negative control. Shuffle within splits and evaluate against intact truth.
        for mask in train, check:
            labels[mask] = shuffle.permutation(labels[mask])
    # A related source shares latent structure by design. No target observations.
    tasks = [1.6*np.outer(neighbour(src, x), neighbour(src, y))]
    tasks.extend(1.6*np.outer(sparse(src), sparse(src)) for _ in range(BANK-1))
    ids = src.permutation(BANK)
    left, _, right = np.linalg.svd(np.array(tasks)[ids]+src.normal(0,.5,(BANK,N,N)))
    templates = left[:,:,0], right[:,0,:]
    wrong = tuple(z[:,src.permutation(N)] for z in templates)
    return (labels, train, check, test, truth, block, templates, wrong,
            int(np.argmin(ids)), init, tasks[0] != 0)


def unit(v):
    return v/np.linalg.norm(v)


def discover(name, R, train, check, paths, templates, wrong, direction):
    # Reads labels only on train and check. The perturbation never changes weights.
    g = R*train
    if name.startswith('shake') or name == 'project':
        l, s, h = np.linalg.svd(paths)
        if name.startswith('shake'):
            g = g + train*(s[0]*np.outer(l[:,0], h[0]))
        if name.endswith('project'):
            q, z = l[:,:2], h[:2].T
            g -= q@(q.T@g)
            g -= (g@z)@z.T
    if name in ('start','random'):
        return direction, None, -1, -1
    if name == 'gate_svd':
        l, _, h = np.linalg.svd(g)
        L, H = l[:,:1].T, h[:1]
    elif name in ('svd','shake','project','shake_project'):
        return np.linalg.svd(g)[0][:,0], None, -1, -1
    else:
        L, H = wrong if name in ('shuffled','gate_wrong') else templates
    T = L[:,:,None]*H[:,None,:]
    dots = (T*g).sum((1,2))
    energy = (T*T*train).sum((1,2))
    # Plug-in Gaussian log evidence for one signed coefficient per candidate.
    var = np.mean(g[train]**2)
    score = .5*(dots**2/(var*(energy + var/SCALE**4))
                - np.log1p(energy*SCALE**4/var))
    j = np.argmax(score)
    sign = np.sign(dots[j])
    evidence = sign*(R[check]@T[j][check])
    if name.startswith('gate'):
        # Heuristic only. No assumption of independence for inferential claims.
        cutoff = 2*np.linalg.norm(T[j][check])*np.sqrt(np.mean(R[check]**2))
        if evidence <= cutoff:
            return np.zeros(N), None, j, 0  # both factors zero, exactly base
    passed = int(evidence > 0)
    if not passed:
        return np.linalg.svd(R*train)[0][:,0], None, j, passed
    return L[j], sign*H[j], j, passed


def run(spec, audit=None):
    seed, count, kind, follow = spec
    arms = FOLLOW if follow else ARMS
    NAMES = list(arms)
    A = len(NAMES)
    spec = seed, count, kind
    Y, train, check, test, truth, block, templates, wrong, related, rng, source_mask = world(*spec)
    # All arms cloned at initialisation, then verified identical at their fork.
    a, b = np.zeros((2,A,N))
    U, V = [np.repeat(rng.normal(0,.12,(1,N,2)), A, axis=0) for _ in range(2)]
    direction = unit(rng.normal(size=N))
    u, v, u0, v0 = np.zeros((4,A,N))
    until = np.zeros((A,1))
    fixed = np.zeros((A,1))
    hit, accepted = np.full((2,A), -1, int)
    rows = []
    rare = test & (block != 0)
    other = test & (block == 0)
    assert rare.any()
    # 'unknown' labels masked out, even for an unused portion of the training pool.
    visible = np.where(train | check, Y, 0.)
    half = .25 if kind == 'weak' else .8
    for t in range(max(STEPS)+1):
        paths = U@V.transpose(0,2,1)
        pred = a[:,:,None]+b[:,None,:]+paths+u[:,:,None]*v[:,None,:]
        R = visible-pred
        if t in STEPS:
            if not np.isfinite(pred).all():
                raise ArithmeticError(spec)
            if audit is not None and t in (316,1000):
                audit(t, NAMES, pred.copy(), truth.copy(), test.copy(), block.copy(), source_mask.copy())
            err = pred-truth
            e = err[:,rare]
            metrics = [np.sqrt(np.mean(err[:,test]**2,1)),
                       np.sqrt(np.mean(e**2,1)), np.sqrt(np.mean(err[:,other]**2,1)),
                       np.mean(abs(e) <= half,1), np.mean(abs(err[:,test]) > 1.6,1),
                       (pred[:,rare]*np.sign(block[rare])).mean(1)
                       - (truth[rare]*np.sign(block[rare])).mean()
                       + (0 if kind == 'null' else 2*half)]
            for i, name in enumerate(NAMES):
                if i and t <= arms[name]:
                    continue  # identical to base
                rows.append((seed, name, t, rare.sum(), hit[i], accepted[i],
                             *('%.7g'%m[i] for m in metrics)))
        if t == max(STEPS):
            break
        for i, name in enumerate(NAMES):
            if arms[name] != t:
                continue
            assert np.array_equal(pred[i], pred[0])
            left, right, j, passed = discover(name, R[i], train, check, paths[i],
                                               templates, wrong, direction)
            if j >= 0:
                hit[i] = int(j == related) if name not in ('shuffled','gate_wrong','gate_svd') else -1
                accepted[i] = passed
            u[i] = SCALE*left
            if right is not None and name not in ('init','gate_init'):
                u0[i], v0[i] = u[i], SCALE*right
                if name == 'fixed':
                    # Scalar GD confined to the selected rank-one direction.
                    fixed[i] = 1
                else:
                    until[i] = t+LENGTH
            assert not np.any(np.outer(u[i],v[i]))
        G = (N/count)*(R*train)
        a += LR*(G.sum(2)-RIDGE*a)
        b += LR*(G.sum(1)-RIDGE*b)
        GT = G.transpose(0,2,1)
        dU = G@V-RIDGE*U
        V += LR*(GT@U-RIDGE*V)
        U += LR*dU
        weight = PULL*(t < until)
        du = (G@v[:,:,None])[:,:,0]-RIDGE*u+weight*(u0-u)
        dv = (GT@u[:,:,None])[:,:,0]-RIDGE*v+weight*(v0-v)
        u += LR*du*(1-fixed)
        v += LR*((1-fixed)*dv+fixed*v0*((dv*v0).sum(1,keepdims=True)/SCALE**2))
    return rows


HEADER = 'seed arm step n_rare hit pass rmse rare other within large amplitude'.split()
if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--first', type=int, default=72101)
    cli.add_argument('--seeds', type=int, default=24)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--out', type=Path, default=Path('results'))
    cli.add_argument('--follow', action='store_true')
    args = cli.parse_args()
    conditions = ([(512,'signal'),(512,'weak'),(512,'null')] if args.follow else
                  [(512,'signal'), (162,'signal'), (512,'null'), (512,'perm')])
    if args.follow and args.first == 72101:
        args.first = 73101
    if args.follow and args.out == Path('results'):
        args.out = Path('follow')
    args.out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for n, kind in conditions:
            with (args.out/f'{kind}{n}.tsv').open('w') as f:
                w = csv.writer(f, delimiter='\t', lineterminator='\n')
                w.writerow(HEADER)
                for rows in pool.map(run, [(s,n,kind,args.follow) for s in
                                           range(args.first,args.first+args.seeds)]):
                    w.writerows(rows)
                    f.flush()
            print(n,kind,flush=True)
