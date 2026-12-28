"""Reproducible pilot. All masks are given. Only rare residuals need simulation."""
import csv
import sys
from time import perf_counter
import numpy as np
from solver import exact_p, search, signatures, confirm, design, update

P, N, V, POOL = 32, 32, 16, 64
SEEDS = range(282201, 282457)


def bits(rng, n):
    return 2. * rng.integers(2, size=(n, P)) - 1.


def trial(seed, condition):
    graph, train, valid, probe, shuffle = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)]
    a, b, c = graph.choice(P, 3, replace=False)
    true = tuple(sorted([int(a), int(graph.choice([b, c]))]))
    amp = 0. if condition == 'null' else 1.

    def sample(rng, n):
        x = bits(rng, n)
        if condition != 'free':
            x[:, c] = x[:, b]
        y = amp * signatures(x, [true])[:, 0] + rng.normal(size=n)
        if condition == 'perm':
            y = shuffle.permutation(y)
        return x, y

    x, y = sample(train, N)
    v, r = sample(valid, V)
    pair, slope = search(x, y)
    marginal, _ = search(x, y, keep=4)
    p, pairs, slopes = confirm(pair, slope, x, v, r)
    enc = lambda t: '-'.join(map(str, t))
    row = dict(seed=seed, case=condition, truth=enc(true) if condition in ('free','alias') else '',
               top=enc(pair), marginal=enc(marginal), slope=slope, p=p,
               accepted=int(bool(pairs)), aliases='|'.join(map(enc, pairs)))
    if condition in ('null', 'perm'):
        return row
    equiv = {true} if condition == 'free' else {tuple(sorted([int(a), int(q)])) for q in (b,c)}
    row.update(joint=int(tuple(pair) in equiv), screen=int(tuple(marginal) in equiv),
               retained=int(true in pairs))
    # Population loss on fresh independent fair bits, where b and c can differ.
    # Distinct pair products are orthonormal. Zero contribution if unconfirmed.
    def evaluate(name, w):
        coef = w * slopes
        correct = float(coef[pairs.index(true)]) if true in pairs else 0.
        row[name + '_excess'] = float(1. + coef @ coef - 2. * correct)
        row[name + '_id'] = float(true in pairs and pairs[int(w.argmax())] == true
                                  and correct > 0) if len(w) else 0.
    w = np.ones(len(pairs)) / max(1, len(pairs))
    evaluate('before', w)
    pool = bits(probe, POOL)
    noise = probe.normal()  # paired across policies, one measurement per arm
    for name in ('random', 'active'):
        if not pairs:
            evaluate(name, w)
            continue
        i = 0 if name == 'random' else design(pool, pairs, slopes)
        obs = signatures(pool[i:i+1], [true])[0, 0] + noise
        post = update(pool[i], obs, pairs, slopes)
        row[name + '_index'] = i
        row[name + '_obs'] = obs
        row[name + '_weights'] = '|'.join(map(str, post))
        evaluate(name, post)
    return row


def checks():
    assert exact_p(np.array([-1,-1,1,1]), np.arange(4)) == 1/6
    assert exact_p(np.ones(4), np.arange(4)) == 1
    assert exact_p(np.array([-1,-1,1,1]), np.ones(4)) == 1
    for seed in list(SEEDS)[:10]:
        rng = np.random.default_rng(seed)
        x, y = bits(rng, N), rng.normal(size=N)
        pair, slope = search(x, y)
        cols = signatures(x, list(zip(*np.triu_indices(P, 1))))
        beta = cols.T @ y / N
        best = ((y[:, None] - cols * beta)**2).sum(0).min()
        assert np.isclose(best, ((y - signatures(x, [pair])[:, 0]*slope)**2).sum())
        assert trial(seed, 'alias') == trial(seed, 'alias')
    x = np.array([[1.,1.,1.],[1.,1.,-1.]])
    assert design(x, [(0,1),(0,2)], np.ones(2)) == 1
    assert np.allclose(update(x[0], 3., [(0,1),(0,2)], np.ones(2)), [.5,.5])


if __name__ == '__main__':
    checks()
    start = perf_counter()
    rows = [trial(s, case) for s in SEEDS for case in ('alias','free','null','perm')]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                            lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    print('pilot seconds', perf_counter()-start, file=sys.stderr)
