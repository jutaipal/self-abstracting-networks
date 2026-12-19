"""One signed comparison and one pooling pass. No supplied groups or rank."""
import csv
from pathlib import Path

import numpy as np

from layer import CASES, evaluate, fit, make

HERE = Path(__file__).resolve().parent
CUTS = (.2, .25, .3, .35, .4, .5, .6, .8, 1.1)
K = (1, 2, 3, 4, 5, 8, 12, 16, 24)
Z = (2., 2.5, 3., 3.5, 4.)


def similarity(w, se):
    b = w * (abs(w) > 2 * se)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    c = b @ b.T
    np.fill_diagonal(c, 1.)
    return c


def routing(c, cutoff, mode='signed'):
    if mode == 'knn':
        # Include self and the k-1 other largest absolute similarities.
        scores = abs(c).copy()
        np.fill_diagonal(scores, 2.)
        index = np.argsort(-scores, axis=1, kind='stable')[:, :int(cutoff)]
        a = np.zeros_like(c)
        i = np.arange(len(a))[:, None]
        a[i, index] = np.sign(c[i, index])
    elif mode == 'positive':
        a = (c >= cutoff).astype(float)
    elif mode == 'signed':
        a = np.sign(c) * (abs(c) >= cutoff)
    else:
        raise ValueError(mode)
    np.fill_diagonal(a, 1.)
    return a / abs(a).sum(1, keepdims=True)


def pool(w, se, p, z=3., gain=True, exceptions=True):
    h = p @ w
    h *= abs(h) > z * np.sqrt((p**2) @ (se**2))
    if gain:
        scale = (w * h).sum(1) / np.maximum((h*h).sum(1), 1e-12)
    else:
        scale = np.ones(len(w))
    g = scale[:, None] * h
    delta = w - g
    e = np.where(abs(delta) > 4 * se, delta, 0.) if exceptions else np.zeros_like(g)
    return g + e, h, scale, e


def compile_layer(h, scale, e):
    """Merge equal or opposite vectors. Store one scalar route per input plus COO."""
    lead = h[np.arange(len(h)), np.argmax(abs(h), axis=1)]
    sign = np.sign(lead)
    bank, ids = np.unique(sign[:, None] * h, axis=0, return_inverse=True)
    row, col = np.nonzero(e)
    return ids, sign * scale, bank, row, col, e[row, col]


def forward(x, model):
    ids, gain, bank, row, col, weights = model
    hidden = np.zeros((len(bank), len(x)))
    np.add.at(hidden, ids, x.T * gain[:, None])
    y = bank.T @ hidden
    np.add.at(y, col, x.T[row] * weights[:, None])
    return y.T


def choose(w, val, se):
    c = similarity(w, se)
    best = {}
    for mode in ('signed', 'positive', 'knn'):
        for cut in K if mode == 'knn' else CUTS:
            p = routing(c, cut, mode)
            for z in Z:
                variants = [(mode, True, True)]
                if mode == 'signed':
                    variants.extend([('no_gain', False, True), ('no_private', True, False)])
                    if cut == .3 and z == 3:
                        variants.append(('fixed', True, True))
                for name, gain, exceptions in variants:
                    pred, h, scale, e = pool(w, se, p, z, gain, exceptions)
                    loss = np.mean((pred - val)**2)
                    if name not in best or loss < best[name][0]:
                        best[name] = (loss, pred, cut, z, h, scale, e)
    return best


def sample(seed, case):
    if case in CASES:
        return make(seed, case)
    w, val, se, truth, rare, private = make(seed, 'overlap')
    rng = np.random.default_rng([seed, 99])
    if case == 'mixed':
        # Half of the inputs also carry another equally strong rule.
        extra = (truth - private)[rng.permutation(len(w))]
        extra[rng.permutation(len(w))[:len(w)//2]] = 0
        return w + extra, val + extra, se, truth + extra, rare, private
    if case == 'random_rare':
        ix = rng.permutation(len(w))
        se, rare = se[ix], rare[ix]
        w, val = truth + se * rng.normal(size=(2, *truth.shape))
        return w, val, se, truth, rare, private
    raise ValueError(case)


def run(path, seeds, cases=CASES + ('random_rare', 'mixed')):
    with path.open('w') as f:
        out = csv.writer(f, delimiter='\t', lineterminator='\n')
        out.writerow(['case', 'seed', 'method', 'gate', 'pooled_z', 'rank', 'residual_z',
                      'restored', 'validation', 'risk', 'rare_mse', 'rare_recall',
                      'private_mse', 'null_mse', 'null_fp'])
        for case in cases:
            for seed in seeds:
                w, val, se, truth, rare, private = sample(seed, case)

                def record(name, cut, z, size, residual, n, loss, pred):
                    scores = evaluate(pred, truth, rare, private)
                    out.writerow([case, seed, name, cut, z, size, residual, n,
                                  *(f'{v:.9g}' for v in (loss, *scores))])

                for name, (loss, pred, cut, z, h, scale, e) in choose(w, val, se).items():
                    model = compile_layer(h, scale, e)
                    check = forward(np.eye(len(w)), model)
                    np.testing.assert_allclose(check, pred, atol=1e-12, rtol=1e-12)
                    record(name, cut, z, len(model[2]), np.inf if name == 'no_private' else 4,
                           np.count_nonzero(e), loss, pred)
                for name, (loss, pred, t, rank, z, n) in fit(w, val, se).items():
                    if name in ('raw', 'hard', 'normal_rank', 'masked_rank', 'cube'):
                        record(name, t, '', rank, z, n, loss, pred)
            print(case, 'done', flush=True)


if __name__ == '__main__':
    run(HERE / 'pool.tsv', range(8301, 8321))
