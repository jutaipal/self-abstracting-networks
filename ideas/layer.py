"""Synthetic layer benchmark. Only training and validation estimates reach fit()."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIZES = (40, 28, 20, 14, 10, 7, 5, 4)
GATES = (0., 1.5, 2., 2.5, 3., 3.5, 4.)
RESIDUAL = (np.inf, 5., 4., 3., 2.5)
RANKS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 48, 64)
CASES = ('disjoint', 'overlap', 'scrambled')


def make(seed, case):
    """Rows are one-hot inputs, columns are outputs. Sufficient statistics for OLS."""
    rng = np.random.default_rng(seed)
    d = sum(SIZES)
    rows, cols = rng.permutation(d), rng.permutation(d)
    shared = np.zeros((d, d))
    rare = np.zeros(d, bool)
    start = 0
    for k, size in enumerate(SIZES):
        i, j = rows[start:start+size], cols[start:start+size]
        if k >= 5:
            rare[i] = True
        if case == 'overlap':
            # Overlap on the output side. Inputs still have unambiguous frequencies.
            j = np.random.default_rng([seed, 40, k]).choice(d, size, replace=False)
        u, v = rng.choice([-1., 1.], (2, size)) * rng.uniform(.85, 1.15, (2, size))
        shared[np.ix_(i, j)] = np.outer(u, v)
        start += size
    if case == 'scrambled':
        # Preserve each magnitude, support, sample frequency and noise draw.
        shared *= np.random.default_rng([seed, 83]).choice([-1, 1], shared.shape)
    elif case not in CASES:
        raise ValueError(case)
    private = np.zeros_like(shared)
    # 24 exceptions inside a rule and 24 new links, with both signs.
    for mask in (shared != 0, shared == 0):
        ids = rng.choice(np.flatnonzero(mask), 24, replace=False)
        private.flat[ids] = 2.2 * rng.choice([-1, 1], 24)
    truth = shared + private
    reps = np.where(rare, 4, 16)
    se = 0.8 / np.sqrt(reps[:, None])
    train, val = truth + se * rng.normal(size=(2, d, d))
    return train, val, se, truth, rare, private


def normalise(b):
    r, c = np.sqrt(abs(b).sum(1)), np.sqrt(abs(b).sum(0))
    r[r == 0], c[c == 0] = 1, 1
    return b / r[:, None] / c, r, c


def cube(b):
    s, r, c = normalise(b)
    return (r[:, None] * ((s @ s.T) @ s)) * c


def rank_models(b, w, normalised):
    """Identify subspaces, then least-squares refit on the unmasked training estimate."""
    if normalised:
        z, r, c = normalise(b)
    else:
        z, r, c = b, np.ones(b.shape[0]), np.ones(b.shape[1])
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    k = min(max(RANKS), int((s > 1e-10).sum()))
    if not k:
        return
    # Unscale each basis, then orthogonalise while preserving each prefix span.
    l = np.linalg.qr(r[:, None] * u[:, :k])[0]
    h = np.linalg.qr(c[:, None] * vt[:k].T)[0]
    core = l.T @ w @ h
    for rank in RANKS:
        if rank > k:
            break
        yield rank, (l[:, :rank] @ core[:rank, :rank]) @ h[:, :rank].T


def fit(w, val, se):
    """Minimise the same validation MSE for every method. No access to truth."""
    best = {}

    def offer(name, g, t, rank, thresholds=RESIDUAL):
        diff = w - g
        for z in thresholds:
            mask = abs(diff) > z * se
            pred = np.where(mask, w, g)
            loss = np.mean((val - pred)**2)
            if name not in best or loss < best[name][0]:
                best[name] = loss, pred, t, rank, z, int(mask.sum())

    no = (np.inf,)
    offer('raw', w, 0, -1, no)
    for t in GATES + (5.,):
        b = w * (abs(w) > t * se)
        offer('hard', b, t, -1, no)
        offer('soft', np.sign(w) * np.maximum(abs(w) - t * se, 0), t, -1, no)
        if t not in GATES:
            continue
        g = cube(b)
        offer('cube_only', g, t, -1, no)
        offer('cube', g, t, -1)
        if not t:
            offer('ungated_cube', g, t, -1)
        raw_cube = (b @ b.T @ b) / max(np.linalg.norm(b, 2)**2, 1e-20)
        offer('global_cube', raw_cube, t, -1)
        for norm in (False, True):
            for rank, pred in rank_models(b, w, norm):
                offer('normal_rank' if norm else 'masked_rank', pred, t, rank)
                if not t and not norm:
                    offer('svd', pred, t, rank, no)
                    offer('svd_private', pred, t, rank)
    return best


def evaluate(pred, truth, rare, private):
    err = (pred - truth)**2
    unmodified = (private == 0) & (truth != 0)
    small = rare[:, None] & unmodified
    null = (private == 0) & (truth == 0)
    ratio = pred[small] / truth[small]
    return (err.mean(), err[small].mean(), np.mean((ratio >= .5) & (ratio <= 1.5)),
            err[private != 0].mean(), err[null].mean(),
            np.mean(abs(pred[null]) > .5))


def run(path, seeds, fit_func=fit, cases=CASES):
    with path.open('w') as f:
        out = csv.writer(f, delimiter='\t', lineterminator='\n')
        out.writerow(['case', 'seed', 'method', 'gate', 'rank', 'residual_z',
                      'restored', 'validation', 'risk', 'rare_mse', 'rare_recall',
                      'private_mse', 'null_mse', 'null_fp'])
        for case in cases:
            for seed in seeds:
                w, val, se, truth, rare, private = make(seed, case)
                for name, (loss, pred, t, rank, z, n) in fit_func(w, val, se).items():
                    scores = evaluate(pred, truth, rare, private)
                    out.writerow([case, seed, name, t, rank, z, n,
                                  *(f'{v:.9g}' for v in (loss, *scores))])
            print(case, 'done', flush=True)


if __name__ == '__main__':
    run(HERE / 'layer.tsv', range(8201, 8221))
