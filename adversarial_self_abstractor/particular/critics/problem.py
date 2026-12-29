"""Fixed data and evaluator. No support or stratum frequencies passed to critics."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

SEEDS = range(27100, 27164)
CASES = ('inside', 'outside', 'single', 'four', 'null')
TRIPLES = np.array(list(combinations(range(12), 3)))
PREFIX = np.flatnonzero(TRIPLES[:, 2] < 6)
REST = np.flatnonzero(TRIPLES[:, 2] >= 6)
THETA = .70


@dataclass
class Pairs:
    X: np.ndarray
    real: np.ndarray
    fake: np.ndarray

    def rows(self, n):
        return Pairs(self.X[:n], self.real[:n], self.fake[:n])


def draw(seed, case):
    support = np.sort(np.random.default_rng([seed, 0]).choice(6, 4, replace=False))
    # Randomise position even for the easy control.
    s = np.random.default_rng([seed, 4]).permutation(support)
    cols = np.sort(s[:dict(single=1, four=4, inside=3, outside=3, null=0)[case]])
    theta = THETA if case != 'null' else 0.
    panels = []
    for stream, n in enumerate((256, 128, 2048), start=1):
        rng = np.random.default_rng([seed, stream])
        x = rng.choice([-1., 1.], (n, 12)) * rng.uniform(.9, 1.1, (n, 12))
        h = np.prod(np.sign(x[:, cols]), axis=1)
        real = np.where(rng.random(n) < (1 + theta*h)/2, 1., -1.) * rng.uniform(.9, 1.1, n)
        fake = rng.choice([-1., 1.], n) * rng.uniform(.9, 1.1, n)
        if case == 'outside':
            x = np.roll(x, 6, axis=1)
        panels.append(Pairs(x, real, fake))
    if case == 'outside':
        cols = cols + 6
    all_x = np.vstack([p.X for p in panels])
    assert len(np.unique(all_x, axis=0)) == len(all_x)
    return tuple(cols.tolist()), theta, panels


def scores(real, fake):
    n = len(real)
    assert len(fake) == n and np.isfinite([real, fake]).all()
    auc = (rankdata(np.r_[real, fake])[:n].sum() - n*(n+1)/2) / (n*n)
    win = np.mean((real > fake) + .5*(real == fake))
    return round(auc, 7), round(win, 7)


def error(theta, correct, slope):
    """Exact integrated squared conditional mean error and tail over sign cube."""
    d = np.array([abs(theta - slope)]) if correct else abs(theta + np.array([-slope, slope]))
    return round(np.mean(d*d), 8), round(np.mean(d > .5), 8), round(d.max(), 8)
