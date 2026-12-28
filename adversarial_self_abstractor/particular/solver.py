"""One gated, signed pair in unit Gaussian residual noise. No truth inputs."""
from functools import lru_cache
from itertools import combinations
from math import comb
import numpy as np


def search(x, y, keep=None):
    """Rare rows only. Profile the slope of each pair, preserving exact aliases."""
    n, p = x.shape
    axes = np.arange(p)
    if keep is not None:
        axes = np.argsort(-np.abs(x.T @ y), kind="stable")[:keep]
    # No n x number-of-pairs design matrix is required.
    u = x[:, axes]
    score = u.T @ (y[:, None] * u)
    i, j = np.triu_indices(len(axes), 1)
    k = np.argmax(np.abs(score[i, j]))
    pair = sorted([int(axes[i[k]]), int(axes[j[k]])])
    return pair, float(score[i[k], j[k]] / n)


def signatures(x, pairs):
    idx = np.asarray(pairs)
    return x[:, idx[:, 0]] * x[:, idx[:, 1]]


@lru_cache(maxsize=16)
def _sets(n, k):
    if comb(n, k) > 20000:
        raise ValueError("Tiny exact test only. Use a calibrated sampler for larger panels.")
    return np.asarray(list(combinations(range(n), k)), dtype=np.intp)


def exact_p(signed_column, response):
    """One-sided conditional randomisation of exchangeable responses.

    Conditional on the number of positive signs, all index subsets are equiprobable.
    Count ties conservatively. Works for this pilot with independent rare units.
    """
    chosen = signed_column > 0
    k = int(chosen.sum())
    if k == 0 or k == len(chosen):
        return 1.
    observed = response[chosen].sum()
    sums = response[_sets(len(chosen), k)].sum(axis=1)
    return float(np.mean(sums >= observed))


def confirm(pair, slope, x, v, response):
    """One frozen direction, fresh v. Do not search confirmation responses."""
    t = signatures(v, [pair])[:, 0]
    p = exact_p(np.sign(slope) * t, response)
    if p > .05:
        return p, [], np.empty(0)
    # Equal up to sign on ALL observed rare inputs. Intercept is fixed at zero.
    u = np.vstack([x, v])
    target = signatures(u, [pair])[:, 0]
    cross = u.T @ (target[:, None] * u)
    i, j = np.where(np.triu(np.abs(cross) == len(u), 1))
    return p, list(zip(i.tolist(), j.tolist())), slope * np.sign(cross[i, j])


def design(pool, pairs, slopes):
    """A random rare probe is row zero. For two aliases this maximizes separation."""
    means = signatures(pool, pairs) * slopes
    return int(np.argmax(means.var(axis=1)))


def update(x, observation, pairs, slopes):
    """Uniform starting weights. Plug-in likelihood, no uncertainty in fitted slope."""
    means = signatures(x[None, :], pairs)[0] * slopes
    logw = -.5 * (observation - means)**2
    w = np.exp(logw - logw.max())
    return w / w.sum()
