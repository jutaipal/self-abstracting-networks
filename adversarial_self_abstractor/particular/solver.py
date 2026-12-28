"""One gated, signed pair in unit Gaussian residual noise. No truth inputs."""
from statistics import NormalDist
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


def confirm(pair, slope, x, v, response):
    """One frozen direction, fresh v. Do not search confirmation responses."""
    t = signatures(v, [pair])[:, 0]
    z = float(np.sign(slope) * (t @ response) / np.sqrt(len(t)))
    if z <= NormalDist().inv_cdf(.95):
        return z, [], np.empty(0)
    # Equal up to sign on ALL observed rare inputs. Intercept is fixed at zero.
    u = np.vstack([x, v])
    target = signatures(u, [pair])[:, 0]
    cross = u.T @ (target[:, None] * u)
    i, j = np.where(np.triu(np.abs(cross) == len(u), 1))
    return z, list(zip(i.tolist(), j.tolist())), slope * np.sign(cross[i, j])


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
