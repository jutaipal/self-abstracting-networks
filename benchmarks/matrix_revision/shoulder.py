"""Neighbour comparisons for moving feature centres. One feature per column."""
import numpy as np
from revision import unit


def distances(a):
    gram = a.T @ a
    v = np.diag(gram)
    d2 = np.maximum(v[:, None]+v[None, :]-2*gram, 0.)
    np.fill_diagonal(d2, np.inf)
    if (d2 < 1e-12).any():
        raise ValueError("Two starting features are indistinguishable")
    return d2


def margins(a, w, d2=None):
    """Entry j,i is i's remaining lead over j, relative to its initial lead."""
    if d2 is None:
        d2 = distances(a)
    scores = a.T @ w - .5*np.sum(a*a, axis=0)[:, None]
    m = 2*(np.diag(scores)[None, :]-scores)/d2
    np.fill_diagonal(m, np.inf)
    return m


def protect(a, w, keep=.5, sphere=False):
    """Correct only unsafe directions. For sphere=True columns of a must be unit."""
    if a.shape != w.shape or a.ndim != 2 or not 0 < keep < 1:
        raise ValueError("Use matching column matrices and 0 < keep < 1")
    if not np.isfinite(w).all() or not np.isfinite(a).all():
        raise ValueError("Nonfinite feature")
    if sphere and not np.allclose((a*a).sum(0), 1., atol=1e-10, rtol=0):
        raise ValueError("Spherical anchors must have unit norm")
    d2 = distances(a)
    w = unit(w) if sphere else w.copy()
    ids = np.arange(a.shape[1])
    # A hard attention step per column. Average exact ties.
    for _ in range(8):
        m = margins(a, w, d2)
        lo = m.min(axis=0)
        if np.all(lo >= keep-1e-11):
            return w
        weights = (m == lo[None, :]).astype(float)
        weights /= weights.sum(0)
        p = weights * (.5*np.maximum(keep-lo, 0.))
        w = w + a*p.sum(axis=0) - a @ p
        if sphere:
            norms = np.linalg.norm(w, axis=0)
            w[:, norms < 1e-12] = a[:, norms < 1e-12]
            w = unit(w)
    # Several active neighbours can interact. Interpolate only if still unsafe.
    lo = margins(a, w, d2).min(axis=0)
    bad = ids[lo < keep]
    if bad.size:
        alpha = (1-keep)/(1-lo[bad])
        w[:, bad] = a[:, bad]+alpha*(w[:, bad]-a[:, bad])
        if sphere:
            w = unit(w)
    if np.min(margins(a, w, d2)) < keep-1e-8:
        raise ArithmeticError("Failed to enforce minimum gap")
    return w
