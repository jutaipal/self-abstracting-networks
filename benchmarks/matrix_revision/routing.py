"""Local competitive routing via matrix products and rectification.

H [..., samples, detectors], Y [..., samples, outputs],
B [..., parents, outputs], links [detectors, parents] or batched.
P [..., detectors, parents] is the learned nonnegative routing matrix.
"""
import numpy as np


def transpose(a):
    return a.swapaxes(-1, -2)


def statistics(h, y, b):
    n = h.shape[-2]
    return transpose(h) @ h/n, b @ transpose(b), (transpose(h) @ y) @ transpose(b)/n


def route(h, y, b, links, penalty=0.00025, steps=1200, initial=None):
    h, y, b = (np.asarray(v, dtype=float) for v in (h,y,b))
    links = np.asarray(links)
    penalty = np.asarray(penalty, dtype=float)
    if (min(h.ndim,y.ndim,b.ndim,links.ndim) < 2 or h.shape[-2] != y.shape[-2]
            or b.shape[-1] != y.shape[-1] or min(h.shape+y.shape+b.shape) == 0
            or links.shape[-2:] != (h.shape[-1],b.shape[-2])):
        raise ValueError("Check sample, detector, parent and output dimensions")
    if (not all(np.isfinite(x).all() for x in (h,y,b))
            or not np.isin(links,[0,1]).all() or not np.isfinite(penalty).all()
            or (penalty < 0).any() or steps < 1):
        raise ValueError("Check matrices, binary mask, step count and penalty")
    g, k, c = statistics(h,y,b)
    # Bound the largest eigenvalue of each Gram matrix by its max absolute row sum.
    bound = lambda m: np.max(np.abs(m).sum(-1),axis=-1,keepdims=True)[...,None]
    lipschitz = bound(g)*bound(k)
    if np.any(lipschitz <= 0):
        raise ValueError("No nonzero detector or output profile")
    p = np.zeros_like(c)
    if initial is not None:
        if not np.isfinite(initial).all() or np.any(np.asarray(initial)<0):
            raise ValueError("Initial routing must be finite and nonnegative")
        p = links*(p+initial)
    v = p
    drive = (c-penalty)/lipschitz
    g = g/lipschitz
    for t in range(steps):
        nxt = links*np.maximum(0., v + drive - (g @ v) @ k)
        v = nxt + (t/(t+3.))*(nxt-p)
        p = nxt
    if not np.isfinite(p).all():
        raise FloatingPointError("Nonfinite routing")
    return p
