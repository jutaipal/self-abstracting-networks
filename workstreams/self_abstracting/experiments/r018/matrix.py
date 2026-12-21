"""R018 model. Pass xp=torch and double tensors for autograd, or use NumPy."""
import math
import numpy as np


def T(x):
    return x.swapaxes(-2, -1)


def eye(n, ref, xp):
    if xp is np:
        return np.eye(n, dtype=ref.dtype)
    return xp.eye(n, dtype=ref.dtype, device=ref.device)


def geometry(g, x, y, xp=np, analytic=False):
    """Return frozen general fit and the dual scores of all named residuals."""
    pinv = xp.linalg.solve(T(g) @ g, T(g))
    a, b = pinv @ x, pinv @ y
    h, r = x - g @ a, y - g @ b
    gram = T(h) @ h
    if analytic:  # complex-step derivative check, avoiding Hermitian Cholesky
        v = xp.linalg.inv(gram)
    else:
        l = xp.linalg.cholesky(gram)
        il = xp.linalg.solve(l, eye(len(l), l, xp))
        v = T(il) @ il
    d = xp.sqrt(xp.diagonal(v))
    u = (h @ v) / d
    return a, b, h, r, d, T(u) @ r


def prob(e, h, t, prior, xp=np):
    s = math.log(prior / (1-prior)) + 0.5*(t/(1+t)*e - h*math.log1p(t))
    return 0.5 + 0.5*xp.tanh(s/2)


def unit(x, xp):
    return x / xp.sqrt((x*x).sum(-1, keepdims=True))


def axis(c, xp):
    # Five normalised squarings avoid overflow. A positive scalar cancels.
    for _ in range(5):
        c = c @ c
        c = c / xp.sqrt((c*c).sum((-2, -1), keepdims=True))
    return unit(c.sum(-1), xp)


def split(z, revisions=3, xp=np):
    """Row j learns its own projector, always excluding input row j."""
    d, k = z.shape
    mask = 1 - eye(d, z, xp)
    outer = (z[:, :, None] * z[:, None, :]).reshape(d, k*k)
    energy = (z*z).sum(-1)
    w = mask
    for step in range(revisions+1):
        c = (w @ outer).reshape(d,k,k) + eye(k, z, xp)
        u = axis(c, xp)
        if step < revisions:
            e = (u @ T(z))**2
            w = mask*(.01 + prob(e, 1, 16, .16, xp)
                      * (1-prob(energy[None, :]-e, k-1, 4, .08, xp)))
    m = (u*z).sum(-1, keepdims=True)*u
    r = z-m
    gm = prob((m*m).sum(-1, keepdims=True), 1, 16, .16, xp)*16/17
    gr = prob((r*r).sum(-1, keepdims=True), k-1, 4, .08, xp)*4/5
    return m, r, gm, gr, u


def predict(g, x, y, gt, xt, revisions=3, xp=np, analytic=False):
    a, b, _, _, d, z = geometry(g, x, y, xp, analytic)
    m, r, gm, gr, _ = split(z, revisions, xp)
    return gt @ b + (xt-gt @ a) @ (d[:, None]*(gm*m + gr*r))
