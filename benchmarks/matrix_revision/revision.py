"""Matrix-only feature revision. Samples on rows, contexts on columns."""
from dataclasses import dataclass

import numpy as np


def matrix(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty, finite matrix")
    return x


def unit(w):
    lengths = np.linalg.norm(w, axis=0)
    if np.any(lengths <= 1e-12):
        raise ValueError("Constant or vanishing feature")
    return w / lengths


def coordinates(x):
    """Fit a metric using only training inputs. T maps raw weights to coordinates."""
    x = matrix(x)
    mean = x.mean(axis=0)
    _, s, vh = np.linalg.svd(x - mean, full_matrices=False)
    keep = s > 1e-9 * s[0]
    if not keep.any():
        raise ValueError("Inputs have zero variance")
    t = (s[keep, None] / np.sqrt(len(x))) * vh[keep]
    return mean, np.linalg.pinv(t), t


def limits(anchors, mode):
    # Half-angle cap with a margin. Directions are points on a unit sphere.
    k = anchors.shape[1]
    if k < 2 and mode == "adaptive":
        raise ValueError("Adaptive separation requires two or more anchors")
    if mode == "free":
        return np.full(k, np.pi)
    if mode == "fixed":
        return np.full(k, 0.35)
    if mode != "adaptive":
        raise ValueError("Unknown constraint")
    angles = np.arccos(np.clip(anchors.T @ anchors, -1, 1))
    np.fill_diagonal(angles, np.inf)
    nearest = angles.min(axis=0)
    if np.any(nearest < 1e-6):
        raise ValueError("Indistinguishable anchors on training inputs")
    return 0.45 * nearest


def project(w, anchors, caps):
    w = unit(w)
    c = np.clip((w * anchors).sum(axis=0), -1, 1)
    hit = np.arccos(c) > caps
    if hit.any():
        a = anchors[:, hit]
        tangent = w[:, hit] - a * c[hit]
        # At the antipode there is no unique closest boundary point.
        good = np.linalg.norm(tangent, axis=0) > 1e-12
        p = a.copy()
        r = caps[hit][good]
        p[:, good] = a[:, good] * np.cos(r) + unit(tangent[:, good]) * np.sin(r)
        w[:, hit] = p
    return w


def features(x, w):
    return np.maximum(x @ w - 0.7, 0.0)


def head(x, y, w):
    h = np.column_stack((np.ones(len(x)), features(x, w)))
    b = np.linalg.lstsq(h, y, rcond=1e-10)[0]
    return h, b, y - h @ b


def residualize(h, z):
    return z - h @ np.linalg.lstsq(h, z, rcond=1e-10)[0]


def jacobian(x, w, h, b):
    """Local output changes after refitting the linear head. Columns in (k,d) order."""
    gate = (h[:, 1:] > 0).astype(float)
    dx = x[:, None, :] * gate[:, :, None]
    # Unit-length directions have no radial degree of freedom.
    dx -= np.sum(dx * w.T, axis=2, keepdims=True) * w.T
    dx = residualize(h, dx.reshape(len(x), -1)).reshape(dx.shape)
    return np.einsum("nkd,kt->ntkd", dx, b[1:]).reshape(len(x)*b.shape[1], -1)


def refine(x, y, anchors, mode, update, steps, start=None):
    """Alternate exact head fits and joint feature changes with backtracking."""
    caps = limits(anchors, mode)
    w = anchors.copy() if start is None else project(start, anchors, caps)
    h, b, r = head(x, y, w)
    for _ in range(steps):
        if update == "gradient":
            g = x.T @ ((r @ b[1:].T) * (h[:, 1:] > 0)) / len(x)
            g -= w * (w * g).sum(axis=0)
            delta = g / max(np.linalg.norm(b[1:], ord=2)**2 * 0.25, 1e-9)
        elif update == "joint":
            j = jacobian(x, w, h, b)
            gram = j.T @ j
            gram.flat[::len(gram)+1] += 0.005 * len(x)
            delta = np.linalg.solve(gram, j.T @ r.ravel()).reshape(w.T.shape).T
        else:
            raise ValueError("Unknown update")
        old = np.sum(r*r)
        for power in range(10):
            trial = project(w + delta * 0.5**power, anchors, caps)
            ht, bt, rt = head(x, y, trial)
            if np.sum(rt*rt) < old - 1e-12 * max(1.0, old):
                w, h, b, r = trial, ht, bt, rt
                break
        else:
            break
    return w, b


def screen(x, y, w, bank, conditional):
    """Incremental training SSE explained by each candidate with free output profile."""
    h, b, r = head(x, y, w)
    q = residualize(h, features(x, bank))
    if conditional:
        j = jacobian(x, w, h, b)
        u, s, _ = np.linalg.svd(j, full_matrices=False)
        u = u[:, s > max(s[0]*1e-9, 1e-10)]
        r = (r.ravel() - u @ (u.T @ r.ravel())).reshape(r.shape)
        basis = u.reshape(len(x), y.shape[1], -1)
        overlap = np.einsum("ntr,nm->mtr", basis, q, optimize=True)
    else:
        overlap = np.zeros((q.shape[1], y.shape[1], 0))
    gram = np.sum(q*q, axis=0)[:, None, None] * np.eye(y.shape[1])
    gram -= overlap @ overlap.swapaxes(1, 2)
    # Absolute floor rejects numerical duplicates of existing columns.
    ev, v = np.linalg.eigh(gram)
    coeff = np.einsum("mt,mti->mi", q.T @ r, v)
    return np.divide(coeff**2, ev, out=np.zeros_like(ev),
                     where=ev > 1e-10 * len(x)).sum(axis=1)


@dataclass
class Model:
    mean: np.ndarray
    transform: np.ndarray
    w: np.ndarray
    b: np.ndarray
    proposal: int = -1
    added: bool = False
    gain: float = 0.0

    def predict(self, x):
        z = (matrix(x) - self.mean) @ self.transform
        return features(z, self.w) @ self.b[1:] + self.b[0]


def fit(x, y, anchors, *, mode="adaptive", update="joint", steps=12,
        candidates=None, validation=None, conditional=True):
    """Fit d by k anchors. Optional d by m candidate matrix and independent (Xv,Yv)."""
    x, y, anchors = map(matrix, (x, y, anchors))
    if len(x) != len(y) or x.shape[1] != anchors.shape[0] or steps < 0:
        raise ValueError("Check training dimensions and steps")
    mean, p, t = coordinates(x)
    z = (x - mean) @ p
    a = unit(t @ anchors)
    w, b = refine(z, y, a, mode, update, steps)
    base = Model(mean, p, w, b)
    if candidates is None:
        return base
    if validation is None:
        raise ValueError("An independent selection split is required")
    xv, yv = map(matrix, validation)
    if len(xv) != len(yv) or yv.shape[1] != y.shape[1]:
        raise ValueError("Check selection dimensions")
    bank = unit(t @ matrix(candidates))
    gains = screen(z, y, w, bank, conditional)
    gains[(a.T @ bank).max(axis=0) > 1-1e-10] = 0
    if gains.max() <= 1e-10:
        return base
    i = int(gains.argmax())
    base.proposal = i
    c = bank[:, i:i+1]
    wt, bt = refine(z, y, np.hstack((a, c)), mode, update, steps,
                    start=np.hstack((w, c)))
    trial = Model(mean, p, wt, bt, i, True)
    diff = ((base.predict(xv)-yv)**2 - (trial.predict(xv)-yv)**2).mean(axis=1)
    if len(diff) < 2:
        raise ValueError("Need at least two independent selection observations")
    base.gain = trial.gain = float(diff.mean())
    # A prespecified decision heuristic for independent rows, not a p-value.
    return trial if diff.mean() > 2 * diff.std(ddof=1)/np.sqrt(len(diff)) else base
