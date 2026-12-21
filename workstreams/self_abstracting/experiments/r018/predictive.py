"""R019. Reversible, Fisher-orthogonal additive predictions in NumPy or PyTorch."""
from typing import NamedTuple
import numpy as np


def root_derivative(values, vectors, delta):
    """JVP and VJP of the SPD square root. values are root eigenvalues."""
    delta = (delta + delta.T) / 2
    local = vectors.T @ delta @ vectors
    return vectors @ (local / (values[:, None] + values[None, :])) @ vectors.T


def _root(a, xp):
    if xp is np:
        lam, v = np.linalg.eigh(a)
        if not np.all(lam > 0):
            raise ValueError('positive definite Gram required, increase ridge')
        return (v * np.sqrt(lam)) @ v.T

    class Root(xp.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            lam, v = xp.linalg.eigh(x)
            if not bool((lam > 0).all()):
                raise ValueError('positive definite Gram required, increase ridge')
            s = xp.sqrt(lam)
            ctx.save_for_backward(s, v)
            return (v * s) @ v.T

        @staticmethod
        @xp.autograd.function.once_differentiable
        def backward(ctx, grad):
            return root_derivative(*ctx.saved_tensors, grad)

    return Root.apply(a)


class Frame(NamedTuple):
    gram: object
    root: object
    inverse: object

    def basis(self, p):
        return p @ self.inverse

    def contributions(self, p):
        """Orthogonal contributions in the full-rank, zero-ridge setting."""
        return self.basis(p) * self.root.sum(1)

    def restore(self, q):
        return q @ self.root

    def weights(self, strength, xp=np):
        """Original named-column weights equivalent to filtering in Q."""
        if strength <= 0:
            raise ValueError('filter strength must be positive')
        a = self.gram
        return xp.linalg.solve(a + strength*_identity(a,xp), a.sum(1))


def _identity(a, xp):
    if xp is np:
        return np.eye(len(a), dtype=a.dtype)
    return xp.eye(len(a), dtype=a.dtype, device=a.device)


def fit(p, w=None, ridge=0., xp=np):
    """p is (stacked observations and outputs, features). Use float64.
    w is absent, a positive diagonal vector, or a symmetric positive metric.
    Pass xp=torch with torch tensors for first-order reverse-mode gradients.
    """
    if p.ndim != 2 or p.shape[1] == 0 or ridge < 0:
        raise ValueError('expected a nonempty matrix and nonnegative ridge')
    if w is None:
        wp = p
    elif w.shape == (len(p),):
        if not bool((w > 0).all()):
            raise ValueError('weights must be positive')
        wp = w[:,None]*p
    elif w.shape == (len(p),len(p)):
        if not xp.allclose(w,w.T):
            raise ValueError('metric must be symmetric')
        xp.linalg.cholesky(w)  # require SPD, no silent repair
        wp = w @ p
    else:
        raise ValueError('metric shape mismatch')
    gram = p.T @ wp
    gram = (gram+gram.T)/2
    identity = _identity(gram,xp)
    root = _root(gram+ridge*identity,xp)
    return Frame(gram, root, xp.linalg.solve(root,identity))
