"""Integer-valued observations -> exact polynomial coordinates. Small bounded benchmark."""
from math import comb, factorial
import numpy as np

D = 10
# Row vectors of coefficients. F[k] expands the product x(x-1)...(x-k+1).
F = np.zeros((D, D), dtype=np.int64)
P = np.zeros_like(F)
F[0, 0] = P[0, 0] = 1
for k in range(1, D):
    F[k] = np.roll(F[k-1], 1) - (k-1)*F[k-1]
    P[k] = np.roll(P[k-1], 1) + np.arange(D)*P[k-1]
assert np.array_equal(F @ P, np.eye(D))
DIFF = np.array([[(-1)**(j-i)*comb(j, i) if j >= i else 0
                  for j in range(D)] for i in range(D)], dtype=np.int64)
FAC = np.array([factorial(j) for j in range(D)])


def construct(y):
    """Return both exact forms from D observations. Require integral coefficients."""
    y = np.asarray(y)
    if (y.ndim != 2 or y.shape[1] != D or y.dtype != np.int64
            or y.min() < -10**11 or y.max() > 10**11):
        raise ValueError("expected bounded int64 observations")
    delta = y @ DIFF
    if (delta % FAC).any():
        raise ValueError("outside integer-coefficient language")
    b = delta // FAC
    if b.min() < -10**7 or b.max() > 10**7:
        raise ValueError("outside benchmark bounds")
    a = b @ F
    if a.min() < -10**7 or a.max() > 10**7:
        raise ValueError("outside benchmark bounds")
    return np.stack((a, b), axis=1)


def evaluate(power, x):
    return power @ (np.asarray(x, dtype=np.int64)[None, :] ** np.arange(D)[:, None])
