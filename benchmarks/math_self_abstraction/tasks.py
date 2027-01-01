"""Generator and independent checks. No private source labels enter the learner."""
import numpy as np
from algebra import D, F, evaluate

SIZES = (320, 640, 160, 512)
EXTRA = np.array([-9, -4, -1, 10, 11, 12])


def dataset(seed, null=False):
    """16 recurring parts, four previously unseen. Vary nuisance coefficients."""
    rng = np.random.default_rng(seed)
    bank = np.zeros((2, 10, D), dtype=np.int64)
    used = set()
    for side in range(2):
        for part in bank[side]:
            while True:
                part[:] = 0
                js = rng.choice(np.arange(1, D), 3, replace=False)
                part[js] = rng.choice([-3, -2, -1, 1, 2, 3], 3)
                key = tuple(part if side == 0 else part @ F)
                if key not in used:
                    used.add(key)
                    break
    seen = set()
    batches = []
    for stage, n in enumerate(SIZES):
        data, origins, native = [], [], []
        while len(data) < n:
            m = 2*n
            side = rng.integers(2, size=m)
            idx = rng.integers(8 if stage < 3 else 10, size=m)
            row = np.arange(m)
            c = bank[side, idx].copy()
            c[:, 0] = rng.integers(-12, 13, m)
            j = rng.integers(1, D, m)
            c[row, j] += rng.choice([-3, -2, -1, 1, 2, 3], m)
            if null:
                # Keep per-coordinate marginal distributions and origin strata.
                for s in range(2):
                    loc = np.flatnonzero(side == s)
                    for col in range(D):
                        c[loc, col] = rng.permutation(c[loc, col])
            a = np.where(side[:, None] == 0, c, c @ F)
            for i, key in enumerate(map(tuple, a)):
                if key in seen:
                    continue
                seen.add(key)
                data.append(a[i])
                origins.append((side[i], idx[i]))
                native.append(c[i])
                if len(data) == n:
                    break
        a = np.asarray(data)
        y = evaluate(a, np.arange(D))
        batches.append((y, a, np.array(origins), np.array(native)))
    return bank, batches


def check(decoded, truth):
    if not np.array_equal(decoded, truth):
        raise AssertionError("polynomial identity failed")
    # Independent evaluation with Python integers.
    exact = np.array([[sum(int(c)*int(x)**k for k, c in enumerate(row))
                       for x in EXTRA] for row in truth])
    if not np.array_equal(evaluate(decoded, EXTRA), exact):
        raise AssertionError("extrapolation failed")
    return exact.size
