"""Admission of frozen prediction changes. See THEORY.md for the scope of the bounds."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.stats import t


def spend(round_number, family_alpha=.05):
    """Round numbers start at 1. Each adaptive round needs fresh confirmation."""
    if not isinstance(round_number, (int, np.integer)) or round_number < 1:
        raise ValueError("positive integer round required")
    if not 0 < family_alpha < .5:
        raise ValueError("invalid family probability")
    return family_alpha / (round_number * (round_number + 1))


@dataclass(frozen=True)
class Decision:
    weights: tuple
    # Simultaneous lower bound on total conditional squared error reduction.
    lower: float
    # The observed sum of squared error reduction, including interference.
    observed: float
    scale: float
    permutation_p: float | None

    def apply(self, base, deltas, *, rollback=False):
        """Deltas are whole-model changes, in the frozen discovery order."""
        x = np.asarray(base)
        if rollback or not any(self.weights):
            return x.copy()
        g = np.asarray(deltas, dtype=float)
        if g.shape != (*x.shape, len(self.weights)) or not np.isfinite(g).all():
            raise ValueError("mismatched or nonfinite prediction changes")
        return x + g @ self.weights


def admit(y, base, deltas, *, alpha=.05, priorities=None, permutations=0, seed=None, reserve=1.):
    """Fit bounded nonnegative gates with a simultaneous lower confidence bound.

    y and base have the same shape. Axis 0 is the independent sampling unit
    for a global permutation veto. deltas has one additional, final edit axis.
    Set priorities before seeing confirmation responses. They need not sum to 1.
    A reserve below 1 moves towards the empirical optimum on the accepted
    support while retaining at least this fraction of the original lower bound.
    The Gaussian guarantee concerns the confirmation design. The optional
    permutation veto targets the complete row-exchangeable null only.
    """
    y, base, g = [np.asarray(x, dtype=float) for x in (y, base, deltas)]
    if not y.ndim or not y.size or base.shape != y.shape or g.shape[:-1] != y.shape:
        raise ValueError("expected y, base and deltas shaped like y + (k,)")
    if not all(np.isfinite(x).all() for x in (y, base, g)):
        raise ValueError("nonfinite input")
    if not 0 < reserve <= 1:
        raise ValueError("reserve must be in (0,1]")
    if not 0 < alpha < .5:
        raise ValueError("invalid alpha")
    if not isinstance(permutations, (int, np.integer)) or permutations < 0:
        raise ValueError("invalid permutation count")
    if permutations and seed is None:
        raise ValueError("a reproducible permutation seed is required")
    k = g.shape[-1]
    w = np.ones(k) if priorities is None else np.asarray(priorities, dtype=float)
    if w.shape != (k,) or np.any(w <= 0) or not np.isfinite(w).all():
        raise ValueError("priorities must be finite and positive")
    raw = g.reshape(y.size, k)
    length = np.linalg.norm(raw, axis=0)
    use = length > 0
    weights = np.zeros(k)
    if not use.any():
        return Decision(tuple(weights.tolist()), 0., 0., 0., 1. if permutations else None)
    u = raw[:, use] / length[use]
    df = y.size - u.shape[1]
    if df <= 0:
        raise ValueError("more scalar confirmation observations than active columns required")
    r = (y - base).ravel()
    # A complete rectangular QR may include extra directions in a rank-deficient
    # library. The chosen df matches that enlarged, response-independent space.
    q = np.linalg.qr(u, mode="reduced")[0]
    scale = float(np.linalg.norm(r - q @ (q.T @ r)) / np.sqrt(df))
    crit = t.isf(alpha * (w[use] / w.sum()), df)
    score = u.T @ r
    h = score - scale * crit
    if not np.isfinite(h).all():
        raise FloatingPointError("nonfinite confidence bound")
    p = None
    if permutations:
        # One common null maximum per random draw. Never shuffle output channels
        # or repeated observations separately within an independent row.
        rng = np.random.default_rng(seed)
        count = 1
        obs = score.max()
        for _ in range(permutations):
            perm = rng.permutation(y, axis=0)
            count += int((u.T @ (perm - base).ravel()).max() >= obs)
        p = count / (permutations + 1)
    if h.max() <= 0 or (p is not None and p > alpha):
        return Decision(tuple(weights.tolist()), 0., 0., scale, p)
    gram = u.T @ u
    # Normalised coordinates make the solve invariant to column units
    # until a fitted step reaches the original proposed amplitude.
    def objective(z):
        v = gram @ z
        return float(z @ (v - 2*h)), 2*(v - h)
    result = minimize(objective, np.zeros_like(h), jac=True, method="L-BFGS-B",
                      bounds=[(0., float(s)) for s in length[use]],
                      options=dict(maxiter=1000, ftol=1e-13, gtol=1e-9, maxls=50))
    if not result.success:
        raise RuntimeError(result.message)
    a = np.clip(result.x / length[use], 0., 1.)
    a[a < 1e-9] = 0.
    z = a * length[use]
    if reserve < 1 and a.any():
        # A simultaneous statement permits choosing another point on the
        # same confirmation data. Do not add any new coordinates.
        def empirical(v):
            qv = gram @ v
            return float(v @ (qv - 2*score)), 2*(qv - score)
        alt = minimize(empirical, z, jac=True, method="L-BFGS-B",
                       bounds=[(0., float(s) if ai else 0.) for ai,s in zip(a,length[use])],
                       options=dict(maxiter=1000, ftol=1e-13, gtol=1e-9, maxls=50))
        if not alt.success:
            raise RuntimeError(alt.message)
        target = reserve * (-objective(z)[0])
        # Concavity makes the feasible part of this segment an interval.
        lo, hi = 0., 1.
        if -objective(alt.x)[0] >= target:
            lo = 1.
        else:
            for _ in range(48):
                mid = (lo + hi) / 2
                if -objective(z + mid * (alt.x-z))[0] >= target:
                    lo = mid
                else:
                    hi = mid
        z = z + lo * (alt.x-z)
        a = np.clip(z / length[use], 0., 1.)
        z = a * length[use]
    weights[use] = a
    step = raw @ weights
    cost = float(step @ step)
    # Recheck the actual returned vector. Safety never needs solver optimality.
    lower = float(2 * h @ z - cost)
    observed = float(2 * r @ step - cost)
    if not np.isfinite([lower, observed]).all():
        raise FloatingPointError("nonfinite squared error change")
    if lower <= 1e-12 * max(1., cost):
        return Decision(tuple(np.zeros(k).tolist()), 0., 0., scale, p)
    return Decision(tuple(weights.tolist()), lower, observed, scale, p)
