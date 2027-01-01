"""Small paired-view vocabulary induction. No labels or supplied class count."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .discovery import Inconsistent, Limits
from .writer import UrHASA


def _silhouette(distances, groups):
    membership = groups[:, None] == np.unique(groups)
    sizes = membership.sum(0)
    sums = distances @ membership
    within = (sums * membership).sum(1) / (membership @ sizes - 1)
    between = np.where(membership, np.inf, sums / sizes).min(1)
    return float(np.mean((between - within) / np.maximum(1e-15, np.maximum(within, between))))


def _membership(groups, prefix):
    return {i: {prefix + str(k): (int(k == j),) for k in np.unique(groups)}
            for i, j in enumerate(groups)}


@dataclass(frozen=True)
class SharedPrimitives:
    """Matched centers in left-group order. A single center means no supported split."""
    groups: tuple[int, ...]
    left: np.ndarray
    right: np.ndarray
    curve: tuple[dict, ...]

    def assign(self, x, y):
        """Abstain if the views disagree or either nearest center is tied."""
        choices = []
        for z, centers in ((x, self.left), (y, self.right)):
            z = np.asarray(z, dtype=float)
            if z.shape != centers.shape[1:] or not np.isfinite(z).all():
                raise ValueError("wrong shape or nonfinite observation")
            d = np.linalg.norm(centers - z, axis=1)
            if np.count_nonzero(d == d.min()) != 1:
                return None
            choices.append(int(d.argmin()))
        return choices[0] if choices[0] == choices[1] else None

    @classmethod
    def fit(cls, x, y, *, minimum=2, floor=0.25, limits=Limits()):
        """Find a repeated split agreed by both Ward trees after a bijection.

        Rows must be aligned observations. The caller supplies both measurements,
        metric, support threshold and score floor. No semantic labels enter.
        """
        from scipy.cluster.hierarchy import cut_tree, linkage
        from scipy.spatial.distance import pdist, squareform
        views = (np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        if any(v.ndim != 2 or not v.size or not np.isfinite(v).all() for v in views):
            raise ValueError("need finite, nonempty matrices")
        n = len(views[0])
        if n != len(views[1]) or type(minimum) is not int or minimum < 2 or not 0 <= floor <= 1:
            raise ValueError("invalid pairing, support or score floor")
        if n*n > limits.cells:
            from .discovery import DiscoveryLimit
            raise DiscoveryLimit("pairwise distance budget exceeded")
        best = floor
        labels = np.zeros(n, dtype=int)
        curve = []
        if n >= 2 * minimum:
            distances = [pdist(v) for v in views]
            trees = [linkage(d, method="ward") for d in distances]
            for k in range(2, n // minimum + 1):
                a, b = [cut_tree(t, n_clusters=k).ravel() for t in trees]
                step = {"count": k}
                curve.append(step)
                if min(np.bincount(g).min() for g in (a, b)) < minimum:
                    step["reject"] = "support"
                    continue
                try:
                    bridge = UrHASA.interventions(_membership(a, "x"), _membership(b, "y"),
                                                  tolerances=(None,), max_errors=0, limits=limits)
                except Inconsistent:
                    step["reject"] = "unmatched"
                    continue
                scores = [_silhouette(squareform(d), g) for d, g in zip(distances, (a, b))]
                step.update(silhouette=scores, translation=bridge.translate(bridge.left))
                if min(scores) > best:
                    best, labels = min(scores), a
        means = [np.stack([v[labels == j].mean(0) for j in np.unique(labels)]) for v in views]
        return cls(tuple(map(int, labels)), *means, tuple(curve))
