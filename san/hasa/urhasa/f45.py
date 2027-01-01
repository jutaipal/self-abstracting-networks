"""Anonymous temporal contrast discovery. No class, onset or alignment labels.

Relative phase must be meaningful across records. Null rotations assume within-
group common circular phase exchangeability. Boundaries can violate this null.
A local contrast is a proposal, not proof of semantics or a required invariant.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LocalContrast:
    shape: tuple[int, int]
    bins: int
    index: int
    threshold: float
    p: float
    supported: bool
    scores: tuple
    null_max: tuple

    @classmethod
    def from_dict(cls, record):
        """Restore immutable fields after a JSON round trip."""
        values = dict(record)
        values['shape'] = tuple(values['shape'])
        values['scores'] = tuple(tuple(s) for s in values['scores'])
        values['null_max'] = tuple(values['null_max'])
        return cls(**values)

    def measure(self, trace):
        x = np.asarray(trace, dtype=float)
        if x.shape != self.shape or not np.isfinite(x).all():
            raise ValueError("wrong trace shape or nonfinite value")
        w = len(x)//self.bins
        patch = x[self.index*w:(self.index+1)*w]
        return float(_distance(np.median(patch, axis=0), np.median(x, axis=0)))

    def deficit(self, trace):
        """Low local change relative to this reference family. None = abstain."""
        return self.measure(trace) < self.threshold if self.supported else None


def _distance(x, y):
    return np.sqrt(np.mean((x-y)**2, axis=-1))


def discover(traces, groups, *, scales=(2, 4, 8), seed, draws=999, alpha=.05):
    """Scan all bin locations. Use per-source medians and a max-over-search null."""
    x = np.asarray(traces, dtype=float)
    if x.ndim != 3 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected finite samples x frames x features")
    n, t, _ = x.shape
    scales = tuple(scales)
    if (not scales or any(type(k) is not int or k < 2 or t % k for k in scales)
            or list(scales) != sorted(set(scales))):
        raise ValueError("need increasing integer divisors of trace length")
    if type(draws) is not int or draws < 1 or not 0 < alpha < 1 or seed is None:
        raise ValueError("invalid randomisation")
    g = np.asarray(groups)
    if g.shape != (n,) or g.dtype.kind not in "iUu":
        raise ValueError("one string or integer source id per trace")
    keys, inverse = np.unique(g, return_inverse=True)
    if len(keys) < 2:
        raise ValueError("need independent source groups")
    overall = np.median(x, axis=1)
    # Cache each possible starting phase, avoiding draws x frames x features.
    labels, rotated = [], []
    for k in scales:
        w = t//k
        extended = np.concatenate([x, x[:, :w-1]], axis=1)
        windows = np.lib.stride_tricks.sliding_window_view(extended, w, axis=1)
        dist = _distance(np.median(windows, axis=-1), overall[:, None])
        for i in range(k):
            labels.append((k, i))
            rotated.append(np.roll(dist, -i*w, axis=1))
    cube = np.stack(rotated, axis=-1)
    by_source = np.stack([np.median(cube[inverse == i], axis=0) for i in range(len(keys))])
    observed = np.median(by_source[:, 0], axis=0)
    if not np.isfinite(by_source).all():
        raise ValueError("invalid contrast score")
    offsets = np.random.default_rng(seed).integers(t, size=(draws, len(keys)))
    maxima = np.median(by_source[np.arange(len(keys)), offsets], axis=1).max(axis=1)
    win = int(observed.argmax())
    k, i = labels[win]
    p = (1 + int(np.sum(maxima >= observed[win])))/(draws+1)
    others = [v for (a, b), v in zip(labels, observed) if a == k and b != i]
    threshold = float((observed[win] + np.median(others))/2)
    return LocalContrast((t, x.shape[2]), k, i, threshold, p, p <= alpha,
                         tuple((a,b,float(v)) for (a,b),v in zip(labels,observed)),
                         tuple(map(float, maxima)))
