"""Ordered-array challenges. A failed exploratory probe calls for investigation.

This generator does not know which changes matter. Only use its probes as
mandatory vetoes if their change expectations are independently warranted.
"""
import numpy as np
from san.advisers.f45 import Contrast, F45Report, audit_contrasts


def sequence_probes(x, scales=(2, 4, 8)):
    """Whole, each part, and equal-length swaps preserving the exact multiset."""
    x = np.asarray(x)
    scales = tuple(scales)
    if (not x.ndim or not scales or any(type(k) is not int or not 2 <= k <= len(x)
                                       for k in scales) or len(set(scales)) != len(scales)):
        raise ValueError("invalid partition scales")
    mid = np.median(x, axis=0)
    yield Contrast("control/copy", x, x.copy(), False)
    yield Contrast("whole/flat", x, np.broadcast_to(mid, x.shape))
    yield Contrast("order/reverse", x, x[::-1])
    for k in scales:
        for i in range(k):
            lo, hi = i*len(x)//k, (i+1)*len(x)//k
            edited = x.astype(float, copy=True)
            edited[lo:hi] = mid
            yield Contrast(f"part/{k}/{i}", x, edited)
            if i:
                width = min(hi-lo, lo - (i-1)*len(x)//k)
                swapped = x.copy()
                swapped[lo-width:lo], swapped[lo:lo+width] = x[lo:lo+width], x[lo-width:lo]
                yield Contrast(f"relation/{k}/{i}", x, swapped)


def f45_check(evaluate):
    """Adapter for backtrack_perceptual(..., invariants={'F45': f45_check(fn)}).

    fn receives the live payload only. Missing evidence must not authorise
    a reduction. Other exceptions propagate.
    """
    def check(payload):
        result = evaluate(payload)
        if result is None:
            return None
        if not isinstance(result, F45Report):
            raise TypeError("expected an F45Report or None")
        if result.failed:
            return False
        return True if result.passed else None
    return check
