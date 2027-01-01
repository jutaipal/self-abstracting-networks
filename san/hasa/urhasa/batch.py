"""Optional exact search for small urHASA batches beyond two probes."""
from itertools import combinations
from math import isfinite

import numpy as np

from .experiment import ExperimentalUrHASA, Plan


class BatchUrHASA(ExperimentalUrHASA):
    @classmethod
    def design_many(cls, labels, probes, *, radius, max_readings, limit=100000):
        """Minimize count then maximize worst cross-label gap.

        Uses the original search up to two readings. Beyond that, enumerate
        small subsets and fail explicitly if the subset budget is exhausted.
        A gap of exactly twice the error radius permits a common answer.
        """
        if not isinstance(max_readings, int) or max_readings < 1:
            raise ValueError("positive integer number of readings required")
        if not isinstance(limit, int) or limit < 1 or not isfinite(radius) or radius < 0:
            raise ValueError("invalid limit or radius")
        plan = cls.design(labels, probes, radius=radius, max_readings=min(2, max_readings))
        if plan.indices or not plan.pairs or min(max_readings, len(probes)) <= 2:
            return plan
        i, j = np.asarray([(a,b) for a,b in combinations(range(len(labels)), 2)
                           if labels[a] != labels[b]]).T
        gap = np.stack([np.maximum(p.low[i]-p.high[j], p.low[j]-p.high[i])
                        for p in probes])
        if np.min(gap.max(axis=0)) <= 2*radius:
            return plan
        work = 0
        for size in range(3, min(max_readings, len(probes))+1):
            best, best_gap = (), 2*radius
            for subset in combinations(range(len(probes)), size):
                work += 1
                if work > limit:
                    raise RuntimeError("batch subset budget exceeded")
                score = float(gap[list(subset)].max(axis=0).min())
                if score > best_gap:
                    best, best_gap = subset, score
            if best:
                return Plan(best, best_gap, len(probes), plan.pairs)
        return plan
