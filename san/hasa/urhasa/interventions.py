"""Empirical correspondence of intervention names on aligned observation groups."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from math import factorial, isfinite
from numbers import Real

from .discovery import DiscoveryLimit, Inconsistent, Limits
from .writer import Untranslated


def _vector(values, tolerances):
    v = tuple(values)
    if len(v) != len(tolerances):
        raise ValueError("effect width mismatch")
    for x, tol in zip(v, tolerances):
        if x is None:
            continue
        if isinstance(x, Real) and not isfinite(x):
            raise ValueError("nonfinite measurement")
        if tol is not None and (not isinstance(x, Real) or isinstance(x, bool)):
            raise ValueError("numeric measurement required")
    return v


def _matches(x, y, tol):
    if x is None or y is None:
        return False
    return bool(x == y if tol is None else abs(x - y) <= tol)


@dataclass(frozen=True)
class InterventionCheck:
    proposed: tuple[str, ...]
    observed: tuple
    passed: tuple[bool, ...]

    @property
    def released(self):
        """Only release translations that preserve every measured coordinate."""
        return self.proposed if all(self.passed) else None


@dataclass(frozen=True)
class InterventionMap:
    """Small bijective action dictionaries. No compositional law is assumed."""
    left: tuple[str, ...]
    maps: tuple[tuple[str, ...], ...]
    calibration: frozenset
    tolerances: tuple
    errors: int
    observations: int

    @classmethod
    def fit(cls, left, right, *, tolerances, max_errors, slack=0, limits=Limits()):
        """Each side maps group -> action -> effect vector.

        A tolerance of None means exact equality. A missing value (None in
        an effect) masks that coordinate across the group for fair comparison.
        Keep all bijections within slack of the best total mismatch count and
        within the absolute error budget. These are empirical hypotheses.
        """
        tol = tuple(tolerances)
        if not tol or any(t is not None and (not isinstance(t, Real) or
                           isinstance(t, bool) or not isfinite(t) or t < 0) for t in tol):
            raise ValueError("supply nonnegative tolerances or None")
        if any(type(n) is not int or n < 0 for n in (slack, max_errors)):
            raise ValueError("invalid integer error allowance")
        if not left or left.keys() != right.keys():
            raise ValueError("calibration groups must be nonempty and paired")
        first = next(iter(left))
        a, b = tuple(left[first]), tuple(right[first])
        n = len(a)
        if not n or n != len(b) or not all(isinstance(k, str) and k for k in a + b):
            raise ValueError("need two equal nonempty action vocabularies")
        if factorial(n) > limits.permutations or n*n*len(left)*len(tol) > limits.cells:
            raise DiscoveryLimit("intervention search limit")
        cost = [[0]*n for _ in a]
        observations = 0
        for group in left:
            if left[group].keys() != set(a) or right[group].keys() != set(b):
                raise ValueError("action vocabulary changed across groups")
            x = [_vector(left[group][k], tol) for k in a]
            y = [_vector(right[group][k], tol) for k in b]
            for d, t in enumerate(tol):
                if any(v[d] is None for v in x + y):
                    continue
                observations += n
                for i in range(n):
                    for j in range(n):
                        cost[i][j] += int(not _matches(x[i][d], y[j][d], t))
        if not observations:
            raise Inconsistent("no comparable observations")
        scores = [(sum(cost[i][j] for i, j in enumerate(p)), p)
                  for p in permutations(range(n))]
        best = min(scores)[0]
        if best > max_errors:
            raise Inconsistent("intervention errors exceed the budget")
        maps = tuple(tuple(b[j] for j in p) for loss, p in scores
                     if loss <= min(best + slack, max_errors))
        return cls(a, maps, frozenset(left), tol, best, observations)

    def translate(self, actions, *, reverse=False):
        """Propose an ordered action sequence only by unanimous correspondence."""
        if isinstance(actions, str):
            raise TypeError("supply a sequence of actions")
        actions = tuple(actions)
        if not actions:
            raise ValueError("empty intervention")
        answer = None
        for row in self.maps:
            table = dict(zip(row, self.left) if reverse else zip(self.left, row))
            try:
                proposal = tuple(table[x] for x in actions)
            except KeyError as exc:
                raise Untranslated("unknown intervention") from exc
            if answer is not None and proposal != answer:
                raise Untranslated("ambiguous intervention")
            answer = proposal
        return answer

    def check(self, actions, *, group, expected, measure, reverse=False):
        """Re-measure the entire proposed edit on a group withheld from fitting.

        measure receives the destination program only. Use a sandboxed evaluator,
        as the effect of the proposal must be observed before release.
        """
        if group in self.calibration:
            raise ValueError("calibration group cannot serve as validation")
        proposed = self.translate(actions, reverse=reverse)
        target = _vector(expected, self.tolerances)
        observed = _vector(measure(proposed), self.tolerances)
        passed = tuple(_matches(x, y, t) for x, y, t in zip(target, observed, self.tolerances))
        return InterventionCheck(proposed, observed, passed)
