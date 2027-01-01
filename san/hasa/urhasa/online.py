"""Single-budget binary experiment design with no historical readings.

See benchmarks/urhasa/online. Certify with a likelihood envelope at each
prefix. Optimise expected coverage under a separate explicit design law.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from math import comb, factorial

from .discovery import DiscoveryLimit, Limits
from .noisy import NoisyLanguage, Probe


@dataclass(frozen=True)
class NoiseEstimate:
    observations: int
    min_errors: int
    bound: int
    upper_rate: Fraction


@dataclass(frozen=True)
class OnlineDecision:
    action: str
    experiment: Probe | None
    stop: int
    repeat: Fraction | None
    new: Fraction | None
    expected: Fraction
    repeat_cost: Fraction
    new_cost: Fraction
    scores: tuple[tuple[Probe, Fraction], ...]


def _move(buckets, agrees):
    """Bucket d contains the worlds disagreeing with exactly d readings."""
    return tuple((same & agrees) | (wrong & ~agrees)
                 for same, wrong in zip((*buckets, 0), (0, *buckets)))


def _likelihoods(horizon, worlds, risk):
    # Integer units for all transcript probabilities at every depth.
    # Integrate the binary likelihood under uniform p in [0,1/2].
    scale = (1 << horizon)*factorial(horizon+1)
    weights, cutoffs = [], []
    for n in range(horizon+1):
        row, thresholds = [], []
        tail = 1 << (n+1)
        for d in range(n+1):
            tail -= comb(n+1, d)
            denominator = (1 << n)*(n+1)*comb(n, d)
            row.append((scale // denominator)*tail)
            # Peak likelihood over 0 <= p <= 1/2. Accept equality.
            if 2*d >= n:
                num, den = 1, 1 << n
            else:
                num, den = d**d * (n-d)**(n-d), n**n
            thresholds.append(scale*worlds*risk.denominator*num // den)
        weights.append(tuple(row))
        cutoffs.append(tuple(thresholds))
    return scale*worlds, weights, cutoffs


class _Planner:
    def __init__(self, lab, menu, budget, risk):
        self.lab, self.menu, self.risk = lab, menu, risk
        self.replies = tuple(lab._model.answers(q) for q in menu)
        self.masks = tuple(tuple(r.values()) for r in self.replies)
        horizon = budget//min(q.cost for q in menu) if menu else 0
        if horizon > 64:
            raise DiscoveryLimit("online horizon exceeds 64")
        self.scale, self.weights, self.cutoffs = _likelihoods(horizon, lab.world_count, risk)
        self.values = {}
        self.allocations = {}
        self.counts = {}

    def stats(self, state):
        n = len(state)-1
        mass = sum(x.bit_count()*y for x, y in zip(state, self.weights[n]))
        threshold = mass*self.risk.numerator
        live = 0
        for x, cutoff in zip(state, self.cutoffs[n]):
            if cutoff < threshold:
                break
            live |= x
        if not live:
            raise ArithmeticError("likelihood envelope excluded every world")
        return mass, live

    def coverage(self, live):
        if live not in self.counts:
            self.counts[live] = self.lab._model.coverage(live)
        return self.counts[live]

    def first(self, state, money, i, mass):
        price = self.menu[i].cost
        a, b = self.masks[i]
        l = self.solve(_move(state, a), money-price)
        r = self.solve(_move(state, b), money-price)
        return l[0]+r[0], mass*price+l[1]+r[1]

    def solve(self, state, money):
        # The objective and tie-break do not depend on which probes were seen.
        # The labels and resource split below do depend on the actual history.
        key = state, money
        if key in self.values:
            return self.values[key]
        mass, live = self.stats(state)
        covered = self.coverage(live)
        best, cost, choice = mass*covered, 0, None
        if covered < self.lab.task_count and money and self.risk:
            for i, q in enumerate(self.menu):
                if q.cost <= money:
                    score, spent = self.first(state, money, i, mass)
                    if (score, -spent) > (best, -cost):
                        best, cost, choice = score, spent, i
        if len(self.values) >= self.lab._model.limits.nodes:
            raise DiscoveryLimit("online planner state limit")
        self.values[key] = best, cost, choice
        return self.values[key]

    def repeat_spend(self, state, money, seen):
        key = state, money, seen
        if key in self.allocations:
            return self.allocations[key]
        _, _, i = self.solve(state, money)
        total = 0
        if i is not None:
            price = self.menu[i].cost
            if i in seen:
                total = self.stats(state)[0]*price
            for mask in self.masks[i]:
                total += self.repeat_spend(_move(state, mask), money-price, seen | {i})
        self.allocations[key] = total
        return total


@dataclass(frozen=True)
class OnlineLanguage:
    """The first reading and every repeat draw on the same budget."""
    _planner: _Planner
    _state: tuple[int, ...]
    _seen: frozenset[int]
    budget: int

    @classmethod
    def fit(cls, *, left, right, budget, error=0, risk="1/20", probes=None,
            arities=(1,), require_bridge=False, limits=Limits()):
        risk = Fraction(str(risk))
        if not 0 <= risk < 1 or type(budget) is not int or budget < 0:
            raise ValueError("need risk in [0,1) and nonnegative integer budget")
        if len(left.values) != 2 or len(right.values) != 2:
            raise ValueError("online inference requires two-valued carriers")
        lab = NoisyLanguage.fit([], [], left=left, right=right, error=error,
                                arities=arities, require_bridge=require_bridge, limits=limits)
        menu = lab.probes if probes is None else tuple(probes)
        if len({replace(q, cost=1) for q in menu}) != len(menu):
            raise ValueError("supply one price per physical probe")
        return cls(_Planner(lab, menu, budget, risk), lab._state, frozenset(), budget)

    @property
    def probes(self):
        return self._planner.menu

    @property
    def task_count(self):
        return self._planner.lab.task_count

    @property
    def coverage(self):
        return self._planner.coverage(self._planner.stats(self._state)[1])

    @property
    def world_count(self):
        return self._planner.stats(self._state)[1].bit_count()

    @property
    def noise(self):
        """Simultaneous upper bounds for past mistakes and the common flip rate."""
        plan = self._planner
        mass, live = plan.stats(self._state)
        n = len(self._state)-1
        ds = [i for i, mask in enumerate(self._state) if mask & live]
        d = ds[0]
        # At any p <= 1/2 the least-disagreeing world has maximal likelihood.
        # Round the upper endpoint OUT on a grid of 2^-20.
        unit = 1 << 20
        a, b = (unit*d//n if n else 0), unit//2
        cutoff = mass*plan.risk.numerator*unit**n
        while a < b:
            mid = (a+b)//2
            if plan.scale*plan.risk.denominator*mid**d*(unit-mid)**(n-d) >= cutoff:
                a = mid+1
            else:
                b = mid
        return NoiseEstimate(n, d, ds[-1], Fraction(b, unit))

    def _view(self):
        return replace(self._planner.lab, _state=(self._planner.stats(self._state)[1],))

    def core(self, arity=1, *, side="left"):
        return self._view().core(arity, side=side)

    def translate(self, term, *, side="left", arity=None):
        return self._view().translate(term, side=side, arity=arity)

    def observe(self, probe, answer):
        if probe not in self.probes or probe.cost > self.budget:
            raise ValueError("probe unavailable or over budget")
        i = self.probes.index(probe)
        replies = self._planner.replies[i]
        if answer not in replies:
            raise ValueError("answer outside declared carrier")
        return replace(self, _state=_move(self._state, replies[answer]),
                       _seen=self._seen | {i}, budget=self.budget-probe.cost)

    def decide(self):
        plan, s, b = self._planner, self._state, self.budget
        mass, live = plan.stats(s)
        score, cost, choice = plan.solve(s, b)
        repeated = plan.repeat_spend(s, b, self._seen)
        scores = {i: Fraction(plan.first(s, b, i, mass)[0], mass)
                  for i, q in enumerate(self.probes) if q.cost <= b}

        def best(rep):
            return max((v for i, v in scores.items() if (i in self._seen) == rep), default=None)

        action = "stop" if choice is None else ("repeat" if choice in self._seen else "new")
        return OnlineDecision(action, None if choice is None else self.probes[choice],
                              plan.coverage(live), best(True), best(False), Fraction(score, mass),
                              Fraction(repeated, mass), Fraction(cost-repeated, mass),
                              tuple((self.probes[i], v) for i, v in scores.items()))
