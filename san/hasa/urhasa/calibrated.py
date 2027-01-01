"""One fixed-horizon calibration and repeated adaptive acquisition.

The historical pairs are held out. See benchmarks/urhasa/calibration for
the sampling assumption, marginal guarantee and common-mode counterexample.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil

from .discovery import Limits
from .noisy import NoisyLanguage, Policy, Probe


@dataclass(frozen=True)
class Calibration:
    horizon: int
    risk: Fraction
    disagreements: tuple[int, ...]
    unused_pairs: int
    rank: int
    bound: int

    @property
    def pairs_used(self):
        return self.horizon * len(self.disagreements)

    @property
    def vacuous(self):
        return self.bound == self.horizon


def calibrate(pairs, horizon: int, *, risk="1/20") -> Calibration:
    """Predict an upper error count from disjoint, ordered pairs of readings.

    Each pair must measure the same stable quantity twice independently.
    The predicted error block must be dominated by an exchangeable block
    of disagreements. Do not pick the pairs or horizon by their outcomes.
    """
    risk = Fraction(str(risk))
    if type(horizon) is not int or horizon < 0 or not 0 <= risk < 1:
        raise ValueError("need nonnegative integer horizon and risk in [0,1)")
    scores, used, errors = [], 0, 0
    for a, b in pairs:
        used += 1
        errors += int(a != b)
        if used == horizon:
            scores.append(errors)
            used, errors = 0, 0
    k = ceil((len(scores)+1)*(1-risk))
    bound = sorted(scores)[k-1] if k <= len(scores) else horizon
    return Calibration(horizon, risk, tuple(scores), used, k, bound)


def _key(q):
    # A new price on the same physical experiment does not make it new.
    return replace(q, cost=1)


@dataclass(frozen=True)
class Decision:
    action: str
    policy: Policy
    stop: int
    repeat: int | None
    new: int | None
    scores: tuple[tuple[Probe, int], ...]


@dataclass(frozen=True)
class CalibratedLanguage:
    """Evidence and budget persist across probes. Calibration never restarts."""
    lab: NoisyLanguage
    calibration: Calibration
    budget: int
    probes: tuple[Probe, ...]
    seen: frozenset[Probe]

    @classmethod
    def fit(cls, left_rows, right_rows, *, left, right, budget, pairs=(), risk="1/20",
            error=0, probes=None, anchors=(), arities=(1,), require_bridge=False,
            limits=Limits()):
        if type(budget) is not int or budget < 0:
            raise ValueError("budget must be a nonnegative integer")
        menu = None if probes is None else tuple(dict.fromkeys(probes))
        future = budget if menu is None else (budget // min(q.cost for q in menu) if menu else 0)
        a, b = ([(name, tuple(x), y) for name, x, y in rows] for rows in (left_rows, right_rows))
        anchors = tuple(anchors)
        n = len(a) + len(b) + len(anchors)
        calibration = calibrate(pairs, n+future, risk=risk)
        lab = NoisyLanguage.fit(a, b, left=left, right=right, noise=calibration.bound,
                                anchors=anchors, error=error, arities=arities,
                                require_bridge=require_bridge, limits=limits)
        if menu is None:
            menu = lab.probes
        if any(_key(q) not in lab.probes for q in menu):
            raise ValueError("experiment outside schema")
        seen = {Probe(side, name, args) for side, rows in (("left", a), ("right", b))
                for name, args, y in rows}
        seen.update(Probe.pair(x) for x, _ in anchors)
        return cls(lab, calibration, budget, menu, frozenset(seen))

    @property
    def spent_range(self):
        """Minimum and maximum past errors across surviving worlds."""
        used = [self.calibration.bound-i for i, worlds in enumerate(self.lab._state) if worlds]
        return min(used), max(used)

    def decide(self) -> Decision:
        """Compare the two kinds of first move with unrestricted continuation."""
        policy, scores = self.lab._solve(self.budget, self.probes, explain=True)

        def best(repeat):
            return max((s for q, s in scores if (_key(q) in self.seen) == repeat), default=None)

        q = policy.experiment
        action = "stop" if q is None else ("repeat" if _key(q) in self.seen else "new")
        return Decision(action, policy, self.lab.coverage, best(True), best(False), scores)

    def observe(self, probe, answer):
        if probe not in self.probes or probe.cost > self.budget:
            raise ValueError("probe unavailable or over remaining budget")
        return replace(self, lab=self.lab.observe(probe, answer), budget=self.budget-probe.cost,
                       seen=self.seen | {_key(probe)})
