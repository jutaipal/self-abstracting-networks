"""Opt-in release decisions downstream of H-ASA. No checkpoint or vault access."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import numpy as np

from san.guards.shift import UniversalVilleSwitch
from .types import CandidateEvaluation


def _unit(x):
    if not 0 <= x <= 1:
        raise ValueError("expected a finite number in [0, 1]")
    return float(x)


def _losses(values, n):
    a = np.asarray(values, dtype=float)
    if a.shape != (n,) or not np.all((0 <= a) & (a <= 1)):
        raise ValueError("one finite pre-normalized [0,1] loss per distinct group required")
    return a


@dataclass(frozen=True)
class ReleaseDecision:
    previous: str
    candidate: str
    live: str
    reason: str
    comparison: int
    groups_seen: int
    paired_bound: float
    evidence_bits: float
    required_bits: Optional[float]
    policy: str
    incumbent_loss: float
    candidate_loss: float
    incumbent_tail: float
    candidate_tail: float
    needs_review: bool


class StableRelease:
    """Track an immutable released model ID separately from the search champion.

    One open comparison at a time. Freeze checkpoints and call begin BEFORE
    observing audit outcomes. Never recycle groups or change the loss scale.
    Retain this object for the entire campaign including changes of regime.
    Callers own the data split, checkpoint store and verification of identity.
    'anytime' requires evidence. 'point' uses the current paired batch only
    for a reversible, provisional recommendation with no error guarantee.
    """
    _bets = (0.05, 0.25, 0.50, 0.90)

    def __init__(self, initial_id: str, *, target: float, catastrophic: float,
                 alpha: float = 0.05, policy: str = "anytime"):
        if policy not in ("anytime", "point"):
            raise ValueError("choose 'anytime' or 'point' for the campaign")
        self._policy = policy
        if not isinstance(initial_id, str) or not initial_id or not 0 < alpha < 1:
            raise ValueError("initial_id and alpha in (0,1) required")
        self._live = initial_id
        self.target = _unit(target)
        self.catastrophic = _unit(catastrophic)
        self._alpha = float(alpha)
        self._index = 0
        self._bound = 1.
        self._used = set()
        self._bet = UniversalVilleSwitch(len(self._bets))
        self._candidate = None
        self._count = 0
        self._history = []

    @property
    def live(self) -> str:
        return self._live

    @property
    def history(self) -> tuple[ReleaseDecision, ...]:
        return tuple(self._history)

    def close(self) -> None:
        """Abandon a comparison, e.g. after drift. No refund of error or data."""
        self._candidate = None
        self._count = 0
        self._bet.reset()

    def begin(self, verdict: CandidateEvaluation, *, against: str, paired_bound: float = 1.) -> None:
        """Predeclare a pair. The anytime policy allocates alpha/(j*(j+1)).

        An optional smaller bound on |old_loss - new_loss| must hold on the
        entire audit population. Never estimate it from observed audit data.
        """
        if not 0 < paired_bound <= 1:
            raise ValueError("paired_bound must be in (0,1]")
        if not isinstance(verdict, CandidateEvaluation) or not verdict.accepted:
            raise ValueError("an accepted Tier 0 candidate is required")
        name = verdict.proposal_name
        if not isinstance(name, str) or not name or name == self.live or against != self.live:
            raise ValueError("use distinct frozen IDs and the current released baseline")
        if self._candidate is not None:
            raise ValueError("close the previous comparison first")
        self._bound = float(paired_bound)
        self._index += 1
        self._candidate = name

    def _consume(self, ids):
        if (not ids or any(not isinstance(k, str) or not k for k in ids)
                or len(set(ids)) != len(ids) or not self._used.isdisjoint(ids)):
            raise ValueError("fresh, nonempty group IDs required across the campaign")
        self._used.update(ids)

    def monitor(self, *, against: str, group_ids: Sequence[str], incumbent_loss) -> bool:
        """Advisory target alarm on fresh groups. A trigger earns investigation."""
        if against != self.live:
            raise ValueError("stale baseline")
        ids = tuple(group_ids)
        old = _losses(incumbent_loss, len(ids))
        self._consume(ids)
        return bool(old.mean() > self.target)

    def review(self, *, candidate: str, against: str, group_ids: Sequence[str],
               incumbent_loss, candidate_loss) -> ReleaseDecision:
        """Add a fresh paired batch for the open frozen comparison.

        The evidence process aggregates across batches. Current batch mean
        and catastrophic frequency are additional empirical vetoes only.
        """
        if self._candidate is None or candidate != self._candidate or against != self.live:
            raise ValueError("no matching open comparison")
        ids = tuple(group_ids)
        old = _losses(incumbent_loss, len(ids))
        new = _losses(candidate_loss, len(ids))
        self._consume(ids)
        delta = old - new
        if np.any(np.abs(delta) > self._bound):
            self.close()
            raise ValueError("paired bound violated, comparison closed. Recheck prior guarantees")
        self._count += len(ids)
        increments = np.log2(1 + np.outer(self._bets, delta / self._bound)).sum(axis=1)
        bits = self._bet.update_log2_lr(increments)
        required = None
        if self._policy == "anytime":
            required = math.log2(self._index * (self._index + 1)) - math.log2(self._alpha)
        a, b = float(old.mean()), float(new.mean())
        p, q = float(np.mean(old >= self.catastrophic)), float(np.mean(new >= self.catastrophic))
        prior = self.live
        if b >= a:
            reason = "no_current_gain"
        elif q > p:
            reason = "tail_regression"
        elif required is not None and bits < required:
            reason = "gather_more"
        else:
            reason = "promote"
            self._live = candidate
        result = ReleaseDecision(prior, candidate, self.live, reason, self._index, self._count,
                                 self._bound, bits, required, self._policy, a, b, p, q,
                                 (b if self.live == candidate else a) > self.target)
        self._history.append(result)
        if reason == "promote":
            self.close()
        return result


@dataclass(frozen=True)
class RiskTrajectory:
    loss_days: float
    days_above_target: float
    first_entry_day: Optional[float]
    sustained_entry_day: Optional[float]
    relapses: int
    terminal_loss: float
    total_variation: float


def score_trajectory(points: Sequence[tuple[float, float]], *, horizon_days: float,
                     target: float) -> RiskTrajectory:
    """Score a piecewise constant risk curve on [0, horizon_days).

    Points are release or environmental change times and their resulting risk.
    Sustained entry means through the end of this observed horizon only.
    """
    a = np.asarray(points, dtype=float)
    if (not math.isfinite(horizon_days) or horizon_days <= 0 or not math.isfinite(target)
            or target < 0 or a.ndim != 2 or a.shape[1] != 2 or not len(a)
            or not np.isfinite(a).all() or a[0, 0] != 0 or (a[:, 1] < 0).any()):
        raise ValueError("finite nonnegative risks from day zero and a positive horizon required")
    days, risk = a.T
    dt = np.diff(days, append=horizon_days)
    if np.any(dt <= 0):
        raise ValueError("times must strictly increase and precede the horizon")
    good = risk <= target
    entries = days[good & ~np.r_[False, good[:-1]]]
    return RiskTrajectory(float(dt @ risk), float(dt[~good].sum()),
                          float(entries[0]) if len(entries) else None,
                          float(entries[-1]) if good[-1] else None,
                          int(np.sum(good[:-1] & ~good[1:])), float(risk[-1]),
                          float(np.abs(np.diff(risk)).sum()))
