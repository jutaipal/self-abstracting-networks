"""Opt-in calendar planning for independent, immediately launchable batches.

A call chooses the next simultaneous launches. At the next completion, update
the direction head, remove completed jobs, and replan with remaining resources.
There is no lab execution, validation access, or mutation of the head.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations
import math
from typing import Mapping

import numpy as np

from .experimental_direction import ExperimentalDirectionHead, ModelDiagnosticsForExperiment


def _nonnegative(name: str, x: float) -> None:
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class RivalQuestion:
    """A consequential disagreement and alternative sources that can test it.

    Values are forecasts from frozen rivals on a specified query. Weight is
    expected utility of obtaining one discriminating observation in the
    head's objective units. Coverage is a forecast, never proof of resolution.
    """
    name: str
    low: float
    high: float
    tolerance: float
    sources: tuple[str, ...]
    weight: float

    def __post_init__(self):
        _nonnegative("tolerance", self.tolerance)
        _nonnegative("weight", self.weight)
        if not self.name or not self.sources or not math.isfinite(self.high - self.low) or self.high < self.low:
            raise ValueError("provide a named question, sources and finite ordered predictions")

    @property
    def disputed(self) -> bool:
        return self.high - self.low > 2 * self.tolerance


@dataclass(frozen=True)
class Launch:
    name: str
    units: int
    cost_usd: float
    days: float


@dataclass(frozen=True)
class CalendarPlan:
    launches: tuple[Launch, ...]
    cost_usd: float
    objective_mode: str
    incremental_gain_days: float
    terminal_gain: float
    horizon_days: float
    terminal_days: float
    pending: tuple[Launch, ...]
    uncovered: tuple[str, ...]
    feasible_subsets: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentCalendar:
    """Finite lookahead for the next batch, in days relative to now.

    Each source is one indivisible batch (default one unit) on one slot.
    'pending_days' holds remaining times of already paid batches still in
    head.data_types. Do not also include them in head.current_data_sources.
    The optional terminal weight is expressed in equivalent days.
    """
    horizon_days: float
    slots: int
    terminal_days: float = 0.0
    units: Mapping[str, int] = field(default_factory=dict)
    pending_days: Mapping[str, float] = field(default_factory=dict)
    questions: tuple[RivalQuestion, ...] = ()

    def plan(self, head: ExperimentalDirectionHead, diag: ModelDiagnosticsForExperiment,
             budget_usd: float) -> CalendarPlan:
        """Maximize integrated forecast gain over waiting for pending jobs alone."""
        _nonnegative("remaining budget", budget_usd)
        _nonnegative("horizon_days", self.horizon_days)
        _nonnegative("terminal_days", self.terminal_days)
        if not self.horizon_days or type(self.slots) is not int or self.slots < 1:
            raise ValueError("positive horizon_days and positive integer slots required")
        free = self.slots - len(self.pending_days)
        if free < 0:
            raise ValueError("pending jobs exceed slots")
        specs = {s.name: s for s in head.data_types}
        if len(specs) != len(head.data_types) or not all(specs):
            raise ValueError("unique nonempty source names required")
        if len({q.name for q in self.questions}) != len(self.questions):
            raise ValueError("duplicate question name")
        unknown = (set(self.units) | set(self.pending_days) |
                   {n for q in self.questions for n in q.sources}) - specs.keys()
        if unknown:
            raise ValueError(f"unknown source names: {sorted(unknown)}")

        target, mode = head._resolve_objective(None, None)
        sigma, weights = head._init_covariance(diag)
        waiting, choices, inputs = [], [], {}
        for name, spec in sorted(specs.items()):
            active = name in self.pending_days
            if spec.effective_cap() == 0 and not active and name not in self.units:
                continue
            count = self.units.get(name, 1)
            if type(count) is not int or not 1 <= count <= spec.effective_cap():
                raise ValueError(f"invalid batch size for {name}")
            days = self.pending_days.get(name, spec.cycle_days)
            for key, value in (("days", days), ("unit cost", spec.unit_cost_usd),
                               ("setup", spec.setup_cost_usd), ("snr", spec.snr_per_unit)):
                _nonnegative(f"{name} {key}", value)
            cost = 0.0 if active else spec.cost_for_units(count)
            _nonnegative("batch price", cost)
            inputs[name] = (head._weighted_v(spec, weights), head._effective_unit_precision(spec))
            job = Launch(name, count, cost, days)
            if active:
                waiting.append(job)
            elif days <= self.horizon_days and cost <= budget_usd:
                choices.append(job)

        cap = min(free, len(choices))
        size = 0
        for k in range(cap + 1):
            size += math.comb(len(choices), k)
            if size > head.exact_search_node_limit:
                raise ValueError("calendar menu exceeds exact_search_node_limit; shortlist sources or slots")

        def forecast(jobs):
            # Recompute every joint prefix including in-flight work. An early
            # observation can reduce the later value of an overlapping one.
            cur, area, total = sigma, 0.0, 0.0
            open_q = {q.name: q for q in self.questions if q.disputed}
            for job in sorted((*waiting, *jobs), key=lambda j: (j.days, j.name)):
                if job.days > self.horizon_days:
                    break
                vector, precision = inputs[job.name]
                gain, cur = head._objective_step_gain(cur, vector, job.units, precision, target, mode)
                for key, question in list(open_q.items()):
                    if job.name in question.sources:
                        gain += question.weight
                        del open_q[key]
                _nonnegative("forecast gain", gain)
                total += gain
                area += gain * (self.horizon_days - job.days)
            return area, total, tuple(open_q)

        area0, end0, uncovered = forecast(())
        best_key = (0.0, 0.0, 0)
        best = ((), 0.0, 0.0, 0.0, uncovered)
        feasible = 1
        for k in range(1, cap + 1):
            for jobs in combinations(choices, k):
                cost = math.fsum(j.cost_usd for j in jobs)
                if cost > budget_usd:
                    continue
                feasible += 1
                area, end, remaining = forecast(jobs)
                score = area - area0 + self.terminal_days * (end - end0)
                if not math.isfinite(score):
                    raise ValueError("nonfinite calendar objective")
                key = (score, -cost, -k)
                if key > best_key:
                    best_key = key
                    best = (jobs, cost, area - area0, end - end0, remaining)
        launches, cost, area, end, uncovered = best
        return CalendarPlan(launches, cost, mode, area, end, self.horizon_days,
                            self.terminal_days, tuple(waiting), uncovered, feasible)
