"""Bounded-error finite observation models. See theory/Uncertain.lean and NoisePlan.lean."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
from math import factorial, prod
from types import MappingProxyType

import numpy as np

from .discovery import (DiscoveryLimit, Inconsistent, Limits, _Observed,
                        _admissible, _closure, _inverse, _push)
from .terms import Language, Op, Term, assignments, evaluate, ports
from .writer import Untranslated


@dataclass(frozen=True)
class Schema:
    """Declared carrier and symbol arities. Even an entire operation can be unobserved."""
    values: tuple
    operators: dict

    def __post_init__(self):
        values = tuple(self.values)
        if not values or len(set(values)) != len(values) or not self.operators:
            raise ValueError("declare distinct values and a nonempty signature")
        for name, k in self.operators.items():
            if not isinstance(name, str) or not name or name.startswith("@"):
                raise ValueError("invalid symbol")
            if type(k) is not int or not 0 <= k <= 8:
                raise ValueError("invalid symbol arity")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "operators", MappingProxyType(dict(self.operators)))

    def cells(self):
        return [(name, args) for name, k in self.operators.items()
                for args in product(self.values, repeat=k)]


@dataclass(frozen=True)
class Probe:
    """One left/right table measurement or a paired value (left to right)."""
    side: str
    name: str
    args: tuple
    cost: int = 1

    def __post_init__(self):
        if self.side not in ("left", "right", "pair") or type(self.cost) is not int or self.cost < 1:
            raise ValueError("unknown experiment or nonpositive integer price")
        object.__setattr__(self, "args", tuple(self.args))

    @classmethod
    def pair(cls, value, cost=1):
        return cls("pair", "", (value,), cost)


@dataclass(frozen=True)
class Policy:
    guaranteed: int
    worst_cost: int
    experiment: Probe | None
    branches: tuple = ()  # (answer, Policy) for each feasible answer

    def after(self, answer):
        if self.experiment is None:
            raise ValueError("policy has stopped")
        return dict(self.branches)[answer]


@dataclass(frozen=True)
class Certificate:
    source: Term
    target: Term
    worst_error: Fraction


def _mask(flags):
    return int.from_bytes(np.packbits(flags, bitorder="little").tobytes(), "little")


def _advance(state, agrees):
    """Index k holds the worlds with exactly k corruptions still possible."""
    return tuple((mask & agrees) | (extra & ~agrees)
                 for mask, extra in zip(state, (*state[1:], 0)))


def _live(state):
    return sum(state)  # disjoint masks


def _completions(schema, rows, noise, limit):
    cells = schema.cells()
    counts = {cell: [0]*len(schema.values) for cell in cells}
    for name, args, y in rows:
        key = (name, tuple(args))
        if key not in counts or y not in schema.values:
            raise ValueError("observation outside declared schema")
        counts[key][schema.values.index(y)] += 1
    errors = [[sum(ns)-c for c in ns] for ns in counts.values()]
    floor = sum(map(min, errors))
    if floor > noise:
        raise Inconsistent("local contradictions exceed the corruption allowance")
    choices = [[i for i, e in enumerate(row) if floor+e-min(row) <= noise] for row in errors]
    if prod(map(len, choices)) > limit:
        raise DiscoveryLimit("local completion enumeration limit")
    options = []
    for vals in product(*choices):
        spent = sum(row[i] for i, row in zip(vals, errors))
        if spent <= noise:
            options.append((vals, spent))
    return options


def _worlds(left, right, observations, anchors, noise, bridge, limits):
    n = len(left.values)
    if n != len(right.values):
        raise Inconsistent("equal finite carrier sizes required")
    if factorial(n) > limits.permutations:
        raise DiscoveryLimit("too many bijections")
    pair_ids = [(left.values.index(x), right.values.index(y)) for x, y in anchors]
    pairs = []
    for p in permutations(range(n)):
        cost = sum(p[i] != j for i, j in pair_ids)
        if cost <= noise:
            pairs.append((p, cost))
    sides = [_completions(s, rows, noise, limits.permutations)
             for s, rows in zip((left, right), observations)]
    if len(pairs)*len(sides[0])*len(sides[1]) > limits.permutations:
        raise DiscoveryLimit("joint completion and pairing limit")

    @lru_cache(None)
    def observed(side, vals):
        schema = (left, right)[side]
        rows = [(k, args, schema.values[i]) for (k, args), i in zip(schema.cells(), vals)]
        return _Observed(rows, schema.values, limits)

    worlds = []
    masks = [0]*(noise+1)
    for (a, i), (b, j), (p, k) in product(*sides, pairs):
        if i+j+k > noise:
            continue
        if bridge:
            x, y = observed(0, a), observed(1, b)
            if not (_admissible(x, y, p) and _admissible(y, x, _inverse(p))):
                continue
        masks[noise-i-j-k] |= 1 << len(worlds)
        worlds.append((a, b, p))
    if not worlds:
        raise Inconsistent("no world satisfies the observations and prior")
    return tuple(worlds), tuple(masks)


class _Joint:
    """An operation acts in parallel in every distinct local completion."""
    def __init__(self, schema, tables, arities, limits):
        self.schema = schema
        self.positions = {key: i for i, key in enumerate(schema.cells())}
        ids = {}
        self.idx = tuple(ids.setdefault(t, len(ids)) for t in tables)
        self.width = len(ids)
        n = len(schema.values)
        self.projection = lambda x: (x,)*self.width

        def operator(name, k):
            offset = self.positions[name, (schema.values[0],)*k]

            def run(*args):
                outputs = []
                for j, table in enumerate(ids):
                    pos = 0
                    for x in args:
                        pos = n*pos+x[j]
                    outputs.append(table[offset+pos])
                return tuple(outputs)
            return Op(name, k, run)

        self.lang = Language("simultaneous", tuple(operator(*kv) for kv in schema.operators.items()), n)
        per = limits.cells // self.width
        if not per:
            raise DiscoveryLimit("too many local completions")
        self.catalogues = {
            k: _closure(self.lang, k, replace(limits, cells=per), projection=self.projection)
            for k in arities
        }

    def profile(self, term, arity):
        env = {op.name: op for op in self.lang.ops}
        return tuple(evaluate(term, tuple(map(self.projection, row)), env)
                     for row in assignments(len(self.schema.values), arity))


class _Rules:
    """One task per source profile at fit time. Do not change denominators after queries."""
    def __init__(self, src, dst, maps, arity, error, limits):
        self.src = src
        self.arity = arity
        self.rows = len(src.schema.values)**arity
        self.allowed = int(error*self.rows)
        self.sources = src.catalogues[arity].terms
        targets = dst.catalogues[arity].terms
        self.targets = tuple(targets.values())
        if len(self.sources)*len(targets)*len(maps)*self.rows > limits.cells:
            raise DiscoveryLimit("joint comparison cell limit")
        self.options = {}
        # Compare the same two syntax trees in each world, including the
        # dependence of BOTH evaluations on the missing or corrupted cells.
        for s in self.sources:
            moved = np.asarray([_push(tuple(v[i] for v in s), arity, p)
                                for i, p in zip(src.idx, maps)], dtype=np.int32)
            options = []
            for t in targets:
                actual = np.asarray(t, dtype=np.int32)[:, dst.idx].T
                loss = np.count_nonzero(moved != actual, axis=1)
                options.append((_mask(loss <= self.allowed), loss))
            self.options[s] = options

    def certify(self, profile, live):
        # Prefer the smallest worst-case error, then the earliest depth witness.
        best = None
        for term, (mask, loss) in zip(self.targets, self.options[profile]):
            if live & ~mask == 0:
                worst = max(int(v) for i, v in enumerate(loss) if live >> i & 1)
                e = Fraction(worst, self.rows)
                if best is None or e < best.worst_error:
                    best = Certificate(self.sources[profile], term, e)
                if not worst:
                    break
        return best


class _Model:
    def __init__(self, left, right, observations, anchors, noise, error, arities, bridge, limits):
        self.error = Fraction(str(error))
        if not 0 <= self.error <= 1 or type(noise) is not int or noise < 0:
            raise ValueError("use error in [0,1] and a nonnegative integer noise allowance")
        if noise > limits.nodes:
            raise DiscoveryLimit("too many corruption levels")
        arities = tuple(dict.fromkeys(arities))
        if not arities or any(type(k) is not int or not 0 <= k <= 8 for k in arities):
            raise ValueError("request one or more arities in 0..8")
        for s in (left, right):
            if len(s.values) > 10:
                raise DiscoveryLimit("noisy discovery supports at most 10 values per side")
            if sum(len(s.values)**k for k in s.operators.values()) > limits.cells:
                raise DiscoveryLimit("local tables too large")
        self.worlds, self.state = _worlds(left, right, observations, anchors, noise, bridge, limits)
        self.sides = [_Joint(s, [w[i] for w in self.worlds], arities, limits)
                      for i, s in enumerate((left, right))]
        self.rules = {}
        self.menus = []
        for i, label in enumerate(("left", "right")):
            maps = [w[2] if i == 0 else _inverse(w[2]) for w in self.worlds]
            for k in arities:
                rules = _Rules(self.sides[i], self.sides[1-i], maps, k, self.error, limits)
                self.rules[label, k] = rules
                self.menus.extend(tuple(mask for mask, _ in options)
                                  for options in rules.options.values())
        self.limits = limits
        self.probes = tuple(Probe(side, name, args) for side, s in zip(("left", "right"), self.sides)
                            for name, args in s.positions) + tuple(Probe.pair(x) for x in left.values)
        self.responses = {}
        for probe in self.probes:
            if probe.side == "pair":
                index = left.values.index(probe.args[0])
                vals = [p[index] for _, _, p in self.worlds]
                labels = right.values
            else:
                side = int(probe.side == "right")
                index = self.sides[side].positions[probe.name, probe.args]
                vals = [w[side][index] for w in self.worlds]
                labels = self.sides[side].schema.values
            self.responses[probe] = {y: _mask(np.asarray(vals) == i) for i, y in enumerate(labels)}

    def answers(self, probe):
        try:
            return self.responses[replace(probe, cost=1)]
        except KeyError as exc:
            raise ValueError("experiment outside schema") from exc

    def coverage(self, live):
        return sum(any(live & ~mask == 0 for mask in menu) for menu in self.menus)


@dataclass(frozen=True)
class NoisyLanguage:
    """A persistent evidence state. No bridge equivalence is assumed by default."""
    _model: _Model
    _state: tuple

    @classmethod
    def fit(cls, left_rows, right_rows, *, left, right, anchors=(), noise=0, error=0,
            arities=(1,), require_bridge=False, limits=Limits()):
        model = _Model(left, right, (left_rows, right_rows), anchors, noise, error,
                       arities, require_bridge, limits)
        return cls(model, model.state)

    @property
    def world_count(self):
        return _live(self._state).bit_count()

    @property
    def task_count(self):
        return len(self._model.menus)

    @property
    def coverage(self):
        return self._model.coverage(_live(self._state))

    @property
    def probes(self):
        return self._model.probes

    def core(self, arity=1, *, side="left"):
        rules = self._model.rules[side, arity]
        live = _live(self._state)
        return tuple(c for s in rules.sources if (c := rules.certify(s, live)) is not None)

    def translate(self, term, *, side="left", arity=None):
        """Certify the WHOLE expression, with no chaining of approximate rules."""
        n = ports(term) if arity is None else arity
        if (side, n) not in self._model.rules:
            raise ValueError("side or arity outside the fitted workload")
        rules = self._model.rules[side, n]
        profile = rules.src.profile(term, n)
        c = rules.certify(profile, _live(self._state))
        if c is None:
            raise Untranslated("no uniform target term within the allowed error")
        return replace(c, source=term)

    def observe(self, probe, answer):
        replies = self._model.answers(probe)
        if answer not in replies:
            raise ValueError("answer outside declared carrier")
        state = _advance(self._state, replies[answer])
        if not any(state):
            raise Inconsistent("observation exceeds every remaining world's noise allowance")
        return replace(self, _state=state)

    def plan(self, budget, probes=None):
        """Maximise worst-case coverage with a local expenditure tie-break."""
        return self._solve(budget, probes, explain=False)[0]

    def _solve(self, budget, probes, *, explain):
        if type(budget) is not int or budget < 0:
            raise ValueError("budget must be a nonnegative integer")
        model = self._model
        actions = [(p, model.answers(p)) for p in (self.probes if probes is None else probes)]
        if actions and budget // min(p.cost for p, _ in actions) > 128:
            raise DiscoveryLimit("decision depth exceeds 128")
        score = lru_cache(None)(model.coverage)
        visited = 0

        @lru_cache(None)
        def search(state, remaining):
            nonlocal visited
            visited += 1
            if visited > model.limits.nodes:
                raise DiscoveryLimit("planner state limit")
            best = Policy(score(_live(state)), 0, None)
            if best.guaranteed == self.task_count:
                return best
            for probe, replies in actions:
                if probe.cost > remaining:
                    continue
                branches = []
                for y, mask in replies.items():
                    child = _advance(state, mask)
                    if child == state:
                        # An adversary can force the original problem with less money.
                        break
                    if any(child):
                        branches.append((y, search(child, remaining-probe.cost)))
                else:
                    value = min(node.guaranteed for _, node in branches)
                    expense = probe.cost + max(node.worst_cost for _, node in branches)
                    if (value, -expense) > (best.guaranteed, -best.worst_cost):
                        best = Policy(value, expense, probe, tuple(branches))
            return best

        policy = search(self._state, budget)
        scores = []
        if explain:
            # A forced first move counts even if one reply leaves the state
            # unchanged. Each follow-up has access to the entire menu.
            for probe, replies in actions:
                if probe.cost <= budget:
                    children = (_advance(self._state, mask) for mask in replies.values())
                    value = min(search(child, budget-probe.cost).guaranteed
                                for child in children if any(child))
                    scores.append((probe, value))
        return policy, tuple(scores)
