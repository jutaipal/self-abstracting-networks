"""Exact finite urHASA discovery from independently labelled observations.

See benchmarks/urhasa/theory. Never use a search prefix as the set of
possible worlds. The primitive tables are observed, not paired by name.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations, product
from math import factorial
from types import MappingProxyType

from .terms import Language, Op, Term, assignments, ports, substitute, unpack
from .writer import Untranslated


class Inconsistent(ValueError):
    """No model satisfies the supplied observations under the stated assumptions."""


class DiscoveryLimit(RuntimeError):
    """Completeness was not established within the finite search limits."""


@dataclass(frozen=True)
class Limits:
    permutations: int = 50000
    applications: int = 100000
    cells: int = 5000000
    nodes: int = 100000

    def __post_init__(self):
        if any(type(k) is not int or k < 1 for k in vars(self).values()):
            raise ValueError("limits must be positive integers")


@dataclass(frozen=True)
class Catalogue:
    terms: dict
    applications: int
    cells: int


def _closure(language, arity, limits, *, projection=lambda x: x):
    """Least fixed point by depth. Retain one minimum-depth witness per table."""
    if type(arity) is not int or not 0 <= arity <= 8:
        raise ValueError("need arity in 0..8")
    rows = assignments(language.size, arity)
    terms = {}
    for i in range(arity):
        terms.setdefault(tuple(projection(r[i]) for r in rows), i)
    old = 0
    count = 0
    first = True
    while first or old < len(terms):
        # First fresh operand partitions this layer's tuples without repeats.
        all_keys = tuple(terms)
        fresh, prior = all_keys[old:], all_keys[:old]
        old = len(all_keys)
        for op in language.ops:
            if op.arity == 0:
                blocks = [()] if first else []
            else:
                blocks = [(prior,)*j + (fresh,) + (all_keys,)*(op.arity-j-1)
                          for j in range(op.arity)]
            for block in blocks:
                for args in product(*block):
                    count += 1
                    if count > limits.applications or count * len(rows) > limits.cells:
                        raise DiscoveryLimit(f"arity {arity} closure did not finish")
                    table = (tuple(op.apply(*x) for x in zip(*args)) if args else
                             (op.apply(),)*len(rows))
                    if table not in terms:
                        terms[table] = (op.name, *(terms[x] for x in args))
        first = False
    return Catalogue(MappingProxyType(terms), count, count*len(rows))


class _Observed:
    def __init__(self, rows, declared, limits):
        values = dict.fromkeys(declared) if declared is not None else {}
        tables, arities = {}, {}
        for name, args, result in rows:
            args = tuple(args)
            if not isinstance(name, str) or not name or name.startswith("@"):
                raise ValueError("expected a nonempty operation name outside @")
            if len(args) > 8 or arities.setdefault(name, len(args)) != len(args):
                raise Inconsistent("invalid or inconsistent arity")
            for x in (*args, result):
                if declared is not None and x not in values:
                    raise Inconsistent("observation outside declared carrier")
                values[x] = None
            table = tables.setdefault(name, {})
            if table.setdefault(args, result) != result:
                raise Inconsistent(f"contradictory observations for {name}")
        if not tables or not values:
            raise ValueError("empty observations")
        self.values = tuple(values)
        self.ids = {v: i for i, v in enumerate(values)}
        for name, data in tables.items():
            if len(data) != len(values)**arities[name]:
                raise ValueError(f"incomplete local table for {name}")
        ops = tuple(Op(name, arities[name], lambda *xs, t=t: t[xs]) for name, t in tables.items())
        self.language = Language.finite("observed", self.values, ops)
        self.signature = {op.name: op for op in self.language.ops}
        self.tables = {op.name: tuple(op.apply(*x) for x in assignments(len(values), op.arity))
                       for op in self.language.ops}
        self.limits = limits
        self._cache = {}

    def catalogue(self, arity):
        if arity not in self._cache:
            self._cache[arity] = _closure(self.language, arity, self.limits)
        return self._cache[arity]

    def work(self):
        return {k: (len(v.terms), v.applications, v.cells) for k, v in self._cache.items()}


def _inverse(p):
    inv = [0]*len(p)
    for x, y in enumerate(p):
        inv[y] = x
    return tuple(inv)


def _push(table, arity, p):
    """Transport a lexicographically ordered operation table into target coordinates."""
    n = len(p)
    if arity == 1:
        out = [0]*n
        for x, y in enumerate(p):
            out[y] = p[table[x]]
        return tuple(out)
    out = []
    for args in product(_inverse(p), repeat=arity):
        index = 0
        for x in args:
            index = index*n+x
        out.append(p[table[index]])
    return tuple(out)


def _admissible(a, b, p):
    return all(_push(a.tables[op.name], op.arity, p) in b.catalogue(op.arity).terms
               for op in a.language.ops)


def _compatible(a, b, given):
    fixed = {}
    for x, y in given:
        if x not in a.ids or y not in b.ids:
            raise Inconsistent("anchor outside observed carrier")
        i, j = a.ids[x], b.ids[y]
        if fixed.setdefault(i, j) != j:
            raise Inconsistent("contradictory anchor")
    if len(set(fixed.values())) != len(fixed):
        raise Inconsistent("anchors are not injective")
    return fixed


@dataclass(frozen=True)
class Operation:
    source: Term
    target: Term
    source_table: tuple
    target_table: tuple


@dataclass(frozen=True)
class Disagreement:
    """Two surviving maps, a target argument tuple and distinct predicted values."""
    maps: tuple
    arguments: tuple
    outputs: tuple


@dataclass(frozen=True)
class Translation:
    term: Term | None
    status: str
    checks: int
    cells: int
    witness: Disagreement | None = None


class Direction:
    """A writer valid for all surviving bijections, in one direction."""
    def __init__(self, source, target, maps):
        self._source, self._target, self._maps = source, target, maps
        self.source_values, self.target_values = source.values, target.values
        self._primitive = {op.name: self._resolve(source.tables[op.name], op.arity)
                           for op in source.language.ops}
        self.rules = MappingProxyType({name: item[0] for name, item in self._primitive.items()})
        self._guess = {op.name: target.catalogue(op.arity).terms[
            _push(source.tables[op.name], op.arity, maps[0])] for op in source.language.ops}

    @property
    def correspondences(self):
        return tuple(tuple(self.target_values[i] for i in p) for p in self._maps)

    def _resolve(self, table, arity):
        first = _push(table, arity, self._maps[0])
        for k, p in enumerate(self._maps[1:], 2):
            other = _push(table, arity, p)
            if first != other:
                j = next(i for i, v in enumerate(first) if other[i] != v)
                args = assignments(len(p), arity)[j]
                labels = self.target_values
                pair = tuple(tuple(labels[i] for i in q) for q in (self._maps[0], p))
                witness = Disagreement(pair, tuple(labels[i] for i in args),
                                       (labels[first[j]], labels[other[j]]))
                return None, k*len(table), witness
        return self._target.catalogue(arity).terms[first], len(self._maps)*len(table), None

    def core(self, arity):
        """All uniformly translatable operations at this arity, up to equality."""
        common = []
        for table, term in self._source.catalogue(arity).terms.items():
            native, _, witness = self._resolve(table, arity)
            if witness is None:
                common.append(Operation(term, native, table, _push(table, arity, self._maps[0])))
        return tuple(common)

    def questions(self, costs=None):
        """Minimum-cost batch of source values identifying the complete writer."""
        names = self.source_values
        fees = [1]*len(names) if costs is None else [costs[x] for x in names]
        if any(type(v) is not int or v < 0 for v in fees):
            raise ValueError("use nonnegative integer costs")
        # Every path that identifies the reference writer separates all writers
        # (Experiments.lean, path_separates). No scores or priors filter the maps.
        ref = self._maps[0]
        supports = set()
        for p in self._maps[1:]:
            if any(_push(self._source.tables[op.name], op.arity, p) !=
                   _push(self._source.tables[op.name], op.arity, ref)
                   for op in self._source.language.ops):
                supports.add(frozenset(i for i, v in enumerate(p) if v != ref[i]))
        if not supports:
            return ()
        active = sorted(set().union(*supports))
        _, _, batch = min((sum(fees[i] for i in s), len(s), s)
                          for k in range(len(active)+1) for s in combinations(active, k)
                          if all(not group.isdisjoint(s) for group in supports))
        return tuple(names[i] for i in batch)

    def translate(self, expression, *, order="whole", checks=None):
        """Translate unseen syntax. 'guess' is an explicitly unsafe experimental control."""
        if order not in ("whole", "bottom", "primitive", "guess"):
            raise ValueError("unknown search order")
        if checks is not None and (type(checks) is not int or checks < 0):
            raise ValueError("invalid check budget")
        signature = self._source.signature
        rules = self._guess if order == "guess" else self.rules
        nodes = 0

        def direct(t):
            nonlocal nodes
            nodes += 1
            if nodes > self._source.limits.nodes:
                raise DiscoveryLimit("input node limit exceeded")
            if type(t) is int and t >= 0:
                return t
            op, args = unpack(t, signature)
            children = tuple(map(direct, args))
            if rules[op.name] is None or None in children:
                return None
            return substitute(rules[op.name], children)

        output = direct(expression)
        if output is not None:
            return Translation(output, "guessed" if order == "guess" else "translated", 0, 0)
        if order == "primitive":
            return Translation(None, "unresolved", 0, 0)
        used = cells = 0
        memo = {}

        def evaluate_table(t, n, rows):
            nonlocal cells
            key = (t, n)
            if key not in memo:
                if type(t) is int:
                    memo[key] = tuple(row[t] for row in rows)
                else:
                    op, args = unpack(t, signature)
                    inputs = [evaluate_table(x, n, rows) for x in args]
                    cells += len(rows)
                    memo[key] = (tuple(op.apply(*row) for row in zip(*inputs)) if inputs
                                 else (op.apply(),)*len(rows))
            return memo[key]

        def visit(t):
            nonlocal used, cells
            if type(t) is int:
                return t, None
            op, args = unpack(t, signature)
            # A literal primitive on its formal ports needs no new experiment.
            if args == tuple(range(op.arity)):
                term, _, why = self._primitive[op.name]
                return term, why
            if order == "bottom":
                children = tuple(visit(x)[0] for x in args)
                if rules[op.name] is not None and None not in children:
                    return substitute(rules[op.name], children), None
            if checks is not None and used >= checks:
                return None, None
            used += 1
            n = ports(t)
            if n > 8:
                raise DiscoveryLimit("compound table exceeds supported arity")
            rows = assignments(len(self.source_values), n)
            table = evaluate_table(t, n, rows)
            term, work, why = self._resolve(table, n)
            cells += work
            return term, why

        result, why = visit(expression)
        status = "translated" if result is not None else "ambiguous" if why else "budget"
        return Translation(result, status, used, cells, why)

    def write(self, expression, **options):
        result = self.translate(expression, **options)
        if result.term is None:
            raise Untranslated(result.status, result.witness)
        return result.term


class CommonLanguage:
    """Finite two-way discovery. Each local table is complete, pairings may be empty."""
    def __init__(self, a, b, maps):
        if not maps:
            raise Inconsistent("no compatible two-way bridge")
        self._a, self._b = a, b
        self.forward = Direction(a, b, maps)
        self.backward = Direction(b, a, tuple(map(_inverse, maps)))

    @classmethod
    def discover(cls, left, right, *, anchors=(), left_values=None, right_values=None,
                 limits=Limits()):
        a, b = _Observed(left, left_values, limits), _Observed(right, right_values, limits)
        if len(a.values) != len(b.values):
            raise Inconsistent("carrier sizes differ")
        fixed = _compatible(a, b, anchors)
        free = [i for i in range(len(a.values)) if i not in fixed]
        remaining = [j for j in range(len(b.values)) if j not in fixed.values()]
        if factorial(len(free)) > limits.permutations:
            raise DiscoveryLimit("too many unanchored bijections")
        maps = []
        for perm in permutations(remaining):
            q = dict(zip(free, perm))
            q.update(fixed)
            p = tuple(q[i] for i in range(len(a.values)))
            if _admissible(a, b, p) and _admissible(b, a, _inverse(p)):
                maps.append(p)
        return cls(a, b, tuple(maps))

    def observe(self, anchors):
        """Restrict a previously discovered language without modifying its history."""
        fixed = _compatible(self._a, self._b, anchors)
        surviving = tuple(p for p in self.forward._maps if all(p[i] == j for i, j in fixed.items()))
        return CommonLanguage(self._a, self._b, surviving)

    def work(self):
        """Per side and arity, return distinct tables, applications and table cells."""
        return self._a.work(), self._b.work()
