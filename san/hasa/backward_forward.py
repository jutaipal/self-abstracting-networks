"""Finite backward inference and independent forward replay for known dynamics.

States are distinct, hashable values in a closed finite carrier. Times are ticks before
the first recorded observation. Pure deterministic callbacks are required. All costs
are nonnegative integers. Histories are never collapsed by a description-length tie.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Generic, Hashable, Iterable, TypeVar

S = TypeVar("S", bound=Hashable)
Y = TypeVar("Y")


def _nat(n, what):
    if type(n) is not int or n < 0:
        raise ValueError(f"{what} must be a nonnegative integer")
    return n


def _lengths(domain, length):
    """Finite binary prefix lengths. Check Kraft by counting available tree slots."""
    width = (len(domain) - 1).bit_length()
    costs = {x: width if length is None else _nat(length(x), "code length") for x in domain}
    slots, depth = 1, 0
    # Cap slots at the number of leaves still needed, even for very large lengths.
    cap = len(domain)
    for n in sorted(costs.values()):
        slots = min(cap, slots << min(n - depth, cap.bit_length())) - 1
        if slots < 0:
            raise ValueError("code lengths violate Kraft's inequality")
        depth = n
    return costs


def _different(expected, actual):
    return int(expected != actual)


@dataclass(frozen=True)
class History(Generic[S]):
    start: S
    elapsed: int
    loss: int
    bits: int


@dataclass(frozen=True)
class SearchWork:
    observation_tests: int
    predecessor_edges: int
    replay_steps: int
    replay_observations: int
    peak_frontier: int


@dataclass(frozen=True)
class ReplayResult(Generic[S]):
    feasible: tuple[History[S], ...]
    work: SearchWork

    @property
    def shortest(self):
        cost = min((h.bits for h in self.feasible), default=None)
        return tuple(h for h in self.feasible if h.bits == cost)

    @property
    def times(self):
        return frozenset(h.elapsed for h in self.feasible)

    @property
    def identified_time(self):
        times = self.times
        return next(iter(times)) if len(times) == 1 else None

    @property
    def status(self):
        return ("infeasible" if not self.feasible else
                "unique" if len(self.feasible) == 1 else "ambiguous")


@dataclass(frozen=True)
class Orientation(Generic[S]):
    recorded: ReplayResult[S]
    reversed: ReplayResult[S]

    @property
    def status(self):
        if self.recorded.feasible:
            return "ambiguous" if self.reversed.feasible else "recorded"
        return "reversed" if self.reversed.feasible else "neither"


@dataclass(frozen=True)
class TimeSeparation(Generic[S, Y]):
    """Worst-case Hamming timing separation across distinct elapsed times."""
    distance: int | None
    pair: tuple[tuple[S, int], tuple[S, int]] | None
    overlap_witness: tuple[Y, ...] | None

    def tolerates(self, error: int) -> bool:
        """True iff no trace fits two elapsed times under this substitution budget."""
        _nat(error, "error")
        return self.distance is None or self.distance > 2*error


class BackwardForwardSolver(Generic[S, Y]):
    """Compile a known update into predecessor lists. Reuse them across queries.

    Observations are supplied chronologically, one per tick. No inverse callback
    is required. A partial observation can have many preimages. All are retained.
    """

    def __init__(self, states: Iterable[S], step: Callable[[S], S], observe: Callable[[S], Y]):
        self.states = tuple(states)
        self._pred = {s: [] for s in self.states}
        if not self.states or len(self._pred) != len(self.states):
            raise ValueError("need a nonempty carrier of distinct states")
        self._step = step
        self._observe = observe
        self._next = {}
        for s in self.states:
            x = step(s)
            if x not in self._pred:
                raise ValueError(f"transition leaves the carrier at {s!r}")
            self._next[s] = x
            self._pred[x].append(s)

    @classmethod
    def from_urhasa(cls, language, update, observe=lambda x: x):
        """Use a unary term of a finite urHASA Language on aligned state indices."""
        if language.size is None:
            raise ValueError("a finite language is required")
        return cls(range(language.size), lambda x: language.evaluate(update, x), observe)

    @classmethod
    def from_composer(cls, composer, programs, step, project=lambda bp: tuple(bp.target_vector_7d)):
        """Use SC to observe declared (base, injection, mode) triples.

        The user supplies the dynamics on programs. SC defines the readout only.
        No imports of H-ASA from Semantic Composer are required.
        """
        def observe(program):
            left, right, mode = program
            bp = composer.compose(base=composer.library[left], inject=[composer.library[right]],
                                  mode=mode, target_medium="science")
            return project(bp)
        return cls(programs, step, observe)

    def _starts(self, starts):
        allowed = self.states if starts is None else tuple(starts)
        if (not allowed or len(set(allowed)) != len(allowed)
                or any(s not in self._pred for s in allowed)):
            raise ValueError("starts must be a nonempty subset without duplicates")
        return allowed

    def time_separation(self, width: int, *, max_elapsed: int,
                        starts: Iterable[S] | None = None) -> TimeSeparation[S, Y]:
        """Audit all pairs on small systems, for unit substitution loss only.

        Quadratic in the number of candidates, linear in record width per pair.
        A closest pair supplies a record compatible with both at ceil(distance/2).
        If only one time is allowed, ambiguity of elapsed time is impossible.
        """
        if _nat(width, "width") == 0:
            raise ValueError("width must be positive")
        _nat(max_elapsed, "max_elapsed")
        allowed = self._starts(starts)
        if max_elapsed == 0:
            return TimeSeparation(None, None, None)
        best = TimeSeparation(None, None, None)
        traces = []
        for s in allowed:
            x = s
            values = []
            for _ in range(width + max_elapsed):
                values.append(self._observe(x))
                x = self._next[x]
            for t in range(max_elapsed + 1):
                window = values[t:t+width]
                for a, u, other in traces:
                    if t == u:
                        continue
                    changes = [k for k in range(width) if other[k] != window[k]]
                    d = len(changes)
                    if best.distance is None or d < best.distance:
                        witness = window.copy()
                        for k in changes[:d//2]:
                            witness[k] = other[k]
                        best = TimeSeparation(d, ((a,u), (s,t)), tuple(witness))
                        if d == 0:
                            return best
                traces.append((s,t,window))
        return best

    def solve(self, observations: Iterable[Y], *, max_elapsed: int, starts: Iterable[S] | None = None,
              error: int = 0, loss: Callable[[Y, Y], int] = _different,
              seed_bits: Callable[[S], int] | None = None,
              time_bits: Callable[[int], int] | None = None) -> ReplayResult[S]:
        """Return all admissible (start, elapsed) pairs and replay each from scratch.

        The total observation loss must be <= error. Defaults are Hamming loss
        and fixed-width codes for allowed starts and times. Custom lengths must
        define feasible prefix codes. Model, observation map, time unit, bounds
        and codebooks are shared context. Bits exclude any exact error correction.
        """
        trace = tuple(observations)
        if not trace:
            raise ValueError("an observed trace cannot be empty")
        _nat(error, "error")
        _nat(max_elapsed, "max_elapsed")
        allowed = self._starts(starts)
        scost = _lengths(allowed, seed_bits)
        times = range(max_elapsed + 1)
        tcost = _lengths(times, time_bits)
        tests = edges = steps = checks = 0

        def mismatch(y, s):
            return _nat(loss(y, self._observe(s)), "loss")

        def previous(frontier):
            # Each source has exactly one successor. There is no duplicate-path merge.
            nonlocal edges
            for x, remaining in frontier.items():
                for s in self._pred[x]:
                    edges += 1
                    yield s, remaining

        # A map from possible states at the current observation to suffix loss.
        frontier = {}
        peak = 0
        for i in range(len(trace) - 1, -1, -1):
            candidates = ((s, 0) for s in self.states) if i == len(trace)-1 else previous(frontier)
            layer = {}
            for s, suffix in candidates:
                tests += 1
                total = suffix + mismatch(trace[i], s)
                if total <= error:
                    layer[s] = total
            frontier = layer
            peak = max(peak, len(layer))
            if not layer:
                break

        histories = []
        for t in times:
            if not frontier:
                break
            for s, expected in frontier.items():
                if s not in scost:
                    continue
                # Independent replay through the original generator, not the predecessor index.
                state, observed_cost = s, 0
                for k in range(t + len(trace)):
                    if k >= t:
                        observed_cost += mismatch(trace[k-t], state)
                        checks += 1
                    if k+1 < t+len(trace):
                        nxt = self._step(state)
                        steps += 1
                        if nxt != self._next[state]:
                            raise ValueError("generator changed during forward replay")
                        state = nxt
                if observed_cost != expected:
                    raise ValueError("loss or observation changed during forward replay")
                histories.append(History(s, t, observed_cost, scost[s] + tcost[t]))
            if t < max_elapsed:
                frontier = dict(previous(frontier))
                peak = max(peak, len(frontier))
        return ReplayResult(tuple(histories), SearchWork(tests, edges, steps, checks, peak))

    def orient(self, observations: Iterable[Y], **kwargs) -> Orientation[S]:
        """Compare both recording orders with identical generator, starts and costs."""
        trace = tuple(observations)
        if kwargs.get("starts") is not None:
            kwargs["starts"] = tuple(kwargs["starts"])
        return Orientation(self.solve(trace, **kwargs), self.solve(reversed(trace), **kwargs))


@dataclass(frozen=True)
class GraphClock(Generic[S]):
    """All maps are restricted to vertices reachable from an allowed origin."""
    earliest: dict[S, int]
    rank: dict[S, int] | None

    @property
    def ticks(self):
        """Unique rooted path lengths if every admissible history agrees."""
        return self.rank if self.rank == self.earliest else None

    @property
    def status(self):
        if self.rank is None:
            return "cycle"
        return "order_only" if self.ticks is None else "unit_clock"


def derive_clock(origins: Iterable[S], transitions: Iterable[tuple[S, S]]) -> GraphClock[S]:
    """Derive a monotone rank and, if possible, a unit clock from untimed edges.

    Each edge is directed, and every path from an origin is taken to be allowed.
    If hidden constraints forbid concatenating edges, first refine the vertices
    with enough state or use the forward generator directly instead.
    """
    earliest = dict.fromkeys(origins, 0)
    if not earliest:
        raise ValueError("at least one origin is required")
    edges = {}
    for u, v in transitions:
        edges.setdefault(u, {})[v] = None

    # Breadth-first discovery gives minimum lengths and reachable indegrees.
    degree = dict.fromkeys(earliest, 0)
    queue = deque(earliest)
    while queue:
        u = queue.popleft()
        for v in edges.get(u, ()):
            degree[v] = degree.get(v, 0) + 1
            if v not in earliest:
                earliest[v] = earliest[u] + 1
                queue.append(v)

    # Longest lengths on a DAG are the pointwise smallest nonnegative rising rank.
    queue.extend(u for u, n in degree.items() if n == 0)
    rank = dict.fromkeys(earliest, 0)
    processed = 0
    while queue:
        u = queue.popleft()
        processed += 1
        for v in edges.get(u, ()):
            rank[v] = max(rank[v], rank[u] + 1)
            degree[v] -= 1
            if degree[v] == 0:
                queue.append(v)
    return GraphClock(earliest, rank if processed == len(earliest) else None)
