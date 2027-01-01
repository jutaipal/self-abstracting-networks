"""Small, independent oracle for one total operation per side, arity 1 or 2.

No urHASA imports. Use explicit tables, sets and transcript budgets. The
benchmark passes probes and returned terms by their public interface only.
"""
from functools import cache
from fractions import Fraction
from itertools import permutations, product


def lookup(table, args):
    return table[args[0]] if len(args) == 1 else table[2*args[0] + args[1]]


def execute(term, table, row, name):
    if isinstance(term, int):
        return row[term]
    assert term[0] == name
    return lookup(table, [execute(t, table, row, name) for t in term[1:]])


def closure(tables, rows):
    """Enumerate simultaneous profiles by rescanning all applications."""
    k = len(rows[0])
    profiles = {tuple(tuple(r[i] for r in rows) for _ in tables) for i in range(k)}
    while True:
        old = len(profiles)
        for operands in product(tuple(profiles), repeat=k):
            profiles.add(tuple(tuple(lookup(table, args) for args in zip(*values))
                               for table, values in zip(tables, zip(*operands))))
        if len(profiles) == old:
            return profiles


def is_equivalent(a, b, p, rows):
    # Compare whole unary monoids after a change of names.
    left = {tuple(p[f[x]] for x in range(len(p))) for f, in closure((a,), rows)}
    right = {tuple(g[y] for y in p) for g, in closure((b,), rows)}
    return left == right


def completions(n, rows, evidence, noise, bridge):
    for a, b in product(product(range(n), repeat=len(rows)), repeat=2):
        used = sum(lookup(t, x) != y for t, side in zip((a, b), evidence) for _, x, y in side)
        if used <= noise:
            for p in permutations(range(n)):
                if not bridge or is_equivalent(a, b, p, rows):
                    yield (a, b, p), noise-used


def truth(w, q):
    if q.side == "pair":
        return w[2][q.args[0]]
    return lookup(w[int(q.side == "right")], q.args)


def discrepancies(f, g, p, rows):
    # Evaluate in source coordinates, renaming each input separately.
    return sum(p[val] != lookup(g, [p[i] for i in row]) for val, row in zip(f, rows))


class Oracle:
    def __init__(self, n, k, evidence, noise, error, bridge, probes):
        rows = tuple(product(range(n), repeat=k))
        worlds, slack = zip(*completions(n, rows, evidence, noise, bridge))
        self.root = tuple(enumerate(slack))
        self.worlds, self.rows, self.probes = worlds, rows, probes
        self.error = error
        self.tables = [sorted({w[d] for w in worlds}) for d in range(2)]
        profiles = [closure(tables, rows) for tables in self.tables]
        self.menus = {}
        self.indices = []
        for d in range(2):
            indices = [(self.tables[d].index(w[d]), self.tables[1-d].index(w[1-d]),
                        tuple(map(w[2].index, range(n))) if d else w[2]) for w in worlds]
            self.indices.append(indices)
            for s in profiles[d]:
                self.menus[d, s] = {
                    frozenset(i for i, (a, b, p) in enumerate(indices)
                              if discrepancies(s[a], t[b], p, rows) <= error*len(rows))
                    for t in profiles[1-d]}
        self.verified = {}

        @cache
        def covered(live):
            return {task for task, options in self.menus.items() if any(live <= w for w in options)}

        @cache
        def branches(state, j):
            out = {}
            for answer in range(n):
                child = tuple((i, left) for i, r in state
                              if (left := r - (truth(worlds[i], probes[j]) != answer)) >= 0)
                if child:
                    out[answer] = child
            return out

        @cache
        def optimum(state, budget):
            values = [self.score(state)]
            for j, q in enumerate(probes):
                if q.cost <= budget:
                    values.append(min(optimum(child, budget-q.cost)
                                      for child in branches(state, j).values()))
            return max(values)

        @cache
        def greedy(state, budget):
            moves = []
            for j, q in enumerate(probes):
                if q.cost <= budget:
                    children = branches(state, j).values()
                    moves.append((min(map(self.score, children)),
                                  -max(sum(1+r for _, r in c) for c in children), -j))
            if not moves:
                return self.score(state)
            j = -max(moves)[2]
            return min(greedy(child, budget-probes[j].cost) for child in branches(state, j).values())

        @cache
        def batch_states(batch):
            if not batch:
                return {self.root}
            return {child for state in batch_states(batch[:-1])
                    for child in branches(state, batch[-1]).values()}

        self.covered, self.branches = covered, branches
        self.optimum, self.greedy, self.batch_states = optimum, greedy, batch_states

    def score(self, state):
        return len(self.covered(frozenset(i for i, _ in state)))

    def fixed(self, budget):
        # All affordable multisets, including repeat measurements and stopping.
        def visit(batch, remaining, start):
            yield min(map(self.score, self.batch_states(batch))), batch
            for j in range(start, len(self.probes)):
                if self.probes[j].cost <= remaining:
                    yield from visit(batch+(j,), remaining-self.probes[j].cost, j)
        return max(visit((), budget, 0), key=lambda pair: pair[0])

    def verify_terms(self, lab, state):
        live = frozenset(i for i, _ in state)
        if live in self.verified:
            return self.verified[live]

        def profile(term, d):
            return tuple(tuple(execute(term, t, row, "ab"[d]) for row in self.rows)
                         for t in self.tables[d])

        tasks, records = set(), []
        for d, side in enumerate(("left", "right")):
            for c in lab.core(len(self.rows[0]), side=side):
                s, t = profile(c.source, d), profile(c.target, 1-d)
                assert (d, s) not in tasks
                tasks.add((d, s))
                worst = max(discrepancies(s[a], t[b], p, self.rows)
                            for i, (a, b, p) in enumerate(self.indices[d]) if i in live)
                assert Fraction(worst, len(self.rows)) == c.worst_error <= self.error
                records.append([side, c.source, c.target, str(c.worst_error)])
        assert tasks == self.covered(live)
        key = len(self.verified), records
        self.verified[live] = key
        return key

    def trace(self, lab, policy, state, budget):
        assert lab.world_count == len(state) and lab.coverage == self.score(state)
        assert policy.guaranteed == self.optimum(state, budget)
        assert policy.worst_cost <= budget
        if policy.experiment is None:
            assert lab.coverage == policy.guaranteed and policy.worst_cost == 0
            index, _ = self.verify_terms(lab, state)
            return dict(terminal=index, remaining=state, coverage=lab.coverage)
        q = policy.experiment
        j = self.probes.index(q)
        children = self.branches(state, j)
        assert set(children) == {y for y, _ in policy.branches}
        assert policy.guaranteed == min(node.guaranteed for _, node in policy.branches)
        assert policy.worst_cost == q.cost + max(node.worst_cost for _, node in policy.branches)
        return dict(probe=j, branches={y: self.trace(lab.observe(q, y), policy.after(y), child,
                                                     budget-q.cost) for y, child in children.items()})
