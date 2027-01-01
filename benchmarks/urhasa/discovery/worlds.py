"""Sealed native models, analytical symmetry oracle and unseen syntax.

This module has no dependency on the learner or its table/transport machinery.
The identity is the true pairing in the private coordinates of each fixture.
"""
from dataclasses import dataclass
from itertools import product
from math import gcd
from random import Random


FAMILIES = ("cycle4", "cycle6", "cycle8", "affine3", "boolean")
SEEDS = (84011, 84012, 84013)
DEPTHS = (4, 6, 8)


@dataclass
class Native:
    labels: list
    operators: dict

    def rows(self, rng):
        out = []
        for key, (arity, fn) in self.operators.items():
            for row in product(range(len(self.labels)), repeat=arity):
                out.append((key, tuple(self.labels[i] for i in row), self.labels[fn(*row)]))
        rng.shuffle(out)
        return out

    def table(self, expr, arity):
        """Interpret native syntax at every valuation, sharing repeated DAG nodes."""
        rows = list(product(range(len(self.labels)), repeat=arity))
        memo = {}

        def visit(t):
            if isinstance(t, int):
                return tuple(r[t] for r in rows), 0
            k = id(t)
            if k not in memo:
                n, fn = self.operators[t[0]]
                assert n == len(t)-1
                children = [visit(v) for v in t[1:]]
                vals = tuple(fn(*z) for z in zip(*(v for v, _ in children)))
                memo[k] = vals, 1 + sum(s for _, s in children)
            return memo[k]

        return visit(expr)


def world(family, seed):
    n = int(family[-1]) if family != "boolean" else 2
    if family.startswith("cycle"):
        a = b = [(1, lambda x: (x+1) % n), (1, lambda x: (x-1) % n)]
    elif family == "affine3":
        a = [(1, lambda x: (x+1) % 3), (2, lambda x, y: (x+y) % 3)]
        b = [(1, lambda x: (x-1) % 3), (2, lambda x, y: (x-y) % 3)]
    elif family == "boolean":
        a = [(2, lambda x, y: 1-x*y)]
        b = [(2, lambda x, y: int(x+y == 0))]
    else:
        raise ValueError(family)

    def make(ops, side):
        rng = Random(f"{seed}-{family}-{side}")
        labels = rng.sample(range(10000, 99999), n)
        keys = rng.sample(range(1000, 9999), len(ops))
        items = [(f"s{k}", op) for k, op in zip(keys, ops)]
        rng.shuffle(items)
        return Native(labels, dict(items))

    return make(a, 0), make(b, 1)


def oracle_maps(n, fixed=()):
    # The normalizer of regular cyclic shifts is all invertible affine
    # recodings. For two or three elements these are all permutations.
    return [tuple((a*x+b) % n for x in range(n))
            for a in range(n) if gcd(a, n) == 1 for b in range(n)
            if all((a*x+b) % n == x for x in fixed)]


def universe(family, n, arity):
    rows = list(product(range(n), repeat=arity))
    if family.startswith("cycle"):
        return {tuple((x[i]+k) % n for x in rows) for i in range(arity) for k in range(n)}
    if family == "affine3":
        return {tuple((sum(a*b for a, b in zip(c, x))+c[-1]) % 3 for x in rows)
                for c in product(range(3), repeat=arity+1)}
    return set(product((0, 1), repeat=len(rows)))


def images(table, n, arity, maps):
    f = dict(zip(product(range(n), repeat=arity), table, strict=True))
    return {tuple(p[f[tuple(p.index(x) for x in y)]] for y in f) for p in maps}


def kind(table, n, arity):
    f = dict(zip(product(range(n), repeat=arity), table, strict=True))
    if len(set(table)) == 1:
        return "constant"
    if any(all(f[x] == x[i] for x in f) for i in range(arity)):
        return "projection"
    active = sum(any(f[x] != f[x[:i]+(0,)+x[i+1:]] for x in f) for i in range(arity))
    return "multi" if active > 1 else "unary"


def trees(model, family, seed, side, depths=DEPTHS):
    """No table or outcome filtering. Enforce only depth, syntax and port use."""
    rng = Random(f"test-{seed}-{family}-{side}")
    keys = list(model.operators)
    if family.startswith("cycle"):
        for depth in depths:
            words = list(product(keys, repeat=depth))
            for word in rng.sample(words, min(len(words), 32)):
                t = 0
                for name in word:
                    t = (name, t)
                yield depth, t
        return

    def draw(depth, used):
        if depth == 0:
            leaf = rng.randrange(3)
            used.add(leaf)
            return leaf
        name = rng.choice(keys)
        arity = model.operators[name][0]
        depths = [depth-1] + [rng.randrange(depth) for _ in range(arity-1)]
        rng.shuffle(depths)
        return (name, *(draw(d, used) for d in depths))

    seen = set()
    for depth in depths:
        count = 0
        while count < 32:
            used = set()
            t = draw(depth, used)
            if len(used) == 3 and t not in seen:
                count += 1
                seen.add(t)
                yield depth, t
