"""Pure, single-sorted signatures. Indices are ports. Tuples are applications."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Hashable, Iterable

Term = int | tuple


@dataclass(frozen=True)
class Op:
    name: str
    arity: int
    apply: Callable[..., Hashable]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or not callable(self.apply):
            raise ValueError("need a name and executable operation")
        if type(self.arity) is not int or not 0 <= self.arity <= 8:
            raise ValueError("expected arity in 0..8")


@dataclass(frozen=True)
class Language:
    """Operations on a common formal algebra, or tables on aligned finite carriers."""
    name: str
    ops: tuple[Op, ...]
    size: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "ops", tuple(self.ops))
        names = {op.name for op in self.ops}
        if not names or len(names) != len(self.ops) or any(n.startswith("@") for n in names):
            raise ValueError("need unique operations, @ reserved for definitions")
        if self.size is not None and (type(self.size) is not int or self.size < 1):
            raise ValueError("empty or invalid carrier")

    @classmethod
    def finite(cls, name: str, values: Iterable, ops: Iterable[Op]):
        """Align by position. Freeze and check every native operation on its domain."""
        values = tuple(values)
        ids = {v: i for i, v in enumerate(values)}
        if not values or len(ids) != len(values):
            raise ValueError("need distinct carrier values")

        def freeze(op):
            table = {}
            for row in assignments(len(values), op.arity):
                v = op.apply(*(values[i] for i in row))
                if v not in ids:
                    raise ValueError(f"{op.name} leaves its carrier at {row}")
                table[row] = ids[v]
            return Op(op.name, op.arity, lambda *xs: table[xs])

        return cls(name, tuple(map(freeze, ops)), len(values))

    def evaluate(self, expression: Term, *inputs):
        """Finite inputs/outputs are aligned indices. Formal inputs are algebra elements."""
        if self.size and any(type(i) is not int or not 0 <= i < self.size for i in inputs):
            raise ValueError("outside the finite carrier")
        return evaluate(expression, inputs, {op.name: op for op in self.ops})


def assignments(size, arity):
    if size ** arity > 65536:
        raise ValueError("finite table exceeds 65536 rows")
    return tuple(product(range(size), repeat=arity))


def unpack(term, signature):
    if not isinstance(term, tuple) or not term or term[0] not in signature:
        raise ValueError(f"unknown application {term!r}")
    op = signature[term[0]]
    if len(term) != op.arity + 1:
        raise ValueError(f"wrong arity for {op.name}")
    return op, term[1:]


def evaluate(term, args, signature):
    if type(term) is int and 0 <= term < len(args):
        return args[term]
    op, children = unpack(term, signature)
    return op.apply(*(evaluate(x, args, signature) for x in children))


def substitute(term, args):
    if type(term) is int:
        return args[term]
    return (term[0], *(substitute(x, args) for x in term[1:]))


def ports(term):
    if type(term) is int:
        return term + 1
    return max((ports(x) for x in term[1:]), default=0)


def extend(target, definitions):
    """Each new symbol closes over only earlier symbols. Recursion is impossible."""
    ops = {op.name: op for op in target.ops}
    for i, body in enumerate(definitions):
        previous = ops.copy()
        name = f"@{i}"
        ops[name] = Op(name, ports(body),
                       lambda *xs, t=body, env=previous: evaluate(t, xs, env))
    return ops


def expand(term, definitions, *, limit=100000):
    """Inline calls with positional binding. Bound work even for duplicating rules."""
    left = limit

    def visit(t):
        nonlocal left
        left -= 1
        if left < 0:
            raise ValueError("expansion budget exceeded")
        if type(t) is int:
            return t
        if t[0].startswith("@"):
            body = definitions[int(t[0][1:])]
            return visit(substitute(body, t[1:]))
        return (t[0], *(visit(x) for x in t[1:]))

    return visit(term)
