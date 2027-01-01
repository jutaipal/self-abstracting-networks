"""Reversible induction of definitions from the writer's own rule bodies."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ..polynomial_codec import _gamma
from .terms import Term, ports


@dataclass(frozen=True)
class Program:
    definitions: tuple[Term, ...]
    rules: tuple[Term | None, ...]  # position in the supplied source signature


class Code:
    """Conditional prefix code. Source order and target primitives are shared."""

    def __init__(self, target):
        self.native = {op.name: i for i, op in enumerate(target.ops)}
        self.width = (len(self.native) - 1).bit_length()

    def term(self, t, arity):
        if type(t) is int:
            width = (arity - 1).bit_length()
            return "0" + (format(t, f"0{width}b") if width else "")
        op = t[0]
        if op.startswith("@"):
            prefix = "11" + _gamma(1 + int(op[1:]))
        else:
            prefix = "10" + (format(self.native[op], f"0{self.width}b") if self.width else "")
        return prefix + "".join(self.term(x, arity) for x in t[1:])

    def encode(self, program, source):
        blocks = [_gamma(len(program.definitions) + 1)]
        for body in program.definitions:
            n = ports(body)
            blocks.extend((_gamma(n + 1), self.term(body, n)))
        for op, rule in zip(source.ops, program.rules, strict=True):
            blocks.append("0" if rule is None else "1" + self.term(rule, op.arity))
        return "".join(blocks)


    def decode(self, bits, source, target):
        if not isinstance(bits, str) or set(bits) - {"0", "1"}:
            raise ValueError("expected binary program")
        pos = 0

        def read(width):
            nonlocal pos
            pos += width
            if pos > len(bits):
                raise ValueError("truncated writer")
            return int(bits[pos-width:pos] or "0", 2)

        def gamma():
            k = 0
            while not read(1):
                k += 1
            return (1 << k) + read(k)

        defs = []

        def term(n, depth=0):
            if depth > 64:
                raise ValueError("writer rule too deep")
            if read(1) == 0:
                idx = read((n - 1).bit_length())
                if idx >= n:
                    raise ValueError("invalid variable")
                return idx
            if read(1):
                i = gamma() - 1
                if i >= len(defs):
                    raise ValueError("forward call")
                name, arity = f"@{i}", ports(defs[i])
            else:
                idx = read(self.width)
                if idx >= len(target.ops):
                    raise ValueError("unknown target symbol")
                op = target.ops[idx]
                name, arity = op.name, op.arity
            return (name, *(term(n, depth+1) for _ in range(arity)))

        count = gamma() - 1
        if count > 16:
            raise ValueError("too many definitions")
        for _ in range(count):
            n = gamma() - 1
            if n > 8:
                raise ValueError("too many ports")
            body = term(n)
            if ports(body) != n:
                raise ValueError("invalid definition arity")
            defs.append(body)
        rules = tuple(term(op.arity) if read(1) else None for op in source.ops)
        if pos != len(bits):
            raise ValueError("trailing data")
        return Program(tuple(defs), rules)


def _patterns(term):
    """Enumerate shallow cuts and full variable-renamed subtrees, retaining aliases."""
    if type(term) is int:
        return
    for child in term[1:]:
        yield from _patterns(child)
    for depth in (1, 2, 3, None):
        bindings = {}

        def cut(t, d):
            if type(t) is int or d == 0:
                return bindings.setdefault(t, len(bindings))
            return (t[0], *(cut(c, None if d is None else d - 1) for c in t[1:]))

        body = cut(term, depth)
        if len(bindings) <= 8 and (len(bindings) < len(body)-1 or
                                   any(isinstance(c, tuple) for c in body[1:])):
            yield body


def _bind(pattern, term, args):
    if type(pattern) is int:
        return args.setdefault(pattern, term) == term
    return (isinstance(term, tuple) and pattern[0] == term[0] and
            all(_bind(p, t, args) for p, t in zip(pattern[1:], term[1:], strict=True)))


def _folder(pattern, name, price):
    @lru_cache(maxsize=None)
    def fold(term):
        if type(term) is int:
            return term
        plain = (term[0], *(fold(t) for t in term[1:]))
        args = {}
        if _bind(pattern, term, args):
            call = (name, *(fold(args[i]) for i in range(len(args))))
            if price(call) < price(plain):
                return call
        return plain
    return fold


def abstract(program, source, code):
    """One greedy edit. Reprice the entire writer, including the new definition."""
    best = program
    best_bits = len(code.encode(best, source))
    candidates = dict.fromkeys(p for r in program.rules if r is not None for p in _patterns(r))
    name = f"@{len(program.definitions)}"
    for p in candidates:
        if p in program.definitions:
            continue
        folders = {n: _folder(p, name, lambda t, a=n: len(code.term(t, a)))
                   for n in {op.arity for op in source.ops}}
        rules = tuple(None if r is None else folders[op.arity](r)
                      for op, r in zip(source.ops, program.rules))
        option = Program(program.definitions + (p,), rules)
        bits = len(code.encode(option, source))
        if bits < best_bits:
            best_bits, best = bits, option
    return best, len(candidates)
