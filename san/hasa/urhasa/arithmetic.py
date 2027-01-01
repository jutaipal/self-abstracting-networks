"""An exact formal semantics and the existing H-ASA polynomial graph boundary."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from operator import add, mul, sub

from ..polynomial_codec import _ratio, encode_program
from ..polynomial_graph import _emit
from .terms import Language, Op, Term, unpack


@dataclass(frozen=True)
class _Poly:
    # A monomial is the sorted multiset of port IDs in its product.
    terms: tuple

    @classmethod
    def collect(cls, items):
        out = {}
        for m, v in items:
            out[m] = out.get(m, 0) + v
        return cls(tuple(sorted((m, v) for m, v in out.items() if v)))

    def __add__(self, other):
        return self.collect(self.terms + other.terms)

    def __sub__(self, other):
        return self.collect(self.terms + tuple((m, -v) for m, v in other.terms))

    def __mul__(self, other):
        return self.collect((tuple(sorted(m + n)), a*b)
                            for m, a in self.terms for n, b in other.terms)

    def __truediv__(self, n):
        return _Poly(tuple((m, v/n) for m, v in self.terms))


def generators(n):
    return tuple(_Poly((((i,), Fraction(1)),)) for i in range(n))


ARITHMETIC = Language("arithmetic", (
    Op("add", 2, add), Op("sub", 2, sub), Op("mul", 2, mul), Op("half", 1, lambda x: x/2)))
POLAR = Language("polar", (
    Op("square", 1, lambda x: x*x), Op("mid", 2, lambda x, y: (x+y)/2),
    Op("delta", 2, lambda x, y: (x-y)/2), Op("minus", 2, sub)))


@dataclass(frozen=True)
class BoundTerm:
    """Rational literals travel separately as additional bound input ports."""
    term: Term
    n_inputs: int
    constants: tuple[Fraction, ...] = ()

    @classmethod
    def from_graph(cls, graph):
        encode_program(graph)  # validate the H-ASA polynomial fragment
        terms, constants = [], {}

        def literal(q):
            return constants.setdefault(q, graph.n_inputs + len(constants))

        for node in graph.nodes:
            args = tuple(terms[i] for i in node.inputs)
            if node.op == "var":
                t = node.var_idx
            elif node.op == "const":
                t = literal(_ratio(node))
            elif node.op == "square":
                t = ("mul", args[0], args[0])
            elif node.op == "scale":
                t = ("mul", literal(_ratio(node)), args[0])
            else:
                t = (node.op, *args)
            terms.append(t)
        return cls(terms[graph.root_id], graph.n_inputs, tuple(constants))

    def translate(self, writer):
        return replace(self, term=writer.write(self.term))

    def to_graph(self, *, limit=100000):
        """Lower an arithmetic term through the same DAG emitter as compile_polynomial."""
        signature = {op.name: op for op in ARITHMETIC.ops}
        remaining = limit

        def lower(t):
            nonlocal remaining
            remaining -= 1
            if remaining < 0:
                raise ValueError("term budget exceeded")
            if type(t) is int:
                if not 0 <= t < self.n_inputs + len(self.constants):
                    raise ValueError("unbound port")
                if t < self.n_inputs:
                    return ("var", t)
                return ("const", self.constants[t-self.n_inputs])
            op, args = unpack(t, signature)
            xs = tuple(map(lower, args))
            if op.name == "half":
                return ("scale", Fraction(1, 2), xs[0])
            if op.name == "sub":
                return ("add", xs[0], ("scale", Fraction(-1), xs[1]))
            return (op.name, *xs)

        graph = _emit(lower(self.term), self.n_inputs)
        graph.two_part_mdl_bits = len(encode_program(graph))
        return graph


def graph_round_trip(graph, bridge):
    """Translate a SAN polynomial graph out and back and recompile its expansion.

    Return the target term with bound literals and a native H-ASA compilation.
    The polynomial coefficients must match both before and after recompilation.
    """
    from ..polynomial_codec import expand_polynomial
    from ..polynomial_graph import compile_polynomial

    if bridge.forward.source != ARITHMETIC or bridge.backward.target != ARITHMETIC:
        raise ValueError("expected an arithmetic bridge")
    expected = expand_polynomial(graph)
    target = BoundTerm.from_graph(graph).translate(bridge.forward)
    raw = target.translate(bridge.backward).to_graph()
    if expand_polynomial(raw) != expected:
        raise ArithmeticError("coefficient mismatch before recompilation")
    result = compile_polynomial(raw)
    if expand_polynomial(result.graph) != expected:
        raise ArithmeticError("coefficient mismatch after recompilation")
    return target, result
