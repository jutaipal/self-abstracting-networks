"""Costed, reversible polynomial compilation for san.hasa.math_graph_projector.

All search decisions use rational coefficients. See benchmarks/polynomial_graph
for the split theorem, code specification and limits of interpolation.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from itertools import islice, permutations, product
from math import fsum, gcd, isfinite, lcm
from numbers import Rational, Real
from random import Random
from typing import Mapping

from .math_graph_projector import FiniteMathGraph, FiniteRational, GraphOpNode
from .polynomial_codec import (
    _graph, _nat, decode_program, encode_program, expand_polynomial, program_parts,
)
from .polynomial_library import decode_library, library_options, lower

Polynomial = dict[tuple[int, ...], Fraction]


def _exact(x):
    if not isinstance(x, Rational) or isinstance(x, bool):
        raise TypeError("use integers or Fractions, not floating point observations")
    return Fraction(int(x.numerator), int(x.denominator))


def interpolate_grid(shape, values) -> Polynomial:
    """Unique polynomial with deg_i < shape[i] on a complete integer grid.

    Supply exact values in itertools.product(*(range(s) for s in shape)) order.
    The degree envelope is an assumption for extrapolation.
    """
    shape = tuple(_nat(s) for s in shape)
    if not shape or len(shape) > 16 or min(shape) < 1 or max(shape) > 32:
        raise ValueError("expected 1..16 dimensions of length 1..32")
    size = reduce(lambda a, b: a*b, shape)
    if size > 4096:
        raise ValueError("grid too large")
    vals = [_exact(x) for x in islice(values, size + 1)]
    if len(vals) != size:
        raise ValueError("need exactly one value at each grid point")
    table = dict(zip(product(*map(range, shape)), vals))
    # Apply the inverse of each univariate evaluation map, one axis at a time.
    for axis, width in enumerate(shape):
        for key in [k for k in table if k[axis] == 0]:
            keys = [key[:axis]+(i,)+key[axis+1:] for i in range(width)]
            row = [table[k] for k in keys]
            coeff = [Fraction(0)] * width
            basis = [Fraction(1)]  # binomial(x, j) in ascending powers
            for j in range(width):
                for k, v in enumerate(basis):
                    coeff[k] += row[0] * v
                row = [b-a for a, b in zip(row, row[1:])]
                basis = [(a-j*b)/(j+1) for a, b in zip([0]+basis, basis+[0])]
            table.update(zip(keys, coeff))
    return {k: v for k, v in table.items() if v}


@dataclass(frozen=True)
class Candidate:
    method: str
    bits: int
    nodes: int
    bound: Fraction
    cut: tuple[int, ...] = ()
    products: int = 0
    residual_terms: int = 0
    order: tuple[int, ...] = ()
    normalize: bool = False
    graph_bits: int = 0
    math_bits: int = 0
    definition_bits: int = 0
    calls: int = 0
    score: float = 0.0


@dataclass
class Compilation:
    graph: FiniteMathGraph
    code: str
    chosen: Candidate
    best_by_method: dict[str, Candidate]
    codes_by_method: dict[str, str]
    ranks: dict[tuple[int, ...], int]
    candidates: int
    language: str
    probabilities: dict[str, float]
    expected_graph_bits: float
    expected_math_bits: float


def decode_written(code, language):
    if language == "native":
        return decode_program(code)
    if language in ("core", "learn"):
        return decode_library(code)
    if language == "hierarchy":
        from .polynomial_hierarchy import decode_hierarchy
        return decode_hierarchy(code)
    raise ValueError("unknown polynomial language")


_ZERO = ("const", Fraction(0))
_ONE = ("const", Fraction(1))


def _add(x, y):
    return y if x == _ZERO else x if y == _ZERO else ("add", x, y)


def _scale(c, x):
    if not c:
        return _ZERO
    if c == 1:
        return x
    if x[0] == "const":
        return ("const", c*x[1])
    if x[0] == "scale":
        return _scale(c*x[1], x[2])
    return ("scale", c, x)


def _mul(x, y):
    if x[0] == "const":
        return _scale(x[1], y)
    if y[0] == "const":
        return _scale(y[1], x)
    return ("square", x) if x == y else ("mul", x, y)


def _power(i, k):
    if k == 1:
        return ("var", i)
    half = _power(i, k//2)
    even = ("square", half)
    return _mul(even, ("var", i)) if k % 2 else even


def _direct(poly):
    out = _ZERO
    for exps, c in sorted(poly.items()):
        term = _ONE
        for i, k in enumerate(exps):
            if k:
                term = _mul(term, _power(i, k))
        out = _add(out, _scale(c, term))
    return out


def _content(poly):
    num = gcd(*(c.numerator for c in poly.values()))
    den = lcm(*(c.denominator for c in poly.values()))
    return Fraction(num if poly[min(poly)] > 0 else -num, den)


def _horner(poly, order, normalize):
    if not poly:
        return _ZERO
    if not order or len(poly) == 1:
        return _direct(poly)
    i, tail = order[0], order[1:]
    c = _content(poly) if normalize else Fraction(1)
    groups = {}
    for m, a in poly.items():
        base = m[:i]+(0,)+m[i+1:]
        groups.setdefault(m[i], {})[base] = a/c if c != 1 else a
    out, prev = _ZERO, None
    for k in sorted(groups, reverse=True):
        if prev is not None:
            out = _mul(out, _power(i, prev-k))
        out = _add(out, _horner(groups[k], tail, normalize))
        prev = k
    if prev:
        out = _mul(out, _power(i, prev))
    return _scale(c, out)


def _emit(expr, d):
    nodes, seen = [], {}

    def visit(term):
        op = term[0]
        var = term[1] if op == "var" else None
        q = term[1] if op in ("const", "scale") else None
        args = () if op in ("var", "const") else tuple(visit(t) for t in term[2 if op == "scale" else 1:])
        if op in ("add", "mul"):
            args = tuple(sorted(args))
        key = (op, args, var, q)
        if key not in seen:
            j = len(nodes)
            coeff = FiniteRational(q.numerator, q.denominator) if q is not None else None
            nodes.append(GraphOpNode(j, op, args, coeff=coeff, var_idx=var))
            seen[key] = j
        return seen[key]

    root = visit(expr)
    return _graph(d, nodes, root, 0)


def _eliminate(poly, cut):
    """Yield a rank-one term and the exact residual after each rational pivot."""
    matrix = {}
    for m, c in poly.items():
        a = tuple(k if i in cut else 0 for i, k in enumerate(m))
        b = tuple(x-y for x, y in zip(m, a))
        matrix[a, b] = c
    while matrix:
        i, j = min(matrix)
        pivot = matrix[i, j]
        left = {a: v for (a, b), v in matrix.items() if b == j}
        right = {b: v/pivot for (a, b), v in matrix.items() if a == i}
        for a, u in left.items():
            for b, v in right.items():
                value = matrix.get((a, b), 0) - u*v
                if value:
                    matrix[a, b] = value
                else:
                    matrix.pop((a, b), None)
        residual = {tuple(x+y for x, y in zip(a, b)): v
                    for (a, b), v in matrix.items()}
        yield left, right, residual


def _norm(poly):
    return sum(map(abs, poly.values()), Fraction(0))


def compile_polynomial(coefficients: Mapping | FiniteMathGraph, n_inputs=None, *,
                       tolerance=0, search_splits=True, max_orders=24,
                       graph_weight=1.0, math_weight=1.0, temperature=0.0,
                       sample_seed=None, max_bits=None, language="native",
                       definition_weight=1., max_definitions=2, beam_width=8) -> Compilation:
    """Compile exponent tuples -> rationals, or recompile a SAN operator DAG.

    Compare program bits. For nonzero tolerance, the guarantee is in exact
    arithmetic on [-1,1]^d only. The zero polynomial needs an explicit arity
    if the coefficient mapping is empty. Exhaustive cuts, bounded Horner orders.
    Weights price wiring and mathematical operators/literals during search.
    max_bits always constrains the actual program. Positive temperature gives
    a distribution on unique programs. A seed opts into sampling one of them.
    The hierarchy language mines a fixed input DAG or the neutral native winner
    from a polynomial. Reprice an existing catalogue with analyse_subgraphs.
    """
    if language not in ("native", "core", "learn", "hierarchy"):
        raise ValueError("unknown polynomial language")
    if language != "hierarchy" and (definition_weight, max_definitions, beam_width) != (1, 2, 8):
        raise ValueError("definition options require language='hierarchy'")
    for w in (graph_weight, math_weight, temperature, definition_weight):
        if isinstance(w, bool) or not isinstance(w, Real) or not isfinite(w) or w < 0:
            raise ValueError("weights and temperature must be finite and nonnegative")
    if graph_weight == math_weight == 0:
        raise ValueError("need a positive weight")
    if sample_seed is not None and not temperature:
        raise ValueError("sampling requires positive temperature")
    if max_bits is not None:
        max_bits = _nat(max_bits)
    source = coefficients if isinstance(coefficients, FiniteMathGraph) else None
    if language == "hierarchy":
        from .polynomial_hierarchy import analyse_subgraphs
        if _exact(tolerance):
            raise ValueError("hierarchical conversion requires exact arithmetic")
        base = None
        if source is None:
            base = compile_polynomial(coefficients, n_inputs, search_splits=search_splits,
                                      max_orders=max_orders)
            source = base.graph
        if n_inputs is not None and n_inputs != source.n_inputs:
            raise ValueError("arity mismatch")
        cat = analyse_subgraphs(source, max_definitions=max_definitions, beam_width=beam_width)
        choices = {}
        for f in cat.forms:
            if max_bits is not None and f.bits > max_bits:
                continue
            score = f.price(graph_weight, math_weight, definition_weight)
            if not isfinite(score):
                raise ValueError("weighted cost overflow")
            choices[f.code] = Candidate(f"depth_{f.depth}", f.bits, len(cat.source.nodes),
                                        Fraction(0), graph_bits=f.graph_bits, math_bits=f.math_bits,
                                        definition_bits=f.definition_bits, calls=f.calls, score=score)
        if not choices:
            raise ValueError("no generated program within the actual bit budget")
        code = cat.select(graph_weight=graph_weight, math_weight=math_weight,
                          definition_weight=definition_weight, max_bits=max_bits).code
        code, probabilities = _sample(choices, code, temperature, sample_seed)
        graph = decode_written(code, language)
        if (graph.n_inputs, graph.nodes, graph.root_id) != (
                cat.source.n_inputs, cat.source.nodes, cat.source.root_id):
            raise ArithmeticError("hierarchical write changed the source graph")
        graph.target_er = 0.
        best, codes = {}, {}
        for word, item in sorted(choices.items(), key=lambda kv: (kv[1].score, kv[1].bits)):
            best.setdefault(item.method, item)
            codes.setdefault(item.method, word)
        return Compilation(graph, code, choices[code], best, codes, base.ranks if base else {},
                           len(cat.forms)+(base.candidates if base else 0), language, probabilities,
                           fsum(p*choices[c].graph_bits for c,p in probabilities.items()),
                           fsum(p*choices[c].math_bits for c,p in probabilities.items()))
    if source is not None:
        if n_inputs is not None and n_inputs != source.n_inputs:
            raise ValueError("arity mismatch")
        n_inputs = source.n_inputs
        coefficients = expand_polynomial(source)
    if n_inputs is None:
        n_inputs = len(next(iter(coefficients), ()))
    d, eps, limit = _nat(n_inputs), _exact(tolerance), _nat(max_orders)
    if not 1 <= d <= 16 or eps < 0 or not 1 <= limit <= 720:
        raise ValueError("require 1..16 inputs, nonnegative tolerance and 1..720 orders")
    poly = {}
    for key, value in coefficients.items():
        key, c = tuple(map(_nat, key)), _exact(value)
        if len(key) != d or sum(key) > 64:
            raise ValueError("arity mismatch or degree above 64")
        if c:
            poly[key] = c
    active = tuple(i for i in range(d) if any(k[i] for k in poly))
    if len(poly) > 256 or len(active) > 6:
        raise ValueError("small compiler supports <=256 terms and <=6 active variables")

    best, codes = {}, {}
    ranks = {}
    options = {}
    count = 0

    def cost(x):
        return (x.score, x.bits, x.bound, x.nodes)

    def consider(method, graph, bound=Fraction(0), *, lowered=False, **metadata):
        nonlocal count
        if language == "native":
            programs = [(*program_parts(graph), 0, 0)]
        else:
            # A decoded core DAG already has an instruction order. Re-traversing
            # it in reverse operand order can oscillate at fixed prices (PG-02).
            if not lowered:
                graph = lower(graph)
            programs = library_options(graph)
            if language == "core":
                programs = islice(programs, 1)
        for bits, g, m, definition, calls in programs:
            count += 1
            if max_bits is not None and len(bits) > max_bits:
                continue
            score = float(graph_weight)*g + float(math_weight)*m
            if not isfinite(score):
                raise ValueError("weighted cost overflow")
            item = Candidate(method, len(bits), len(graph.nodes), bound, **metadata,
                             graph_bits=g, math_bits=m, definition_bits=definition,
                             calls=calls, score=score)
            if method not in best or cost(item) < cost(best[method]):
                best[method] = item
                codes[method] = bits
            options.setdefault(bits, item)

    if source is not None and language == "native":
        consider("input", source)
    consider("direct", _emit(_direct(poly), d))
    # Try most frequent variable first. Exhaust all orders through d=4 by default.
    order = tuple(sorted(active, key=lambda i: (-sum(k[i] > 0 for k in poly), i)))
    for perm in islice(permutations(order), limit):
        for norm in (False, True):
            expr = _horner(poly, perm, norm)
            consider("horner_content" if norm else "horner", _emit(expr, d),
                     order=perm, normalize=norm)
    if eps and _norm(poly) <= eps:
        consider("zero", _emit(_ZERO, d), _norm(poly))

    if search_splits and len(active) > 1:
        # Include the first active variable on the left to quotient A|B vs B|A.
        for mask in range(2**(len(active)-1)-1):
            cut = (active[0],) + tuple(i for j, i in enumerate(active[1:]) if mask >> j & 1)
            left_order = tuple(i for i in order if i in cut)
            right_order = tuple(i for i in order if i not in cut)
            rows = {tuple(k[i] for i in left_order) for k in poly}
            cols = {tuple(k[i] for i in right_order) for k in poly}
            if len(rows)*len(cols) > 256:
                raise ValueError("split exceeds 256 cells, use search_splits=False")
            partial = {False: _ZERO, True: _ZERO}
            for r, (left, right, residual) in enumerate(_eliminate(poly, cut), 1):
                ranks[cut] = r
                bound = _norm(residual) if eps else None
                for norm in (False, True):
                    a = _horner(left, left_order, norm)
                    b = _horner(right, right_order, norm)
                    partial[norm] = _add(partial[norm], _mul(a, b))
                    tail = _horner(residual, order, norm)
                    meta = dict(cut=cut, products=r, residual_terms=len(residual),
                                order=order, normalize=norm)
                    consider("residual" if residual else "full",
                             _emit(_add(partial[norm], tail), d), **meta)
                    if residual and eps and bound <= eps:
                        consider("truncate", _emit(partial[norm], d), bound, **meta)

    # Prefer a regenerated route on exact ties, even when given a previous answer.
    if source is not None and language in ("core", "learn"):
        consider("input", source, lowered=all(n.op in ("var", "const", "add", "mul")
                                              for n in source.nodes))

    # Certify the program the receiver actually reconstructs, independently
    # of the generator's expression, estimated costs or rank.
    if not options:
        raise ValueError("no generated program within the actual bit budget")
    code = min(options, key=lambda c: cost(options[c]))
    # Inlining can expose a cheaper operand order for the same unary body
    # (PG-02, seed 73559). Take strict improvements before returning a winner.
    # Retain the incumbent throughout, so a change of order cannot oscillate.
    if language == "learn" and not temperature:
        for _ in range(4):
            item = options[code]
            if not item.calls:
                break
            consider(item.method, decode_library(code), item.bound, lowered=True, cut=item.cut,
                     products=item.products, residual_terms=item.residual_terms,
                     order=item.order, normalize=item.normalize)
            better = min(options, key=lambda c: cost(options[c]))
            if better == code:
                break
            code = better
    code, probabilities = _sample(options, code, temperature, sample_seed)
    winner = options[code]
    graph = decode_written(code, language)
    actual = expand_polynomial(graph)
    error = sum((abs(poly.get(m, 0) - actual.get(m, 0))
                 for m in set(poly) | set(actual)), Fraction(0))
    if error != winner.bound or error > eps:
        raise ArithmeticError("decoded program failed the coefficient certificate")
    graph.target_er = float(eps)
    return Compilation(graph, code, winner, best, codes, ranks, count,
                       language, probabilities,
                       fsum(p*options[c].graph_bits for c, p in probabilities.items()),
                       fsum(p*options[c].math_bits for c, p in probabilities.items()))


def _sample(options, code, temperature, sample_seed):
    if not temperature:
        return code, {code: 1.0}
    offset = options[code].score
    mass = {c: 2.0**((offset-v.score)/temperature) for c, v in options.items()}
    z = fsum(mass.values())
    if sample_seed is not None:
        code = Random(_nat(sample_seed)).choices(list(mass), weights=list(mass.values()))[0]
    return code, {c: v/z for c, v in mass.items()}
