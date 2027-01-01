"""A decodable program code for the rational fragment of FiniteMathGraph.

A codeword represents a function. Search history, error certificates and
measurements are deliberately separate. See benchmarks/polynomial_graph.
"""
from __future__ import annotations

import math
from fractions import Fraction
from numbers import Integral

from .math_graph_projector import FiniteMathGraph, FiniteRational, GraphOpNode

_ARITY = {"var": 0, "const": 0, "scale": 1, "square": 1, "add": 2, "mul": 2}
_OPS = tuple(_ARITY)
_CALL_OPS = _OPS + ("call",)


def _nat(n):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("expected a nonnegative integer")
    return int(n)


def _gamma(n):
    word = bin(_nat(n))[2:]
    if not n:
        raise ValueError("gamma requires a positive integer")
    return "0" * (len(word) - 1) + word


def _fixed(n, count):
    if _nat(n) >= count:
        raise ValueError("operand outside alphabet or forward reference")
    width = (count - 1).bit_length()
    return format(n, f"0{width}b") if width else ""


def _ratio(node):
    c = node.coeff
    if c is None:
        return Fraction(int(node.op == "scale"))
    if not isinstance(c.p, Integral) or not isinstance(c.q, Integral) or c.q <= 0:
        raise ValueError("invalid rational")
    return Fraction(int(c.p), int(c.q))


def program_parts(graph: FiniteMathGraph, *, allow_calls=False, call_arities=()) -> tuple[str, int, int]:
    """Return the actual code and its wiring and operator/literal bit counts."""
    if graph.kind != "operator_dag" or graph.smooth_residual_leaf is not None:
        raise ValueError("expected a polynomial operator DAG")
    d, n = _nat(graph.n_inputs), len(graph.nodes)
    ops = _CALL_OPS if allow_calls or call_arities else _OPS
    bits = [_gamma(d), _gamma(n)]
    math_bits = 3*n  # the opcode of each arithmetic or terminal node
    for i, node in enumerate(graph.nodes):
        # In a multi-definition caller the call's index selects an earlier body.
        # The original single-body codec has an implicit unary target.
        target = ""
        arity = _ARITY.get(node.op, 1)
        if node.op == "call" and call_arities:
            target = _fixed(node.var_idx, len(call_arities))
            arity = call_arities[node.var_idx]
        if (_nat(node.node_id) != i or node.op not in ops or arity != len(node.inputs)):
            raise ValueError("unsupported operator, arity or node numbering")
        bits.append(_fixed(ops.index(node.op), 8))
        bits.append(target)
        bits.extend(_fixed(j, i) for j in node.inputs)
        if node.op == "var":
            bits.append(_fixed(node.var_idx, d))
        elif node.op in ("const", "scale"):
            q = _ratio(node)
            bits.extend((str(int(q < 0)), _gamma(abs(q.numerator) + 1),
                         _gamma(q.denominator)))
            math_bits += 1 + len(bits[-2]) + len(bits[-1])
    bits.append(_fixed(graph.root_id, n))
    code = "".join(bits)
    return code, len(code) - math_bits, math_bits


def encode_program(graph: FiniteMathGraph) -> str:
    """Encode sequential topological IDs, including an explicit output ID."""
    return program_parts(graph)[0]


def _graph(d, nodes, root, length):
    # No samples are used to measure floating-point errors here.
    return FiniteMathGraph(
        kind="operator_dag", stage_tier="polynomial", n_inputs=d, nodes=nodes,
        root_id=root, max_fan_in=max(len(n.inputs) for n in nodes),
        target_er=math.nan, measured_max_err=math.nan, measured_rmse=math.nan,
        two_part_mdl_bits=length,
    )


def _read_program(bits: str, *, allow_calls=False, call_arities=()):
    if not isinstance(bits, str) or set(bits) - {"0", "1"}:
        raise ValueError("expected a bit string")
    pos = 0
    ops = _CALL_OPS if allow_calls or call_arities else _OPS

    def read(k):
        nonlocal pos
        if pos + k > len(bits):
            raise ValueError("truncated program")
        pos += k
        return int(bits[pos-k:pos] or "0", 2)

    def gamma():
        zeros = 0
        while read(1) == 0:
            zeros += 1
        return (1 << zeros) + read(zeros)

    def index(count):
        if not count:
            raise ValueError("missing operand")
        j = read((count - 1).bit_length())
        if j >= count:
            raise ValueError("invalid index")
        return j

    d, n = gamma(), gamma()
    if n > len(bits) // 3:
        raise ValueError("impossible node count")
    nodes = []
    for i in range(n):
        op = ops[index(len(ops))]
        target = index(len(call_arities)) if op == "call" and call_arities else None
        arity = call_arities[target] if target is not None else _ARITY.get(op, 1)
        inputs = tuple(index(i) for _ in range(arity))
        var = index(d) if op == "var" else target
        coeff = None
        if op in ("const", "scale"):
            negative, p, q = read(1), gamma() - 1, gamma()
            if (negative and not p) or math.gcd(p, q) != 1:
                raise ValueError("noncanonical rational")
            coeff = FiniteRational(-p if negative else p, q)
        nodes.append(GraphOpNode(i, op, inputs, coeff=coeff, var_idx=var))
    root = index(n)
    return _graph(d, nodes, root, pos), bits[pos:]


def decode_program(bits: str) -> FiniteMathGraph:
    """Read exactly one canonical program, rejecting invalid or trailing bits."""
    graph, suffix = _read_program(bits)
    if suffix:
        raise ValueError("trailing bits")
    return graph


def expand_polynomial(graph: FiniteMathGraph, *, max_terms=4096, max_degree=256):
    """Read back a polynomial over Q, rejecting unsupported graphs or large expansions."""
    encode_program(graph)  # validate operators and references before any expansion
    if graph.n_inputs > 256:
        raise ValueError("too many input variables to expand")
    zero = (0,) * graph.n_inputs
    values = []
    for node in graph.nodes:
        args = [values[j] for j in node.inputs]
        if node.op == "var":
            key = list(zero)
            key[node.var_idx] = 1
            p = {tuple(key): Fraction(1)}
        elif node.op == "const":
            p = {zero: _ratio(node)}
        elif node.op == "scale":
            c = _ratio(node)
            p = {m: c*v for m, v in args[0].items()}
        elif node.op == "add":
            p = args[0].copy()
            for m, v in args[1].items():
                p[m] = p.get(m, 0) + v
        else:
            p = {}
            if len(args[0]) * len(args[-1]) > max_terms * 16:
                raise ValueError("product expansion budget exceeded")
            for a, c in args[0].items():
                for b, v in args[-1].items():
                    m = tuple(x+y for x, y in zip(a, b))
                    if sum(m) > max_degree:
                        raise ValueError("degree budget exceeded")
                    p[m] = p.get(m, 0) + c*v
        p = {m: v for m, v in p.items() if v}
        if len(p) > max_terms or any(max(abs(v.numerator).bit_length(),
                                         v.denominator.bit_length()) > 8192 for v in p.values()):
            raise ValueError("polynomial expansion budget exceeded")
        values.append(p)
    return values[graph.root_id]
