"""Optional one-definition graph language on a common arithmetic basis.

Both sources (formula or existing graph) lower to var/const/add/mul. A learned
unary primitive is encoded once as an ordinary graph, with no free definitions.
"""
from __future__ import annotations

from .math_graph_projector import FiniteRational, GraphOpNode
from .polynomial_codec import _graph, _ratio, _read_program, decode_program, program_parts


class _Builder:
    def __init__(self):
        self.nodes = []
        self.memo = {}

    def put(self, op, args=(), var=None, q=None):
        if op in ("add", "mul"):
            args = tuple(sorted(args))
        key = op, args, var, q
        if key not in self.memo:
            i = len(self.nodes)
            c = None if q is None else FiniteRational(q.numerator, q.denominator)
            self.nodes.append(GraphOpNode(i, op, args, var_idx=var, coeff=c))
            self.memo[key] = i
        return self.memo[key]

    def copy(self, graph, *, arg=None, definition=None, pattern=None, signatures=None):
        # Copy only reachable nodes. A call cuts off traversal of its body.
        mapped = {}
        stack = [graph.root_id]
        while stack:
            i = stack[-1]
            nd = graph.nodes[i]
            if i in mapped:
                stack.pop()
                continue
            # The same anonymous tree may bind two distinct input ports.
            # Matching x*x must never rewrite x*y to a unary call.
            if (pattern is not None and signatures[i][0] == pattern
                    and len(signatures[i][1]) == 1):
                x = self.put("var", var=next(iter(signatures[i][1])))
                mapped[i] = self.put("call", (x,))
                continue
            missing = [j for j in nd.inputs if j not in mapped]
            if missing:
                stack.extend(missing)
                continue
            inputs = tuple(mapped[j] for j in nd.inputs)
            if nd.op == "var":
                new = self.put("var", var=nd.var_idx) if arg is None else arg
            elif nd.op == "const":
                new = self.put("const", q=_ratio(nd))
            elif nd.op == "square":
                new = self.put("mul", inputs*2)
            elif nd.op == "scale":
                new = self.put("mul", inputs+(self.put("const", q=_ratio(nd)),))
            elif nd.op == "call":
                new = self.copy(definition, arg=inputs[0])
            else:
                new = self.put(nd.op, inputs)
            mapped[i] = new
        return mapped[graph.root_id]


def lower(graph):
    """Expand scale and square, sharing constants and identical operations."""
    program_parts(graph)
    b = _Builder()
    root = b.copy(graph)
    return _graph(graph.n_inputs, b.nodes, root, 0)


def _patterns(graph):
    # Structural IDs ignore the name of a single input but retain all constants.
    table, signatures, groups = {}, [], {}
    for nd in graph.nodes:
        args = tuple(sorted(signatures[j][0] for j in nd.inputs))
        ports = (frozenset([nd.var_idx]) if nd.op == "var" else
                 frozenset().union(*(signatures[j][1] for j in nd.inputs)))
        key = nd.op, args, nd.coeff
        tag = table.setdefault(key, len(table))
        signatures.append((tag, ports))
        if len(ports) == 1 and args:
            groups.setdefault(tag, []).append(nd.node_id)
    return signatures, groups


def library_options(graph, *, include_singletons=False):
    """Yield (code, wiring, math, definition length, calls) for a lowered graph."""
    if any(n.op not in ("var", "const", "add", "mul") for n in graph.nodes):
        raise ValueError("lower the graph before mining")
    code, wiring, math = program_parts(graph)
    yield "0"+code, wiring+1, math, 0, 0
    signatures, groups = _patterns(graph)
    for pattern, occurrences in groups.items():
        if len(occurrences) < 2 and not include_singletons:
            continue
        b = _Builder()
        subgraph = _graph(graph.n_inputs, graph.nodes, occurrences[0], 0)
        root = b.copy(subgraph, arg=b.put("var", var=0))
        body, bg, bm = program_parts(_graph(1, b.nodes, root, 0))
        w = _Builder()
        root = w.copy(graph, pattern=pattern, signatures=signatures)
        main, mg, mm = program_parts(_graph(graph.n_inputs, w.nodes, root, 0), allow_calls=True)
        yield "1"+body+main, 1+bg+mg, bm+mm, len(body), sum(n.op == "call" for n in w.nodes)


def decode_library(bits):
    """Restore a normal SAN graph by exact substitution of the paid definition."""
    if bits.startswith("0"):
        graph = decode_program(bits[1:])
    elif bits.startswith("1"):
        body, rest = _read_program(bits[1:])
        caller, tail = _read_program(rest, allow_calls=True)
        calls = sum(n.op == "call" for n in caller.nodes)
        if body.n_inputs != 1 or tail or not calls:
            raise ValueError("invalid library or unused definition")
        if calls * len(body.nodes) > 100000:
            raise ValueError("library expansion budget exceeded")
        b = _Builder()
        root = b.copy(caller, definition=body)
        graph = _graph(caller.n_inputs, b.nodes, root, 0)
    else:
        raise ValueError("missing library header")
    graph.two_part_mdl_bits = len(bits)
    return graph
