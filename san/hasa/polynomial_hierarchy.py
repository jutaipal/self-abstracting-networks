"""Paid, nonrecursive definitions that can call earlier graph definitions.

The catalogue is independent of prices. Repricing a catalogue does no mining.
All lengths use polynomial_codec, including target IDs for multi-body calls.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import permutations, product
from math import isfinite

from .math_graph_projector import FiniteMathGraph, GraphOpNode
from .polynomial_codec import _graph, _nat, _ratio, _read_program, program_parts
from .polynomial_library import _Builder, lower


def _slice(graph, root, ports=(), replacements=None, target=None):
    """Copy a cone in topological order, stopping at named ports or matches."""
    ports = tuple(ports)
    if len(set(ports)) != len(ports):
        raise ValueError("duplicate port")
    pins = {p: i for i, p in enumerate(ports)}
    kept, todo = {}, [root]
    while todo:
        i = todo.pop()
        if i in kept:
            continue
        if _nat(i) >= len(graph.nodes) or graph.nodes[i].node_id != i:
            raise ValueError("invalid node ID")
        node = graph.nodes[i]
        if i in pins:
            node = GraphOpNode(i, "var", var_idx=pins[i])
        elif replacements and i in replacements:
            node = GraphOpNode(i, "call", replacements[i], var_idx=target)
        elif pins and node.op == "var":
            raise ValueError("explicit ports must cut every path to a variable")
        if any(_nat(j) >= i for j in node.inputs):
            raise ValueError("non-topological input")
        kept[i] = node
        todo.extend(node.inputs)
    if not pins.keys() <= kept.keys():
        raise ValueError("unreachable port")
    order = sorted(kept)
    remap = {j: i for i, j in enumerate(order)}
    nodes = [replace(kept[j], node_id=remap[j],
                     inputs=tuple(remap[k] for k in kept[j].inputs)) for j in order]
    return _graph(len(ports) or graph.n_inputs, nodes, remap[root], 0)


def _canonical(graph):
    """Stable numbering after inlining, insensitive to operand order and node IDs."""
    levels, heights = {}, []
    for i, n in enumerate(graph.nodes):
        h = 1 + max((heights[j] for j in n.inputs), default=-1)
        heights.append(h)
        levels.setdefault(h, []).append(i)
    b, mapped = _Builder(), {}
    for layer in levels.values():
        keys = {}
        for i in layer:
            n = graph.nodes[i]
            inputs = tuple(sorted(mapped[j] for j in n.inputs))
            q = _ratio(n) if n.op == "const" else None
            keys[i] = n.op, inputs, n.var_idx, q
        for i in sorted(layer, key=keys.get):
            mapped[i] = b.put(*keys[i])
    return _graph(graph.n_inputs, b.nodes, mapped[graph.root_id], 0)


def extract_subgraph(graph, root=None, *, ports=()):
    """Select an original SAN node. Optional ordered boundary nodes become x0, x1, ...

    With no ports the original input coordinates are retained. With ports the
    result describes the local map conditional on those intermediate values.
    """
    if graph.kind != "operator_dag" or graph.smooth_residual_leaf is not None:
        raise ValueError("expected an operator DAG")
    part = _slice(graph, graph.root_id if root is None else root, ports)
    return _canonical(lower(part))


def _expand(blocks):
    """Expand with memoised arithmetic nodes and a bounded number of substitutions."""
    b = _Builder()
    work = 0

    def inline(block, args=None):
        nonlocal work
        work += len(block.nodes)
        if work > 100000:
            raise ValueError("too many instructions after expansion")
        ids = []
        for n in block.nodes:
            inputs = tuple(ids[j] for j in n.inputs)
            if n.op == "call":
                i = inline(blocks[n.var_idx], inputs)
            elif n.op == "var" and args is not None:
                i = args[n.var_idx]
            else:
                q = _ratio(n) if n.op == "const" else None
                i = b.put(n.op, inputs, n.var_idx, q)
            ids.append(i)
        return ids[block.root_id]

    main = blocks[-1]
    root = inline(main)
    return _canonical(_graph(main.n_inputs, b.nodes, root, 0))


def _read_blocks(bits):
    if not isinstance(bits, str) or "0" not in bits:
        raise ValueError("missing definition count")
    k = bits.index("0")
    if k > 4 or bits[:k] != "1"*k:
        raise ValueError("invalid or excessive definition count")
    blocks, arities = [], []
    rest = bits[k+1:]
    for i in range(k+1):
        block, rest = _read_program(rest, call_arities=arities)
        if i < k and block.n_inputs not in (1, 2):
            raise ValueError("definition requires one or two arguments")
        if any(n.op in ("scale", "square") for n in block.nodes):
            raise ValueError("unlowered instruction")
        if len(_slice(block, block.root_id).nodes) != len(block.nodes):
            raise ValueError("unused instructions")
        blocks.append(block)
        arities.append(block.n_inputs)
    used = {n.var_idx for block in blocks for n in block.nodes if n.op == "call"}
    if rest or used != set(range(k)):
        raise ValueError("trailing bits or unused definitions")
    return blocks


def decode_hierarchy(bits):
    """Read a self-contained program with only backward calls into the dictionary."""
    graph = _expand(_read_blocks(bits))
    graph.two_part_mdl_bits = len(bits)
    return graph


def _patterns(main, max_body_ops):
    """Enumerate small one- and two-port cuts. Compare topology with exact bindings."""
    cuts, intern, matches = [], {}, {}
    for root, n in enumerate(main.nodes):
        choices = {frozenset([root])}
        if n.op == "const":
            choices.add(frozenset())
        elif n.inputs:
            for inputs in product(*(cuts[j] for j in n.inputs)):
                boundary = frozenset().union(*inputs)
                if len(boundary) <= 2:
                    choices.add(boundary)
        cuts.append(choices)
        for ports in sorted((tuple(sorted(s)) for s in choices if s and root not in s)):
            # Repeated occurrences of a port share a label. A separate permutation
            # of two ports is necessary for x*x+y to match v+u*u with binding (u,v).
            cone, todo = set(), [root]
            while todo and len(cone) <= max_body_ops:
                j = todo.pop()
                if j not in cone and j not in ports:
                    cone.add(j)
                    todo.extend(main.nodes[j].inputs)
            if len(cone) > max_body_ops or len(cone) < 2:
                continue
            if any(main.nodes[j].op == "var" for j in cone):
                continue
            if not set(ports) <= {v for j in cone for v in main.nodes[j].inputs}:
                continue
            forms = []
            for binding in permutations(ports):
                tags = {j: -1-i for i, j in enumerate(binding)}
                for j in sorted(cone):
                    nd = main.nodes[j]
                    args = tuple(tags[a] for a in nd.inputs)
                    if nd.op in ("add", "mul"):
                        args = tuple(sorted(args))
                    key = nd.op, args, nd.coeff, nd.var_idx
                    tags[j] = intern.setdefault(key, len(intern))
                forms.append((tags[root], binding))
            tag, binding = min(forms)
            matches.setdefault(tag, {}).setdefault(root, binding)
    for bindings in matches.values():
        if len(bindings) >= 2:
            yield bindings


@dataclass(frozen=True)
class GraphForm:
    code: str
    graph_bits: int
    math_bits: int
    definition_bits: int
    definition_graph_bits: int
    definitions: int
    depth: int
    calls: int
    body_bits: tuple[int, ...]
    sites: tuple[tuple[tuple[int, tuple[int, ...]], ...], ...]

    @property
    def bits(self):
        return len(self.code)

    def price(self, graph_weight=1., math_weight=1., definition_weight=1.):
        gd = self.definition_graph_bits
        md = self.definition_bits - gd
        return (graph_weight*(self.graph_bits-gd + definition_weight*gd)
                + math_weight*(self.math_bits-md + definition_weight*md))

    def inspect(self):
        """Return local block IDs, ordered bindings and the body used at each call."""
        return [dict(block=i, bits=block.two_part_mdl_bits, arity=block.n_inputs,
                     root=block.root_id,
                     instructions=[(n.op, n.inputs, n.var_idx,
                                    n.coeff.to_str() if n.coeff else None)
                                   for n in block.nodes])
                for i, block in enumerate(_read_blocks(self.code))]


def _form(blocks, sites):
    k = len(blocks)-1
    code = "1"*k + "0"
    graph_bits, math_bits, calls = len(code), 0, 0
    costs, depths, arities = [], [], []
    for block in blocks:
        part, g, m = program_parts(block, call_arities=arities)
        code += part
        graph_bits += g
        math_bits += m
        costs.append(len(part))
        targets = [n.var_idx for n in block.nodes if n.op == "call"]
        calls += len(targets)
        depths.append(1 + max((depths[t] for t in targets), default=0))
        arities.append(block.n_inputs)
    return GraphForm(code, graph_bits, math_bits, sum(costs[:-1]), graph_bits-(k+1)-g, k,
                     depths[-1]-1, calls, tuple(costs[:-1]), sites)


@dataclass(frozen=True)
class GraphCatalogue:
    source: FiniteMathGraph
    forms: tuple[GraphForm, ...]

    def select(self, *, graph_weight=1., math_weight=1., definition_weight=1.,
               max_bits=None, max_depth=None, max_definitions=None):
        """Reprice the same inventory. A definition weight of one is neutral.

        Other values multiply the wiring and operator prices inside definitions.
        The main program, dictionary count and hard budget remain undiscounted.
        """
        weights = graph_weight, math_weight, definition_weight
        if any(not isfinite(w) or w < 0 for w in weights) or graph_weight == math_weight == 0:
            raise ValueError("invalid price")
        for cap in (max_bits, max_depth, max_definitions):
            if cap is not None:
                _nat(cap)
        eligible = [f for f in self.forms if
                    (max_bits is None or f.bits <= max_bits) and
                    (max_depth is None or f.depth <= max_depth) and
                    (max_definitions is None or f.definitions <= max_definitions)]
        if not eligible:
            raise ValueError("no form within the specified limits")

        def key(f):
            score = f.price(*weights)
            if not isfinite(score):
                raise ValueError("weight overflow")
            return score, f.bits, f.definitions, f.code

        return min(eligible, key=key)

    def convert(self, **prices):
        """Return the selected description and its checked executable expansion."""
        form = self.select(**prices)
        graph = decode_hierarchy(form.code)
        if (self.source.n_inputs, self.source.nodes, self.source.root_id) != (
                graph.n_inputs, graph.nodes, graph.root_id):
            raise ArithmeticError("definition substitution changed the arithmetic DAG")
        return form, graph


def analyse_subgraphs(graph, root=None, *, ports=(), max_definitions=2,
                      beam_width=8, max_body_ops=16):
    """Mine a finite catalogue, optionally local to a root and an ordered cut.

    Expand the shortest beam_width parents at each level, even when they are
    more expensive than their parent. Keep all generated candidates for pricing.
    Definition sites are local (root, argument nodes) in the parent main block.
    """
    if not (0 <= _nat(max_definitions) <= 4 and 1 <= _nat(beam_width) <= 128
            and 2 <= _nat(max_body_ops) <= 64):
        raise ValueError("invalid enumeration limits")
    source = extract_subgraph(graph, root, ports=ports)
    if len(source.nodes) > 256:
        raise ValueError("choose a subgraph with at most 256 lowered nodes")
    inline = _form((source,), ())
    forms = {inline.code: inline}
    beam = [(inline, (source,))]
    for _ in range(max_definitions):
        new = []
        for parent, blocks in beam:
            main, target = blocks[-1], len(blocks)-1
            for bindings in _patterns(main, max_body_ops):
                first = min(bindings)
                body = _slice(main, first, bindings[first])
                caller = _slice(main, main.root_id, replacements=bindings, target=target)
                if sum(n.op == "call" and n.var_idx == target for n in caller.nodes) < 2:
                    continue
                parts = blocks[:-1]+(body, caller)
                sites = parent.sites+(tuple(sorted(bindings.items())),)
                candidate = _form(parts, sites)
                if candidate.code not in forms:
                    forms[candidate.code] = candidate
                    new.append((candidate, parts))
        beam = sorted(new, key=lambda pair: (pair[0].bits, pair[0].code))[:beam_width]
        if not beam:
            break
    return GraphCatalogue(source, tuple(forms.values()))
