"""Repeated conversion with exact checks, including reconstruction from bytes."""
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from san.hasa import compile_polynomial, expand_polynomial
from san.hasa.polynomial_codec import encode_program
from san.hasa.polynomial_hierarchy import analyse_subgraphs, decode_hierarchy
from .cases import example

SEEDS = range(72101, 72107)
CASES = ("nested", "changed", "flat", "none")
# A single price at a time on an unchanged inventory, including the reverse path.
PRICES = [(w, 1) for w in (1, .125, 8, .125, 1)] + [
    (1, d) for d in (0, 1, 2, 4, 8, 16, 8, 4, 2, 1, 0, 1)]


def exercise(g, seed, case):
    rng = np.random.default_rng(seed + 24000)
    X = rng.uniform(-1, 1, (128, g.n_inputs))
    truth = expand_polynomial(g)
    start = perf_counter_ns()
    cat = analyse_subgraphs(g)
    mine_ns = perf_counter_ns()-start
    assert expand_polynomial(cat.source) == truth
    # Verify every mined byte string, not just the winner.
    for form in cat.forms:
        decoded = decode_hierarchy(form.code)
        assert decoded.nodes == cat.source.nodes and decoded.root_id == cat.source.root_id
        assert decoded.n_inputs == g.n_inputs
        assert form.bits == form.graph_bits+form.math_bits == form.price()
    # Weight-independent structural ablations on the very same menu.
    controls = [cat.select(max_definitions=0), cat.select(max_definitions=1),
                cat.select(max_depth=1), cat.select()]
    assert all(a.bits >= b.bits for a, b in zip(controls, controls[1:]))
    traces, seen, visited = [], {}, {}
    start = perf_counter_ns()
    for w, d in PRICES:
        form, decoded = cat.convert(graph_weight=w, definition_weight=d)
        assert seen.setdefault((w, d), form.code) == form.code
        if form.code not in visited:
            assert expand_polynomial(decoded) == truth
            np.testing.assert_array_equal(decoded.eval_batch(X), g.eval_batch(X))
            visited[form.code] = len(visited)
        traces.append([w, d, visited[form.code], form.bits, form.depth, form.definition_bits])
    check_ns = perf_counter_ns()-start
    # Cold conversions deliberately discard the catalogue after each selection.
    # The input to each step is the previous decoded graph.
    cold = []
    graph = g
    start = perf_counter_ns()
    for w, d in ((1,1), (.125,1), (8,1), (1,8), (1,16), (1,1)):
        rebuilt = analyse_subgraphs(graph)
        f, graph = rebuilt.convert(graph_weight=w, definition_weight=d)
        assert f.code == seen[w,d]
        cold.append(visited[f.code])
    cold_ns = perf_counter_ns()-start
    row = dict(case=case, seed=seed, original=encode_program(g), inventory=len(cat.forms),
               inline=controls[0].bits, one=controls[1].bits, flat=controls[2].bits,
               nested=controls[3].bits, levels=controls[3].depth, traces=traces, cold=cold,
               programs=list(visited), sites=controls[3].sites, body_bits=controls[3].body_bits,
               selected_blocks=controls[3].inspect())
    return row, dict(case=case, seed=seed, mine_ns=mine_ns, warm_with_checks_ns=check_ns,
                     cold_ns=cold_ns)


def sweep():
    # Post hoc witness for a pure wiring/operation crossover.
    p = {(3, 0): 1, (0, 3): 1}
    g = compile_polynomial(p, search_splits=False).graph
    cat = analyse_subgraphs(g)
    codes = {}
    for i in range(100):
        price = (.125, 8)[i % 2]
        cat = analyse_subgraphs(g)
        f, g = cat.convert(graph_weight=price)
        assert expand_polynomial(g) == p
        assert codes.setdefault(price, f.code) == f.code
    return [dict(weight=w, code=c, graph=cat.select(graph_weight=w).graph_bits,
                 math=cat.select(graph_weight=w).math_bits) for w,c in codes.items()]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("use assertions")
    rows, times = [], []
    for seed in SEEDS:
        for case in CASES:
            row, timing = exercise(example(seed, case), seed, case)
            rows.append(row)
            times.append(timing)
            print(case, seed, row["inventory"], row["inline"], row["flat"], row["nested"], flush=True)
    for path, data in zip(sys.argv[1:3], [dict(rows=rows, sweep=sweep()), times]):
        Path(path).write_text(json.dumps(data, sort_keys=True, indent=1, allow_nan=False)+"\n")
