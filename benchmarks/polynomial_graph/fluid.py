"""Inspect weights, the definition bill and H-ASA's independent confirmation gate."""
import json
from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np

from san.hasa import (
    HASAOrchestrator, MissionSpec, PolynomialGraphWorker, compile_polynomial, expand_polynomial,
)
from san.hasa.polynomial_library import library_options, decode_library


def reuse():
    for different in (False, True):
        for d in range(1, 7):
            # One common polynomial or different coefficients at every site.
            p = {tuple(k if i == j else 0 for i in range(d)): c + 7*j*int(different)
                 for j in range(d) for k, c in ((2, 3), (4, 5), (7, 1))}
            kw = dict(search_splits=False, max_orders=1)
            base = compile_polynomial(p, language="core", **kw)
            learned = compile_polynomial(p, language="learn", **kw)
            assert expand_polynomial(learned.graph) == p
            options = []
            for code, g, m, definition, calls in library_options(base.graph, include_singletons=True):
                assert expand_polynomial(decode_library(code)) == p
                options.append(dict(bits=g+m, definition=definition, calls=calls))
            # Hypothetical side information. Compare with a preinstalled definition
            # of the entire one-variable calculation when it recurs identically.
            whole = max(options, key=lambda x: x["definition"])
            yield dict(distinct=different, inputs=d, core=len(base.code),
                       paid=len(learned.code), definition=learned.chosen.definition_bits,
                       calls=learned.chosen.calls, code=learned.code,
                       largest_body=whole["definition"], largest_calls=whole["calls"],
                       largest_paid=whole["bits"], largest_free=whole["bits"]-whole["definition"])


def mission():
    # Hand-selected crossover example. The solver gets only the four training values.
    X = np.array(list(product(range(2), repeat=2)))
    def y(x):
        return x[:, 0]*(3+15*x[:, 1])
    rng = np.random.default_rng(721)
    S = rng.uniform(-1, 1, size=(64, 2))
    C = rng.uniform(-2, 2, size=(128, 2))
    T = rng.uniform(2, 4, size=(256, 2))
    sets = [set(map(tuple, a)) for a in (X, S, C, T)]
    assert sum(map(len, sets)) == len(set.union(*sets))
    truth = tuple(y(X))
    for labels in sorted(set(permutations(truth))):
        # Null diagnostics reassign only training labels, keeping confirm truth fixed.
        for w in ([0, 0.125, 0.16, 1/6, 0.18, 0.25, 0.5, 1, 2, 8] if labels == truth else [1]):
            worker = PolynomialGraphWorker((2, 2), graph_weight=w, math_weight=1, temperature=3)
            h = HASAOrchestrator(MissionSpec("price", "write a polynomial graph"),
                                 asa_worker=worker, X_train=X, y_train=labels,
                                 X_screen=S, y_screen=y(S), X_confirm=C, y_confirm=y(C))
            ev = h.run(max_cycles=1).evaluations[0]
            r = worker.last_compilation
            m = r.chosen
            assert ev.struct_bits_delta == len(r.code)
            test_error = abs(r.graph.eval_batch(T)-y(T))
            yield dict(train=list(map(int, labels)), truth=labels == truth, seed=721,
                       graph_weight=w, math_weight=1, temperature=3, code=r.code,
                       graph=m.graph_bits, math=m.math_bits, score=m.score, method=m.method,
                       expected_g=r.expected_graph_bits, expected_m=r.expected_math_bits,
                       probability=r.probabilities[r.code], gate_bits=ev.struct_bits_delta,
                       accepted=ev.accepted, net_bits=ev.net_mdl_gain_bits,
                       confirm_mae=ev.confirm_mae, proposal_test_max=float(test_error.max()),
                       proposal_test_mae=float(test_error.mean()))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions")
    result = dict(reuse=list(reuse()), missions=list(mission()))
    Path(sys.argv[1]).write_text(json.dumps(result, sort_keys=True, indent=1, allow_nan=False)+"\n")
