"""Independent exact generation and verification. Run from the repository root."""
import json
import platform
import resource
import sys
from dataclasses import asdict
from itertools import product
from math import prod
from random import Random
from statistics import median
from time import perf_counter_ns

import numpy as np

from san.hasa.polynomial_graph import (
    compile_polynomial, decode_program, encode_program, expand_polynomial, interpolate_grid,
)

GRID = list(product(range(3), repeat=4))
SEEDS = range(70101, 70109)


def cases(seed):
    rng = Random(seed)
    perm = rng.sample(range(4), 4)
    def block():
        return [rng.choice((-5, -3, -2, -1, 1, 2, 3, 5)) for _ in range(9)]

    def pair():
        a, b = block(), block()
        return [a[3*m[perm[0]]+m[perm[1]]] * b[3*m[perm[2]]+m[perm[3]]] for m in GRID]
    first, second = pair(), pair()
    altered = first.copy()
    altered[rng.randrange(len(GRID))] += 1
    shuffled = rng.sample(first, len(first))
    sparse = [0]*len(GRID)
    for i in rng.sample(range(len(GRID)), 4):
        sparse[i] = rng.choice((-2, 1, 3))
    for case, v in (("product", first), ("two", [a+b for a, b in zip(first, second)]),
                    ("exception", altered), ("permutation", shuffled), ("sparse", sparse)):
        yield case, {k: c for k, c in zip(GRID, v) if c}, perm


def evaluate(p, row):
    return sum(c*prod(x**k for x, k in zip(row, m)) for m, c in p.items())


def time_graph(g, X):
    g.eval_batch(X)
    times = []
    for _ in range(5):
        t = perf_counter_ns()
        for _ in range(5):
            g.eval_batch(X)
        times.append((perf_counter_ns()-t)/5)
    return median(times)


def run():
    rows, times = [], []
    for seed in SEEDS:
        for case, truth, perm in cases(seed):
            samples = [evaluate(truth, x) for x in GRID]
            start = perf_counter_ns()
            recovered = interpolate_grid((3,)*4, samples)
            dt_grid = perf_counter_ns() - start
            assert recovered == truth
            start = perf_counter_ns()
            control = compile_polynomial(recovered, 4, search_splits=False)
            dt_control = perf_counter_ns() - start
            start = perf_counter_ns()
            result = compile_polynomial(recovered, 4)
            dt_search = perf_counter_ns() - start
            assert len(result.code) <= len(control.code)
            assert all(result.codes_by_method[k] == code
                       for k, code in control.codes_by_method.items())
            # Unseen integer points, all outside [0,2]^4. No fitting after this line.
            rng = Random(seed + 411000)
            points = [tuple(rng.choice((-4,-3,-2,-1,3,4)) for _ in range(4))
                      for _ in range(128)]
            assert not set(GRID).intersection(points)
            y = np.array([evaluate(truth, x) for x in points])
            X = np.asarray(points, dtype=float)
            batch = np.tile(X, (32, 1))
            methods = {}
            runtime = {}
            for name, code in result.codes_by_method.items():
                graph = decode_program(code)
                assert expand_polynomial(graph) == truth and encode_program(graph) == code
                err = abs(graph.eval_batch(X) - y)
                m = result.best_by_method[name]
                # Keep the original pre-weight benchmark schema for byte-for-byte replay.
                original = {k: v for k, v in asdict(m).items()
                            if k in ("method", "bits", "nodes", "bound", "cut", "products",
                                     "residual_terms", "order", "normalize")}
                methods[name] = dict(**original, code=code, max_error=float(err.max()),
                                     rmse=float(np.mean(err**2)**0.5))
                runtime[name] = time_graph(graph, batch)
            rows.append(dict(seed=seed, case=case, perm=perm, values=samples,
                             ranks=[(k,v) for k,v in result.ranks.items()],
                             candidates=result.candidates, baseline=control.chosen.method,
                             selected=result.chosen.method, methods=methods))
            times.append(dict(case=case, seed=seed, interpolate_ns=dt_grid,
                              no_splits_ns=dt_control, search_ns=dt_search,
                              execute_ns_4096=runtime))
    return rows, dict(python=sys.version, numpy=np.__version__, system=platform.platform(),
                      peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      timing=times)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks require running without -O")
    rows, resources = run()
    with open(sys.argv[1], "w") as f:
        json.dump(rows, f, sort_keys=True, default=str, allow_nan=False, indent=1)
        f.write("\n")
    with open(sys.argv[2], "w") as f:
        json.dump(resources, f, indent=1, allow_nan=False)
        f.write("\n")
