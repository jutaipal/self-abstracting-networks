"""Frozen graph pilot. The evaluator owns all hidden programs and test rows."""
import csv
import time
from pathlib import Path
import numpy as np
import solver

ROOT = Path(__file__).resolve().parent
CASES = (('switch', 4), ('switch', 6), ('switch', 8),
         ('single', 8), ('null', 8), ('commute', 8))
METHODS = ('full', 'meet', 'local', 'random')
V, A, F = 128, 4, 8


def rng(seed, case, stream):
    return np.random.default_rng([seed, case, stream, 411])


def hidden(gen, kind, length):
    a, b = map(int, gen.choice(A**length, size=2, replace=False))
    k = int(gen.integers(F))
    if kind == 'null':
        return None, k
    if kind == 'single':
        return solver.Model(a), k
    return solver.Model(a, b, k), k


def graph_data(gen, n, family):
    if family == 'commute':
        graph = (np.arange(V)[None, :, None] + gen.integers(V, size=(n, 1, A))) % V
    elif family == 'merge':
        graph = gen.integers(V, size=(n, V, A))
    else:
        graph = np.argsort(gen.random((n, V, A)), axis=1)
    return graph, gen.integers(V, size=n), gen.random((n, F)) < 1/12


def truth(model, graph, start, flags, length):
    # Independent string decoder to avoid inheriting search-side indexing errors.
    out = start.copy()
    for i in range(len(out)):
        word = model.other if model.flag >= 0 and flags[i, model.flag] else model.common
        for digit in np.base_repr(word, base=A).zfill(length):
            out[i] = graph[i, out[i], int(digit)]
    return out


def observed(gen, n, model, kind, length):
    graph, start, flags = graph_data(gen, n, kind)
    y = gen.integers(V, size=n)
    if model is not None:
        clean = truth(model, graph, start, flags, length)
        y = np.where(gen.random(n) < .15, y, clean)
    for x in (graph, start, flags, y):
        x.setflags(write=False)
    return solver.Data(graph, start, flags, y)


def score(seed, case, models, target, flag, length):
    if target is None:
        return {name: {} for name in METHODS}
    result = {name: {} for name in METHODS}
    for i, family in enumerate(('permutation', 'merge')):
        graph, start, flags = graph_data(rng(seed, case, 100+i), 96, family)
        for on in (0, 1):
            flags[:, flag] = on
            y = truth(target, graph, start, flags, length)
            for name, model in models.items():
                pred = solver.predict(model, graph, start, flags, length)
                result[name][family + str(on)] = float(np.mean(pred == y))
    return result


def run(seed, case):
    kind, length = CASES[case]
    target, flag = hidden(rng(seed, case, 1), kind, length)
    train = observed(rng(seed, case, 2), 96, target, kind, length)
    valid = observed(rng(seed, case, 3), 64, target, kind, length)
    models, elapsed, sizes = {}, {}, {}
    for index in rng(seed, case, 4).permutation(len(METHODS)):
        method = METHODS[index]
        gen = rng(seed, case, 10+int(index))
        start = time.perf_counter_ns()
        model, size = solver.fit(method, train, valid, length, gen)
        elapsed[method] = (time.perf_counter_ns()-start)/1e6
        models[method], sizes[method] = model, size
    # Compare the entire sparse training hit table outside the fitting timers.
    def table(search):
        rows, words = search(train, length)
        return np.sort(rows * (A**length) + words)
    hits = table(solver.meet)
    np.testing.assert_array_equal(hits, table(solver.exhaustive))
    assert models['full'] == models['meet']
    perf = score(seed, case, models, target, flag, length)
    for method in METHODS:
        fit = models[method]
        exact = fit == target
        measures = perf[method]
        solved = exact and (not measures or min(measures.values()) >= .95)
        switch = fit is not None and fit.flag >= 0
        yield dict(seed=seed, kind=kind, length=length, method=method,
                   ms=round(elapsed[method], 6), vocabulary=sizes[method],
                   exact_hits=len(hits), true_active_train=int(train.flags[:,flag].sum()),
                   true_active_valid=int(valid.flags[:,flag].sum()),
                   abstain=int(fit is None), switch=int(switch), exact=int(exact),
                   solved=int(solved), **measures)


if __name__ == '__main__':
    rows = [r for case in range(len(CASES)) for seed in range(18101,18113)
            for r in run(seed, case)]
    with (ROOT/'pilot.tsv').open('w') as f:
        writer = csv.DictWriter(f, list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'method runs. Every training vote and both exact decisions agreed.')
