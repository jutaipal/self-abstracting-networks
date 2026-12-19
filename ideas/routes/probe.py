"""Follow-up to the failed commutative cases. One route, two labelled probes per arm."""
from pathlib import Path
import csv
import numpy as np
import pilot
import solver

LENGTH = 6
ARMS = ('none', 'random', 'order', 'disagreement')


def order_score(graph, start):
    """Does changing the order of two colours change an endpoint at this start?"""
    i = np.arange(len(start))
    one = graph[i, start]
    two = graph[i[:, None], one]
    return (two != two.transpose(0, 2, 1)).sum(axis=(1, 2))


def select(method, graph, start, candidates, rng):
    """Choose two probes without labels or the identity of the generating family."""
    if method == 'none':
        return np.array([], dtype=int)
    if method == 'random':
        return rng.choice(len(start), 2, replace=False)
    if method == 'order':
        utility = order_score(graph, start)
    elif method == 'disagreement':
        endpoints = solver.destinations(graph, start, candidates, LENGTH)
        counts = np.array([np.bincount(a, minlength=graph.shape[1]) for a in endpoints])
        # Negative collision count. The higher the score, the more hypotheses disagree.
        utility = -np.sum(counts**2, axis=1)
    else:
        raise ValueError(method)
    return np.argsort(-utility, kind='stable')[:2]


def run(seed):
    def stream(i):
        return pilot.rng(seed, 40, i)
    target, _ = pilot.hidden(stream(1), 'single', LENGTH)
    data = pilot.observed(stream(2), 160, target, 'commute', LENGTH)
    _, words = solver.meet(data, LENGTH)
    scores = np.bincount(words, minlength=pilot.A**LENGTH)
    candidates = np.flatnonzero(scores == scores.max())

    # The same shuffled unlabelled pool and same potential label per row for each arm.
    g1 = pilot.graph_data(stream(3), 14, 'commute')
    g2 = pilot.graph_data(stream(4), 2, 'permutation')
    idx = stream(5).permutation(16)
    g, start, flags = (np.concatenate(pair)[idx] for pair in zip(g1, g2))
    choices = {a: select(a, g, start, candidates, stream(6)) for a in ARMS}
    gen = stream(7)
    clean = pilot.truth(target, g, start, flags, LENGTH)
    noisy = np.where(gen.random(16) < .15, gen.integers(pilot.V, size=16), clean)
    fitted = {}
    for a, q in choices.items():
        votes = np.zeros(len(candidates), dtype=int)
        if len(q):
            pred = solver.destinations(g[q], start[q], candidates, LENGTH)
            votes = (pred == noisy[q, None]).sum(axis=0)
        best = candidates[votes == votes.max()]
        fitted[a] = (solver.Model(int(best[0])), len(best))

    test = pilot.graph_data(stream(8), 96, 'merge')
    y = pilot.truth(target, *test, LENGTH)
    for a, (model, tied) in fitted.items():
        q = choices[a]
        yield dict(seed=seed, method=a, initial=len(candidates), remaining=tied,
                   queries=len(q), changed=int((idx[q] >= 14).sum()),
                   corrupted=int((noisy[q] != clean[q]).sum()), exact=int(model == target),
                   test_accuracy=float(np.mean(solver.predict(model, *test, LENGTH) == y)))


if __name__ == '__main__':
    records = [row for s in range(18201,18225) for row in run(s)]
    with Path(__file__).with_name('probe.tsv').open('w') as f:
        writer = csv.DictWriter(f, list(records[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
