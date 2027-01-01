"""Design before simulation. Uses only candidate signatures and error bounds."""
from itertools import combinations, product
from dataclasses import asdict

import numpy as np

from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine, Probe

NAMES = ("F", "B", "FB")
DRIFT = (-1, 0, 1)
ERROR = 1
MOVES = (1, 2, 3)


def cost(name, word):
    # Closed-form distances. Validation uses a separate program interpreter.
    if name == "F":
        return sum(word)
    if name == "B":
        return sum(4-x for x in word)
    if name == "FB":
        return sum(min(x, 4-x) for x in word)
    if name == "padded":
        return cost("FB", word) + 2*word.count(3)
    raise ValueError(name)


def profile(name, reference, word, drift):
    return cost(reference, word) - cost(name, word) + drift*len(word)


def candidates(reference, depth, padded=False):
    names = NAMES + (("padded",) if padded else ())
    rows = list(product(names, DRIFT, range(-8, 9)))
    labels = ["FB" if m == "padded" else m for m, _, _ in rows]

    def read(word):
        y = [profile(m, reference, word, s)+b for m, s, b in rows]
        return y, y

    actions = {v: (lambda w, v=v: w + (v,)) for v in MOVES}
    probes = Engine.probes((), actions, {"ticks": read}, depth=depth)
    return labels, probes


def independent(reference):
    # Full ordered grammar without the planner's deduplication or offset grid.
    # Profile differences remove unrestricted setup. Allow a different drift
    # in each rival, fixed across the entire batch.
    words = [w for n in range(5) for w in product(MOVES, repeat=n)]
    pairs = [(u, v) for u, v in combinations(list(product(NAMES, DRIFT)), 2)
             if u[0] != v[0]]
    diffs = np.array([[profile(a, reference, w, i) - profile(b, reference, w, j)
                       for (a, i), (b, j) in pairs] for w in words])
    score = np.abs(diffs[:, None] - diffs[None, :]).min(axis=-1)
    hist = {}
    for depth in range(1, 5):
        k = sum(len(w) <= depth for w in words)
        values = score[np.triu_indices(k, k=1)]
        hist[depth] = {"pairs": len(values), "best": int(values.max()),
                       "counts": np.bincount(values).tolist(),
                       "licensed": int((values > 4*ERROR).sum())}
    return words, score, hist


def design(reference):
    words, scores, hist = independent(reference)
    out = {}
    for depth in range(1, 5):
        labels, probes = candidates(reference, depth)
        plan = Engine.design(labels, probes, radius=ERROR)
        batch = [probes[i].word for i in plan.indices]
        assert bool(batch) == bool(hist[depth]["licensed"])
        if batch:
            assert len(batch) == 2
            i, j = map(words.index, batch)
            assert scores[i, j] == hist[depth]["best"] and scores[i, j] > 4*ERROR
        out[depth] = dict(plan=asdict(plan), batch=batch, exhaustive=hist[depth])
    # Controls also go through the actual planner.
    assert not Engine.design(labels, probes, radius=ERROR, max_readings=1).indices
    no_time = [Probe(p.word, "terminal", np.zeros(len(labels)), np.zeros(len(labels)))
               for p in probes]
    assert not Engine.design(labels, no_time, radius=0).indices
    richer, enlarged = candidates(reference, 4, padded=True)
    assert not Engine.design(richer, enlarged, radius=0).indices
    order = np.arange(len(labels))[::-1]
    shuffled = [Probe(p.word, p.sensor, p.low[order], p.high[order]) for p in probes]
    reranked = Engine.design([labels[i] for i in order], shuffled, radius=ERROR)
    assert reranked.gap == plan.gap
    assert {probes[i].word for i in reranked.indices} == set(batch)
    return dict(depths=out, single=False, output_only=False, padded_family=False,
                reversed_row_check=True, chosen=batch)


def infer(reference, batch, readings, padded=False):
    # Eliminate the unbounded offset exactly. The same drift must survive
    # both readings. One contrast has error radius 2*ERROR.
    a, b = batch
    machines = NAMES + (("padded",) if padded else ())
    rows = list(product(machines, DRIFT))
    labels = ["FB" if m == "padded" else m for m, _ in rows]
    y = np.array([profile(m, reference, a, s) - profile(m, reference, b, s)
                  for m, s in rows])
    contrast = Probe((), "difference", y, y)
    return Engine.compatible(labels, [contrast], [readings[0]-readings[1]], radius=2*ERROR)
