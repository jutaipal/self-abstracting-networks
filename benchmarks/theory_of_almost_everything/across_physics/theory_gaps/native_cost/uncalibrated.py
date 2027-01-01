"""Exploratory follow-up after the calibrated search. See Clock.lean."""
from itertools import combinations, product
from pathlib import Path
import json
import sys

from search import Engine, ERROR, MOVES, NAMES, profile
from terrain import observe

DEPTH = 9


def exact(d):
    return all(min(a, b) <= 0 <= max(a, b) and abs(a-b) > 4*ERROR
               for a, b in combinations(d, 2))


def followup(ref):
    # Equal sizes remove even an unbounded common linear drift. Each side
    # is canonical under permutation of the independent cells.
    def extend(state, x, y):
        a, b = state
        if a and (x < a[-1] or y < b[-1]):
            return None
        return (a+(x,), b+(y,))

    def differences(a, b):
        return [profile(m, ref, a, 0)-profile(m, ref, b, 0) for m in NAMES]

    def read(state):
        d = differences(*state)
        # All contrasts are even with magnitude <= 4*DEPTH. Same-sign
        # candidates collide with gains <= 2*DEPTH by cross-multiplication.
        assert all(t % 2 == 0 and abs(t) <= 4*DEPTH for t in d)
        values = [t*g for t in d for g in range(1, 2*DEPTH+1)]
        return values, values

    actions = {(x,y): (lambda s, x=x, y=y: extend(s, x, y))
               for x, y in product(MOVES, repeat=2)}
    probes = Engine.probes(((), ()), actions, {"contrast": read}, depth=DEPTH)
    labels = [m for m in NAMES for _ in range(2*DEPTH)]
    result = {}
    for n in range(1, DEPTH+1):
        ps = [p for p in probes if len(p.word) <= n]
        plan = Engine.design(labels, ps, radius=2*ERROR, max_readings=1)
        licensed = []
        for p in ps:
            a, b = zip(*p.word) if p.word else ((), ())
            d = differences(a, b)
            if exact(d):
                licensed.append(min(abs(i-j) for i,j in combinations(d, 2)))
        assert bool(plan.indices) == bool(licensed)
        result[n] = dict(profiles=len(ps), certified=len(licensed), margin=plan.gap)
        if plan.indices:
            assert plan.gap == max(licensed)
            a, b = zip(*ps[plan.indices[0]].word)
            d = differences(a, b)
            assert exact(d)
            break
    assert plan.indices
    # New gains beyond the planning grid. No gain, drift or hidden label
    # is passed to the decision rule. Large shifts exercise cancellation.
    test = []
    for m, g, drift, i, j in product(NAMES, (1, 19, 103), (-13, 7),
                                       range(-ERROR, ERROR+1), range(-ERROR, ERROR+1)):
        x = 701 + g*observe(m, ref, a, 0, drift, 0)[-1] + i
        y = 701 + g*observe(m, ref, b, 0, drift, 0)[-1] + j
        z = x-y
        allowed = [k for k, t in zip(NAMES, d)
                   if (abs(z) <= 2*ERROR if t == 0 else
                       z >= t - 2*ERROR if t > 0 else z <= t + 2*ERROR)]
        assert allowed == [m]
        test.append([m, g, drift, i, j, x, y, allowed[0]])
    return dict(reference=ref, depths=result, min_size=n, first=a, second=b,
                contrast_by_machine=dict(zip(NAMES, d)), verified=len(test)), test


if __name__ == "__main__":
    out = Path(sys.argv[1])
    results = {}
    with (out / "clock.tsv").open("w") as f:
        print("reference", "machine", "gain", "drift", "e1", "e2", "y1", "y2", "decision",
              sep="\t", file=f)
        for ref in NAMES:
            results[ref], raw = followup(ref)
            for row in raw:
                print(ref, *row, sep="\t", file=f)
            print(results[ref])
    (out / "clock.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
