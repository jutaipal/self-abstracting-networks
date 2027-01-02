"""Public alternatives only. A setting is one independently biased sign per port.
Synthesize a word and two comparisons before generating any observations.
"""
from itertools import combinations, permutations, product
import json
from pathlib import Path

import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine, Probe

PORTS = "GOI"
ROUTES = ("G", "O", "I", "GO")
AXES = ("x", "y", "p")
ROWS = [("null", "-", 0)] + list(product(AXES, ROUTES, (-1, 1)))
LABELS = ["null" if s == 0 else a + r for a, r, s in ROWS]
CORNERS = tuple("".join(c) for c in product("-+", repeat=3))
PAIRS = list(combinations(CORNERS, 2))
START = tuple((x, y, 0) for x, y in product(range(2), repeat=2))
BASIS = np.array([(2*x-1, 2*y-1, 2*(x^y)-1) for x, y, _ in START])
RADIUS = 3


def response(c):
    g, o, i = ({"-": -1, "+": 1, ".": 0}[k] for k in c)
    return dict(G=g, O=o, I=i, GO=-g*o)


def propagate(word, state):
    if word == "U":
        return tuple((x, 1-z, y) for x, y, z in state)
    if word == "V":
        return tuple((1-y, x, z) for x, y, z in state)
    return tuple((*divmod(int(word[2*x+y]), 2), z) for x, y, z in state)


def menu(extended=True, pairs=PAIRS, depth=2):
    # The new action alphabet is ALL reversible truth tables on two bits.
    # No parity gate or readout sequence selected by hand.
    names = ["U", "V"]
    if extended:
        names.extend("".join(p) for p in permutations("0123"))
    actions = {name: (lambda a, t=name: propagate(t, a)) for name in names}

    def measure(pair):
        v, w = map(response, pair)
        low, high = [], []
        for _, r, s in ROWS:
            d = s*(v[r]-w[r]) if s else 0
            a, b = 8*d, (8 if r == "GO" else 16)*d
            low.append(min(a, b))
            high.append(max(a, b))
        return np.array(low), np.array(high)

    def read(pair):
        low, high = measure(pair)

        def sensor(state):
            projection = np.array([2*z-1 for x, y, z in state]) @ BASIS
            assert np.sum(np.abs(projection)) in (0, 4) and not np.any(projection % 4)
            k = np.repeat(projection//4, 8)
            a, b = np.r_[0, k]*low, np.r_[0, k]*high
            return np.minimum(a, b), np.maximum(a, b)
        return sensor

    return Engine.probes(START, actions, {p: read(p) for p in pairs}, depth=depth)


def axis(probe):
    return {a for (a, _, _), l, h in zip(ROWS, probe.low, probe.high) if l or h}


def solve(probes, labels=LABELS, radius=RADIUS):
    # Distinct projections can never share one contrast in this menu.
    # Use the same null in every subproblem. Assign each probe once.
    assert all(len(axis(p)) <= 1 for p in probes)
    assert not Engine.design(labels, probes, radius=2*radius).indices
    batch = []
    for a in AXES:
        keep = [j for j, (b, _, _) in enumerate(ROWS) if b in (a, "null")]
        local = [Probe(p.word, p.sensor, p.low[keep], p.high[keep]) for p in probes]
        plan = Engine.design([labels[j] for j in keep], local, radius=2*radius)
        if not plan.indices:
            return []
        batch.extend(probes[k] for k in plan.indices)
    return batch


def pack(p):
    return dict(word=p.word, arms=p.sensor, low=p.low.astype(int).tolist(),
                high=p.high.astype(int).tolist())


def audit(batch, labels=LABELS, radius=RADIUS):
    # All rows that differ in target label must be separated. Fixed
    # polarity is a nuisance shared across the two independent pairs.
    pairs = [(j,k) for j,k in combinations(range(len(labels)),2) if labels[j] != labels[k]]
    margins = [max(max(int(p.low[j]-p.high[k]), int(p.low[k]-p.high[j]))
                   for p in batch) for j,k in pairs]
    unresolved = sorted({" / ".join(sorted((labels[j],labels[k])))
                         for (j,k),m in zip(pairs,margins) if m <= 4*radius})
    return dict(gap=min(margins), unresolved=unresolved, pairs=len(pairs),
                row_collisions=sum(m <= 4*radius for m in margins))


def lower_bound():
    # Independent enumeration. At the weakest common gain, observations
    # up to an unknown polarity can only partition the settings into two
    # groups. A constant response collides with the null after centering.
    def capacity(panel):
        codes = {tuple(response(c)[r] != response(panel[0])[r] for c in panel[1:])
                 for r in ROUTES}
        return len(codes - {(False,)*(len(panel)-1)})

    return {str(k): max(capacity(q) for q in combinations(CORNERS,k)) for k in range(1,5)}


def main():
    probes = menu()
    batch = solve(probes)
    assert len(batch) == 6 and audit(batch)["gap"] == 16
    assert not solve(probes, radius=4)
    assert lower_bound() == {"1": 0, "2": 1, "3": 3, "4": 4}
    checks = {}
    for a in AXES:
        arms = [p for p in batch if axis(p) == {a}]
        assert len(arms) == 2 and len({c for p in arms for c in p.sensor}) == 4
        # Unique physical settings, allowing the same projection with reversed sign.
        checks[a] = [p.sensor for p in arms]
    tests = dict(full=probes, original=menu(False), shallow=menu(depth=1),
                 tied=menu(pairs=[(c,d) for c,d in PAIRS if c[0]==c[1] and d[0]==d[1]]))
    # Disabled controls are FAIR, not pinned to a secretly known sign.
    for j,r in enumerate(PORTS):
        corners = sorted({c[:j]+"."+c[j+1:] for c in CORNERS})
        tests["no_"+r] = menu(pairs=list(combinations(corners,2)))
    results = {k:dict(probes=len(v), **audit(v)) for k,v in tests.items()}
    results["radius4"] = audit(probes, radius=4)
    labels = ["null" if r == "I" else k for k, (_,r,_) in zip(LABELS,ROWS)]
    partial = solve(tests["no_I"], labels)
    assert len(partial) == 6 and not audit(partial, labels)["unresolved"]
    assert all(v["unresolved"] for k,v in results.items() if k != "full")
    data = dict(rows=ROWS, labels=LABELS, batch=list(map(pack,batch)), by_axis=checks,
                readout_pulses=sum(2*len(p.word) for p in batch),
                radius=RADIUS, minimum_settings_check=lower_bound(),
                selected=audit(batch), ablations=results,
                two_ports=dict(batch=list(map(pack,partial)), labels=labels,
                               selected=audit(partial,labels)))
    Path("design.json").write_text(json.dumps(data, indent=1)+"\n")
    print("Selected", [(p.word,p.sensor) for p in batch])
    print("Ablations (unresolved label pairs)", {k:len(v["unresolved"]) for k,v in results.items()})


if __name__ == "__main__":
    main()
