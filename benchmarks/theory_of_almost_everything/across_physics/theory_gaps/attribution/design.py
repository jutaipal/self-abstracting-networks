"""No measured response, test seed or hidden test table enters the planner."""
from collections import Counter
from dataclasses import asdict
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from san.hasa.urhasa.batch import BatchUrHASA

R = 1 / 128
ZERO_MAX = 1 / 256
POS_MIN = 3 / 128
FULL = ("constant", "A", "B", "joint", "fresh", "detector")
WORDS = ("turn", "pin", "tap")


def classify(t):
    # Semantic target, derived by changes of each coordinate in the whole map.
    a, b, c = (np.any(np.diff(t.astype(int), axis=i)) for i in range(3))
    if c:
        return "fresh"
    if a and b:
        return "joint"
    return "A" if a else "B" if b else "constant"


def catalogue():
    tables = np.array(list(product((0,1), repeat=8)), dtype=np.uint8)
    labels = [classify(t.reshape(2,2,2)) for t in tables] + ["detector"]
    coords = np.array(list(product((0,1), repeat=3)))
    # Build each response from all possible pairs of preparations.
    possible = {}
    for mask in range(4):
        allowed = np.ones((8,8), dtype=bool)
        for i in (0,1):
            if mask & (1 << i):
                allowed &= coords[:,i,None] == coords[None,:,i]
        different = tables[:,:,None] != tables[:,None,:]
        possible[mask] = np.r_[different[:,allowed].any(axis=1), True]
    possible[4] = np.r_[np.zeros(len(tables), dtype=bool), True]
    return labels, possible


def candidates(menu=FULL, commands=WORDS, depth=3):
    labels, possible = catalogue()
    take = np.array([name in menu for name in labels])
    targets = [name for name in labels if name in menu]

    def measure(state):
        _, mask = state
        var = possible[mask][take]
        return np.where(var, POS_MIN, 0.), np.where(var, .5, ZERO_MAX)

    operations = {
        "turn": lambda s: (1-s[0], s[1]) if s[1] != 4 else None,
        "pin": lambda s: (s[0], s[1] | (1 << s[0])) if s[1] != 4 else None,
        "tap": lambda s: (s[0], 4) if s[1] == 0 else None,
    }
    probes = BatchUrHASA.probes((0,0), {k:operations[k] for k in commands},
                                  {"disagree":measure}, depth=depth)
    return targets, probes


def collapse(labels, probes):
    # Deduplicate identical enclosures within each label without changing any gap.
    rows = {}
    for i, label in enumerate(labels):
        signature = (label, tuple((float(p.low[i]),float(p.high[i])) for p in probes))
        rows.setdefault(signature, i)
    return list(rows)


def exhaustive(rows, n, radius, limit):
    # Independent scalar check on unique rows, no bit masks or inherited planner.
    margins = []
    for (u, xs), (v, ys) in combinations(rows,2):
        if u != v:
            margins.append([max(a-d,c-b) for (a,b),(c,d) in zip(xs,ys)])
    for size in range(1,min(n,limit)+1):
        valid = []
        for ix in combinations(range(n),size):
            gap = min(max(g[k] for k in ix) for g in margins)
            if gap > 2*radius:
                valid.append((gap,ix))
        if valid:
            return max(valid)
    return 0., ()


def plan(menu=FULL, commands=WORDS, depth=3, radius=R, budget=4):
    labels, probes = candidates(menu, commands, depth)
    best = BatchUrHASA.design_many(labels, probes, radius=radius, max_readings=budget)
    rows = collapse(labels, probes)
    gap, ref = exhaustive(rows,len(probes),radius,budget)
    assert (best.gap,len(best.indices)) == (gap,len(ref))
    if best.indices:
        achieved = min(max(max(x[i][0]-y[i][1],y[i][0]-x[i][1]) for i in best.indices)
                       for (k,x),(l,y) in combinations(rows,2) if k!=l)
        assert achieved == gap
    return dict(menu=menu, commands=commands, depth=depth, radius=radius, budget=budget,
                populations=dict(Counter(labels)), probes=[p.word for p in probes],
                rows=rows, plan=asdict(best), reference=ref,
                chosen=[probes[i].word for i in best.indices])


def main():
    cases = {
        "restricted": dict(menu=("A","B","fresh"),commands=("turn","pin")),
        "no_detector": dict(menu=FULL[:-1],commands=("turn","pin")),
        "complete": {}, "no_tap": dict(commands=("turn","pin")),
        "no_turn": dict(commands=("pin","tap")), "no_pin": dict(commands=("turn","tap")),
        "passive": dict(depth=0), "shallow": dict(depth=2), "budget3": dict(budget=3),
        "touching": dict(radius=(POS_MIN-ZERO_MAX)/2),
    }
    results = {name:plan(**kwargs) for name,kwargs in cases.items()}
    Path("plans.json").write_text(json.dumps(results,indent=1,allow_nan=False)+"\n")
    for k,v in results.items():
        print(k, v["plan"], v["chosen"])


if __name__ == "__main__":
    main()
