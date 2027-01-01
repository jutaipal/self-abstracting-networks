"""Exact minimax barrier in the finite independent root-replacement graph."""
from collections import Counter
from heapq import heappop, heappush
import json
from pathlib import Path
import sys
from forms import size


def measures(record):
    # The four root families are disjoint. No substitutions inside another family.
    counts, widths = Counter(), {}
    for t, p in zip(record["trees"], record["packed"], strict=True):
        assert p[0]=="call"
        i = p[1]
        counts[i] += 1
        gain = size(t)-1-len(p[2])
        assert gain == widths.setdefault(i, gain) and gain>0
    setup = [size(t) for t in record["definitions"]]
    price = [(d, widths[i], counts[i]) for i, d in enumerate(setup)]
    assert record["before"]+sum(d-g*n for d,g,n in price)==record["after"]
    return price


def minimax(price, bundle):
    """-1 absent, 0 installed, k>0 calls. Reverse edits allowed, no search fee."""
    start = (-1,)*len(price)
    goal = tuple(n for d,g,n in price)
    def delta(s):
        return sum(d-g*k for k,(d,g,n) in zip(s, price) if k>=0)
    best = {start: 0}
    todo = [(0, start)]
    while todo:
        peak, s = heappop(todo)
        if peak != best[s]:
            continue
        if s == goal:
            return peak
        for i, (k, (d, g, n)) in enumerate(zip(s, price)):
            if k == -1:
                choices = range(min(bundle, n)+1)
            else:
                choices = [k-1, k+1] + ([-1] if k<=bundle else [])
            for v in choices:
                if v > n:
                    continue
                z = s[:i]+(v,)+s[i+1:]
                cost = max(peak, delta(z))
                if z not in best or cost < best[z]:
                    best[z] = cost
                    heappush(todo, (cost, z))
    raise AssertionError("unreachable")


if __name__=="__main__":
    out = Path(sys.argv[1])
    data = json.loads((out/"forms.json").read_text())
    prices = [sorted(measures(record)) for record in data]
    assert all(p == prices[0] for p in prices)
    price = prices[0]
    result = dict(definition_gain_count=price,
                  barrier_bytes=[minimax(price, k) for k in range(9)])
    print(result)
    (out/"barrier.json").write_text(json.dumps(result, indent=2)+"\n")
