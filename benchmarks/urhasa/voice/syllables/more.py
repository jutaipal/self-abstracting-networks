"""Same graph, many requests. No additional selection or rendering."""
import json
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from .synth import build, solve, prices, SEED


def compare(root):
    bank,streams = build(root)
    price = prices(streams)
    @lru_cache(None)
    def cached(i,j):
        return price(bank[i], bank[j])
    idx = {id(g):i for i,g in enumerate(bank)}
    def lookup(a,b):
        return cached(idx[id(a)],idx[id(b)])
    rng = np.random.default_rng(SEED+1)
    requests = [rng.choice(sorted({g.named for g in bank}),7,replace=False).tolist()
                for _ in range(256)]
    results = []
    for i,q in enumerate(requests):
        pitch = ('F3','A3')[i%2]
        row = dict(pitch=pitch, request=q)
        for mode in ('global','ordered','learned','fixed','random'):
            path = solve(bank, pitch, q, lookup, mode, rng)
            row[mode] = dict(slots=[idx[id(g)] for g in path],
                             context=sum(u.current==v.previous for u,v in zip(path,path[1:])),
                             tokens=sum(g.named==c for g,c in zip(path,q)))
        results.append(row)
    return results


if __name__ == '__main__':
    print(json.dumps(compare(Path(sys.argv[1])),allow_nan=False))
