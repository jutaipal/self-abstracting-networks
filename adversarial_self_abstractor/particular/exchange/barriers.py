"""Exact bottleneck paths and slot-level counterfactuals. No trained critic required."""
import heapq
from itertools import product
import numpy as np
from pilot import graph, START, population


def search(g, risk, allow_duplicate):
    best = {START:risk[START]}
    queue = [(best[START], START)]
    parent = {}
    while queue:
        high, x = heapq.heappop(queue)
        if best[x] < high:
            continue
        if risk[x] < risk[START]:
            path = [x]
            while path[-1] != START:
                path.append(parent[path[-1]])
            return high-risk[START], path[::-1]
        for i, options in enumerate(g):
            for v in options:
                u = x[:i]+(v,)+x[i+1:]
                if not allow_duplicate and len(set(u))<4:
                    continue
                edge = max(high,risk[u])
                if edge < best.get(u,float('inf')):
                    best[u], parent[u] = edge, x
                    heapq.heappush(queue,(edge,u))
    return None, []


def alias(x):
    return ','.join('ABCDHJ'[v] if v<6 else str(v) for v in x)


def main():
    for case in ('path','broken','competing','residual_null'):
        g = graph(case)
        weights = np.rint(100*population(case)).astype(int)**2
        risk = {x:int(weights.sum()-weights[list(set(x))].sum()) for x in product(*g)}
        legal = [x for x in risk if len(set(x))==4]
        optimum = min(risk[x] for x in legal)
        print(case, 'start, best', risk[START]/10000, optimum/10000)
        unlock = [min(risk[x] for x in legal if x[i]==i)-optimum for i in START]
        print('penalty for individually locking each slot', *[p/10000 for p in unlock])
        if case=='path':
            assert unlock == [5225,5225,5225,0]
        for j in (4,5):
            profile = []
            for k in range(1,5):
                forced = [risk[x] for x in legal if j in x and sum(u!=v for u,v in zip(START,x))<=k]
                profile.append((risk[START]-min(forced))/10000)
            print('gain when forcing',alias([j]),'within 1 to 4 edits',*profile)
        for duplicate in [False,True]:
            peak, path = search(g,risk,duplicate)
            if case=='path':
                assert peak == (400 if duplicate else 16875)
            print('temporary duplicates',duplicate,'minimum rise to any improvement',
                  peak/10000 if peak is not None else 'unreachable',
                  ' / '.join(f'{alias(x)} ({risk[x]/10000})' for x in path) or '-')


if __name__=='__main__':
    main()
