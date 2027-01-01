"""Exact checks independent of the seven-control generator."""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import prod
import json
from pathlib import Path

from san.hasa.urhasa.replay import infer, probes


def law(sets, q, weights):
    # Exact integer mismatch counts with a synthetic common denominator.
    n = 32*sum(weights)
    def fail(i,j):
        return (4-q[i]) if (sets[i]>>j)&1 else 4
    rates = {word: sum(w*prod(fail(i,j) for i in word)*4**(2-len(word))
                       for j,w in enumerate(weights)) for word in probes(len(q))}
    return n,rates


def main():
    n_cases,yes = 0,0
    # With three positive footprints a unique tree with a fork has one
    # maximum and two disjoint proper subsets. Compute by raw bit masks.
    for sets in product(range(1,8),repeat=3):
        wanted = []
        for i,j,k in permutations(range(3)):
            if i<j and not sets[i]&sets[j] and (sets[i]|sets[j]) & ~sets[k]==0:
                wanted.append((k,[i,j]))
        for q in product((1,3),repeat=3):
            n,counts = law(sets,q,[1,1,1])
            ans = infer(3,counts,n,width=0,floor=0)
            assert (ans["status"]=="ok")==bool(wanted)
            if wanted:
                assert (ans["root"],ans["arms"])==wanted[0]
                yes += 1
            n_cases += 1
    # Omit repetitions. Opposite orientations in two three-control worlds
    # with a downstream universal checkpoint.
    n,x = law([1,3,7],[2,1,3],[1,1,1])
    _,y = law([3,1,7],[1,2,3],[1,1,1])
    mixed = lambda z:{w:c for w,c in z.items() if len(w)==len(set(w))}
    assert x!=y and mixed(x)==mixed(y)
    assert infer(3,mixed(x),n,width=0)["status"]=="missing measurements"
    # Hidden duplication and proportional subdivision give identical counts.
    assert law([1,2,3],[1,3,2],[2,2])==law([3,12,15],[1,3,2],[1,1,1,1])
    # Independent check that zero-floor data with finite slack cannot rule
    # out a tiny changed footprint. Give an extra atom to the left handle.
    tiny = 10**8
    left = law([1,2,7],[1,3,2],[tiny,tiny,1])
    right = law([5,2,7],[1,3,2],[tiny,tiny,1])
    gap = max(F(abs(left[1][w]-right[1][w]),left[0]) for w in left[1])
    assert 0<gap< F(1,10**7)
    # Verify each triple forecast is a valid rate independent of the key.
    from san.hasa.urhasa.replay import predict_triples
    for line in Path("fit25.jsonl").read_text().splitlines():
        row = json.loads(line)["fit"]
        if row["status"]=="ok":
            estimates = predict_triples(row)
            assert set(estimates)==set(combinations(range(7),3))
            assert all(0<=y<=.5 for y in estimates.values())
    print(n_cases,"exact systems,",yes,"forks; retry, split, weak effect and rate checks passed")


if __name__=="__main__":
    main()
