"""Small exhaustive checks for the finite permutation and cyclic quotient results."""
from collections import Counter
from itertools import permutations
import json


def periods(f):
    lengths = []
    for start in range(len(f)):
        i, p = f[start], 1
        while i != start:
            i, p = f[i], p + 1
        lengths.append(p)
    return lengths


def symmetry_check(n):
    # Each sorted multiset of point periods specifies a conjugacy class.
    # Enumerate all updates, then test every relabelling of each representative.
    perms = list(permutations(range(n)))
    reps, sizes = {}, Counter()
    for f in perms:
        key = tuple(sorted(periods(f)))
        reps.setdefault(key, f)
        sizes[key] += 1
    rows = []
    for key, f in sorted(reps.items()):
        images = [set() for _ in f]
        count = 0
        for g in perms:
            if all(g[f[i]] == f[g[i]] for i in range(n)):
                count += 1
                for i, dest in enumerate(g):
                    images[i].add(dest)
        assert count * sizes[key] == len(perms)
        p = periods(f)
        assert all(images[i] == {j for j in range(n) if p[i] == p[j]} for i in range(n))
        fixed = sum(all((bits >> i ^ bits >> j) & 1 == 0
                        for i in range(n) for j in images[i]) for bits in range(1 << n))
        distinct = len(set(map(frozenset, images)))
        assert fixed == 2**distinct
        rows.append(dict(update=f, multiplicity=sizes[key], symmetries=count,
                         point_periods=p, fixed_classes=distinct, binary_labels=fixed))
    return rows


def partitions(n, prefix=(0,)):
    # Restricted growth strings, one representative per anonymous partition.
    if len(prefix) == n:
        yield prefix
    else:
        for a in range(max(prefix) + 2):
            yield from partitions(n, prefix + (a,))


def functional(fine, coarse):
    return len(set(zip(fine, coarse))) == len(set(fine))


def cycle_check(n):
    accepted = {}
    for total, x in enumerate(partitions(n), 1):
        if functional(x, x[1:] + x[:1]):
            d = len(set(x))
            assert d not in accepted
            accepted[d] = x
    assert accepted == {d: tuple(i % d for i in range(n))
                        for d in range(1, n + 1) if n % d == 0}
    covers = []
    for d, x in accepted.items():
        for e, y in accepted.items():
            assert functional(y, x) == (e % d == 0)
            if e <= d or not functional(y, x):
                continue
            mid = any(d < h < e and functional(y, z) and functional(z, x)
                      for h, z in accepted.items())
            k = e // d
            assert mid == any(k % r == 0 for r in range(2, k))
            if not mid:
                covers.append((d, e))
    return dict(partitions=total, closed=accepted, irreducible=covers)


def nested(n, d):
    k = n // d
    assert n == k*d
    assert all(i % d + d*(i // d) == i for i in range(n))
    assert Counter(i % d for i in range(n)) == {a: k for a in range(d)}
    assert functional([i % d for i in range(n)], [((i+1) % n) % d for i in range(n)])
    return dict(classes=d, alternatives=k, label_bits=(d-1).bit_length(),
                detail_bits=(k-1).bit_length())


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Checks require Python assertions")
    results = {n: dict(updates=symmetry_check(n), cycle=cycle_check(n)) for n in range(1, 9)}
    print(json.dumps(dict(small=results, cycle256=[nested(256, d) for d in (64, 32, 16)]),
                     indent=2, sort_keys=True))
