"""Audit saved ten-unit policies over the whole independent binary flip interval.

Pure standard library. The calculation uses integer path counts and rational
Bernstein coefficients. No calls to the solver or its independent oracle.
"""
import csv
import gzip
import json
import sys
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path

ROOT = Path(__file__).parent / "results"
H = 10
HALF = F(1, 2)
EPS = F(1, 10**9)


def split(coeffs, t):
    """de Casteljau subdivision, returning coefficients on both subintervals."""
    left, right = [], []
    while coeffs:
        left.append(coeffs[0])
        right.append(coeffs[-1])
        coeffs = [(1-t)*x+t*y for x, y in zip(coeffs, coeffs[1:])]
    return left, right[::-1]


def bound(coeffs):
    """Enclose the supremum. The endpoint and convex-hull bounds are exact."""
    lo, hi = max(coeffs[0], coeffs[-1]), max(coeffs)
    if hi-lo <= EPS:
        return lo, hi
    a, b = (bound(piece) for piece in split(coeffs, HALF))
    return max(a[0], b[0]), max(a[1], b[1])


def paths(policy, index, world):
    def walk(node, n, d, rate, failed):
        rate = min(rate, F(node["rate_cap"]))
        failed |= not (node["live"] >> index & 1) or d > node["count_cap"]
        j = node["action"]
        if j < 0:
            invalid = policy["certificates"][str(node["live"])][1][index] > 0
            assert not invalid or failed
            yield n, d, rate, failed, invalid
        else:
            assert n < H and len(node["children"]) == 2
            for y, child in enumerate(node["children"]):
                yield from walk(child, n+1, d+(world[j] != y), rate, failed)
    return list(walk(policy["tree"], 0, 0, HALF, False))


def coefficients(leaves):
    # Pad every halted history with all possible unobserved suffixes.
    # Entry k is the share of length-H strings with k errors in this event.
    counts = [0]*(H+1)
    for n,d,*_ in leaves:
        for extra in range(H-n+1):
            counts[d+extra] += comb(H-n, extra)
    return [F(c, comb(H,k)) for k,c in enumerate(counts)]


def worst(leaves, joint):
    cuts = {F(0), HALF}
    if joint:
        cuts.update(r for _,_,r,_,_ in leaves)
    ordered = sorted(cuts)
    bounds = []
    for a,b in zip(ordered,ordered[1:]):
        # A rate failure is strict. On (a,b] exactly cutoffs <= a fail.
        # Extending this polynomial to a uses its right limit, preserving
        # the supremum. At zero the true event is contained in that limit.
        coeffs = coefficients(path for path in leaves
                              if (path[4] or (joint and (path[3] or path[2] <= a))))
        _, right = split(coeffs, a)
        part, _ = split(right, (b-a)/(1-a))
        bounds.append(bound(part))
    lo, hi = map(max, zip(*bounds))
    assert hi-lo <= EPS and hi <= F(1,10)
    return str(lo), str(hi)


def rows():
    with gzip.open(ROOT / "policies.json.gz") as f:
        policies = json.load(f)
    with (ROOT / "worlds.tsv").open() as f:
        grid = {(int(r["pair_price"]), F(r["error"]), r["world"], F(r["p"])): r
                for r in csv.DictReader(f, delimiter="\t") if r["mode"] == "independent"}
    checked = 0
    for policy in policies:
        price, e = policy["pair_price"], F(policy["tolerance"],2)
        for i, world in enumerate(product((0,1), repeat=5)):
            key = "".join(map(str,world))
            leaves = paths(policy, i, world)
            assert coefficients(leaves) == [1]*(H+1)
            for p in (F(0), F(1,50), F(1,10), F(1,4), HALF):
                old = grid[price,e,key,p]
                prob = sum(p**d*(1-p)**(n-d) for n,d,_,_,bad in leaves if bad)
                assert prob == F(int(old["invalid"]),int(old["denominator"]))
                checked += 1
            lo,hi = worst(leaves, True)
            il,ih = worst(leaves, False)
            yield (price, str(e), key, lo, hi, il, ih)
    assert checked == len(grid) == 640


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["pair_price","error","world","joint_lower","joint_upper",
                     "invalid_lower","invalid_upper"])
    writer.writerows(rows())
