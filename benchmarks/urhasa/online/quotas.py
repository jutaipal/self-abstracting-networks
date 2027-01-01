"""Fixed first-visit and repeat accounts with adaptive probe choice."""
import csv
import sys
from functools import cache

from .oracle import B, TOTAL, ZERO, move, score, solver, stat


def fixed_split(k, tol):
    @cache
    def solve(n, z, used):
        mass, live = stat(n,z)
        new = used.bit_count()
        repeat = n-new
        assert new <= k and repeat <= B-k
        best = (mass*score(live,tol), 0, 0)
        for j in range(5):
            repeat_now = bool(used & (1 << j))
            if (repeat == B-k if repeat_now else new == k):
                continue
            l, r = (solve(n+1, move(z,j,y), used | (1 << j)) for y in (0,1))
            value = l[0]+r[0]
            a = l[1]+r[1]+mass*int(not repeat_now)
            b = l[2]+r[2]+mass*int(repeat_now)
            if (value,-a-b) > (best[0],-best[1]-best[2]):
                best = value, a, b
        return best

    value, new, repeat = solve(0,ZERO,0)
    states = solve.cache_info().currsize
    solve.cache_clear()
    assert new <= k*TOTAL and repeat <= (B-k)*TOTAL
    return value,new,repeat,states


def grid():
    for tol in (0,1):
        flexible = solver((1,)*5,tol)
        target = flexible(0,ZERO,B)[0]
        flexible.cache_clear()
        for k in range(B+1):
            fixed,a,b,size = fixed_split(k,tol)
            assert fixed <= target
            yield dict(error="1/2" if tol else "0", new_cap=k, repeat_cap=B-k,
                       scale=TOTAL, flexible=target, fixed=fixed,
                       paid_new=a, paid_repeat=b, states=size)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    rows = list(grid())
    w = csv.DictWriter(sys.stdout, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
