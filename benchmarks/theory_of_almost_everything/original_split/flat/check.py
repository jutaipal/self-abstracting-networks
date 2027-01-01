"""Enumerate all codes of at most 21 bits for the public 3-bit design.
The four-atom lower bound is 4*5+3*2 = 26. No search heuristics.
"""
from collections import Counter
import csv
from functools import lru_cache
from itertools import product, permutations
from operator import and_, or_, xor
from pathlib import Path

if not __debug__:
    raise RuntimeError("Enable Python assertions to verify results")

CODES = {
    "even": ("000", "001", "010", "011"),
    "shortAnd": ("010", "00", "0110", "0111"),
    "shortSep": ("00", "010", "0110", "0111"),
}
OPS = and_, or_, xor
LIMIT = 21
PAIRS = tuple(product(range(8), repeat=2))


def mask(f):
    return sum(int(f(x, y)) << i for i, (x, y) in enumerate(PAIRS))


TRUTH = mask(lambda x, y: x == y)


def atom(i, j):
    return mask(lambda x, y: ((x >> (2-i)) & 1) == ((y >> (2-j)) & 1))


def decode(packet, code):
    """Read the actual bits anew for each of the 64 pairs via truth masks."""
    tokens = {v: i for i, v in enumerate(code)}
    tokens["1"] = -1
    pos = 0

    def read(n):
        nonlocal pos
        if pos + n > len(packet):
            raise ValueError("Truncated code")
        word = packet[pos:pos+n]
        pos += n
        return word

    def parse(outer):
        start = pos
        token = read(1)
        while token not in tokens:
            if len(token) >= 4:
                raise ValueError("Invalid prefix")
            token += read(1)
        op = tokens[token]
        if op == -1:
            i, j = int(read(2), 2), int(read(2), 2)
            if max(i, j) >= 3:
                raise ValueError("Invalid index")
            value = mask(lambda x, y: format(x,"03b")[i] == format(y,"03b")[j])
        elif op == 0:
            if not outer:
                raise ValueError("Nested separator")
            left, pre = parse(False)
            right, post = parse(True)
            return left & right, pre + post
        else:
            left, _ = parse(False)
            right, _ = parse(False)
            value = OPS[op-1](left, right)
        return value, (pos-start,)

    result = parse(True)
    if pos != len(packet):
        raise ValueError("Trailing bits")
    return result


def enumerate_all(code):
    sep = code[0]
    assert all(not s.startswith(t) for s, t in permutations(("1",)+code, 2))

    @lru_cache(None)
    def terms(n):
        if n == 1:
            return [(f"1{i:02b}{j:02b}", atom(i,j)) for i,j in product(range(3),repeat=2)]
        return [(op + s + t, f(x,y))
                for left in range(1,n)
                for op,f in zip(code[1:],OPS,strict=True)
                for s,x in terms(left)
                for t,y in terms(n-left)]

    def books(n):
        for s,v in terms(n):
            yield s,v,(len(s),)
        for left in range(1,n):
            for t,y,b in books(n-left):
                for s,x in terms(left):
                    yield sep+s+t,x & y,(len(s),)+b

    stream = []
    for n in range(1,4):
        for s,y,sizes in books(n):
            if len(s) > LIMIT:
                continue
            assert decode(s,code) == (y,sizes)
            stream.append((s,y,sizes))
    strings = sorted(s for s,_,_ in stream)
    assert all(not b.startswith(a) for a,b in zip(strings,strings[1:]))
    return stream


def table(path, names, rows):
    with open(path, "w", newline="") as f:
        wr = csv.writer(f, delimiter="\t", lineterminator="\n")
        wr.writerow(names.split())
        wr.writerows(rows)


def run():
    table("relation.tsv", "x y accepted", [(f"{x:03b}",f"{y:03b}",int(x==y)) for x,y in PAIRS])
    inventory, cells, matches = [], [], []
    null = {sum(1 << (8*i+y) for i,y in enumerate(p)):p for p in permutations(range(8))}
    assert len(null) == 40320
    for name,code in CODES.items():
        stream = enumerate_all(code)
        outcomes = {y for _,y,_ in stream}
        counts = Counter((len(s),len(b),max(b),(v ^ TRUTH).bit_count()) for s,v,b in stream)
        inventory.extend((name,*key,q) for key,q in sorted(counts.items()))
        exact = [(len(s),len(b),max(b),s) for s,y,b in stream if y == TRUTH]
        matches.extend((name,*row) for row in sorted(exact))
        assert {k:min(l for l,r,_,_ in exact if r==k) for k in (1,2,3)} == {
            "even":{1:21,2:21,3:21}, "shortAnd":{1:19,2:20,3:21},
            "shortSep":{1:21,2:20,3:19}}[name]
        for cap in range(LIMIT+1):
            eligible = [(l,k) for l,k,m,_ in exact if m <= cap]
            best = min((l for l,_ in eligible),default=None)
            winners = sorted({k for l,k in eligible if l == best})
            if name == "shortAnd":
                k = 3 if cap < 12 else 2 if cap < 19 else 1
                assert (best,winners) == ((None,[]) if cap<5 else (18+k,[k]))
            for total in range(LIMIT+1):
                feasible = sorted({k for l,k in eligible if l <= total})
                cells.append((name,cap,total,",".join(map(str,feasible)),
                              best if feasible else "",",".join(map(str,winners)) if feasible else ""))
                if name == "shortAnd" and cap == 12 and total == 20:
                    assert feasible == [2]
        supported = sorted("".join(map(str,null[y])) for y in outcomes.intersection(null))
        assert len(supported) == 6 and "01234567" in supported
        print(name, "packets",len(stream),"exact",len(exact),
              "representable output permutations out of 40320",",".join(supported))
    table("counts.tsv","code bits systems longest_system mistakes frequency",inventory)
    table("exact.tsv","code bits systems longest_system packet",matches)
    table("caps.tsv","code cap total feasible_counts minimum_bits minimising_counts",cells)
    with (Path(__file__).resolve().parent.parent / "plans.tsv").open() as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    assert len(rows)==404
    costs = [min([31]+[int(r["lossless_bits"]) for r in rows if int(r["leaves"])<=k])
             for k in (1,2,4)]
    assert costs == [31,29,27]
    print("Previous fifteen observations, no split / at most one split / at most two levels",*costs)


if __name__ == "__main__":
    run()
