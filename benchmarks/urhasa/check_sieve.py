"""Deterministic finite oracle. Run with python -m benchmarks.urhasa.check_sieve."""
import json
from itertools import product
from operator import and_, xor
from san.hasa.urhasa import Language, Op
from san.hasa.urhasa.sieve import binary_rules, rewrite, sieve


def expressions(lang, n):
    if not n:
        yield from (0, 1)
        return
    for op in lang.ops:
        if op.arity == 1:
            for x in expressions(lang, n-1):
                yield (op.name, x)
        else:
            assert op.arity == 2
            for i in range(n):
                for x, y in product(expressions(lang, i), expressions(lang, n-1-i)):
                    yield op.name, x, y


def cost(t):
    if type(t) is int:
        return (2, 0)
    return tuple(map(sum, zip(costs[t[0]], *map(cost, t[1:]))))


def table(lang, t):
    return sum(lang.evaluate(t, *row) << i
               for i, row in enumerate(product(range(2), repeat=2)))


def scan(lang, reduced, removed):
    count, frontier = 0, {}
    for n in range(4):
        for t in expressions(lang, n):
            count += 1
            bits, w = cost(t)
            out = table(lang, t)
            if removed:
                u = rewrite(t, removed)
                assert table(reduced, u) == out
                b, v = cost(u)
                assert b <= bits and v <= w
            k = out, w
            frontier[k] = min(bits, frontier.get(k, bits))
    return count, [min((b for (out, w), b in frontier.items()
                        if w <= B and (out ^ target).bit_count() <= e), default=None)
                   for target in range(16) for B in range(13) for e in range(5)]


# Prefix code exists by Kraft (two 2-bit ports plus these operation lengths).
costs = dict(short=(3,4), fast=(5,1), copy=(5,2), tie=(5,1),
             both=(4,2), redundant=(5,3), inv=(4,1), flip=(5,2))
ops = [Op(k, 2, xor) for k in ('short','fast','copy','tie')]
ops += [Op(k, 2, and_) for k in ('both','redundant')]
ops += [Op(k, 1, lambda x: 1-x) for k in ('inv','flip')]
full = Language.finite('logic', range(2), ops)
small, aliases = sieve(full, costs)
assert set(aliases) == {'tie','copy','redundant','flip'}
naive = Language('shortest', tuple(o for o in small.ops if o.name != 'fast'), 2)
a, gold = scan(full, small, aliases)
b, safe = scan(small, small, {})
c, unsafe = scan(naive, naive, {})
assert safe == gold and gold[6*65+5] == 9 and unsafe[6*65+5] is None
rules = tuple(binary_rules(1))
# Independently read Wolfram code with first port least significant.
for i, op in enumerate(rules):
    assert sum(op.apply(x&1, (x>>1)&1, x>>2)<<x for x in range(8)) == i
ca = Language.finite('CA', range(2), rules + (Op('parity',3,lambda l,c,r:l^r),))
_, ca_map = sieve(ca, {o.name:(9,1) for o in ca.ops})
assert ca_map == {'parity':'d1r90'}
print(json.dumps(dict(order='target 0..15, B 0..12, e 0..4 fastest', aliases=aliases,
    ca=ca_map, counts=[a,b,c], feasible=sum(x is not None for x in gold),
    unsafe_failures=sum(x!=y for x,y in zip(gold,unsafe)), exhaustive=gold,
    sieved=safe, shortest_only=unsafe)))
