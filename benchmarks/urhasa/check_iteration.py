"""Exhaustive unary programs on the seven-state cycle."""
import json
from itertools import product
from san.hasa.urhasa import Language, Op
from san.hasa.urhasa.iteration import Iterate
from san.hasa.urhasa.sieve import sieve
from san.hasa.urhasa.arithmetic import ARITHMETIC

square = Iterate(('mul', 0, 0), 3)
assert square.evaluate(ARITHMETIC, {'mul':1}, 6, 2) == 256
try:
    square.evaluate(ARITHMETIC, {'mul':1}, 5, 2)
except ValueError as exc:
    assert 'insufficient' in str(exc)
else:
    raise AssertionError('fuel check failed')

L = Language.finite('cycle', range(7), [
    Op('inc',1,lambda x:(x+1)%7), Op('slow',1,lambda x:(x+1)%7),
    Op('neg',1,lambda x:-x%7)])
cost = dict(inc=1, slow=2, neg=1)
small, _ = sieve(L, {k:(4,v) for k,v in cost.items()})


def scan(lang, limit):
    candidates = []
    for depth in range(7):
        for names in product([o.name for o in lang.ops], repeat=depth):
            body = 0
            for name in names:
                body = name, body
            for n in range(1, limit+1):
                p = Iterate(body, n)
                word, work = p.price(L, 1, cost)
                if work > 12:
                    continue
                vals = [p.evaluate(L, cost, 12, x) for x in range(7)]
                for x, val in enumerate(vals):
                    y = x
                    for name in names*n:
                        y = -y%7 if name == 'neg' else (y+1)%7
                    assert val == y
                candidates.append((len(word), work, (vals[0], (vals[1]-vals[0])%7)))
    return [min((b for b,w,t in candidates if w <= B and t == (a,s)),default=None)
            for a in range(7) for s in (1,6) for B in range(1,13)]


full, reduced, plain = scan(L,6), scan(small,6), scan(L,1)
assert full == reduced
assert (plain[3*24+11],full[3*24+11]) == (14,9)
print(json.dumps(dict(order='offset, slope (1,6), budget 1..12 fastest',
                      full=full,reduced=reduced,plain=plain,
                      wins=sum(x<y for x,y in zip(full,plain) if y is not None))))
