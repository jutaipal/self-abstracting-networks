"""Independent finite oracle. No urHASA imports or fit-time inputs."""
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import comb, factorial, prod

B = 10
WORLDS = tuple(product((0, 1), repeat=5))
ZERO = (0,)*5
SCALE = factorial(B+1)*2**B
TOTAL = SCALE*len(WORLDS)


def integral(n, d):
    # Expand (1-p)^(n-d), integrate each power directly.
    q = sum(F((-1)**j*comb(n-d, j), (1+d+j)*2**(d+j))
            for j in range(n-d+1))
    assert (q*SCALE).denominator == 1
    return int(q*SCALE)


MASS = [[integral(n, d) for d in range(n+1)] for n in range(B+1)]
PEAK = [[max(F(d,n)**d*(1-F(d,n))**(n-d) if n and 2*d <= n else F(0),
             F(1, 2**n)) for d in range(n+1)] for n in range(B+1)]


def move(z, j, y):
    return z[:j]+(z[j]+2*y-1,)+z[j+1:]


def wrong(n, z, world):
    return (n + sum(x if not bit else -x for bit, x in zip(world, z)))//2


@cache
def stat(n, z):
    ds = [wrong(n, z, w) for w in WORLDS]
    weights = MASS[n]
    mass = sum(weights[d] for d in ds)
    threshold = F(mass, 10*TOTAL)
    accepted = [p >= threshold for p in PEAK[n]]
    live = sum(1 << i for i, d in enumerate(ds) if accepted[d])
    assert live
    return mass, live


def power(tab, j):
    a = (0, 1)
    for _ in range(j):
        a = tuple(tab[x] for x in a)
    return a


def losses():
    # A unary operation on two points only has three possible powers
    # as a joint profile (identity, one step and two steps).
    for d, src in product(range(2), range(3)):
        options = []
        for dst in range(3):
            errors = []
            for w in WORLDS:
                a, b, flip = w[:2], w[2:4], w[4]
                if d:
                    a, b = b, a
                f, g = power(a, src), power(b, dst)
                errors.append(sum(f[x]^flip != g[x^flip] for x in (0, 1)))
            options.append(errors)
        yield options


TABLE = tuple(losses())
SUPPORT = [[[sum(1 << i for i, err in enumerate(option) if err <= tol)
             for option in task] for task in TABLE] for tol in (0, 1)]


@cache
def score(live, tol):
    return sum(any(live & mask == live for mask in options) for options in SUPPORT[tol])


def solver(prices, tol):
    @cache
    def best(n, z, b):
        mass, live = stat(n, z)
        here = score(live, tol)
        opts = [(mass*here, 0, -1)]
        for j, c in enumerate(prices):
            if c <= b:
                x, y = (best(n+1, move(z, j, bit), b-c) for bit in (0, 1))
                opts.append((x[0]+y[0], mass*c+x[1]+y[1], j))
        return max(opts, key=lambda t: (t[0], -t[1]))
    return best


@cache
def batch(counts, tol):
    n = sum(counts)
    mass = payoff = 0
    for ones in product(*(range(c+1) for c in counts)):
        v = tuple(2*x-c for x,c in zip(ones, counts))
        q, live = stat(n, v)
        multiplicity = prod(comb(c,x) for x,c in zip(ones, counts))
        mass += multiplicity*q
        payoff += multiplicity*q*score(live, tol)
    assert mass == TOTAL
    return payoff


def controls(budget, prices, tol):
    def multisets(b, counts):
        if len(counts) == len(prices):
            yield counts
        else:
            c = prices[len(counts)]
            for i in range(b//c+1):
                yield from multisets(b-c*i, counts+(i,))

    fixed = list(multisets(budget, ()))
    best = max(fixed, key=lambda c: batch(c, tol))
    no_repeat = max(batch(c, tol) for c in fixed if max(c) <= 1)
    one = max(batch(tuple(budget//cost if i==j else 0 for i in range(5)), tol)
              for j,cost in enumerate(prices))
    counts = [0]*5
    while budget:
        for j,cost in enumerate(prices):
            if cost <= budget:
                counts[j] += 1
                budget -= cost
    return best, [batch(best, tol), no_repeat, one, batch(tuple(counts), tol)]
