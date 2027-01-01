"""Fixed case generator and complete finite-domain adjudicator, independent of search."""
from itertools import permutations, product
from random import Random

from san.hasa.urhasa import Language, Op

SEEDS = (7301, 7302, 7303)
ROWS = tuple(product((0, 1), repeat=3))


def grouped(seed):
    groups = {}
    for mask in range(256):
        keys = []
        for p in permutations(range(3)):
            shifted = sum(((mask >> (4*x[p[0]] + 2*x[p[1]] + x[p[2]])) & 1) << i
                          for i, x in enumerate(ROWS))
            keys.extend([shifted, 255-shifted])
        groups.setdefault(min(keys), []).append(mask)
    ids = sorted(groups)
    Random(seed).shuffle(ids)
    n = len(ids)
    splits = [sorted(x for k in ids[i:j] for x in groups[k]) for i, j in
              [(0, n//2), (n//2, 3*n//4), (3*n//4, n)]]
    assert sorted(sum(splits, [])) == list(range(256))
    assert all(set(groups[k]) <= set(s) for s in splits for k in ids if k in s)
    return splits


def functions(indices, arity=3):
    def op(k):
        def apply(*args):
            i = int("".join(map(str, args)), 2)
            return (k >> i) & 1
        return Op(f"f{k}", arity, apply)
    return Language.finite("table", (0, 1), map(op, indices))


NAND = Language.finite("nand", (0, 1), (Op("N", 2, lambda x, y: 1-x*y),))
NOR = Language.finite("nor", (0, 1), (Op("R", 2, lambda x, y: int(x+y == 0)),))
IMPLICATION = Language.finite("implication", (0, 1, 2), (
    Op("neg", 1, lambda x: 2-x), Op("imp", 2, lambda x, y: min(2, 2-x+y))))
LATTICE = Language.finite("lattice", (0, 1, 2), (
    Op("inv", 1, lambda x: 2-x), Op("sum", 2, lambda x, y: min(2, x+y)),
    Op("min", 2, min), Op("max", 2, max)))


def interaction(mask):
    f = [(mask >> i) & 1 for i in range(8)]
    return any(f[i] + f[i | a | b] != f[i | a] + f[i | b]
               for a, b in ((1, 2), (1, 4), (2, 4)) for i in range(8) if not i & (a | b))


def size(t):
    return 0 if type(t) is int else 1 + sum(map(size, t[1:]))


def score(writer, ids, seed):
    rng, null = Random(seed+10000), ids.copy()
    while any(x == y for x, y in zip(ids, null)):
        rng.shuffle(null)
    results = []
    for k, shuffled in zip(ids, null):
        name = f"f{k}"
        if name in writer.missing:
            continue
        native = writer.write((name, 0, 1, 2))
        mask = sum(writer.target.evaluate(native, *x) << i for i, x in enumerate(ROWS))
        results.append((k, mask, shuffled, size(native)))
    groups = {}
    for name, subset in (("all", ids), ("rare_positive", [i for i in ids if i.bit_count() == 1]),
                         ("rare_negative", [i for i in ids if i.bit_count() == 7]),
                         ("interaction", [i for i in ids if interaction(i)])):
        out = [r for r in results if r[0] in subset]
        groups[name] = dict(total=len(subset), emitted=len(out),
                            wrong_cells=sum((a ^ b).bit_count() for a, b, _, _ in out),
                            null_pass=sum(b == c for _, b, c, _ in out))
    assert not groups["all"]["wrong_cells"] and not groups["all"]["null_pass"]
    return dict(groups=groups, rows=results)


def grids(seed):
    rng = Random(seed)
    for _ in range(12):
        a, b, c, d = (rng.choice((-5, -3, -2, -1, 1, 2, 3, 5)) for _ in range(4))
        yield [a+b*x+c*y+d*x*y for x, y in product((0, 1), repeat=2)]
