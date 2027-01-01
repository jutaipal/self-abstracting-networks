"""Exhaustive independent check for unary signatures. Run from the repository root."""
from functools import lru_cache
from itertools import combinations, permutations, product
import json
from pathlib import Path

from san.hasa.urhasa import Language, Op, UrHASA


def compose(f, g):
    return tuple(f[i] for i in g)


def inverse(p):
    return tuple(p.index(i) for i in range(len(p)))


def transport(f, p):
    return compose(p, compose(f, inverse(p)))


def powers(f):
    """Shortest unary words, including the zero-cost projection."""
    x = tuple(range(len(f)))
    lengths = {}
    while x not in lengths:
        lengths[x] = len(lengths)
        x = compose(f, x)
    return lengths


def candidates(a, b):
    """A one-letter writer uses k applications followed by a variable, coded 1^k0."""
    left, right = powers(a), powers(b)
    out = {}
    for p in permutations(range(len(a))):
        f, g = transport(a, p), transport(b, inverse(p))
        if f in right and g in left:
            out[p] = ((f, g), 2 + right[f] + left[g])
    return out


def subsets(n):
    return [s for k in range(n+1) for s in combinations(range(n), k)]


def bucket(maps, xs):
    cells = {}
    for p in maps:
        cells.setdefault(tuple(p[i] for i in xs), []).append(p)
    return [tuple(cell) for cell in cells.values()]


def adaptive(maps, costs, *, paid):
    """Search every splitting decision tree, with no symmetry assumption."""
    @lru_cache(None)
    def solve(group):
        if len({maps[p][0] for p in group}) == 1:
            return maps[group[0]][1] if paid else 0
        choices = []
        for i, fee in enumerate(costs):
            cells = bucket(group, [i])
            if len(cells) > 1:
                choices.append(fee + max(solve(cell) for cell in cells))
        return min(choices)
    return solve(tuple(maps))


def batch(maps, costs, identify_all=False):
    def solves(xs):
        for group in bucket(maps, xs):
            if identify_all and len(group) > 1:
                return False
            if len({maps[p][0] for p in group}) > 1:
                return False
        return True
    return min((sum(costs[i] for i in xs), xs) for xs in subsets(len(costs)) if solves(xs))


@lru_cache(None)
def movers(a):
    theory = set(powers(a))
    return [tuple(i for i, v in enumerate(g) if v != i)
            for g in permutations(range(len(a)))
            if transport(a, g) != a and {transport(f, g) for f in theory} == theory]


def audit(a, b, maps, anchors, costs):
    """Cross-check direct semantics, stabilizer hitting sets and decision trees."""
    n = len(a)
    live = [s for s in movers(a) if set(s).isdisjoint(anchors)]
    hit = min((sum(costs[i] for i in xs), xs) for xs in subsets(n)
              if all(set(xs).intersection(s) for s in live))
    direct = batch(maps, costs)
    decision = adaptive(maps, costs, paid=False)
    paid = adaptive(maps, costs, paid=True)
    worst = max(price for _, price in maps.values())
    assert direct == hit and direct[0] == decision
    assert paid == direct[0] + worst
    # A nontrivial relabelling can give the same two-sided writer.
    assert len({fg for fg, _ in maps.values()}) == len({fg[0] for fg, _ in maps.values()})
    # Independently compute the common sublanguage by intersecting the
    # transport predictions, then compare with the residual symmetry test.
    family = set(powers(a))
    common = {f for f in family if len({transport(f, p) for p in maps}) == 1}
    group = [g for g in permutations(range(n)) if all(g[x] == x for x in anchors)
             and {transport(f, g) for f in family} == family]
    assert common == {f for f in family if all(transport(f, g) == f for g in group)}
    assert all(compose(f, g) in common for f in common for g in common)
    assert (a in common) == (direct[0] == 0)
    return dict(left=a, right=b, observations=anchors, costs=costs, maps=len(maps),
                common=sorted(common),
                writers=len({fg for fg, _ in maps.values()}), questions=direct[1],
                batch_cost=direct[0], adaptive_cost=decision, worst_writer=worst, total=paid)


def exhaustive():
    tables = list(product(range(3), repeat=3))
    records = []
    pairs = accepted = 0
    for a, b in product(tables, repeat=2):
        maps = candidates(a, b)
        pairs += bool(maps)
        accepted += len(maps)
        if not maps:
            continue
        for xs in subsets(3):
            for group in bucket(maps, xs):
                data = {i: group[0][i] for i in xs}
                state = {p: maps[p] for p in group}
                for costs in ((1, 1, 1), (1, 3, 2)):
                    records.append(audit(a, b, state, data, costs))
    return dict(pairs=len(tables)**2, compatible_pairs=pairs, valid_bijections=accepted,
                cases=len(records), determined=sum(r["batch_cost"] == 0 for r in records),
                ambiguous_but_determined=sum(r["maps"] > 1 and r["batch_cost"] == 0
                                             for r in records)), records


def five_symbols():
    a, b = (1, 2, 0, 3, 4), (2, 0, 1, 3, 4)
    maps = candidates(a, b)
    fees = (1,)*5
    check = audit(a, b, maps, {}, fees)
    check["full_map_cost"] = batch(maps, fees, identify_all=True)[0]
    # Hide the identity alignment. Only two pairs are revealed to the synthesizer.
    after = {p: data for p, data in maps.items() if p[0] == 0 and p[1] == 1}
    check["survivors"] = list(after)
    assert len(after) == 2 and len(set(after.values())) == 1
    emitted = []
    for p in after:
        # Reindex the source by target coordinates. No generator matching is supplied.
        source = Language.finite("A", inverse(p), (Op("a", 1, a.__getitem__),))
        target = Language.finite("B", range(5), (Op("b", 1, b.__getitem__),))
        pair = UrHASA.fit(source, target, max_ops=4).require_total()
        emitted.append([pair.forward.encode(), pair.backward.encode()])
        for w, u, letter, op in ((pair.forward, pair.backward, "a", a),
                                 (pair.backward, pair.forward, "b", b)):
            t = 0
            expected = list(range(5))
            for _ in range(8):
                t = (letter, t)
                expected = [op[i] for i in expected]
                native = w.write(t)
                returned = u.write(native)
                for x in range(5):
                    # Adjudicate in the hidden true coordinates, independent of the fit.
                    raw = b if letter == "a" else a
                    assert run_unary(raw, native, x) == expected[x]
                    assert run_unary(op, returned, x) == expected[x]
    assert len(set(map(tuple, emitted))) == 1
    check.update(actual_urhasa_codes=emitted, nested_input_checks=2*2*8*5)
    return check


def run_unary(table, term, x):
    return x if term == 0 else table[run_unary(table, term[1], x)]


def hidden_orientation():
    # Agreement on the square does not require an agreement on the generator.
    a = (1, 2, 3, 0)
    b = (3, 0, 1, 2)
    maps = candidates(a, b)
    check = audit(a, b, maps, {}, (1,)*4)
    square = compose(a, a)
    assert a not in check["common"] and square in check["common"]
    assert len(check["common"]) == 2 and len(maps) == 8
    target = Language.finite("B", range(4), (Op("b", 1, b.__getitem__),))
    plans = []
    for p in maps:
        source = Language.finite("A", inverse(p), (Op("a", 1, a.__getitem__),))
        full = UrHASA.fit(source, target, max_ops=3).require_total()
        # Derive a common rule from the source term itself. Names are local.
        fragment = Language.finite("square", inverse(p), (Op("d", 1, square.__getitem__),))
        bridge = UrHASA.fit(fragment, target, max_ops=3)
        rule = bridge.forward.write(("d", 0))
        assert all(run_unary(b, rule, x) == square[x] for x in range(4))
        assert bridge.backward.missing == ("b",)
        plans.append(dict(mapping=p, generator=full.forward.write(("a", 0)), square=rule))
    assert len({r["generator"] for r in plans}) == 2
    assert len({r["square"] for r in plans}) == 1
    return dict(audit=check, plans=plans)


def outside_hypotheses():
    # Source and target both offer a 6-cycle and a transposition. Conjugates of
    # the transposition generate adjacent swaps and hence all permutations.
    cycle, swap = (1, 2, 3, 4, 5, 0), (1, 0, 2, 3, 4, 5)
    maps = {}
    for s in ("000", "010", "100", "101"):
        p = tuple(i ^ int(s[i//2]) for i in range(6))
        maps[p] = ((transport(cycle, p), transport(swap, p)), 0)
    assert len(set(maps.values())) == 4
    fees = (1,)*6
    q = batch(maps, fees)
    depth = adaptive(maps, fees, paid=False)
    assert (q[0], depth) == (3, 2)
    return dict(restricted_maps=list(maps), batch=q, adaptive=depth)


def main(out):
    if not __debug__:
        raise RuntimeError("enable assertions")
    out.mkdir(parents=True, exist_ok=True)
    summary, rows = exhaustive()
    result = dict(exhaustive=summary, example=five_symbols(), orientation=hidden_orientation(),
                  restricted=outside_hypotheses())
    with (out/"cases.tsv").open("w") as handle:
        keys = list(rows[0])
        print(*keys, sep="\t", file=handle)
        for r in rows:
            print(*(json.dumps(r[k], separators=(",", ":")) for k in keys), sep="\t", file=handle)
    text = json.dumps(result, indent=2)
    (out/"summary.json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results"))
