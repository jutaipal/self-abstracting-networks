"""Independent checker for this finite example only. Python 3 standard library."""
import itertools
import json
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O so all checks execute")

writer = json.loads(Path(sys.argv[1]).read_text())["binary"][0]["writer"]


def evaluate(term, args):
    if isinstance(term, int):
        return args[term]
    op, *subs = term
    values = [evaluate(s, args) for s in subs]
    if op == "N":
        return 1 - values[0] * values[1]
    assert op.startswith("@")
    return evaluate(writer["definitions"][int(op[1:])], values)


rows = tuple(itertools.product(range(2), repeat=2))
tables = {
    name: sum(evaluate(term, row) << i for i, row in enumerate(rows))
    for name, term in writer["rules"].items()
}
assert tables == {f"f{i}": i for i in range(16)}
ids = tuple(range(4))


def arc(i, j):
    return f"{i:02b}{j:02b}"


def inventory(data):
    facts = {(i, j) for i, j in itertools.permutations(ids, 2)
             if (data[i] & data[j]) == data[i]}
    common = 64 + 7 * 2**len(facts) + 128
    trials = {}
    for swap in [None, *itertools.combinations(ids, 2)]:
        p = list(ids)
        if swap is not None:
            a, b = swap
            p[a], p[b] = b, a
        if {(p[i], p[j]) for i, j in facts} != facts:
            continue
        header = "0" if swap is None else "1" + arc(*swap)
        for size in range(len(facts) + 1):
            for seeds in itertools.combinations(sorted(facts), size):
                rules = set(seeds) | {(p[i], p[j]) for i, j in seeds}
                assert rules <= facts
                # Independent reachability check via Floyd-Warshall.
                closure = set(rules)
                for k in ids:
                    closure.update({(i, j) for i, j in itertools.product(ids, repeat=2)
                                    if (i, k) in closure and (k, j) in closure})
                assert closure <= facts
                bits = header + "".join("1" + arc(i, j) for i, j in seeds) + "0"
                assert bits not in trials
                trials[bits] = (len(closure), len(bits), common + len(bits) + 4*len(rules))
    return trials


def best(trials, budget, free_header=False):
    def scores():
        for word, (value, length, cost) in trials.items():
            discount = (1 + 4 * int(word[0])) if free_header else 0
            if cost - discount <= budget:
                yield value, -(length - discount)
    return max(scores(), default=None)


datasets = {"diamond": [8, 12, 10, 14], "chain": [8, 12, 14, 15]}
lines = Path(sys.argv[2]).read_text().splitlines()
assert len(lines) == 16
assert [line.split()[0] for line in lines] == ["diamond"] * 11 + ["chain"] * 5
for name, masks in datasets.items():
    data = [tables[f"f{i}"] for i in masks]
    trials = inventory(data)
    rows_to_check = [s.split() for s in lines if s.split()[0] == name]
    for _, budget, word, *nums in rows_to_check:
        goal = best(trials, int(budget))
        if word == "none":
            assert goal is None and not nums
            continue
        value, length, cost = map(int, nums)
        assert trials[word] == (value, length, cost)
        assert cost <= int(budget) and (value, -length) == goal
    for perm in itertools.permutations(data):
        assert sorted(inventory(perm).values()) == sorted(trials.values())
    print(name, "verified", len(rows_to_check), "budgets,", len(trials),
          "admissible codes, all 24 index permutations")
    if name == "diamond":
        strict = best(trials, 444)[0]
        undercharged = best(trials, 444, True)[0]
        assert (strict, undercharged) == (3, 5)
        print("diamond at 444 units, priced vs free headers:", strict, undercharged)
print("Verified 16 reconstructed truth tables and every reported optimum")
