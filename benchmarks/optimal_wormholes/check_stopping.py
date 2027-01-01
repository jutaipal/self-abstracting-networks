"""Independent exhaustive models, policy enumeration, and held-out scoring."""
import csv
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

from check_nested import curves, dataset, trees

PRICES = [(1, 0), (16, 1), (2, 1), (1, 4)]
BUDGETS = [8, 40, 200, 2048]
SPECIAL = {"base", "shuffled", "flat", "rent", "noSpace", "lossy", "none",
           "empty", "short", "tight", "limited", "oldBoundary"}


def load(path):
    with path.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            yield {k: int(v) if k != "case" and v.isdigit() else v for k, v in row.items()}


@lru_cache(None)
def catalog(label, err):
    """Enumerate all histories, then all numerical bodies independently."""
    data = dataset(label + "-0-0" if label.isdigit() else label)
    n = len(data)
    w = len(data[0]) if data else 4
    plan, pool = trees(n, label != "flat")
    rent = 40 if label == "rent" else 0
    cap = 0 if label == "noSpace" else 99 if label.isdigit() else 999
    offsets = [tuple(z - r[0] for z in r) for r in data]
    programs = set()
    for built, kept, raw, groups, (fixed, refs), (tokens, copies) in pool:
        costs = [curves(tuple(offsets[i] for i in g), err) for g in groups]
        if None in costs:
            continue
        store = fixed + kept + sum(costs[i] for i in refs)
        if store <= cap:
            price = (1 + 8*n + 8*(w-1)*raw + store + tokens +
                     sum(costs[i] for i in copies) + rent*kept)
            programs.add((price, n + built + kept, store, built, kept))
    return n, 1+n*(8*w+2), plan, programs


def check_model(row):
    label, e, B, q, p = (row[k] for k in ("case", "e", "B", "q", "p"))
    n, raw, plan, terms = catalog(label, e)
    if B < 2*n:
        assert row["status"] == "short"
        return None
    assert row["status"] in ("proved", "reserve", "policy")
    score, deploy, paid = (row[k] for k in ("score", "deploy", "paid"))
    assert (score, deploy, row["stored"], row["built"], row["kept"]) in terms
    assert paid + deploy <= B and paid >= n and (paid-n) % 2 == 0
    assert q*score + p*(paid+deploy) == row["loss"]
    assert q*score + p*deploy <= q*raw + p*n
    if row["status"] == "reserve":
        assert paid + deploy + 2 > B
    if row["status"] == "proved":
        assert all(q*score+p*deploy <= q*s+p*(w+2)
                   for s, w, *_ in terms if paid+2+w <= B)
    best = min(s for s, *_ in terms)
    if p == 0 and row["status"] == "proved" and paid+2+5*n <= B:
        assert score == best
    exhaustive = min((q*s+p*(plan+w) for s, w, *_ in terms if plan+w <= B), default=None)
    return n, q*raw+2*p*n, plan, best, exhaustive


def trace(full, literal):
    now, *suffix = full["trace"].split(",")
    costs = [int(now)] + [int(v[1:]) for v in suffix]
    hits = [v.startswith("+") for v in suffix]
    assert costs[0] == literal and costs[-1] == full["loss"]
    return costs, hits


def split(xs, i):
    return [[x for x in xs if x[1][i] == b] for b in (False, True)]


def enumerate_costs(xs, i=0, end=7):
    """Every distinguishable stopping tree, including non-optimal subtrees."""
    yield sum(c[i] for c, _ in xs)
    if i < end and xs:
        a, b = split(xs, i)
        for u, v in product(enumerate_costs(a, i+1, end), enumerate_costs(b, i+1, end)):
            yield u+v


def spectrum(xs, i=0):
    """Bit k is set iff SOME policy achieves aggregate cost k.
    Form the full sumset, with no Bellman minima or pruning. Unobserved
    branches have a single representative. Count trees separately from costs.
    """
    mask = 1 << sum(c[i] for c, _ in xs)
    if i == 11 or not xs:
        return mask, 1
    (a, ca), (b, cb) = [spectrum(branch, i+1) for branch in split(xs, i)]
    if b.bit_count() < a.bit_count():
        a, b = b, a
    while a:
        least = a & -a
        mask |= b << (least.bit_length()-1)
        a -= least
    return mask, 1 + ca*cb


def optimal(xs, i=0):
    here = sum(c[i] for c, _ in xs)
    if not xs or i == 11:
        return here, "s"
    (left, a), (right, b) = [optimal(branch, i+1) for branch in split(xs, i)]
    return (left+right, "g"+a+b) if left+right < here else (here, "s")


def parse(plan):
    tokens = iter(plan)

    def read():
        token = next(tokens)
        assert token in "sg"
        return None if token == "s" else (read(), read())

    result = read()
    assert next(tokens, None) is None
    return result


def play(plan, x):
    costs, hits = x
    i = 0
    while plan is not None:
        plan = plan[hits[i]]
        i += 1
    return costs[i]


def fold(i):
    word = [(i//3**k) % 3 for k in range(4)]
    return 10*word.count(0) + word.count(1)


def run(root):
    rows = list(load(root/"examples.tsv"))
    assert len(rows) == len(SPECIAL)*4
    assert {(r["case"], r["q"], r["p"]) for r in rows} == {
        (label, *price) for label in SPECIAL for price in PRICES}
    with (root/"comparisons.tsv").open("w") as f:
        out = csv.writer(f, delimiter="\t", lineterminator="\n")
        out.writerow("case e B q p literal full hindsight best_bits exhaustive_plan exhaustive_loss".split())
        for r in rows:
            ref = check_model(r)
            if ref is None:
                continue
            n, raw, plan, best, exhaustive = ref
            costs, _ = trace(r, raw)
            out.writerow([r[k] for k in ("case", "e", "B", "q", "p")] +
                         [raw, r["loss"], min(costs), best, plan, exhaustive])
    print(len(rows), "example decisions checked")
    groups = defaultdict(dict)
    for row in load(root/"grid.tsv"):
        key = tuple(row[k] for k in ("B", "e", "q", "p"))
        case = (int(row["case"]), row["mode"])
        assert case not in groups[key]
        groups[key][case] = row, check_model(row)
    assert groups.keys() == {(b,e,*price) for b,e,price in product(BUDGETS,[0,1],PRICES)}
    summary = []
    small_count = 0
    folds = 0
    paid_train = 0
    full_count = 0
    fits = []
    for key, items in groups.items():
        B, e, q, p = key
        assert items.keys() == set(product(range(81), ("full", "learn")))
        traces = {}
        fulls = {}
        for i in range(81):
            full, (n, raw, plan, best, exhaustive) = items[i, "full"]
            fulls[i] = full
            traces[i] = trace(full, raw)
            assert len(traces[i][0]) == 12
            paid_train += full["paid"]
            if B == 2048:
                assert full["status"] == "proved"
                if p == 0:
                    assert full["score"] == best
        for test in sorted(set(map(fold, range(81)))):
            train = [x for i,x in traces.items() if fold(i) != test]
            exhaustive_small = list(enumerate_costs(train))
            small_count += len(exhaustive_small)
            folds += 1
            opt, code = optimal(train)
            mask, count = spectrum(train)
            full_count += count
            assert opt == (mask & -mask).bit_length()-1
            fits.append([*key, test, len(train), count, mask.bit_count(), opt,
                         sum(fulls[j]["paid"] for j in traces if fold(j) != test), code])
            plan_live = parse(code)
            fixed = min(range(12), key=lambda j: sum(x[0][j] for x in train))
            for i, x in traces.items():
                if fold(i) != test:
                    continue
                live, (n, raw, plan, best, exhaustive) = items[i, "learn"]
                got = live["trace"].split(",")
                assert got == [str(test), str(opt), str(min(exhaustive_small)), code]
                assert live["loss"] == play(plan_live, x)
                full = fulls[i]
                summary.append([*key, i, test, raw, x[0][fixed], live["loss"], full["loss"],
                                min(x[0]), best, full["score"], live["score"], plan,
                                exhaustive, full["paid"], live["paid"], full["status"], live["status"]])
    print(len(summary), "grid jobs with two live policies checked against exhaustive models")
    print(folds, "folds verified at horizon 11,", small_count, "policies enumerated at horizon 7")
    print("Full cost spectra checked over", full_count, "trees across folds at horizon 11")
    with (root/"policies.tsv").open("w") as f:
        out = csv.writer(f, delimiter="\t", lineterminator="\n")
        out.writerow("B e q p fold ntrain trees distinct_costs opt history_work plan".split())
        out.writerows(fits)
    assert len(fits) == 480
    assert list(load(root/"policies.tsv")) == [dict(zip(
        "B e q p fold ntrain trees distinct_costs opt history_work plan".split(), r)) for r in fits]
    print("Historical read/probe units for one trace per grid job", paid_train)
    with (root/"heldout.tsv").open("w") as f:
        out = csv.writer(f, delimiter="\t", lineterminator="\n")
        out.writerow(("B e q p id fold literal fixed learn full hindsight best_bits full_bits "
                      "learn_bits exhaustive_plan exhaustive_loss paid_full paid_learn status_full status_learn").split())
        out.writerows(summary)
    for q, p in PRICES:
        for B in BUDGETS:
            part = [r for r in summary if r[0] == B and tuple(r[2:4]) == (q,p)]
            assert len(part) == 162
            means = [round(sum(r[j] for r in part)/len(part)/q, 3) for j in range(6, 11)]
            if B == 2048:
                print("Ample budget, mean full/learn planning and charged exhaustive loss",
                      *(round(sum(r[j] for r in part)/162, 3) for j in [16, 17]),
                      round(sum(r[15] for r in part)/(162*q), 3),
                      "learn worse than literal", sum(r[8] > r[6] for r in part))
            print("B",B,"price",f"{p}/{q}","mean literal/fixed/learn/full/hindsight",*means,
                  "full matches minimum bits",sum(r[11] == r[12] for r in part),
                  "learn beats/ties/loses to fixed",
                  *(sum((r[8]>r[7])-(r[8]<r[7]) == flag for r in part) for flag in (-1,0,1)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(Path(sys.argv[1]))
