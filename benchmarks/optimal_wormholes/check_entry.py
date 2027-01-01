"""Offline only. Enumerate legal programs, all direct masks and every paid cutoff."""
import csv
import sys
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean

from check_nested import curves, dataset, trees
from check_stopping import BUDGETS, PRICES, SPECIAL, catalog, load

KEYS = ("case", "e", "B", "q", "p")
ARMS = ("direct", "guarded", "unguarded")


def key(row):
    return tuple(row[k] for k in KEYS)


def sign(x):
    return (x > 0) - (x < 0)


@lru_cache(None)
def models(label, e):
    if label.startswith("f") and label[1:].isdigit():
        patterns = ((0,0,0), (0,4,1), (0,1,5), (0,-2,3))
        data = [[60+7*j+v for v in patterns[int(label[1:])//4**j % 4]] for j in range(3)]
    else:
        data = dataset(label+"-0-0" if label.isdigit() else label)
    n = len(data)
    w = len(data[0]) if n else 4
    rows = [tuple(x-r[0] for x in r) for r in data]
    if n != 3:
        count, raw, plan, terms = catalog(label, e)
        assert count == n
    else:
        raw = 1 + n*(8*w+2)
        plan, pool = trees(n, True)
        terms = set()
        for built, kept, literals, groups, (tags, refs), (tokens, copies) in pool:
            costs = [curves(tuple(rows[i] for i in g), e) for g in groups]
            if None in costs:
                continue
            store = tags + kept + sum(costs[k] for k in refs)
            if store <= 99:
                bits = 1+8*n+8*(w-1)*literals+store+tokens+sum(costs[k] for k in copies)
                terms.add((bits, n+built+kept, store, built, kept))
    # Treat literal or leaf independently. Enumerate even infeasible masks.
    bodies = [curves((row,), e) for row in rows]
    masks = []
    for flags in product((0,1), repeat=n):
        parts = [b for b,on in zip(bodies, flags) if on]
        if None in parts:
            continue
        bits = raw + sum(b-8*(w-1) for b in parts)
        m = sum(flags)
        masks.append((bits, n+m, 0, m, 0))
    assert set(masks) <= terms
    return n, w, raw, plan, terms, masks, bodies.count(None)


def evaluate(row):
    label, e, B, q, p = key(row)
    n, w, raw, plan, terms, masks, forced = models(label, e)
    if B < 2*n:
        assert all(row[k] == "-" for k in (*ARMS,"choice","path"))
        return None
    literal = q*raw + 2*n*p
    coarse = q*(1+8*n) + p*n
    floor = coarse + q*8*(w-1)*forced
    pairs = {(b,d) for b,d,*_ in terms}
    optimum = min(q*b+p*d for b,d in pairs)
    assert optimum >= floor
    exhaustive = min((q*b+p*(plan+d) for b,d in pairs if plan+d <= B), default=None)
    fee = 2*n+1
    paid_pass = 3*n+fee <= B and coarse + p*(n+fee) < literal
    setup = fee if paid_pass else 0
    direct = min(masks, key=lambda t: (q*t[0]+p*t[1], t[3])) if paid_pass else (raw,n,0,0,0)
    b, d = direct[:2]
    model = q*b+p*d
    paid = n + setup
    # State before a purchase. An independent continuation supplies observations
    # only after each decision, and verifies the last affordable checkpoint.
    path = row["path"].split(",") if row["path"] else []
    assert not path or paid_pass
    hist = [(b, d, paid, 0, 0, model+p*paid)]
    k, done, slots = n+1, 0, 0
    for item in path:
        assert not done and paid+1+2*k+d <= B
        paid += 1+2*k
        slots += k
        b,d,unused,done = map(int, item.split("/"))
        assert (b,d) in pairs and paid+d <= B and q*b+p*d <= model
        assert done in (0,1) and 0 <= unused <= k and (not unused or done)
        model = q*b+p*d
        if done:
            assert model == min(q*s+p*t for s,t in pairs if paid+t <= B)
        hist.append((b, d, paid, slots, unused, model+p*paid))
        k *= 2
    assert not paid_pass or done or paid+1+2*k+d > B
    costs = [h[-1] for h in hist]

    def replay(mode):
        chosen = 0
        if mode != "direct":
            low = literal
            for i,(b,d,_,_,_,loss) in enumerate(hist[:-1]):
                low = min(low, loss)
                bill = p*(1+2*(n+1)*2**i)
                if q*b+p*d-floor <= loss-low+2*bill:
                    break
                if mode == "guarded" and loss+bill >= literal:
                    break
                chosen += 1
        fields = tuple(map(int, row[mode].split("/")))
        b,d,stored,built,kept,c,s,i,slots,unused,total = fields
        assert fields[:5] in terms
        assert c+d <= B and s == setup and c == n+s+i+2*slots
        assert i == chosen and hist[i] == (b,d,c,slots,unused,total)
        assert total == q*b+p*(c+d)
        if i == 0:
            assert fields[:5] == direct
        return total,i,b,d

    (flat,_,_,_), (live,blocks,b,d), (unguarded,unblocks,_,_) = map(replay, ARMS)
    assert (flat < literal) == (live < literal)
    assert not blocks or live < literal
    assert blocks <= unblocks
    # Fourth, post-protocol policy. Enumerate the regret of each possible
    # action on every integer gross gain, using raw costs, no threshold.
    possible = n * max(0, q*(8*(w-1)-w)-p)
    cost = p*fee
    def worst(go):
        return max((cost-g if go else p)-min(0,cost-g) for g in range(possible+1))
    decision = worst(True) < worst(False)
    choice = tuple(map(int, row["choice"].split("/")))
    fits = 3*n+fee <= B
    if p == 0:
        assert row["choice"] == row["guarded"]
    elif fits and decision:
        assert paid_pass and row["choice"] == row["direct"]
        assert 0 <= literal+p*fee-flat <= possible
    else:
        charge = int(fits)
        assert choice == (raw,n,0,0,0,n+charge,charge,0,0,0,literal+p*charge)
    assert choice[:5] in terms and choice[1]+choice[5] <= B
    return dict(**dict(zip(KEYS,key(row))), literal=literal, setup=setup, direct=flat,
                choice=choice[-1], choice_setup=choice[6], choice_blocks=choice[7],
                guarded=live, unguarded=unguarded, blocks=blocks, unblocks=unblocks,
                best_after_pass=min(costs), best_positive=min(costs[1:], default=None),
                hindsight=min(literal,*costs), full=costs[-1], plan=plan, exhaustive=exhaustive,
                bits=b, exact_bits=min(x for x,_ in pairs), model=q*b+p*d, optimum=optimum,
                direct_model=flat-p*(n+setup), forced=forced)


def save(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, delimiter="\t", lineterminator="\n", fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def wtl(rows, col, target="literal"):
    counts = Counter(sign(r[col]-r[target]) for r in rows)
    return "/".join(str(counts[i]) for i in [-1,0,1])


def summary(rows, columns):
    for col in columns:
        print(col, "W/T/L", wtl(rows,col), "mean", round(mean(r[col]/r["q"] for r in rows),4))
    print("Entered", sum(r["blocks"]>0 for r in rows), "vs direct", wtl(rows,"guarded","direct"),
          "paid-pass best wins over direct",sum(r["best_after_pass"]<r["direct"] for r in rows),
          "hindsight matches",sum(r["hindsight"]==r["guarded"] for r in rows))
    print("Optimal model",sum(r["model"]==r["optimum"] for r in rows),
          "optimal bits",sum(r["bits"]==r["exact_bits"] for r in rows))


def main(root):
    old = {key(r):r for r in load(Path("single_results/grid.tsv")) if r["scan"] == 1}
    assert set(old) == {
        (str(i),e,B,q,p) for i in range(81) for e in [0,1] for B in BUDGETS for q,p in PRICES}
    groups = {}
    for source in ("examples","fresh","grid"):
        rows = list(load(root/(source+".tsv")))
        keys = {key(r) for r in rows}
        assert len(keys) == len(rows)
        if source == "grid":
            assert keys == set(old)
        elif source == "fresh":
            assert keys == {("f"+str(i),e,2048,2,1) for i in range(64) for e in [0,1,2]}
        else:
            assert {(k[0],*k[3:]) for k in keys} == {(x,q,p) for x in SPECIAL for q,p in PRICES}
            assert len(keys) == 4*len(SPECIAL)
        groups[source] = [r for r in map(evaluate, rows) if r is not None]
        print(source, len(rows), "jobs", len(groups[source]), "funded", "four arms verified")
    grid = groups["grid"]
    for r in grid:
        prior = old[key(r)]
        r["previous"] = prior["loss"]
        # Optimistic veto control. Even grant the oracle the correct bit for
        # one work unit. Only outcomes still affordable after that fee qualify.
        veto = r["literal"]+r["p"]
        if prior["paid"]+prior["deploy"]+1 <= r["B"]:
            veto = min(veto, r["previous"]+r["p"])
        r["veto"] = veto if r["B"] > 8 else r["literal"]
    focus = [r for r in grid if (r["B"], r["q"],r["p"]) == (2048,2,1)]
    assert len(focus) == 162 and wtl(focus,"previous") == "105/2/55"
    for r in focus:
        assert r["plan"] == 885
        assert (r["guarded"] < r["literal"]) == ((r["case"],r["e"]) != ("80",0))
    assert wtl(focus,"choice") == "161/0/1"
    assert all(r["choice"] < r["previous"] for r in focus if r["previous"] < r["literal"])
    save(root/"paired.tsv", focus)
    save(root/"other.tsv",groups["examples"]+groups["fresh"])
    print("Original target with half-bit work price")
    summary(focus, ["literal","previous","veto","direct","choice","guarded","unguarded","full","exhaustive"])
    for old_sign in [-1,0,1]:
        sub = [r for r in focus if sign(r["previous"]-r["literal"]) == old_sign]
        print("Choice vs previous",wtl(sub,"choice","previous"), "mean change",
              round(mean((r["choice"]-r["previous"])/2 for r in sub),4), "max change",
              max((r["choice"]-r["previous"])/2 for r in sub))
        print("Previous",old_sign,"now W/T/L",wtl(sub,"guarded"),"vs previous",wtl(sub,"guarded","previous"),
              "mean change", round(mean((r["guarded"]-r["previous"])/2 for r in sub),4),
              "exact error count",sum(r["e"]==0 for r in sub))
    print("Direct assessment sensitivity, units per row plus one decision")
    for price in range(1,7):
        values = [{"literal":r["literal"],"test":r["direct_model"]+4+4*price+1} for r in focus]
        print(price, wtl(values,"test"))
    print("All budgets and prices. Counts are W/T/L against literals")
    for B in BUDGETS:
        for q,p in PRICES:
            sub = [r for r in grid if (r["B"],r["q"],r["p"]) == (B,q,p)]
            print(B, p, "/", q, "previous",wtl(sub,"previous"),"direct",wtl(sub,"direct"),
                  "choice",wtl(sub,"choice"), "guarded",wtl(sub,"guarded"),"unguarded",wtl(sub,"unguarded"),
                  "entered",sum(r["blocks"]>0 for r in sub),
                  "vs direct",wtl(sub,"guarded","direct"), "optimal bits",
                  sum(r["bits"]==r["exact_bits"] for r in sub))
    print("Disjoint three-row inputs")
    summary(groups["fresh"], ["literal","direct","choice","guarded","unguarded","exhaustive"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
