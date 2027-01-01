"""Offline verifier. The live Lean solver never calls this module."""
import csv
import sys
from collections import Counter, defaultdict
from itertools import product, combinations_with_replacement
from pathlib import Path
from statistics import mean
from check_nested import dataset
from check_stopping import BUDGETS, PRICES, SPECIAL, catalog, load


def adversaries(path):
    """Build the complete observation tree, then solve from actual leaf
    losses and hindsight, without the closed-form interval recurrence."""
    seen = set()
    leaves = 0
    for r in load(path):
        a, g, i, j, k = (r[s] for s in ("a", "g", "c1", "c2", "c3"))
        key = a, g, i, j, k
        assert key not in seen
        seen.add(key)
        worlds = []
        for x, y, z in combinations_with_replacement(range(g+1), 3):
            bills = (a, a+i-x, a+i+j-y, a+i+j+k-z)
            best = min(0, *bills)
            worlds.append((x, y, z, tuple(c-best for c in bills)))
        leaves += len(worlds)

        def play(branch, t):
            stop = max(w[-1][t] for w in branch)
            if t == 3:
                return stop, stop
            children = defaultdict(list)
            for w in branch:
                children[w[t]].append(w)
            go = max(min(play(child, t+1)) for child in children.values())
            return stop, go

        risks = play(worlds, 0)
        assert min(risks) == r["worst"] == risks[r["buy"]], (r, risks)
    assert seen == {(a,g,i,j,k) for a in range(6) for g in range(11)
                    for i in range(4) for j in range(i,5) for k in range(j,6)}
    print("Exhaustive adversaries", len(seen), "games and", leaves, "return paths")


def evaluate(r):
    label, e, B, q, p, scan = [r[k] for k in ("case", "e", "B", "q", "p", "scan")]
    n, raw, plan, terms = catalog(label, e)
    if B < 2*n:
        assert r["status"] == "short" and r["loss"] == "-"
        return None
    data = dataset(label + "-0-0" if label.isdigit() else label)
    forced = sum(min(row)+e < row[0] for row in data)
    width = len(data[0]) if n else 4
    floor = (1+8*n)*q+p*n
    refined = floor + 8*(width-1)*forced*q
    literal = raw*q + 2*n*p
    value0 = raw*q + n*p
    assert min(q*b+p*d for b,d,*_ in terms) >= refined
    assert (r["bits"], r["deploy"], r["stored"], r["built"], r["kept"]) in terms
    assert r["paid"]+r["deploy"] <= B
    fee = (n+1)*scan
    k = n+1
    startup = fee + 1 + 2*k
    room = 2*n + startup <= B
    enter = room and 2*p*startup < value0-floor
    assert r["floor"] == (refined if enter and scan else floor)
    assert r["setup"] == (fee if enter else 0)
    path = r["path"].split(",") if r["path"] else []
    assert bool(path) == room
    paid = n+fee
    slots = 0
    history = [(raw,n,0,0,literal,0)]
    prices = []
    model = value0
    for t, item in enumerate(path):
        b, d, unused, done = map(int,item.split("/"))
        assert history[-1][3] == 0 and paid + (1+2*k) + history[-1][1] <= B
        paid += 1 + 2*k
        prices.append((1+2*k+(fee if t == 0 else 0))*p)
        slots += k
        assert done in (0,1) and 0 <= unused <= k and (not unused or done)
        assert (b,d) in {(s,w) for s,w,*_ in terms} and paid + d <= B
        assert q*b + p*d <= model
        model = q*b + p*d
        if done:
            assert model == min(q*s+p*w for s,w,*_ in terms if paid+w <= B)
        history.append((b,d,unused,done,model+p*paid,slots))
        k *= 2
    if path:
        assert history[-1][3] or paid + 1 + 2*k + history[-1][1] > B
    costs = [h[4] for h in history]
    assert r["full"] == costs[-1] and r["hindsight"] == min(costs)
    # Replay the live decision, using only observations before that purchase.
    def stop_at(bound):
        chosen = 0
        if enter:
            for t, h in enumerate(history[:-1]):
                b, d = h[:2]
                current = h[4] if t else literal+p*fee
                debt = current - min(costs[:t+1])
                gap = q*b+p*d-bound
                next_cost = p*(1+2*(n+1)*2**t)
                if gap <= debt + 2*next_cost:
                    break
                chosen += 1
        return chosen

    ix = stop_at(r["floor"])
    # Post-protocol diagnostic. Hide the evidence, keep the same scan cost,
    # budget and available checkpoints. No future checkpoint enters a choice.
    blind_ix = stop_at(floor)
    blind = costs[blind_ix] + (p*r["setup"] if blind_ix == 0 else 0)
    assert ix <= blind_ix
    if not forced or not scan:
        assert ix == blind_ix
    chosen = history[ix]
    status = ("budget" if not room else "gate" if not enter else
              "complete" if chosen[3] else "reserve" if ix == len(path) else "stop")
    assert (r["blocks"], r["status"]) == (ix,status), r
    assert (r["bits"],r["deploy"],r["unused"],r["slots"]) == (
        chosen[0],chosen[1],chosen[2],chosen[5])
    assert r["paid"] == n + r["setup"] + ix + 2*chosen[5]
    assert r["loss"] == chosen[4] + (p*r["setup"] if ix == 0 else 0)
    # Enumerate every no-hit cutoff in the interval game. The next
    # unobserved gain could reach the floor immediately.
    bound = min([sum(prices)] + [max(sum(prices[:t]), value0-floor-c)
                                  for t,c in enumerate(prices)])
    regret = r["loss"] - min(costs)
    assert 0 <= regret <= bound, (r,regret,bound)
    exact = min(s for s,*_ in terms)
    affordable = min((q*s+p*(plan+w) for s,w,*_ in terms if plan+w <= B),default=None)
    if p == 0 and r["status"] == "complete" and r["paid"]+5*n <= B:
        assert r["bits"] == exact
    return [label,e,B,q,p,scan,literal,r["loss"],r["full"],min(costs),regret,
            bound,exact,r["bits"],plan,affordable,r["setup"]+ix,r["paid"],
            r["unused"],r["status"],forced,blind,blind_ix,ix]


def main(root):
    adversaries(root/"game.tsv")
    outcomes = []
    group = defaultdict(dict)
    for source in ("examples","grid"):
        seen = set()
        for r in load(root/(source+".tsv")):
            key = tuple(r[k] for k in ("case","e","B","q","p","scan"))
            assert key not in seen
            seen.add(key)
            row = evaluate(r)
            if row is None:
                continue
            outcomes.append(row)
            if source == "grid":
                group[row[2],row[3],row[4],row[5]][row[0],row[1]] = row
        if source == "grid":
            assert seen == {(str(i),e,b,*pr,s) for i,e,b,pr,s in
                            product(range(81),[0,1],BUDGETS,PRICES,[0,1])}
        else:
            assert len(seen) == 8*len(SPECIAL) and {k[0] for k in seen} == SPECIAL
        print(len(seen), source, "decisions checked")
    with (root/"comparison.tsv").open("w") as f:
        out = csv.writer(f, delimiter="\t", lineterminator="\n")
        out.writerow(("case e B q p scan literal loss full hindsight regret bound best_bits "
                      "bits exhaustive_paid exhaustive_loss learning paid unused status forced blinded blinded_blocks blocks").split())
        out.writerows(outcomes)
    for q,p in PRICES:
        for b in BUDGETS:
            rich, cheap = (group[b,q,p,s] for s in [1,0])
            assert rich.keys() == cheap.keys() and len(rich) == 162
            xs = list(rich.values())
            diffs = [x[7]-cheap[key][7] for key,x in rich.items()]
            def avg(i):
                return round(mean(x[i] for x in xs)/q,3)
            metrics = [avg(i) for i in (6,7,8,9)]
            ref = avg(15) if all(x[15] is not None for x in xs) else "-"
            ablate = round(mean(x[7] for x in cheap.values())/q,3)
            if b == 2048:
                print("Matched-cost blinded scan",avg(21),"changed decisions",
                      sum(x[22] != x[23] for x in xs), "worse than literal",
                      sum(x[7] > x[6] for x in xs), "achieved hindsight",
                      sum(x[10] == 0 for x in xs),"mean bound",avg(11),
                      "max regret",max(x[10] for x in xs)/q)
            print("B",b,"price",f"{p}/{q}","literal/paid/full/oracle/no-scan/exhaustive",
                  *metrics,ablate,ref,"scan W/T/L",*(sum((x>0)-(x<0)==k for x in diffs)
                  for k in [-1,0,1]),"bits match",sum(x[12]==x[13] for x in xs),
                  "mean work learning/all",*(round(mean(x[j] for x in xs),3) for j in (16,17)),
                  dict(sorted(Counter(x[19] for x in xs).items())))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main(Path(sys.argv[1]))
