"""Exact finite benchmark for archive-free inference. See PROTOCOL.md."""
import csv
import gzip
import json
import resource
import sys
import time
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from san.hasa.urhasa import Probe, Schema, UrHASA
from .oracle import (B, TOTAL, WORLDS, ZERO, controls, move, score, solver,
                     stat, wrong)

RATES = (F(0), F(1,50), F(1,10), F(1,4), F(1,2))
PROBES = tuple(Probe(side, name, (x,)) for side,name in (("left","a"),("right","b"))
               for x in (0, 1))
ALL = (1 << len(WORLDS))-1


def experiment(b, price, tol):
    return UrHASA.online(left=Schema((0, 1), {"a": 1}), right=Schema((0, 1), {"b": 1}),
                         budget=b, risk="1/10", error=F(tol,2),
                         probes=PROBES+(Probe.pair(0, cost=price),))


def direct(term, x, table, symbol):
    while isinstance(term, tuple):
        assert len(term) == 2 and term[0] == symbol
        x = table[x]
        term = term[1]
    assert term == 0
    return x


def certificates(lab, live, tol):
    incorrect = [0]*len(WORLDS)
    records = []
    for d,side in enumerate(("left","right")):
        for c in lab.core(1, side=side):
            assert lab.translate(c.source, side=side) == c
            worst = 0
            for i,w in enumerate(WORLDS):
                a, b, flip = w[:2], w[2:4], w[4]
                if d:
                    a,b = b,a
                loss = sum((direct(c.source,x,a,"ab"[d])^flip) !=
                           direct(c.target,x^flip,b,"ba"[d]) for x in (0, 1))
                incorrect[i] += int(loss > tol)
                if live >> i & 1:
                    worst = max(worst, loss)
            assert F(worst,2) == c.worst_error <= F(tol,2)
            records.append([d, c.source, c.target, worst])
    assert len(records) == score(live, tol) == lab.coverage
    return records, incorrect


def policy(lab, best, prices, tol):
    """Replay all branches, checking first moves and expected resource splits."""
    leaves, certs = [], {}
    counts = Counter()

    def visit(x, z, hist, excluded, over, min_upper, new_cost):
        b, n = x.budget, len(hist)
        mass, live = stat(n, z)
        seen = {j for j,_ in hist}
        d, u = x.decide(), x.noise
        errors = tuple(wrong(n, z, w) for w in WORLDS)
        active = [err for i,err in enumerate(errors) if live >> i & 1]
        assert (n, min(active), max(active)) == (u.observations, u.min_errors, u.bound)
        assert (x.world_count, x.coverage) == (live.bit_count(), score(live, tol))
        excluded |= ALL ^ live
        over |= sum(1 << j for j,v in enumerate(errors) if v > u.bound)
        min_upper = min(min_upper, u.upper_rate)
        reward, expense, action = best(n,z,b)
        assert reward == d.expected*mass and expense == (d.new_cost+d.repeat_cost)*mass
        assert expense <= mass*b
        forced = {}
        for i,q in enumerate(x.probes):
            if q.cost <= b:
                forced[i] = F(sum(best(n+1,move(z,i,y),b-q.cost)[0] for y in (0,1)),mass)
        assert tuple(d.scores) == tuple((x.probes[i],s) for i,s in forced.items())
        assert d.repeat == max((s for i,s in forced.items() if i in seen), default=None)
        assert d.new == max((s for i,s in forced.items() if i not in seen), default=None)
        assert action == (-1 if d.experiment is None else x.probes.index(d.experiment))
        counts[d.action] += 1
        rec = dict(action=action, budget=b, count_cap=u.bound, min_errors=u.min_errors,
                   rate_cap=str(u.upper_rate), live=live, coverage=x.coverage,
                   expected=str(d.expected), repeat=str(d.repeat), new=str(d.new))
        if action == -1:
            if live not in certs:
                certs[live] = certificates(x, live, tol)
            leaves.append((hist, errors, excluded, over, min_upper, new_cost,
                           B-b-new_cost, x.coverage, certs[live][1]))
            return rec, 0, 0
        q = d.experiment
        fresh = action not in seen
        assert d.action == ("new" if fresh else "repeat")
        fresh_mass = mass*q.cost*int(fresh)
        repeat_mass = mass*q.cost*int(not fresh)
        rec["children"] = []
        for y in (0,1):
            child, paid_new, paid_repeat = visit(x.observe(q, y), move(z,action,y),
                hist+((action,y),), excluded, over, min_upper, new_cost+q.cost*int(fresh))
            rec["children"].append(child)
            fresh_mass += paid_new
            repeat_mass += paid_repeat
        assert fresh_mass == mass*d.new_cost and repeat_mass == mass*d.repeat_cost
        return rec, fresh_mass, repeat_mass

    tree, _, _ = visit(lab, ZERO, (), 0, 0, F(1,2), 0)
    return dict(pair_price=prices[-1], tolerance=tol, tree=tree, counts=dict(counts),
                certificates=certs), leaves


def hidden(prices, tol, leaves):
    for mode,p in [("independent", p) for p in RATES]+[("persistent",F(1,10))]:
        num, den = p.numerator, p.denominator
        scale = den**B
        for i,w in enumerate(WORLDS):
            total = Counter()
            for hist, errors, excluded, over, upper, fresh, repeats, covered, invalid in leaves:
                n, d = len(hist), errors[i]
                if mode == "persistent":
                    # Draw a single wrong-or-right flag for each distinct probe.
                    if len(set(hist)) != len(dict(hist)):
                        continue
                    n = len(set(hist))
                    d = sum(w[j] != y for j,y in set(hist))
                wt = num**d*(den-num)**(n-d)*den**(B-n)
                total["mass"] += wt
                total["excluded"] += wt*((excluded >> i)&1)
                total["count_failure"] += wt*((over >> i)&1)
                total["rate_failure"] += wt*int(p > upper)
                total["invalid"] += wt*int(invalid[i] > 0)
                total["valid_coverage"] += wt*(covered-invalid[i])
                total["new_cost"] += wt*fresh
                total["repeat_cost"] += wt*repeats
                total["stop_early"] += wt*int(fresh+repeats < B)
            assert total["mass"] == scale
            if mode == "independent":
                for key in ("excluded", "count_failure", "rate_failure", "invalid"):
                    assert 10*total[key] <= scale
            yield dict(pair_price=prices[-1], error=str(F(tol,2)), mode=mode, p=str(p),
                       world="".join(map(str,w)), denominator=scale, **dict(total))


def save(out, name, rows):
    with (out/name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    curves, audit, results = [], [], []
    for price, tol in product((1,2), (0,1)):
        prices = (1,1,1,1,price)
        best = solver(prices,tol)
        for b in range(B+1):
            x = experiment(b,price,tol)
            d = x.decide()
            value, cost, j = best(0,ZERO,b)
            assert value == TOTAL*d.expected and cost == TOTAL*(d.repeat_cost+d.new_cost)
            fixed, vals = controls(b, prices, tol)
            assert value >= max(vals)
            curves.append(dict(pair_price=price,error=str(F(tol,2)),budget=b,scale=TOTAL,
                               stop=d.stop*TOTAL,adaptive=value,fixed=vals[0],novel_only=vals[1],
                               one_probe=vals[2],cyclic=vals[3],fixed_counts=",".join(map(str,fixed)),
                               new_cost=int(TOTAL*d.new_cost),repeat_cost=int(TOTAL*d.repeat_cost),
                               first=j,states=len(x._planner.values)))
            if b == B:
                tree, leaves = policy(x,best,prices,tol)
                audit.append(tree)
                results.extend(hidden(prices,tol,leaves))
        best.cache_clear()
    save(out, "budget.tsv", curves)
    save(out, "worlds.tsv", results)
    (out/"policies.json.gz").write_bytes(gzip.compress(
        json.dumps(audit, sort_keys=True, separators=(",",":")).encode(), mtime=0))
    groups = []
    for price, err, mode, p in sorted(set((r["pair_price"], r["error"],r["mode"],r["p"]) for r in results)):
        rows = [r for r in results if (r["pair_price"], r["error"],r["mode"],r["p"])==(price,err,mode,p)]
        assert len(rows)==32
        means = {k:sum(r[k] for r in rows)/sum(r["denominator"] for r in rows)
                 for k in ("excluded","count_failure","rate_failure","invalid","valid_coverage",
                           "new_cost","repeat_cost","stop_early")}
        groups.append(dict(pair_price=price, error=err, mode=mode, p=p, **means,
                           max_exclusion=max(r["excluded"]/r["denominator"] for r in rows)))
    save(out,"summary.tsv",groups)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    start = time.perf_counter()
    run(Path(sys.argv[1]))
    print(f"wall seconds {time.perf_counter()-start:.3f}")
    print("peak RSS KiB (Linux)",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
