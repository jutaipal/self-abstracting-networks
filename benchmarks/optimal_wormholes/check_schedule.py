"""Offline comparisons only. The Lean controller never reads a trace."""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean
import csv
import sys

from check_stopping import PRICES, BUDGETS, SPECIAL, catalog, dataset, load


def key(r):
    return tuple(r[k] for k in ("case", "e", "B", "q", "p", "scan"))


def sizes(r):
    return list(map(int, str(r["plan"]).split(","))) if r["plan"] else []


def delay(xs):
    return max((i + 2*(k-1) for i,k in enumerate(xs,1)), default=0)


def partitions(root):
    # Each mask identifies one subset of the h-1 possible interior cuts.
    best = {}
    total = 0
    for h in range(1,17):
        for mask in range(1 << (h-1)):
            ends = [0] + [i+1 for i in range(h-1) if mask & (1<<i)] + [h]
            xs = [b-a for a,b in zip(ends,ends[1:])]
            # Score the delay after each individual probe, including all fees.
            regret = max(2*b+j-2*t for j,(a,b) in enumerate(zip(ends, ends[1:]),1)
                         for t in range(a+1,b+1))
            assert regret == delay(xs)
            total += 1
            k = h,len(xs)
            best[k] = min(best.get(k,10**9),regret)
    seen = set()
    for row in load(root/"partitions.tsv"):
        h,m = row["h"],row["m"]
        xs = sizes(row)
        assert sum(xs)==h and min(xs)>0 and len(xs)<=m and (h,m) not in seen
        seen.add((h,m))
        assert row["tax"] == delay(xs)
        assert (row["tax"],len(xs)) == min((best[h,j],j) for j in range(1,m+1))
    assert seen == set(best)
    print("Exhaustive integer schedules",total,"horizon and budget pairs",len(seen))


@lru_cache(None)
def optimal(h, m):
    # Independent check. Try each possible delay ceiling and add the
    # allowed block widths one by one. No triangle identity or binary search.
    if not h:
        return 0,0
    for risk in range(1,2*h+1):
        covered = 0
        for j in range(1,min(m,risk)+1):
            covered += 1+(risk-j)//2
            if covered >= h:
                return risk,j
    raise AssertionError((h,m))


def risk(a,g,prices):
    # All possible no-hit cutoffs including the final one.
    return min([a+sum(prices)] +
               [max(a+sum(prices[:j]),g-x) for j,x in enumerate(prices)])


def check(r,old):
    label,e,B,q,p,scan = key(r)
    n,raw,plan,terms = catalog(label,e)
    if B < 2*n:
        assert r["status"] == "short"
        return
    data = dataset(label + "-0-0" if label.isdigit() else label)
    width = len(data[0]) if data else 4
    forced = sum(min(x)+e<x[0] for x in data)
    V = raw*q+p*n
    literal = V + n*p
    zero = q*(1+8*n)+p*n
    floor = zero + scan*8*(width-1)*q*forced
    w = max(0,B-6*n)
    def horizon(setup,l):
        if w < setup+3:
            return 0
        h = (w-setup-1)//2
        if p:
            h = max(0,min(h, (V-l-p*setup-1-2*p)//(4*p)))
        if h:
            assert 2*h+1+setup<=w and (not p or V-l>p*setup+2*p*(1+2*h))
        assert 2*h+3+setup>w or (p and V-l<=p*setup+2*p*(3+2*h))
        return h
    fee = scan*(n+1)
    comparisons = 2*max(1,(2*horizon(0,zero)).bit_length())
    setup = fee+comparisons
    gated = not horizon(setup,zero)
    h = horizon(setup,floor)
    m = min(h,max(0,w-setup-2*h))
    xs = sizes(r)
    assert (h,m)==(r["h"],r["maxchecks"])
    assert all(x>0 for x in xs) and sum(xs)==h and len(xs)<=m
    assert (r["tax"],len(xs)) == optimal(h,m) == (delay(xs),len(xs))
    assert xs == sorted(xs,reverse=True)
    assert r["setup"] == (0 if gated else fee if not h else setup)
    assert r["paid"] == n+r["setup"]+2*r["slots"]+r["checks"]
    assert r["paid"]+r["deploy"]<=B
    assert (r["bits"],r["deploy"],r["stored"],r["built"],r["kept"]) in terms
    assert q*r["bits"]+p*(r["paid"]+r["deploy"])==r["loss"]
    exhaustive = min((q*b+p*(plan+d) for b,d,*_ in terms if plan+d<=B),default=None)
    best = min(b for b,*_ in terms)
    stream = [(0,raw,n)]
    if r["changes"]:
        stream.extend(tuple(map(int,x.split("/"))) for x in r["changes"].split(","))
    for (i,b,d),(j,z,v) in zip(stream,stream[1:]):
        assert 0<=i<j<=r["visited"]<=w//2
        assert q*b+p*d>q*z+p*v>=floor
        assert any((z,v)==t[:2] for t in terms)
    assert r["closed"] or r["visited"]==w//2
    if r["closed"]:
        _,b,d=stream[-1]
        assert q*b+p*d==min(q*y+p*k for y,k,*_ in terms)
    atomic = min(q*b+p*(n+2*i+d) for i,b,d in stream)
    assert r["loss"]>=atomic

    def follow(sizes,auto):
        t = used = 0
        low = literal
        v = V
        b,d = raw,n
        paid = n+r["setup"]
        for i,k in enumerate(sizes):
            if r["closed"] and t>=r["visited"]:
                break
            costs = [p*(1+2*x) for x in sizes[i:]]
            debt = v+p*paid-low
            g = v-floor
            if auto and risk(debt+costs[0],g,costs[1:]) >= max(debt,g-costs[0]):
                break
            t += k
            used += 1
            paid += 2*k+1
            _,b,d=max(z for z in stream if z[0]<=t)
            v=q*b+p*d
            low=min(low,v+p*paid)
        return used,t,b,d,v+p*paid,low
    used,t,b,d,loss,_ = follow(xs,True)
    assert (used,t,b,d,loss)==tuple(r[z] for z in ("checks","slots","bits","deploy","loss"))
    assert r["unused"]==max(0,t-r["visited"])
    reason = ("gate" if gated else "scan" if not h else
              "complete" if r["closed"] and t>=r["visited"] else
              "horizon" if used==len(xs) else "stop")
    assert reason==r["status"]
    full=follow(xs,False)
    assert full[-2:]==(r["full"],r["bestcheck"])
    # Same setup fee, probe horizon, maximum check count. Merge any
    # remaining suffix into the last permitted check.
    doubled=[]
    left=h
    while left:
        k=left if len(doubled)+1==m else min(left,(n+1)*2**len(doubled))
        doubled.append(k)
        left-=k
    matched=follow(doubled,True)[4]
    assert delay(xs)<=delay(doubled)
    prior=old[key(r)]["loss"]
    outcome = ("still" if loss>literal else "cleared") if prior>literal else (
              "new" if loss>literal else "neither")
    return [*key(r),literal,prior,loss,matched,atomic,r["bestcheck"],best,b,
            plan,exhaustive,comparisons if h else 0,r["paid"],delay(xs),
            delay(doubled),outcome,forced,r["status"],int(atomic==literal)]


def main(root):
    partitions(root)
    rows = []
    for source in ("examples","grid"):
        old = {key(r):r for r in load(Path("single_results")/(source+".tsv"))}
        seen=set()
        for r in load(root/(source+".tsv")):
            assert key(r) not in seen
            seen.add(key(r))
            result=check(r,old)
            if result:
                rows.append(result)
        assert seen==old.keys()
        if source=="grid":
            assert seen=={(str(i),e,b,*pr,s) for i,e,b,pr,s in
                          product(range(81),[0,1],BUDGETS,PRICES,[0,1])}
        else:
            assert len(seen)==8*len(SPECIAL)
        print(source,len(seen),"paired runs verified")
    names=("case e B q p scan literal prior current matched_doubling atomic bestcheck "
           "minimum_bits bits exhaustive_plan exhaustive_loss planning paid tax doubling_tax "
           "outcome forced status atomic_literal").split()
    grid=[x for x in rows if x[0].isdigit() and x[5]==1]
    focus=[x for x in grid if x[2:5]==[2048,2,1]]
    assert len(focus)==162 and sum(x[7]>x[6] for x in focus)==55
    for name,table in [("comparison",rows),("failures",[x for x in focus if x[20]!="neither"])]:
        with (root/(name+".tsv")).open("w") as f:
            out=csv.writer(f,delimiter="\t",lineterminator="\n")
            out.writerow(names)
            out.writerows(table)
    for q,p in PRICES:
        for b in BUDGETS:
            xs=[x for x in grid if x[2:5]==[b,q,p]]
            avgs=[round(mean(x[j] for x in xs)/q,3) for j in (6,7,8,9,10,11)]
            print("B",b,"price",f"{p}/{q}","raw/previous/new/matched/atomic/bestcheck",*avgs,
                  "bits match",sum(x[12]==x[13] for x in xs),
                  dict(sorted(Counter(x[20] for x in xs).items())))
    print("Focus split by atomic literal optimum",
          sorted(Counter((x[20],x[23]) for x in focus).items()))
    print("Mean planner, planning work overall, delay and matched delay",
          *(round(mean(x[j] for x in focus),3) for j in (16,17,18,19)))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main(Path(sys.argv[1]))
