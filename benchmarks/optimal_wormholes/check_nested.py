"""Independent small-data reference. No Lean terms or envelope fitting code.

Represent expressions as tapes plus affine bit prices. Enumerate depth first.
For each index, try every bounded integer curve by Cartesian product.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
import csv
import sys
from pathlib import Path


@lru_cache(None)
def curves(rows, e):
    if any(z < -e for row in rows for z in row):
        return None
    # Clipping higher entries to the largest observed offset only improves fit
    # and size. Enumerate the entire box including the anchor coordinate.
    maximum = max(max(row) for row in rows)
    width = len(rows[0])
    best = None
    for trial in product(range(maximum+1), repeat=width):
        if all(abs(a-b) <= e for row in rows for a,b in zip(row, trial)):
            price = width + sum(trial)
            best = price if best is None else min(best,price)
    return best


@lru_cache(None)
def trees(n, nested):
    """Each block has (expanded labels, fixed bits, inline body occurrences).
    Prices for the persistent table and the root stream are kept separately.
    """
    complete = []
    visits = 0

    def visit(space, stack, available, table, nextkey):
        nonlocal visits
        visits += 1
        if space == 0:
            tape = tuple(j for t,_,_ in stack for j in t)
            assert len(tape)==n
            groups = tuple(tuple(k for k,x in enumerate(tape) if x==j)
                           for j in range(nextkey))
            assert all(groups)
            def price(xs):
                return (sum(z[1] for z in xs),
                        tuple(i for _,_,ids in xs for i in ids))
            complete.append((len(available), len(table), tape.count(-1),
                             groups, price(table), price(stack)))
            return

        def define(left, rest, block, key):
            visit(left, rest+(block,), available+(block,), table, key)
            call = (block[0], 3+len(table), ())
            visit(left, rest+(call,), available+(call,), table+(block,), key)

        visit(space-1, stack+(((-1,),2,()),), available, table, nextkey)
        define(space-1, stack, ((nextkey,),2,(nextkey,)), nextkey+1)
        for block in available:
            if len(block[0]) <= space:
                visit(space-len(block[0]), stack+(block,), available, table, nextkey)
        if nested and len(stack) >= 2:
            u,v = stack[-2:]
            if len(u[0])+len(v[0]) <= space:
                define(space,stack[:-2],(u[0]+v[0],2+u[1]+v[1],u[2]+v[2]),nextkey)

    visit(n, (), (), (), 0)
    return visits+n, complete


def oracle(data, budget, e, rent, capacity, nested):
    """Search all terms at fixed budget. Return all pairs and price witnesses."""
    n = len(data)
    w = len(data[0]) if data else 4
    centered = [tuple(z-r[0] for z in r) for r in data]
    plan, pool = trees(n,nested)
    if plan > budget:
        return "short",plan,None,None,None
    best, pairs, witnesses = None,set(),set()
    groups_seen = {}
    for build, keep, raw, groups, (fixed, refs), (tokens, copies) in pool:
        deploy = n+build+keep
        if plan+deploy>budget:
            continue
        if groups not in groups_seen:
            groups_seen[groups] = tuple(curves(tuple(centered[i] for i in g), e) for g in groups)
        costs = groups_seen[groups]
        if None in costs:
            continue
        stored = fixed+keep+sum(costs[k] for k in refs)
        if stored>capacity:
            continue
        size = 1 + 8*n + 8*(w-1)*raw + stored + tokens + sum(costs[k] for k in copies)
        score = size + rent*keep
        if best is None or score<best:
            best,pairs,witnesses = score,set(),set()
        if score==best:
            pairs.add((build,keep))
            witnesses.add((size,stored,deploy))
    return ("ok" if pairs else "infeasible"),plan,best,pairs,witnesses


base = [[10,13,10,15],[20,20,25,22],[30,33,30,35],[40,40,45,42],[50,53,50,55]]
def dataset(key):
    if "-" in key:
        i,_,_ = map(int,key.split("-"))
        return [[10*(j+1)+v for v in ((0,1,2),(0,2,1),(0,-1,0))[i//(3**j)%3]]
                for j in range(4)]
    if key.startswith("shuffled"):
        return [base[i] for i in [0,2,4,1,3]]
    return {"none":[[80,1,90,2],[100,0,0,2]], "empty":[], "fourRows":base[:4],
            "novel":[[80,1,90,2],[10,13,10,15],[40,41,42,43],[60,63,60,63]]}.get(key,base)


def check(path, grid):
    seen, tally, scores = set(),Counter(),{}
    with path.open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            key = row["case"]
            assert key not in seen
            seen.add(key)
            args = [int(row[k]) for k in ("budget","e","rent","capacity")]
            result = oracle(dataset(key), *args, row["nested"]=="true")
            status,plan,best,pairs,witnesses = result
            assert status == row["status"],(key,result,row)
            tally[status] += 1
            if status!="ok":
                continue
            got = {tuple(map(int,k.split("/"))) for k in row["all_counts"].split(",")}
            assert got==pairs and int(row["objective"])==best,(key,result,row)
            assert tuple(int(row[k]) for k in ("bits","stored","deploy")) in witnesses
            preferred = tuple(map(int,row["min_work_pair"].split("/")))
            assert preferred in pairs and sum(preferred)==min(map(sum,pairs))
            if row["planning"]:
                assert int(row["planning"])==plan
            tally["multiple_counts"] += len(pairs)>1
            scores[key]=best
    if grid:
        assert seen == {f"{i}-{e}-{m}" for i,e,m in product(range(81),range(2),range(4))}
        for e in range(2):
            gains = [scores[f"{i}-{e}-3"]-scores[f"{i}-{e}-0"] for i in range(81)]
            assert min(gains)>=0
            print("Grid nested gain in bits, e =",e,dict(sorted(Counter(gains).items())))
    else:
        assert len(seen)==25
    print(path.name,len(seen),"matched",dict(sorted(tally.items())))


if __name__=="__main__":
    directory = Path(sys.argv[1])
    check(directory/"examples.tsv",False)
    check(directory/"grid.tsv",True)
