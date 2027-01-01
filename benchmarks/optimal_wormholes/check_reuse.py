"""Offline only. Compare against prior costs, all programs and funded cutoffs."""
from pathlib import Path
from statistics import mean
import sys

from check_deep import offsets, key, fields, enumerate_models, evaluate
from check_entry import wtl, save
from check_nested import curves
from check_stopping import load


def identity(row):
    return key(row),row["cap"],row["nest"]


def score(row, orig):
    # Recheck frozen comparator, exhaustive numerical body boxes and every
    # available checkpoint before using its result for paired comparisons.
    previous = evaluate(orig)
    assert row["previous"] == orig["previous"]
    if previous is None:
        assert row["pass"] == row["buy"] == row["result"] == "-"
        return None
    label,e,B,q,p = key(row)
    n = previous["n"]
    rows = offsets(label)
    rent = 40 if label=="rent" else 0
    _,terms,_ = enumerate_models(rows,e,row["nest"],rent,row["cap"])
    prior = fields(row["previous"])
    ans = fields(row["result"])
    b,d,stored,built,kept,paid,setup,blocks,slots,unused,total = ans
    assert ans[:5] in terms and paid+d<=B and setup==prior[6]
    assert paid==n+setup+blocks+2*slots and 0<=unused<=slots
    assert total==q*b+p*(paid+d) and total<=prior[-1]
    active = p>0 and n>0 and prior[6]==2*n+1
    assert row["pass"] == str(active).lower()
    if active:
        assert setup == 1+n+(n-1)+1
    buy = row["buy"]=="true"
    clear = not row["nest"] or n<4
    ready = active and clear and prior[5]+prior[1]+2*(n+1)+1<=B
    oracle = previous["first"]
    assert buy == bool(ready and oracle is not None and oracle<prior[-1])
    if buy:
        assert total==oracle and paid==prior[5]+2*(n+1)+1 and unused==0
        assert blocks==1 and slots==n+1 and kept==built==1
        body = curves(rows,e)
        assert body is not None and stored==body+3
        assert b==1+8*n+stored+3*n+rent
    else:
        assert prior==ans
    # Compare with a standalone direct fit also credited with removing the
    # old validation slots. No gains are claimed against this counterfactual.
    return dict(case=label,e=e,B=B,q=q,p=p,cap=row["cap"],nest=row["nest"],n=n,
                literal=previous["literal"],prior=prior[-1],paid_scan=previous["current"],
                reused=total,ablate=prior[-1]-(n*p if active else 0),
                best_stop=previous["best_stop"],exhaustive=previous["exhaustive"],
                model=q*b+p*d,optimum=previous["optimum"],active=int(active),buy=int(buy))


def describe(name,rs):
    def avg(k):
        return round(mean(x[k]/x["q"] for x in rs),6)
    print(name, len(rs), "vs prior W/T/L",wtl(rs,"reused","prior"),
          "vs literal",wtl(rs,"reused"),"vs best funded stop",wtl(rs,"reused","best_stop"))
    print("means prior / second pass / reuse / streamlined direct without gate",
          *(avg(k) for k in ("prior","paid_scan","reused","ablate")))
    print("buys",sum(x["buy"] for x in rs),"optimal deployed",sum(x["model"]==x["optimum"] for x in rs))
    if all(x["exhaustive"] is not None for x in rs):
        print("mean exhaustive",avg("exhaustive"),"vs exhaustive",wtl(rs,"reused","exhaustive"))


def main(out):
    groups = {}
    for name in ("examples","fresh","grid","challenge"):
        old = {identity(r):r for r in load(Path("deep_results")/(name+".tsv"))}
        inp = list(load(out/(name+".tsv")))
        assert len(inp)==len(old) and set(map(identity,inp))==set(old)
        rows = [score(r,old[identity(r)]) for r in inp]
        groups[name] = [r for r in rows if r is not None]
        print(name,len(rows),"jobs",len(groups[name]),"funded")
    allrows = sum(groups.values(),[])
    print("All funded jobs",len(allrows),"regressions",sum(x["reused"]>x["prior"] for x in allrows))
    focus = [x for x in groups["grid"] if (x["B"],x["q"],x["p"])==(2048,2,1)]
    fresh = groups["fresh"]
    assert len(focus)==162 and len(fresh)==192
    assert wtl(focus,"reused")=="161/0/1" and all(x["reused"]==x["prior"] for x in focus)
    assert all(x["reused"]==x["best_stop"] for x in focus+fresh)
    for name,rs in [("original",focus),("additional",fresh)]:
        describe(name,rs)
        # Maximum tolerable surcharge at unchanged decisions and ample slack.
        extra = sum(r["prior"]-r["reused"] for r in rs)
        print("break-even extra units per job",extra,"/",len(rs),
              "one extra unit per active job changes total cost by",
              (sum(x["active"] for x in rs)-extra)/2, "bits relative to prior")
    gains = [x for x in fresh if x["buy"]]
    assert {(x["case"],x["e"]) for x in gains} == {
        ("f21",0),("f42",0),("f21",1),("f42",1),("f42",2)}
    for x in gains:
        assert x["model"]==x["optimum"]
        print(x["case"],"e",x["e"],"prior / reused",x["prior"]/2,x["reused"]/2)
    save(out/"paired.tsv",focus+fresh)
    ch = groups["challenge"]
    keys = ("n","B","q","cap","nest")
    for k in sorted({tuple(r[s] for s in keys) for r in ch}):
        rs = [r for r in ch if tuple(r[s] for s in keys)==k]
        describe("challenge (n,B,q,capacity,nest) "+str(k),rs)
    print("Every exhaustive witness, paid ledger and eligible first checkpoint checked.")


if __name__=="__main__":
    main(Path(sys.argv[1]))
