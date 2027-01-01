"""Direct economic objective and per-failure lower bounds, after the primary test."""
from check_stopping import BUDGETS, PRICES, load
from functools import lru_cache
from itertools import combinations_with_replacement, product
from pathlib import Path
from statistics import mean
import csv
import sys


def exhaustive(v,n,unit,fee,room):
    # All integer nonincreasing returns and every adapted decision to buy
    # a later check, with a fee at each check. A policy sees only its past.
    xs=[(v,)+z for z in combinations_with_replacement(range(v,-1,-1),n)]
    opt=[min(x[t]+unit*t for t in range(n+1)) for x in xs]
    @lru_cache(None)
    def score(prefix,t,j):
        stop=max(xs[i][t]+t*unit+j*fee-opt[i] for i in prefix)
        best=stop
        for k in range(t+1,n+int(room)):
            groups={}
            for i in prefix:
                groups.setdefault(xs[i][k],[]).append(i)
            risk=max(score(tuple(group),k,j+1) for group in groups.values())
            best=min(best,risk)
        return best
    return score(tuple(range(len(xs))),0,0)


def main(root):
    tests=list(load(root/"economic.tsv"))
    small=tests[:-32]
    assert len(small)==9*6*4*3*2
    for x in small:
        v,n,u,a,room=[x[k] for k in ("v","n","unit","fee","room")]
        ref=exhaustive(v,n,u,a,room)
        assert ref==x["regret"]
        if x["buy"]:
            assert room and n*u+a==ref
        else:
            assert (max(v-u,0) if n else 0)==ref
    print("Adaptive checkpoint games checked against all monotone paths",len(small))
    refs=iter(tests[-32:])
    for B,(q,p) in product(BUDGETS,PRICES):
        for N in (max(0,B-24)//2,max(0,B-25)//2):
            action=next(refs)
            assert action["n"]==N and action["unit"]==2*p
            if B==2048 and p>0:
                assert action["buy"]==0
    comps={(r["case"],r["e"]): r for r in load(root/"comparison.tsv")
           if r["case"].isdigit() and r["B"]==2048 and r["q"]==2 and r["scan"]==1}
    focus=[]
    for r in load(root/"grid.tsv"):
        if (r["B"],r["q"],r["scan"])!=(2048,2,1):
            continue
        c=comps[r["case"],r["e"]]
        assert c["literal"]==218 and c["p"]==1
        # The entire traversal has closed inside the deployment reserve.
        # There is no possible gain between changes. Include the option
        # to stop immediately after setup without even buying a probe.
        assert r["closed"] and 2*r["visited"]+20<=2048-24
        hits=[tuple(map(int,x.split("/"))) for x in r["changes"].split(",") if x]
        def best(setup):
            return min([(218+setup,0)]+[(2*bits+dep+4+setup+2*i+1,i)
                                      for i,bits,dep in hits])
        cold,at=best(0)
        scan,_=best(5)
        paid,k=best(19)
        assert c["atomic"]<=cold<=scan<=paid
        # 19 is the full entry price if planning is purchased.
        actualfee,_=best(r["setup"])
        assert actualfee<=c["current"]
        focus.append([r["case"],r["e"],c["forced"],c["prior"],c["current"],
                      c["atomic"],cold,at,scan,paid,k,actualfee,c["outcome"]])
    assert len(focus)==162
    old=[x for x in focus if x[3]>218]
    assert len(old)==55
    print("Failure subset, better/equal/worse vs literals after each sunk fee")
    for j in [5,6,8,9,11]:
        print(j,*(sum((r[j]>218)-(r[j]<218)==flag for r in old) for flag in (-1,0,1)))
    print("Late oracle with full fee on new failures, unavoidable losses",
          sum(x[11]>218 for x in focus if x[12]=="new"))
    print("Literal minimax at half-bit price for either horizon, mean loss 109,",
          "raw strictly beaten by free atomic prefixes",sum(x[5]<218 for x in focus),
          "prior strictly beats literals",sum(x[3]<218 for x in focus))
    print("Mean atomic, best paid one-block after full setup, actual",
          *(round(mean(x[j] for x in focus)/2,3) for j in (5,9,4)))
    with (root/"diagnosis.tsv").open("w") as f:
        out=csv.writer(f,delimiter="\t",lineterminator="\n")
        out.writerow(("case e forced prior current free_atomic one_check at_probe "
                      "after_scan after_full_setup paid_at_probe after_actual_setup outcome").split())
        out.writerows(focus)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main(Path(sys.argv[1]))
