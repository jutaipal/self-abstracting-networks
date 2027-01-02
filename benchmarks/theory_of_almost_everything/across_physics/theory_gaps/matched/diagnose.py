"""Post-hoc diagnostics. No feedback to probe or calibration selection."""
from pathlib import Path
from collections import Counter
import csv
import json
from search import OUT,save
from live import ARMS,PROTOCOLS
from math import comb

AUDIT=Path(__file__).resolve().parent/"live"


def nearest(spec,bits):
    # Minimum Hamming distance to any full ideal response, with a
    # label tie marked unknown. Never use the actual installed budget.
    best=[1000,1000]
    assert spec["radius"]==0
    for label,spare in spec["rows"]:
        d=sum(int(bit)!=int(k<=spare[ARMS.index(a)])
              for bit,(a,k) in zip(bits,spec["fixed"]))
        best[label]=min(best[label],d)
    return -1 if best[0]==best[1] else int(best[0]>best[1])


def summarize(pairs):
    result={}
    for key in ["fixed","nearest","adaptive"]:
        correct=fp=fn=unknown=0
        for c,t in pairs:
            if t[key]==-1: unknown+=1
            elif c==t[key]: correct+=1
            elif c: fn+=1
            else: fp+=1
        result[key]=dict(correct=correct,false_positive=fp,false_negative=fn,abstain=unknown)
    result["adaptive_correct_fixed_other"]=sum(t["adaptive"]==c!=t["fixed"] for c,t in pairs)
    result["fixed_correct_adaptive_other"]=sum(t["fixed"]==c!=t["adaptive"] for c,t in pairs)
    return result


def main():
    plans=json.loads((OUT/"search.json").read_text())
    cases={}
    violations=Counter()
    counts=Counter()
    for seed in [862103,862141]:
        with (AUDIT/f"decisions_{seed}.csv").open() as f:
            rows=list(csv.DictReader(f))
        info={r["case"]:r for r in rows}
        for r in rows:
            key=r["protocol"],seed,int(r["b"]),int(r["shared"])
            v=cases.setdefault(key,{})
            if int(r["method"]):
                v["adaptive"]=int(r["call"])
            else:
                v["fixed"]=int(r["call"])
                v["nearest"]=nearest(plans[PROTOCOLS[key[0]][0]],r["bits"])
                assert v["fixed"]==-1 or v["nearest"]==v["fixed"]
        with (AUDIT/f"audit_{seed}.csv").open() as f:
            for line in csv.DictReader(f):
                if line["method"]=="cal": continue
                r=info[line["id"]]
                if r["protocol"]=="unmatched": continue
                a=int(line["arm"])
                debit=2*(a==1 and int(r["shared"]))+2*(a!=0 and r["protocol"]=="bypass")
                expected=int(int(line["units"])<=int(r["b"])-debit)
                name="adaptive" if int(line["method"]) else "fixed"
                counts[name]+=1
                violations[name]+=int(expected!=int(line["bit"]))
    assert len(cases)==128
    per={name:summarize([(k[3],t) for k,t in cases.items() if k[0]==name]) for name in PROTOCOLS}
    valid={k:v for k,v in cases.items() if k[0]!="unmatched"}
    # Pair labels within (seed,protocol,b) only. Under an exchangeable
    # no-label-effect null, opposite calls in a pair have two possible orders.
    correct=reversed_order=same=0
    for name,seed,b in {k[:3] for k in valid}:
        z=[valid[name,seed,b,c]["adaptive"] for c in range(2)]
        if z==[0,1]: correct+=1
        elif z==[1,0]: reversed_order+=1
        else: same+=1
    n=correct+reversed_order
    reference=min(1.,2*sum(comb(n,i) for i in range(min(correct,reversed_order)+1))/2**n)
    totals=summarize([(k[3],t) for k,t in valid.items()])
    save("diagnostic.json",dict(protocols=per,matched=totals,bits=dict(counts),violations=dict(violations),
        paired_adaptive=dict(correct=correct,reversed=reversed_order,same=same,swap_reference=reference)))
    print("Hardware decisions and matched-label controls verified.")


if __name__=="__main__":
    main()
