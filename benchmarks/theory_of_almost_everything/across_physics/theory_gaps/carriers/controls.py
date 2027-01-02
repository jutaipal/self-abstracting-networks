"""Independent coverage check including channels absent from the winning pair."""
import csv
from itertools import combinations
import json
from pathlib import Path
import numpy as np

from terrain import withdraw, raw

NAMES=("EE","PP","GG","PG","GP","H")
PAIRS=list(combinations(range(6),2))
DISTINCT=[z for z,p in enumerate(PAIRS) if p!=(0,5)]


def settings():
    for size in range(1,13):
        for c in "PG":
            yield c,c*size
        for j in range(size+1):
            word="B"*j+"A"*(size-j)
            for c in "ET":
                yield c,word


def main():
    assert __debug__
    fields=list(settings())
    count=0
    selected=[]
    for w in (3,4,6):
        raw_costs=[]
        for c,word in fields:
            vals=[withdraw(a,w,2,5,c,word) for a in NAMES]
            # Different state, constant and command order. Include every
            # local-application and particle-storage control.
            assert vals==[withdraw(a,w,7,1,c,word[::-1]) for a in NAMES]
            assert vals[0]==vals[5]
            raw_costs.append(vals)
            count+=2*len(NAMES)
        for q in range(1,5):
            windows=[]
            for vals in raw_costs:
                row=[]
                for value in vals:
                    ys=[]
                    for baseline in range(17*q,18*q):
                        ref,busy=raw(value,q,baseline,0,0)
                        ys.append(busy-ref)
                    row.append([min(ys),max(ys)])
                windows.append(row)
            windows=np.array(windows)
            gaps=np.array([np.maximum(windows[:,i,0]-windows[:,j,1],
                                      windows[:,j,0]-windows[:,i,1]) for i,j in PAIRS]).T
            if (w,q)==(3,2):
                for report in json.loads(Path("design/channels.json").read_text()):
                    mask=np.array([c in report["channels"] for c,_ in fields])
                    missing=np.nonzero(~(gaps[mask]>4).any(0))[0]
                    assert ["/".join(NAMES[v] for v in PAIRS[k]) for k in missing]==report["unresolved"]
            for case in json.loads(Path("design/grid.json").read_text()):
                if (w,q)!=(case["w"],case["q"]):
                    continue
                r=case["r"]
                for n in range(1,13):
                    allowed=np.array([len(word)<=n for _,word in fields])
                    g=gaps[allowed][:,DISTINCT]
                    assert g.min(1).max()<=4*r
                    best_any=int(g.max(0).min())
                    best_pair=int(np.maximum(g[:,None,:],g[None,:,:]).min(2).max())
                    if best_any>4*r:
                        break
                assert n==case["front"][0]["n"]
                minimum=n
                if len(case["front"][0]["batch"])==3:
                    # The saved triple reaches the best gap available with
                    # any number of questions at this peak.
                    assert best_any==case["front"][0]["gap"]
                while best_pair<=4*r:
                    n+=1
                    assert n<=12
                    allowed=np.array([len(word)<=n for _,word in fields])
                    g=gaps[allowed][:,DISTINCT]
                    best_pair=int(np.maximum(g[:,None,:],g[None,:,:]).min(2).max())
                last=case["front"][-1]
                assert n==last["n"] and len(last["batch"])==2 and best_pair==last["gap"]
                selected.append([w,q,r,minimum,n,best_pair])
    assert len(selected)==36
    with Path("out/controls.tsv").open("w",newline="") as f:
        wr=csv.writer(f,delimiter="\t",lineterminator="\n")
        wr.writerow("width bin radius peak_any peak_two best_gap_two".split())
        wr.writerows(selected)
    print(count,"independent resource executions",len(selected),"frontiers and 16 ablations")


if __name__=="__main__":
    main()
