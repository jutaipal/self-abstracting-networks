"""Cross whole channels between sources while preserving the marginal data.

Offline diagnostic. Same seed, same class, held-out sources only. Keep a
whole-block rotation as a positive control and use different rotations per
channel as the negative control. The block identities never reach decideBlock.
"""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np
from check_stopping import load
from check_wave0 import oracle
from check_deep import fields


def make(out):
    groups = defaultdict(list)
    for line in (out/"blocks.tsv").read_text().splitlines():
        name,e,*rows=line.split("\t")
        if name.endswith("_sc"):
            seed,idx=name[:-3].split("-")
            assert e=="1" and len(rows)==3
            groups[seed,int(idx)%2].append((name[:-3],rows))
    assert len(groups)==6
    data=[]
    for key,group in groups.items():
        n=len(group)
        assert n==12
        for mode,delta in [("together",(1,1,1)),("apart",(0,1,2))]:
            for i,(name,_) in enumerate(group):
                src=[group[(i+k)%n] for k in delta]
                tag="_".join([mode,name]+[s[0] for s in src])
                data.append("\t".join([tag,"1"]+[s[1][j] for j,s in enumerate(src)]))
    (out/"alignment.tsv").write_text("\n".join(data)+"\n")


def check(out):
    original={r["case"][:-3]:r for r in load(out/"decisions.tsv") if r["case"].endswith("_sc")}
    inputs={z[0]:z[2:] for z in (x.split("\t") for x in (out/"alignment.tsv").read_text().splitlines())}
    logged=list(load(out/"alignment_decisions.tsv"))
    assert len(inputs)==len(logged)==144 and {r["case"] for r in logged}==set(inputs)
    blocks={z[0][:-3]:z[2:] for z in (x.split("\t") for x in (out/"blocks.tsv").read_text().splitlines())
            if z[0].endswith("_sc")}
    for mode in ("together","apart"):
        sub=[r for r in logged if r["case"].startswith(mode+"_")]
        assert len(sub)==len(blocks)==len(original)==72
        for j in range(3):
            assert Counter(inputs[r["case"]][j] for r in sub)==Counter(x[j] for x in blocks.values())
        assert sum(fields(r["previous"])[-1] for r in sub)==sum(fields(r["previous"])[-1] for r in original.values())
        gains=[]
        for r in sub:
            _,name,*sources=r["case"].split("_")
            assert len(set(sources))==(1 if mode=="together" else 3)
            assert inputs[r["case"]]==[blocks[src][j] for j,src in enumerate(sources)]
            if mode=="together":
                assert r["result"]==original[sources[0]]["result"]
            xs=np.array([list(map(int,x.split(","))) for x in inputs[r["case"]]])
            plan,terms,shared=oracle(xs,r["e"],r["cap"])
            previous=fields(r["previous"])
            answer=fields(r["result"])
            assert answer[:5] in terms and plan+answer[1]<=r["B"]
            best=min(2*t[0]+t[1] for t in terms)
            assert 2*answer[0]+answer[1]==best
            buy=shared is not None and 2*shared[0]+shared[1]+9<previous[-1]-previous[5]
            assert (r["buy"]=="true")==buy
            gains.append((previous[-1]-answer[-1])/2)
        print(mode,"blocks",len(sub),"buys",sum(x>0 for x in gains),
              "saving",sum(gains),"mean saving",round(sum(gains)/len(sub),6))
    print("Channel multisets and total independent prices identical in both arms.")


if __name__=="__main__":
    {"make":make,"check":check}[sys.argv[1]](Path(sys.argv[2]))
