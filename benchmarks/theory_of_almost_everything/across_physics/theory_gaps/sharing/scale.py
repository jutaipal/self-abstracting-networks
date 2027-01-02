"""Exploratory proportional-vs-additive study. Fit on the two earlier schedules."""
import csv
from pathlib import Path
from statistics import median
import json
import sys
import numpy as np
from score import score, dump, OUT, HERE
from design import SEEDS

FRESH = (852103,852149)


def pairs(folder,seed,wide):
    data={}
    with (folder/f"{seed}.csv").open() as f:
        for row in csv.DictReader(f):
            a,p,r,b,active,swap,t=(int(row[x]) for x in ["A","P","R","block","active","swap","ns"])
            if (a==r==active==1)==wide:
                k=b,swap,active,a,r
                assert p not in data.setdefault(k,{})
                data[k][p]=t
    return np.array([[data[k][0],data[k][1]] for k in sorted(data)])


def fit(folder):
    rows=[]
    for seed in SEEDS:
        s,p=pairs(folder,seed,False).T
        assert len(s)==280
        rows.append([float(median(p-s)),float(median(p/s))])
    return rows


def qubits():
    with (HERE/"table105.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["type"]=="pair"]
    ans={}
    for begin in [1,3]:
        # Inputs below are doubled ppm for exact half-unit bounds.
        sub=[q for q in rows if int(q["target"]) in (begin,begin+1)]
        assert len(sub)==4
        box={}
        for k in [1,2,4]:
            low,high=[],[]
            for t in sub:
                z=2*int(t["error_ppm"])
                err=2*k*int(t["fit_ppm"])+1
                low.append(max(0,z-err))
                high.append(z+err)
            d_min=low[0]*low[3]-high[1]*high[2]
            d_max=high[0]*high[3]-low[1]*low[2]
            box[k]=dict(interval_in_squared_ppm=[d_min/4,d_max/4],
                        excludes_zero=not d_min<=0<=d_max)
        ans[begin]=box
    return ans


def main():
    assert __debug__
    orig=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"observed"
    if len(sys.argv)>2 and sys.argv[2]=="freeze":
        OUT.mkdir(exist_ok=True)
        dump("frozen.json",fit(orig))
        return
    folder=Path(sys.argv[2]) if len(sys.argv)>2 else orig
    frozen=json.loads((HERE/"results/frozen.json").read_text())
    assert fit(orig)==frozen
    dump("frozen.json",frozen)
    c=np.array(json.loads((OUT/"design.json").read_text())["crossed"]["answer"]["c"])
    results={}
    measured={}
    for seed,(d,r) in zip(FRESH,frozen):
        measured[seed]=score(seed,folder,c)
        s,p=pairs(folder,seed,True).T
        assert len(p)==40
        preds=np.stack([s+d,s*r,s*0.5],axis=1)
        err=np.abs(preds-p[:,None])/1.e6
        avg=err.reshape(20,2,3).mean(axis=1)
        results[seed]=dict(typical_delta_ns=d,typical_ratio=r,labels=["delta","ratio","half"],
            mean_absolute_ms=err.mean(axis=0).tolist(),median_absolute_ms=np.median(err,axis=0).tolist(),
            within_1ms=(err<=1).sum(axis=0).tolist(),
            ratio_beats_delta=int(sum(avg[:,1]<avg[:,0])),
            ratio_beats_half=int(sum(avg[:,1]<avg[:,2])))
        np.savetxt(OUT/f"holdout_{seed}.csv",np.column_stack((s,p,preds)),fmt="%.6f",
                   delimiter=",",comments="",header="serial_ns,parallel_ns,delta_ns,ratio_ns,half_ns")
    dump("new_timing.json",measured)
    dump("scale.json",dict(holdout=results,spin=qubits()))


if __name__=="__main__":
    main()
