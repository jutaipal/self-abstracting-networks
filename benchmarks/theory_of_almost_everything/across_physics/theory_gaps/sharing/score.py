"""One row per complete hardware block. Keep every cell and all controls."""
from math import comb
from pathlib import Path
import csv
import json
import sys
import numpy as np
from design import SEEDS

HERE=Path(__file__).resolve().parent
OUT=Path("results")


def dump(name,v):
    (OUT/name).write_text(json.dumps(v,indent=1,allow_nan=False)+"\n")


def qubits(design):
    with (HERE/"table105.csv").open() as f:
        rows=list(csv.DictReader(f))
    def values(kind):
        return {(int(t["target"]),int(t["partner"])):np.array([int(t["error_ppm"]),int(t["fit_ppm"])])
                for t in rows if t["type"]==kind}
    single=values("single")
    pairs=values("pair")
    assert len(pairs)==8 and len(single)==4
    # Half the last quoted unit for each value. No independent-error assumption.
    def test(a,key):
        c=np.array(design[key]["answer"]["c"])
        z=np.stack(a)
        t=int(c@z[:,0])
        radius={k:float(k*z[:,1].sum()+len(c)/2) for k in [1,2,4]}
        return dict(contrast=t,halfwidth=radius,excludes_zero={k:abs(t)>r for k,r in radius.items()})
    results={}
    for i in range(1,5):
        a=[pairs[k] for k in sorted(pairs) if k[0]==i]
        results[f"target{i}"]=dict(test(a,"pair"),
            minus_single=[int(m[0]-single[i,0][0]) for m in a])
    for first in [1,3]:
        arr=[pairs[k] for k in sorted(pairs) if first<=k[0]<first+2]
        record=test(arr,"rectangle")
        c=np.array(design["rectangle"]["answer"]["c"])
        target=np.array([int(m[0]) for m in arr])
        # Predict one cell using only the other three in the same readout group.
        pred=[-int(c[j])*sum(int(c[i]*target[i]) for i in range(4) if i!=j) for j in range(4)]
        assert set(abs(np.array(pred)-target))=={abs(record["contrast"])}
        results[f"targets{first}_{first+1}"]=dict(record,observed=target.tolist(),predicted=pred)
    dump("spin.json",results)


def summary(v):
    pos=int((v>0).sum())
    neg=int((v<0).sum())
    n=pos+neg
    ref=min(1.,2*sum(comb(n,i) for i in range(min(pos,neg)+1))/2**n)
    return dict(median=float(np.median(v)),positive=pos,negative=neg,tied=len(v)-n,
                sign_reference=ref,chunk_medians=np.median(v.reshape(4,5),axis=1).tolist())


def score(seed,folder,c):
    times=np.zeros((20,2,2,8),dtype=np.int64)
    schedule=[]
    with (folder/f"{seed}.csv").open() as f:
        for idx,row in enumerate(csv.DictReader(f)):
            d={k:int(v) for k,v in row.items()}
            block=d["block"]
            assert d["seed"]==seed and (block,d["order"])==divmod(idx,32)
            assert d["lead"]==block%2
            assert d["requests"]==4194304 and d["sum_payload"]==40632320000
            assert d["sum_labels"]==d["requests"]*([63,2**20-1][d["A"]])//2
            bits=[d[k] for k in ["active","swap","A","P","R"]]
            assert set(bits)<={0,1}
            j=4*d["A"]+2*d["P"]+d["R"]
            place=(block,d["active"],d["swap"],j)
            assert times[place]==0 and d["ns"]>0
            times[place]=d["ns"]
            schedule.append(bits)
    assert np.all(times>0) and len(schedule)==640
    result = dict(cell_medians_ms=np.median(times,axis=(0,2)).tolist())
    result["cell_medians_ms"]=(np.array(result["cell_medians_ms"])/1.e6).tolist()
    for name,arr in [("ms",times/1.e6),("logratio",np.log(times.astype(float)))]:
        contrast=arr@c
        mean=contrast.mean(axis=2)
        effects=dict(active=mean[:,1],sham=mean[:,0],adjusted=mean[:,1]-mean[:,0],
                     route0=contrast[:,1,0]-contrast[:,0,0],
                     route1=contrast[:,1,1]-contrast[:,0,1])
        result[name]={k:summary(v) for k,v in effects.items()}
        np.savetxt(OUT/f"{name}_{seed}.csv",np.stack(list(effects.values()),axis=1),
                   delimiter=",",fmt="%.12f",header=",".join(effects),comments="")
    return result


def main():
    assert __debug__
    design=json.loads((OUT/"design.json").read_text())
    qubits(design)
    c=np.array(design["crossed"]["answer"]["c"])
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"observed"
    measured={seed:score(seed,folder,c) for seed in SEEDS}
    dump("timing.json",measured)
    for seed,r in measured.items():
        for key in ["ms","logratio"]:
            print(seed,key,[(k,round(v["median"],4),v["positive"]) for k,v in r[key].items()])


if __name__=="__main__":
    main()
