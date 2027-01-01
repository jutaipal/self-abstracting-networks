"""One final pass over the locked temporal tails and predeclared contrasts."""
import json
from pathlib import Path
import numpy as np
from panels import TASKS,blocks,subset
from search import predict,loss,synthetic

def audit(record):
    return next((g["name"] for g in record["gate"] if g["bits"]>0),record["baseline"])


def shifts(x,y,groups,seed):
    """Randomly roll the correction vector inside each contiguous block."""
    rng = np.random.default_rng(seed)
    trials = np.zeros(4095)
    for ix in groups:
        z = np.fft.irfft(np.fft.rfft(x[ix])*np.fft.rfft(y[ix]).conj(),n=len(ix))
        trials += z[rng.integers(0,len(ix),len(trials))]
    target = x@y
    return float((1+np.count_nonzero(trials >= target-1e-8*max(1,abs(target))))/4096)


def compare(y,ref,p,seed):
    reduction = (y-ref)**2-(y-p)**2
    ix = np.array_split(np.arange(len(y)),16)
    totals = np.array([reduction[t].sum() for t in ix])
    diff = np.array([0.])
    for v in totals:
        diff = np.r_[diff-v,diff+v]
    pflip = np.mean(diff>=totals.sum()-1e-10*max(1,abs(totals.sum())))
    return dict(rmse_ratio=float(np.sqrt(loss(y,p)/loss(y,ref))),
                win_blocks=int(sum(totals>0)),mse_gain_by_block=[float(reduction[t].mean()) for t in ix],
                halves=[float(1-loss(y[g],p[g])/loss(y[g],ref[g])) for g in
                        np.array_split(np.arange(len(y)),2)],
                p_sign=float(pflip),p_shift=shifts(y-ref,p-ref,ix,seed))


def main():
    records=json.loads(Path("choices.json").read_text())
    results = {}
    for j,name in enumerate(TASKS):
        rec = records[name]
        ref = rec["baseline"]
        chosen = audit(rec)
        tr,_,_,test = blocks(name)
        pred = predict(tr,[test],name.startswith("room"))[0]
        y = test["y"]
        pairs = {"audit":(chosen,ref),"screen":(rec["challenger"],ref),
                 "full_versus_clock":("mixed","clock"),
                 "previous_aux":("aux","clock"),"state_only":("state","clock")}
        if name.startswith("room"):
            pairs.update(full_versus_local=("mixed","local"),environment_with_fan=("both","state"),
                         fan_with_environment=("both","aux"))
            for field in ("pressure","temperature","humidity","tvoc"):
                pairs[field]=("both","without_"+field)
        contrasts={}
        for k,(a,b) in pairs.items():
            contrasts[k] = dict(candidate=a,reference=b,**compare(y,pred[b],pred[a],75000+j))
        metrics={k:dict(rmse=loss(y,p)**.5,mae=float(abs(y-p).mean())) for k,p in pred.items()}
        results[name] = dict(n=len(y),baseline=ref,default=rec["choice"],audit=chosen,
                             metrics=metrics,tests=contrasts)
        print(name,ref,chosen,{k:round(v["rmse"],5) for k,v in metrics.items()})
        for k,c in contrasts.items():
            if k in ("audit","previous_aux") or name.startswith("room"):
                print(k,round(c["rmse_ratio"],4),c["win_blocks"],
                      round(c["p_sign"],5),round(c["p_shift"],5),np.round(c["halves"],4))
    controls=json.loads(Path("controls.json").read_text())
    examples=[]
    for r in controls:
        sim=synthetic(r["seed"],r["kind"],5000)
        tr,ts=subset(sim,slice(2000)),subset(sim,slice(3500,None))
        pred=predict(tr,[ts])[0]
        gain=1-loss(ts["y"],pred[audit(r)])/loss(ts["y"],pred[r["baseline"]])
        examples.append(dict(seed=r["seed"],kind=r["kind"],audit=audit(r),gain=gain))
    results["synthetic"]=examples
    for k in (0,2,5):
        print("synthetic",k,[round(x["gain"],3) for x in examples if x["kind"]==k])
    Path("scores.json").write_text(json.dumps(results,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
