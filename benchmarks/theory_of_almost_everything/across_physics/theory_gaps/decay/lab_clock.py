"""Post-test stress checks for the carbon lead. No new confirmatory claims."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from lab_repeat import paired, later, tests
from lab_sync import calendar, correlation, center
from search import loss


def daily(reference,forecast,y,time,seed):
    # When a forecast increment is rotated, its squared norm is constant.
    # Match clock hour exactly. Only complete days enter this diagnostic.
    ids,groups=calendar(time)
    error=(y-reference)[ids]
    inc=(forecast-reference)[ids]
    check=correlation(error,inc,groups,seed)
    gain=error**2-(error-inc)**2
    return dict(whole_day_shift_p_two_sided=check["p"],days=len(gain),
                days_won=int(np.sum(gain.mean(axis=1)>0)),
                rmse_drop=float(1-np.sqrt(np.mean((error-inc)**2)/np.mean(error**2))),
                day_centered=correlation(center(error),center(inc),groups,seed))


def simple(train,test):
    def single(data):
        return {**data,"aux":data["aux"][:,:4]}
    ref=tests(train,test)
    temp=tests(single(train),single(test))["aux"]
    y=test["y"]
    return dict(clock=loss(y,ref["clock"])**.5,temp_only_added=loss(y,temp)**.5,
                all_added=loss(y,ref["aux"])**.5,
                temp_control=daily(ref["clock"],temp,y,test["origin"],19189),
                full_control=daily(ref["clock"],ref["aux"],y,test["origin"],19189))


def main():
    g=np.load("lab_grid.npz")
    t,v=later()
    n=int(len(g["time"])*.4)
    results={}
    for k,name in [(2,"C14"),(5,"Ra226")]:
        train=paired(g["time"][:n],g["obs"][:n,[2,5,6,7,8]],k)
        test=paired(t,v,k)
        results[name]=simple(train,test)
    # Simulate the full daily matched test under independent noise or a
    # known common fluctuation, with the same gaps and sample sizes.
    idx,groups=calendar(test["origin"])
    stats=[]
    for seed in range(128000,128256):
        rng=np.random.default_rng(seed)
        a=center(rng.normal(size=idx.shape))
        b=center(rng.normal(size=idx.shape))
        stats.append([seed]+[correlation(a,b+amp*a,groups,seed+10000)["p"]
                             for amp in (0,.03,.10)])
    results["simulation"]=stats
    print({k:v for k,v in results.items() if k!="simulation"})
    print("rejections at 0.0125",np.sum(np.array(stats)[:,1:]<.0125,axis=0))
    Path("clock_checks.json").write_text(json.dumps(results,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
