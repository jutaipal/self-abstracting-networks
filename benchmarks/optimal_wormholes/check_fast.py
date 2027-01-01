"""Equivalence and extra negative controls, after inspecting the main comparison."""
from time import perf_counter_ns
from pathlib import Path
from statistics import median
import json
import sys
import numpy as np
from layer1_fast import group_radii,views,calibrate
from layer1_trial import SEEDS,F,S,C,N,fixture,anchor,save
from check_layer1 import load


def run(out):
    timings=[]
    controls=[]
    same=0
    for seed in SEEDS:
        x,tele,trace,blanks,event,targets,truth,standards,gain,bias,err=fixture(seed)
        original=json.loads((out/f"{seed}.json").read_text())
        start=perf_counter_ns()
        groups,proposals=views(x,trace,blanks,F)
        timings.append(dict(seed=seed,item="features",ns=perf_counter_ns()-start))
        assert [m["dims"] for m in original["shapes"]]==groups
        for i in range(5):
            start=perf_counter_ns()
            assert group_radii(x[:F],x)[0]==groups
            timings.append(dict(seed=seed,item="group_only",ns=perf_counter_ns()-start))
        rows=load(out/f"{seed}_test.tsv")
        choices=load(out/f"{seed}_choices.tsv")
        for task,signal in targets.items():
            raw=bias+gain*(truth+err+signal[:,None,None])
            y=(anchor(raw,standards)-truth).mean(axis=(1,2))
            start=perf_counter_ns()
            pred,choice,_=calibrate(proposals,y[:C],F,S,seed)
            timings.append(dict(seed=seed,item="SC_"+task,ns=perf_counter_ns()-start))
            previous=[float(r["group_policy"]) for r in rows if r["task"]==task]
            np.testing.assert_array_equal(pred,previous)
            prev,=[r for r in choices if r["policy"]=="group_policy" and r["task"]==task]
            assert all(str(v)==prev[k] for k,v in choice.items())
            same+=1
        # Conditional nulls. Preserve the entire measurement error within a
        # block. Re-pair mixed offsets and X independently in each split.
        rng=np.random.default_rng(119000+seed)
        correction=targets["mixed"]+err.mean(axis=(1,2))
        for repeat in range(16):
            perm=np.concatenate([rng.permutation(np.arange(i,j)) for i,j in zip((0,F,S,C),(F,S,C,N))])
            pred,choice,_=calibrate(proposals,correction[perm[:C]],F,S,seed+100+repeat)
            controls.append(dict(seed=seed,repeat=repeat,**choice,
                test_mse=float(np.mean((pred-correction[perm[C:]])**2))))
    save(out/"fast_timing.tsv",timings)
    save(out/"permutations.tsv",controls)
    print("Identical held-out decisions and predictions",same,"of",len(SEEDS)*9)
    print("Additional promotions on permuted blocks",sum(r["accepted"] for r in controls),"of",len(controls))
    print("Nonzero incumbents on permuted blocks",sum(r["base"]!="zero" for r in controls))
    print("Nonzero selections on permuted blocks",sum(r["selected"]!="zero" for r in controls))
    for name in ("group_only","features","SC_"):
        ns=[r["ns"] for r in timings if r["item"].startswith(name)]
        print(name,"median ms",round(median(ns)*1e-6,4))


if __name__=="__main__":
    run(Path(sys.argv[1]))
