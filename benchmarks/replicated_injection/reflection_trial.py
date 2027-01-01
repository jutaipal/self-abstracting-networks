"""Direct comparison on the updated graph-language branch's own task generator."""
import csv
from pathlib import Path
from time import perf_counter
import sys
import numpy as np

from san.lang import multitask_eb as engine
from benchmarks.unified_language.run_pillar7_robust_fhs_vc_eb import _gen_multitask_vc_suite
from reflection import reflection_gate

CASES=[
    ("UltraWeak_035x_M8_Floor",48),("Outlier5pct_RandomSign_035x_M8",48),
    ("Compound_RandomSign_035x_M8",48),("Hetero10x_RandomSign_035x_M8",48),
    ("Compound_RandomSign_06x_M8",48),("R5_PureNull_Outlier_M8",128),
    ("R5_PureNull_Compound_M8",128),("Skew_PureNull_M8",32),
]


def generate(case,seed):
    ts,truth=_gen_multitask_vc_suite(case,seed)
    if case.startswith("Skew"):
        # Counterexample. E[y|X]=0 but the conditional median depends on x0.
        # Whole-sign symmetry given X fails. Keep the true conditional-mean test.
        rng=np.random.default_rng([seed,874])
        def skew(x):
            return (np.sign(x[:,0])*(20*(rng.random(len(x))<.05)-1)
                    +rng.normal(scale=.1,size=len(x)))
        ts=[(a,b,c,skew(a),skew(b),z) for a,b,c,_,_,z in ts]
    return ts,truth


def trial(case,seed):
    start=perf_counter()
    ts,truth=generate(case,seed)
    result=engine.run_multitask_eb_pool(ts,method="robust_fhs_vc_eb")
    selected=result.selected_features
    base=np.stack([x[2][:,selected]@w + b for x,w,b in
                   zip(ts,result.weights_by_task,result.intercepts_by_task)])
    answers={"native":(selected,base,None)}
    train=[(x[0],x[3]) for x in ts]
    confirm=[(x[1],x[4]) for x in ts]
    for arm,robust,clip in [("split_clip",True,True),("split_raw",True,False),("energy_clip",False,True)]:
        ids,sel,w,offs=reflection_gate(train,confirm,engine,robust=robust,clip=clip)
        p=np.stack([x[2][:,sel]@c+b for x,c,b in zip(ts,w,offs)])
        answers[arm]=(sel,p,ids)
    mu=np.stack([x[5] for x in ts])
    rows=[]
    for arm,(sel,p,ids) in answers.items():
        error=np.abs(p-mu)
        r2=(1-np.mean(np.mean(error**2,1)/np.var(mu,axis=1))) if truth else ""
        high=error>.35
        rows.append([case,seed,arm,int(set(sel)==set(truth)),int(bool(set(sel)-set(truth))),
                     len(sel),len(set(truth)&set(sel)),np.mean(error**2),r2,high.mean(),
                     error[high].mean() if high.any() else "",",".join(map(str,sel)),
                     "" if ids is None else ",".join(map(str,ids))])
    return rows,perf_counter()-start


if __name__=="__main__":
    pilot="--pilot" in sys.argv
    path=Path(sys.argv[1])
    start=perf_counter()
    with path.open("w",newline="") as f:
        out=csv.writer(f,delimiter="\t",lineterminator="\n")
        out.writerow("case seed arm exact fwer kept hits clean_mse r2 cat severity selected screen".split())
        for i,(case,count) in enumerate(CASES):
            ids=[90200+i] if pilot else list(range(91000+200*i,91000+200*i+count))
            if i==0 and not pilot:
                ids+=list(range(5))
            for seed in ids:
                rows,_=trial(case,seed)
                out.writerows(rows)
            f.flush()
            print(case,len(ids),round(perf_counter()-start,2),flush=True)
