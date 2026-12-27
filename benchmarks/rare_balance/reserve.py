"""Protected residual direction follow-up. NumPy only."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from pilot import generate, fit, calibrate, nominate, row_weights, random_match, evaluate, save, SCENARIOS

METHODS = ("rank3","rank4","rank4_weighted","reserve_uniform","reserve_weighted","reserve_random","full_ridge")

def trial(seed, scenario):
    parts,beta,rare=generate(seed,scenario)
    if scenario=="permuted":
        parts=[(x,y-y.mean(0),clean) for x,y,clean in parts]
    (x,y,_),(d1,y1,_),(d2,y2,_),(cal,cy,_),(test,_,clean)=parts
    f=x.mean(0)
    eligible=np.flatnonzero((f<=np.median(f))&(x.sum(0)>=2))
    t=time.perf_counter()
    base=fit(x,y,np.ones(len(x)))
    base_time=time.perf_counter()-t
    t=time.perf_counter()
    first=nominate(d1,y1,base,eligible,[])
    ids=np.r_[first,nominate(d2,y2,base,eligible,first)]
    prep=base_time+time.perf_counter()-t
    t=time.perf_counter()
    random_ids=random_match(ids,eligible,f,np.random.default_rng([seed,928]))
    random_prep=prep+time.perf_counter()-t
    residual=y-x@base[0]-base[1]
    rows=[]
    for method in METHODS:
        chosen=ids if method in ("rank4_weighted","reserve_weighted") else random_ids if method=="reserve_random" else []
        t=time.perf_counter()
        w=row_weights(x,chosen)
        np.testing.assert_allclose(w.mean(),1.)
        elapsed=0.
        if method=="rank3":
            model=base
            elapsed=base_time
        elif method.startswith("reserve"):
            rb,ri,ru=fit(x,residual,w,rank=1)
            model=(base[0]+rb,base[1]+ri,np.concatenate([base[2],ru],axis=1))
            elapsed=random_prep if method=="reserve_random" else prep if method=="reserve_weighted" else base_time
        else:
            model=fit(x,y,w,rank=None if method=="full_ridge" else 4)
            if method=="rank4_weighted":
                elapsed=prep
        elapsed+=time.perf_counter()-t
        t=time.perf_counter()
        corrected=calibrate(model[2],cal,cy)
        for phase,(b,intercept),seconds in (("native",model[:2],elapsed),("calibrated",corrected,elapsed+time.perf_counter()-t)):
            rank=int(np.linalg.matrix_rank(b))
            assert rank <= (3 if method=="rank3" else 8 if method=="full_ridge" else 4)
            rows.append(dict(seed=seed,scenario=scenario,method=method,phase=phase,rank=rank,fit_s=seconds,
                ess=float(w.sum()**2/(w@w)),rare_nominated=int(np.isin(chosen,rare).sum()),ids=",".join(map(str,chosen)),**evaluate(b,intercept,beta,rare,test,clean)))
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--seed",type=int,default=19350)
    ap.add_argument("--count",type=int,default=12)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in range(args.seed,args.seed+args.count):
        for scenario in SCENARIOS:
            a=trial(seed,scenario)
            if seed==args.seed:
                b=trial(seed,scenario)
                assert [{k:v for k,v in r.items() if k!="fit_s"} for r in a]==[{k:v for k,v in r.items() if k!="fit_s"} for r in b]
            rows.extend(a)
        save(args.out/"raw.tsv",rows)
        print(f"{seed-args.seed+1}/{args.count} seed={seed}",flush=True)
    summaries=[]
    fields=("risk","rare_found","rare_total","rare_mse","total_found","null_power","false","absent_rare_false","rare_nominated","ess","fit_s","rank")
    for scenario in SCENARIOS:
        for method in METHODS:
            for phase in ("native","calibrated"):
                subset=[r for r in rows if (r["scenario"],r["method"],r["phase"])==(scenario,method,phase)]
                group=dict(scenario=scenario,method=method,phase=phase,seeds=len(subset))
                group.update({k:float(np.mean([r[k] for r in subset])) for k in fields})
                baseline=[r for r in rows if (r["scenario"],r["method"],r["phase"])==(scenario,"rank4",phase)]
                for k in ("risk","rare_found","rare_mse","false"):
                    d=np.array([r[k]-b[k] for r,b in zip(subset,baseline)])
                    group[k+"_diff"]=float(d.mean())
                    group[k+"_se"]=float(d.std(ddof=1)/np.sqrt(len(d))) if len(d)>1 else 0.
                summaries.append(group)
    save(args.out/"summary.tsv",summaries)
    (args.out/"parameters.json").write_text(json.dumps(dict(first=args.seed,count=args.count,numpy=np.__version__,replay="first seed, all scenarios, exact excluding timing"),indent=2)+"\n")

if __name__=="__main__":
    main()
