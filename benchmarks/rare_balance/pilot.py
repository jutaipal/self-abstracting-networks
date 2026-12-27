"""Paired rare-exposure pilot. Run with BLAS threads=1. No biological data."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

P, C, R = 128, 8, 3
SCENARIOS = ("masked", "shared", "partial_null", "permuted")
METHODS = ("baseline", "full_ridge", "random", "static", "adaptive", "oracle", "all_rows")


def generate(seed, scenario):
    rng = np.random.default_rng(seed)
    freq = .35 / np.arange(1, P + 1)**.75
    order = rng.permutation(P)
    freq = freq[order]
    common = np.flatnonzero(order < 6)
    rare = rng.choice(np.flatnonzero(order >= 3*P//4), 6, False)
    weak = rng.choice(np.setdiff1d(np.arange(P), np.r_[common, rare]), 8, False)
    q = np.linalg.qr(rng.normal(size=(C,C)))[0].T
    beta = np.zeros((P,C))
    beta[common] = (rng.choice([-1,1],6)*np.array([14,12,10,9,8,7]))[:,None]*q[np.arange(6)%3]
    rare_axis = q[3] if scenario != "shared" else q[2]
    beta[rare] = (rng.choice([-1,1],6)*np.linspace(10,6,6))[:,None]*rare_axis
    beta[weak] = rng.choice([-1,1],8)[:,None]*q[np.arange(8)%3]
    if scenario == "partial_null":
        beta[rare] = 0
    parts = []
    for n in (2048,512,512,1024,4096):
        x = (rng.random((n,P)) < freq).astype(float)
        clean = x @ beta
        y = clean+rng.normal(size=clean.shape)
        if scenario == "permuted":
            y = y[rng.permutation(n)]
            clean = np.zeros_like(clean)
        parts.append((x,y,clean))
    if scenario == "permuted":
        beta = np.zeros_like(beta)
    return parts,beta,rare


def fit(x,y,w,rank=R):
    """Weighted ridge, then optimal rank-constrained ridge projection."""
    w = w/w.sum()
    mx, my = w@x, w@y
    # Keep scale in natural fit coordinates for all weighted variants.
    sd = np.maximum(x.std(0),.02)
    z = (x-mx)/sd
    g = z.T@(w[:,None]*z) + .02*np.eye(x.shape[1])
    h = z.T@(w[:,None]*(y-my))
    b = np.linalg.solve(g,h)
    if rank is not None:
        cov = h.T@b
        _,v = np.linalg.eigh((cov+cov.T)/2)
        u = b@v[:,-rank:]
        b = u@v[:,-rank:].T
    else:
        u = np.eye(x.shape[1])
    # Store basis in raw indicator coordinates. Natural readout can only rotate
    # and rescale within its span.
    b = b/sd[:,None]
    basis = u/sd[:,None]
    return b,my-mx@b,basis


def calibrate(basis,x,y):
    z=x@basis
    mu=z.mean(0)
    sd=np.maximum(z.std(0),1e-8)
    z=(z-mu)/sd
    head=np.linalg.solve(z.T@z/len(z)+.001*np.eye(z.shape[1]),z.T@(y-y.mean(0))/len(z))
    b=(basis/sd)@head
    return b,y.mean(0)-mu@(head/sd[:,None])


def nominate(x,y,model,eligible,used):
    residual = y-(x@model[0]+model[1])
    z = x-x.mean(0)
    norm = np.sqrt((z*z).sum(0))
    score = np.linalg.norm(z.T@residual,axis=1)/np.maximum(norm,1e-12)
    allowed = np.setdiff1d(eligible,used)
    return allowed[np.argsort(-score[allowed],kind="stable")[:8]]


def row_weights(x, ids):
    f=x.mean(0)
    w=np.ones(len(x))
    if len(ids):
        scale=np.clip(np.sqrt(.1/np.maximum(f[ids],1/len(x))),1,8)
        w=np.maximum(w,(x[:,ids]*scale).max(1))
    return w/w.mean()


def random_match(ids,eligible,f,rng):
    avail=list(eligible)
    chosen=[]
    for j in ids:
        allowed=np.array(avail)
        dist=np.abs(np.log(np.maximum(f[allowed],1e-9)/max(f[j],1e-9)))
        near=allowed[np.argsort(dist,kind="stable")[:min(8,len(allowed))]]
        k=int(rng.choice(near))
        chosen.append(k);avail.remove(k)
    return np.array(chosen,dtype=int)


def evaluate(b,intercept,beta,rare,x,clean):
    true_norm=np.linalg.norm(beta,axis=1)
    err=np.linalg.norm(b-beta,axis=1)
    rare_active=rare[true_norm[rare]>0]
    null=true_norm==0
    return dict(risk=float(np.mean((x@b+intercept-clean)**2)),
                rare_found=int(np.sum(err[rare_active]<=.5*true_norm[rare_active])),
                rare_total=len(rare_active),
                rare_mse=float(np.mean((b[rare]-beta[rare])**2)),
                total_found=int(np.sum((true_norm>0)&(err<=.5*true_norm))),
                null_power=float(np.mean(b[null]**2)),
                false=int(np.sum(np.linalg.norm(b[null],axis=1)>=1)),
                absent_rare_false=int(np.sum((true_norm[rare]==0)&(np.linalg.norm(b[rare],axis=1)>=1))))


def trial(seed,scenario):
    parts,beta,rare=generate(seed,scenario)
    (x,y,_),(d1,y1,_),(d2,y2,_),(cal,cy,_),(test,_,clean)=parts
    f=x.mean(0)
    eligible=np.flatnonzero((f<=np.median(f))&(x.sum(0)>=2))
    if len(eligible)<16:
        raise ValueError("insufficient eligible candidates")
    t=time.perf_counter()
    base=fit(x,y,np.ones(len(x)))
    base_time=time.perf_counter()-t
    t=time.perf_counter()
    first=nominate(d1,y1,base,eligible,[])
    common_time=base_time+time.perf_counter()-t
    t=time.perf_counter()
    static_ids=np.r_[first,nominate(d2,y2,base,eligible,first)]
    static_time=common_time+time.perf_counter()-t
    t=time.perf_counter()
    mid=fit(x,y,row_weights(x,first))
    adaptive_ids=np.r_[first,nominate(d2,y2,mid,eligible,first)]
    adaptive_time=common_time+time.perf_counter()-t
    t=time.perf_counter()
    random_ids=random_match(static_ids,eligible,f,np.random.default_rng([seed,928]))
    random_time=static_time+time.perf_counter()-t
    methods={"baseline":([],base_time),"full_ridge":([],0),
             "random":(random_ids,random_time),"static":(static_ids,static_time),
             "adaptive":(adaptive_ids,adaptive_time),"oracle":(rare,0),"all_rows":([],0)}
    rows=[]
    for method,(ids,prep) in methods.items():
        t=time.perf_counter()
        xx,yy=x,y
        if method=="all_rows":
            xx=np.concatenate([x,d1,d2,cal]);yy=np.concatenate([y,y1,y2,cy])
        w=row_weights(xx,ids)
        model=base if method=="baseline" else fit(xx,yy,w,rank=None if method=="full_ridge" else R)
        elapsed=prep+time.perf_counter()-t
        cname="native"
        versions=[(cname,model[:2],elapsed)]
        if method!="all_rows":
            t=time.perf_counter()
            corrected=calibrate(model[2],cal,cy)
            versions.append(("calibrated",corrected,elapsed+time.perf_counter()-t))
        for phase,(b,intercept),secs in versions:
            rows.append(dict(seed=seed,scenario=scenario,method=method,phase=phase,
                        n=4096,fit_s=secs,ess=float(w.sum()**2/(w@w)),
                        nominated=len(ids),rare_nominated=int(np.isin(ids,rare).sum()),
                        ids=",".join(str(i) for i in ids),
                        **evaluate(b,intercept,beta,rare,test,clean)))
    return rows


def save(path,rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t")
        w.writeheader();w.writerows(rows)
    tmp.replace(path)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--seed",type=int,default=19300)
    ap.add_argument("--count",type=int,default=12)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in range(args.seed,args.seed+args.count):
        for scenario in SCENARIOS:
            rows.extend(trial(seed,scenario))
        save(args.out/"raw.tsv",rows)
        print(f"{seed-args.seed+1}/{args.count} seed={seed}",flush=True)
    summaries=[]
    fields=("risk","rare_found","rare_total","rare_mse","total_found","null_power","false","absent_rare_false","rare_nominated","ess","fit_s")
    for scenario in SCENARIOS:
        for method in METHODS:
            for phase in ("native","calibrated"):
                subset=[r for r in rows if (r["scenario"],r["method"],r["phase"])==(scenario,method,phase)]
                if not subset:continue
                group=dict(scenario=scenario,method=method,phase=phase,seeds=len(subset))
                group.update({k:float(np.mean([r[k] for r in subset])) for k in fields})
                baseline=[r for r in rows if (r["scenario"],r["method"],r["phase"])==(scenario,"baseline",phase)]
                for k in ("risk","rare_found","rare_mse","false"):
                    d=np.array([r[k]-b[k] for r,b in zip(subset,baseline)])
                    group[k+"_diff"]=float(d.mean())
                    group[k+"_se"]=float(d.std(ddof=1)/np.sqrt(len(d))) if len(d)>1 else 0.
                summaries.append(group)
    save(args.out/"summary.tsv",summaries)
    (args.out/"parameters.json").write_text(json.dumps(dict(first=args.seed,count=args.count,numpy=np.__version__,P=P,C=C,rank=R),indent=2)+"\n")


if __name__=="__main__":
    main()
