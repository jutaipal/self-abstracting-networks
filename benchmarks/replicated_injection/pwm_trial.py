"""Native PWM500 inputs and targets, independent locked evaluator."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from data import Panel, check_splits, M
from pwm_predict import control_bank, scan, raw_network, prediction_menu


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def evaluate(panel, clean, noisy, change, reps, prediction):
    test = prediction[:len(clean)]
    before, after = np.split(prediction[len(clean):],2)
    delta=(after-before).reshape(M,reps,-1).mean(1)
    truth=change.reshape(M,reps,-1).mean(1)
    err=test-clean
    rare_row=np.max(np.abs(clean),axis=1)>=10.
    cat=np.max(np.abs(err),axis=1)>10.
    active = panel.kind>0
    weak = panel.kind==1
    rare = weak & (panel.rate < 1/M)
    private = weak & (panel.roles=="private")
    decoy = ~active
    power=np.linalg.norm(delta,axis=1)
    norm=np.linalg.norm(truth,axis=1)
    recovered=np.linalg.norm(delta-truth,axis=1)**2 < .5*norm**2
    def signed(group):
        mask = group[:,None] & (np.abs(truth)>.5)
        return np.mean((delta[mask]*np.sign(truth[mask]))>=.25*np.abs(truth[mask]))
    def subset(mask):
        return np.mean(err[mask]**2) if np.any(mask) else ""
    # Decoy calibration uses the documented first 64 sorted indices.
    ids=np.flatnonzero(decoy)
    threshold=np.quantile(power[ids[:64]],.95)
    return dict(clean_mse=np.mean(err**2),noisy_mse=np.mean((test-noisy)**2),
                noisy_R2=1-np.mean((test-noisy)**2)/np.var(noisy,axis=0).mean(),
                high_n=rare_row.sum(),high_mse=subset(rare_row),low_mse=subset(~rare_row),
                cat=cat.mean(),severity=np.abs(err[cat]).max(1).mean() if cat.any() else "",
                strong=recovered[panel.kind==2].mean(),weak=recovered[weak].mean(),
                rare=recovered[rare].mean(),private=recovered[private].mean(),
                weak95=np.mean(recovered[weak] & (power[weak]>threshold)),
                decoy95=np.mean(power[ids[64:]]>threshold),
                specificity=np.mean(power[decoy]<=.5),weak_signed=signed(weak),
                rare_signed=signed(rare),rare_error=np.mean((delta[rare]-truth[rare])**2),
                decoy_rms=np.sqrt(np.mean(delta[decoy]**2)),n_rare=rare.sum(),
                delta_digest=digest(delta),pred_digest=digest(test))


def trial(seed, jaspar, out, pilot):
    start=perf_counter()
    def log(stage):
        print(seed,stage,round(perf_counter()-start,2),flush=True)
    budgets=[(768,256)] if pilot else [(1536,512),(6144,2048)]
    nt=1024 if pilot else 4096
    reps=2 if pilot else 16
    epochs=2 if pilot else 12
    panel=Panel(jaspar,seed)
    nmax,vmax=budgets[-1]
    x,_,train=panel.sample(nmax,1,"pairs")
    v,_,val=panel.sample(vmax,2,"pairs")
    test,clean,noisy=panel.sample(nt,3,"pairs")
    before,after,change=panel.probes(reps,"pairs")
    # Paired probes share backgrounds within the test set by construction.
    # Added draws can exactly equal an empty bin by chance. Use separate
    # checks for before and after to allow a within-pair zero change.
    check_splits(x,v,test,before)
    check_splits(x,v,test,after)
    keys={min(a.tobytes(),(3-a[::-1]).tobytes()):i for i,a in enumerate(before)}
    for i,a in enumerate(after):
        if keys.get(min(a.tobytes(),(3-a[::-1]).tobytes()), i) != i:
            raise ValueError("probe overlap across background pairs")
    allx=np.concatenate([x,v,test,before,after])
    meta=dict(seed=seed,epochs=epochs,reps=reps,n_test=nt,
              hashes={name:digest(arr) for name,arr in zip(
                  "x train v val test clean noisy before after change filters".split(),
                  (x,train,v,val,test,clean,noisy,before,after,change,panel.filters))})
    log("panel")
    results=[]
    timing={}
    banks={"real":panel.filters, "shuffled":control_bank(panel.filters,seed)}
    prepared={}
    for name,bank in banks.items():
        tic=perf_counter()
        prepared[name]=scan(allx,bank)
        timing["scan_"+name]=perf_counter()-tic
        log("scan_"+name)
    for n,nv in budgets:
        ids=np.r_[0:n,nmax:nmax+nv,nmax+vmax:len(allx)]
        for control in (["signal","permuted"] if n==nmax else ["signal"]):
            key=f"{n}_{control}"
            g=np.random.default_rng([seed,301])
            y,yv=[a.astype(float) for a in (train[:n],val[:nv])]
            if control=="permuted":
                y,yv=g.permutation(y,axis=0),g.permutation(yv,axis=0)
            tic=perf_counter()
            pred,history,model_hash=raw_network(allx[ids],y,seed,epochs)
            timing[key+"_CNN"]=perf_counter()-tic
            meta[key]=dict(losses=history,network=model_hash,discovery=digest(y),confirm=digest(yv))
            log(key+"_CNN")
            for name in (["real","shuffled"] if control=="signal" else ["real"]):
                tic=perf_counter()
                fits,info,order=prediction_menu(prepared[name][ids],banks[name],y,yv,pred,seed)
                timing[key+"_"+name]=perf_counter()-tic
                meta[key][name]=dict(fits=info,top=order[:128].tolist())
                for arm,fit in fits.items():
                    if not np.isfinite(fit).all():
                        raise FloatingPointError(f"{seed}, {arm}")
                    summary=evaluate(panel,clean,noisy,change,reps,fit[n+nv:])
                    details=info.get(arm,{})
                    results.append(dict(seed=seed,n=n,nv=nv,control=control,bank=name,arm=arm,
                                        p=details.get("p",""),lower=details.get("lower",""),
                                        **summary))
                log(key+"_"+name)
    timing.update(elapsed=perf_counter()-start,worker_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    prefix=out/str(seed)
    prefix.with_suffix(".json").write_text(json.dumps(meta,sort_keys=True,indent=1)+"\n")
    prefix.with_suffix(".times").write_text(json.dumps(timing,sort_keys=True,indent=1)+"\n")
    with prefix.with_suffix(".tsv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    log("complete")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("jaspar",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--first",type=int,default=0)
    ap.add_argument("--end",type=int,default=10)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for seed in ([60003] if args.pilot else range(60201+args.first,60201+args.end)):
        trial(seed,args.jaspar,args.out,args.pilot)
