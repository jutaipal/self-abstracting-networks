"""Independent, lower-alpha replication, plus the historical five seeds."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from scipy.stats import t
from unittest.mock import patch

from vc_trial import make, clean_targets, proposals, old, MODE, R5
from gate import admit

HISTORICAL = (7070,18071,22072,31415,27182)


def jobs(pilot):
    if pilot:
        for group,mode in enumerate([MODE,"permuted",R5]):
            yield "pilot", mode, 110000000 + 10000 * group
        return
    for mode in (MODE,R5):
        for seed in HISTORICAL:
            yield "v6", mode, seed
    for group,mode in enumerate([MODE, "permuted",R5]):
        for i in range(128 if group==0 else 1024):
            yield "fresh", mode, 120000000 + group * 20000000 + 10000 * i


def run(job):
    cohort,mode,seed = job
    data = make(mode,.35,seed,600)
    xt,xv,xe,yt,yv,ye,_=zip(*data.values())
    yt,yv,ye = map(np.array, [yt,yv,ye])
    idx,base,z0,coef,_,_,_ = proposals(xt,yt,xv,yv)
    def transform(xs):
        return (np.stack([x[:,idx] for x in xs])-z0)*coef[:,None,:]
    g = transform(xv)
    b = np.broadcast_to(base,yv.shape)
    m = MODE if mode=="permuted" else mode
    with patch.object(old,"_gen_vc_task",lambda label,key,**kw: data[key]):
        ref = old.run_variance_component_trial(m,"VarianceComponent_EB_v05",seed,snr_scale=.35)
    pri = 1/np.arange(1,len(idx)+1,dtype=float)**2
    gc = g-g.mean(1,keepdims=True)
    vc = yv-yv.mean(1,keepdims=True)
    den = np.maximum(np.linalg.norm(gc,axis=(0,1))*np.linalg.norm(vc),1.e-30)
    r = np.einsum("mnk,mn->k",gc,vc)/den
    df = vc.size-len(vc)-1
    p = t.sf(r*np.sqrt(df/np.maximum(1-r**2,1e-15)),df)
    choices = {}
    for alpha in (.001,.05):
        choices[alpha,"signed"] = (p < alpha*pri/pri.sum(),None)
        prev = None
        for name, reserve in (("ranked",1.),("refit",.1)):
            gate = admit(yv,b,g,alpha=alpha,priorities=pri,reserve=reserve)
            if prev is not None:
                assert gate.lower+1e-8 >= .1*prev.lower
                assert gate.observed+1.e-7 >= prev.observed
                assert set(np.flatnonzero(gate.weights)) <= set(np.flatnonzero(prev.weights))
            prev = gate
            choices[alpha,name] = np.array(gate.weights),gate.lower
    truth, mu = clean_targets(mode,.35,seed,data)
    true = {0,8} if mode==MODE else set()
    ge = transform(xe)
    rows=[]
    ref_id=set(ref["selected_idx"])
    rows.append([cohort,mode,seed,"parent","",int(ref_id==true),int(bool(ref_id-true)),
                 ref["test_r2"],"","","","","",",".join(map(str,sorted(ref_id)))])
    for (alpha,name),(a,lower) in choices.items():
        pred=base+ge@a
        chosen=set(idx[a>1.e-9])
        signed=0
        for j, feat in enumerate([0,8]):
            if feat in chosen and mode==MODE:
                beta=(coef*a)[:,np.flatnonzero(idx==feat)[0]]
                signed+=np.sum(beta*np.sign(truth[:,j])>=.25*np.abs(truth[:,j]))
        err=np.abs(pred-mu)
        r2=1-np.mean(((ye-pred)**2).mean(1)/(ye.var(1)+1.e-12))
        cat=err>.35
        rows.append([cohort,mode,seed,name,alpha,int(chosen==true),int(bool(chosen-true)),
                     r2,signed/16 if true else "",np.mean(err**2),cat.mean(),
                     err[cat].mean() if cat.any() else "",lower,
                     ",".join(f"{j}={v:.8g}" for j,v in zip(idx,a) if v>1.e-9)])
    return rows


if __name__=="__main__":
    pilot="--pilot" in sys.argv
    start=perf_counter()
    with Path(sys.argv[1]).open("w",newline="") as f, ProcessPoolExecutor(1) as pool:
        writer=csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow("cohort mode seed arm alpha exact fwer r2 signed cmse cat severity lower edits".split())
        for i,rows in enumerate(pool.map(run,jobs(pilot))):
            writer.writerows(rows)
            if i%100==0:
                f.flush()
                print(i,round(perf_counter()-start,2),flush=True)
    print(i+1,round(perf_counter()-start,2))
