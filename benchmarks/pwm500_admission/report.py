"""Paired estimates and exact archive of all 16 panels, including all negative controls."""
import io
import gzip
import tarfile
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest

SEEDS=list(range(864101,864117))
METRICS=["clean_mse","noisy_mse","noisy_R2","rare_error","skill","rare","rare_signed",
         "calibrated","sign_chance","net_hit","holdout_decoy","weak","weak_signed",
         "specificity","decoy_rms","high_mse","low_mse","strong","private","cat","severity"]
RESAMPLE=np.random.default_rng(7113).integers(0,16,size=(10000,16))


def interval(x):
    a=np.asarray(x,dtype=float)
    if a.shape!=(16,) or not np.isfinite(a).all():
        raise ValueError("invalid panel count or metric")
    return [np.mean(a),*np.quantile(a[RESAMPLE].mean(1),[.025,.975])]


def archive(folder,dest,kinds):
    with dest.open("wb") as f,gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as z, \
            tarfile.open(fileobj=z,mode="w",format=tarfile.USTAR_FORMAT) as tar:
        for s in SEEDS:
            for k in kinds:
                name=f"{s}.{k}"
                b=(folder/name).read_bytes()
                rec=tarfile.TarInfo(name)
                rec.size=len(b)
                tar.addfile(rec,io.BytesIO(b))


def summarize(folder,dest):
    dest.mkdir(exist_ok=True,parents=True)
    panels=[]
    timing=[]
    eligibility=[]
    for s in SEEDS:
        tab=pd.read_csv(folder/f"{s}.tsv",sep="\t")
        assert len(tab)==36 and tab.seed.eq(s).all()
        p=json.loads((folder/f"{s}.json").read_text())
        assert p["seed"]==s and p["config"]==[6144,2048,4096,16,12]
        for case in ("signal","permuted","noise"):
            m=p[case]
            part=tab[tab.case==case].set_index("method")
            assert part.loc["zero","skill"]==0
            for policy in ("hybrid","matched","cnn_only"):
                d=m[policy]
                selected=policy+"_unchecked" if d["switch"] else "fallback"
                for key in ("pred_digest","delta_digest"):
                    assert part.loc[policy,key]==part.loc[selected,key]
                w=d["weights"]
                eligibility.append(dict(seed=s,case=case,policy=policy,switched=int(d["switch"]),
                    cnn_weight=w.get("cnn",0.),new_weight=sum(w[k] for k in ("8","16","64","628","robust","sparse") if k in w),
                    fallback_mean=int(m["fallback"]["lower"]<=0),gain=d["gain"],lower=d["lower"],p=d["p"]))
        panels.append(tab)
        timing.append(dict(seed=s,**json.loads((folder/f"{s}.times").read_text())))
    f=pd.concat(panels,ignore_index=True)
    assert not f.duplicated(["seed","method","case"]).any()
    def save(tbl,name):
        tbl.to_csv(dest/(name+".tsv"),sep="\t",index=False)
    e=pd.DataFrame(eligibility)
    save(e,"decisions")
    save(pd.DataFrame(timing),"cost")
    save(f.groupby(["case","method"])[METRICS+["switch"]].mean().reset_index(),"means")
    store={(case,arm):x.sort_values("seed").reset_index(drop=True) for (case,arm),x in f.groupby(["case","method"])}
    assert all(x.seed.tolist()==SEEDS for x in store.values())
    paired=[]
    for arm in sorted(f.method.unique()):
        t=store["signal",arm]
        for metric in METRICS:
            diff=store["signal","hybrid"][metric]-t[metric]
            pos=int((diff>0).sum())
            neg=int((diff<0).sum())
            sign_p=binomtest(pos,neg+pos).pvalue if pos+neg else 1.
            paired.append(["hybrid",arm,metric,neg,pos,sign_p,*interval(diff)])
    save(pd.DataFrame(paired,columns="arm minus metric lower higher sign_p diff lo hi".split()),"paired")
    tests=[]
    for arm in sorted(f.method.unique()):
        t,p,n=[store[k,arm] for k in ("signal","permuted","noise")]
        for metric in ("skill","net_hit","rare","calibrated"):
            a,b,c,g=[interval(q) for q in (t[metric],p[metric],n[metric],t[metric]-p[metric])]
            decision=(a[1]>0 and g[1]>0 and b[1]<=0 and c[1]<=0) if metric=="skill" else ""
            tests.append([arm,metric,*a,*b,*c,*g,decision])
    save(pd.DataFrame(tests,columns=("arm metric mean lo hi shuffled p_lo p_hi noise n_lo n_hi "
                                    "minus_shuffle diff_lo diff_hi qualifies").split()),"rare")
    archive(folder,dest/"scores.tar.gz",("tsv","json"))
    archive(folder,dest/"times.tar.gz",("times",))


if __name__=="__main__":
    summarize(Path(sys.argv[1]),Path(sys.argv[2]))
