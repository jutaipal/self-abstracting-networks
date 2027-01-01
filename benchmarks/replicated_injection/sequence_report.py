"""Sealed aggregate reports and deterministic archives of the underlying panel files."""
import argparse
import gzip
import json
import pathlib
import tarfile
import numpy as np
import pandas as pd
from vc_report import ci

ROOT=pathlib.Path("results")
ENDPOINTS=["clean_mse","noisy_R2","high_mse","low_mse","cat","severity","strong",
           "weak","rare","private","weak95","decoy95","specificity","weak_signed",
           "rare_signed","rare_error","decoy_rms"]


def read_all(path,seeds):
    parts=[]
    for seed in seeds:
        tab=pd.read_csv(path/f"{seed}.tsv",sep="\t")
        meta=json.loads((path/f"{seed}.json").read_text())
        assert tab.seed.eq(seed).all() and meta["seed"]==seed
        assert not tab[["clean_mse","noisy_R2","rare","weak","decoy_rms"]].isna().any().any()
        parts.append(tab)
    return pd.concat(parts,ignore_index=True)


def archive(path,seeds):
    for suffix,ex in [("raw",["tsv","json"]),("time",["times"])]:
        target=path.with_suffix("."+suffix+".tar.gz")
        with target.open("wb") as f, gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as out, \
                tarfile.open(fileobj=out,mode="w",format=tarfile.USTAR_FORMAT) as tar:
            for seed in seeds:
                for typ in ex:
                    name=f"{seed}.{typ}"
                    file=path/name
                    info=tarfile.TarInfo(path.name+"/"+name)
                    info.size=file.stat().st_size
                    with file.open("rb") as blob:
                        tar.addfile(info,blob)
    costs=pd.DataFrame([json.loads((path/f"{s}.times").read_text()) for s in seeds])
    costs.index=seeds
    costs.to_csv(path.with_suffix(".cost.tsv"),sep="\t",index_label="seed")


def summarize(f,keys,seeds,dest):
    grouped=f.groupby(keys)
    assert not f.duplicated(keys+["seed"]).any() and grouped.size().eq(len(seeds)).all()
    out=grouped[ENDPOINTS].mean()
    out["activated"]=grouped.lower.apply(lambda col:int((col>0).sum()) if col.notna().all() else np.nan)
    out["seeds"]=grouped.size()
    out.to_csv(dest,sep="\t")


def paired(f,keys,arm,controls,records,metrics):
    for metric in metrics:
        pivot=f.pivot(index="seed",columns=keys,values=metric)
        for comp in controls:
            diff=pivot[arm]-pivot[comp]
            if diff.notna().all():
                records.append([*arm,*comp,metric,int((diff<0).sum()),*ci(diff)])


def pwm():
    dest=ROOT/"pwm"
    seeds=range(60201,60211)
    f=read_all(dest,seeds)
    assert len(f)==65*len(seeds)
    assert f[f.arm=="raw_net"].groupby(["n","control","seed"]).pred_digest.nunique().eq(1).all()
    summarize(f,["n","control","bank","arm"],seeds,dest.with_suffix(".summary.tsv"))
    records=[]
    for n in (1536,6144):
        for bank in ("real","shuffled"):
            arm=(n,bank,"hybrid_safe")
            comparators=[(n,bank,k) for k in
                ["raw_net","tuned_ridge","best_single","prior_safe","hybrid_stack","offset","hybrid_noveto"]]
            if bank=="real":
                comparators.append((n,"shuffled","hybrid_safe"))
            paired(f[f.control=="signal"],["n","bank","arm"],arm,comparators,records,ENDPOINTS)
    pd.DataFrame(records,columns="n bank arm n2 bank2 minus metric lower_count delta lo hi".split()).to_csv(
        dest.with_suffix(".paired.tsv"),index=False,sep="\t")
    archive(dest,seeds)


def batch():
    dest=ROOT/"batch"
    seeds=range(60701,60725)
    f=read_all(dest,seeds)
    assert len(f)==18*len(seeds)
    # Every acquisition row records the shared gate metadata, but only one
    # of the three predictors uses the gate.
    f.loc[f.arm!="admit","lower"]=np.nan
    summarize(f,["policy","arm","labels"],seeds,dest.with_suffix(".summary.tsv"))
    records=[]
    for arm in ("admit","ridge","fixed"):
        for policy in ("gain","disagreement","variance"):
            comparators=[(p,arm) for p in ("random4","random","initial")]
            paired(f,["policy","arm"],(policy,arm),comparators,records,ENDPOINTS)
    pd.DataFrame(records,columns="policy arm minus arm2 metric lower_count delta lo hi".split()).to_csv(
        dest.with_suffix(".paired.tsv"),index=False,sep="\t")
    archive(dest,seeds)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("study",choices=("pwm","batch"))
    opt=ap.parse_args()
    (pwm if opt.study=="pwm" else batch)()
