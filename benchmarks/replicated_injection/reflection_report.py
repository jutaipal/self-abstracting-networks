"""Summaries keep the five historical seeds separate."""
import pandas as pd
from vc_report import ci

if __name__=="__main__":
    d=pd.read_csv("results/reflection.tsv.gz",sep="\t")
    assert len(d)==(528+5)*4 and not d.duplicated(["seed","arm"]).any()
    d["cohort"]=(d.seed<5).map({True:"old",False:"fresh"})
    out=d.groupby(["cohort","case","arm"]).agg(n=("seed","size"),exact=("exact","sum"),
        false=("fwer","sum"),clean_mse=("clean_mse","mean"),R2=("r2","mean"),
        catastrophic=("cat","mean"),severity=("severity","mean"))
    out.to_csv("results/reflection.summary.tsv",sep="\t")
    f=d[(d.cohort=="fresh") & (d["case"]=="UltraWeak_035x_M8_Floor")]
    rows=[]
    for metric in ["exact","r2","clean_mse","cat"]:
        table=f.pivot(index="seed",columns="arm",values=metric)
        for other in ["native","split_raw","energy_clip"]:
            rows.append([metric,other,*ci(table.split_clip-table[other])])
    pd.DataFrame(rows,columns="metric minus delta lo hi".split()).to_csv(
        "results/reflection.paired.tsv",index=False,sep="\t")
