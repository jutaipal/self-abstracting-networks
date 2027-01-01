"""Retrospective replication and new independent panels kept separate."""
from scipy.stats import binomtest
import pandas as pd
from vc_report import ci

if __name__=="__main__":
    f=pd.read_csv("results/tight.tsv.gz",sep="\t")
    assert len(f)==2186*7 and not f.duplicated(["cohort","mode","seed","alpha","arm"]).any()
    g=f.groupby(["cohort","mode","alpha","arm"],dropna=False)
    out=g.agg(n=("exact","size"),exact=("exact","sum"),false=("fwer","sum"),
              R2=("r2","mean"),signed=("signed","mean"),clean=("cmse","mean"),
              cat=("cat","mean"),severity=("severity","mean")).reset_index()
    out["lo"],out["hi"]=zip(*(binomtest(int(k),int(n)).proportion_ci()
                              for k,n in zip(out.false,out.n)))
    out.to_csv("results/tight.summary.tsv",sep="\t",index=False)
    signal=f[(f.cohort=="fresh") & (f["mode"]=="RandomSign_ZeroMean_CEx")]
    rows=[]
    for a in [.001,.05]:
        for key in ["r2","exact","signed","cmse","cat"]:
            tab=signal[(signal.alpha==a) | (signal.arm=="parent")].pivot(
                index="seed",columns="arm",values=key)
            for arm in ["ranked","signed","parent"]:
                if tab[arm].notna().all():
                    rows.append([a,"refit",arm,key,*ci(tab.refit-tab[arm])])
    pd.DataFrame(rows,columns="alpha arm minus metric mean low high".split()).to_csv(
        "results/tight.paired.tsv",sep="\t",index=False)
