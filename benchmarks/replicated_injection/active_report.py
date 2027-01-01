"""Paired acquisition comparisons. The seed is the sampling unit."""
import pandas as pd
from vc_report import ci
from active_trial import CASES

if __name__=="__main__":
    d=pd.read_csv("results/active.tsv.gz",sep="\t")
    assert len(d)==4*128*3*14 and not d.duplicated(["case","seed","state","policy","budget"]).any()
    g=d.groupby(["case","policy","budget"])
    out=g[["mse","cat","severity","correct"]].mean()
    out["inactive_mse"]=d[d.state==2].groupby(["case","policy","budget"]).mse.mean()
    out["active_mse"]=d[d.state!=2].groupby(["case","policy","budget"]).mse.mean()
    out.to_csv("results/active.summary.tsv",sep="\t")
    pairs=[]
    for case in CASES:
        for subgroup,sub in [("all",d),("inactive",d[d.state==2]),("active",d[d.state!=2])]:
            f=sub[sub["case"]==case].pivot_table(index="seed",columns=["policy","budget"],
                                               values="mse",aggfunc="mean")
            assert f.shape==(128,14) and f.notna().all().all()
            for b in [1,4]:
                for c in [("random",24),("random",b),("disagreement",b),("binary",b),("cold",0),
                          ("sign_only",b),("rollback",0)]:
                    pairs.append([case,subgroup,b,*c,*ci(f["gain",b]-f[c])])
    pd.DataFrame(pairs,columns="case group labels minus comparator_n delta low high".split()).to_csv(
        "results/active.paired.tsv",index=False,sep="\t")
