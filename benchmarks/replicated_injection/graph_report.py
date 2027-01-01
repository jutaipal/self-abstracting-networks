"""Paired across discovery budgets and signs, independent across seeds only."""
import pandas as pd
from vc_report import ci

if __name__=="__main__":
    f=pd.read_csv("results/graph.tsv.gz",sep="\t")
    assert len(f)==1280 and not f.duplicated(["seed","mode","graphs"]).any()
    g=f.groupby(["mode","graphs"])
    assert g.size().eq(128).all()
    cols=f.columns.difference(["seed","graphs","mode"]).tolist()
    summary=g[cols].mean(numeric_only=True)
    summary.to_csv("results/graph.summary.tsv",sep="\t")
    delta=[]
    for (mode,n),v in g:
        for control in ["rollback","one_donor","one_anchor_graph","readout","expanded","oracle_cold"]:
            for end in ["","_cat","_rare"]:
                x=v["output_mean"+end]-v[control+end]
                if x.notna().all():
                    delta.append([mode,n,control,end or "_all", *ci(x)])
    pd.DataFrame(delta,columns="mode graphs minus metric effect low high".split()).to_csv(
        "results/graph.paired.tsv",index=False,sep="\t")
    print(summary["activation site_hit exact signed rollback output_mean readout expanded one_anchor_graph oracle_cold".split()].round(5).to_string())
