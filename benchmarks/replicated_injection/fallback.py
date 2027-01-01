"""Post hoc diagnostic. No training or test-dependent fallback selection.

This script uses only the archive. Replace vetoed hybrid predictions by a
pre-existing alternative on the same seed, never an oracle per-seed winner.
"""
import io
import tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from gate import admit
from vc_report import ci

DIR=Path("results")
KEYS=["seed","n","control","bank"]
METRICS=["clean_mse","noisy_R2","rare","rare_error","specificity","cat","severity"]


def paradoxes():
    y=np.zeros((20,1))
    incumbent=np.tile([-1.,1.],10).reshape(-1,1)
    changes=-incumbent[...,None]
    a=admit(y,incumbent,changes)
    b=admit(y,incumbent,changes,permutations=199,seed=10)
    assert a.lower>19.99 and b.lower==0 and b.permutation_p==1
    np.testing.assert_allclose(a.apply(incumbent,changes),0,atol=1e-10)
    np.testing.assert_array_equal(b.apply(incumbent,changes),incumbent)
    # Uninformative, fixed positive prediction, balanced +/- truths.
    truth=np.array([-1.,1.])
    err=(truth-1.)**2
    assert np.mean(err<.5*truth**2)==.5 and np.mean(err)==2*np.mean(truth**2)


def load():
    with tarfile.open(DIR/"pwm.raw.tar.gz","r:gz") as f:
        panels=[pd.read_csv(io.BytesIO(f.extractfile(f"pwm/{s}.tsv").read()),sep="\t")
                for s in range(60201,60211)]
    df=pd.concat(panels,ignore_index=True)
    assert len(df)==650 and not df.duplicated(KEYS+["arm"]).any()
    out=[]
    for index,sub in df.groupby(KEYS):
        p=sub.set_index("arm")
        gate=p.loc["hybrid_safe"]
        assert np.isfinite(gate.lower)
        if gate.lower==0:
            assert gate.pred_digest==p.loc["raw_net"].pred_digest
        for arm in ("raw_net","offset","prior_safe","prior_stack","hybrid_noveto"):
            chosen=arm if gate.lower==0 else "hybrid_safe"
            row=p.loc[chosen]
            out.append(dict(zip(KEYS,index))|dict(fallback=arm,used=int(gate.lower==0),
                       choice=chosen,p=gate.p,**{k:row[k] for k in METRICS}))
    return pd.DataFrame(out),df


def run():
    paradoxes()
    f,df=load()
    f.to_csv(DIR/"fallback.tsv",sep="\t",index=False)
    results=[]
    for idx,grp in f.groupby(KEYS[1:]+["fallback"]):
        n,ctl,bank,arm=idx
        s=grp.set_index("seed").sort_index()
        assert len(s)==10
        comp=df[(df.n==n)&(df.bank==bank)&(df.control==ctl)]
        out=dict(zip(KEYS[1:]+["fallback"],idx))|{"used":int(s.used.sum()),"p_gt_05":int((s.p>.05).sum())}
        for metric in METRICS:
            out[metric]=s[metric].mean()
        for ref in ("hybrid_safe","prior_safe","offset"):
            target=comp[comp.arm==ref].set_index("seed").sort_index()
            assert s.index.equals(target.index)
            mean,lo,hi=ci(s.clean_mse-target.clean_mse)
            out.update({f"vs_{ref}":mean,f"lo_{ref}":lo,f"hi_{ref}":hi})
        results.append(out)
    pd.DataFrame(results).to_csv(DIR/"fallback.summary.tsv",sep="\t",index=False)
    contrast=[]
    for arm,rows in df[(df.n==6144)&(df.bank=="real")].groupby("arm"):
        for metric in ["rare","rare_error","specificity","weak95","decoy95","clean_mse"]:
            tab=rows.pivot(index="seed",columns="control",values=metric)
            diff=tab.signal-tab.permuted
            assert len(diff)==10 and np.isfinite(diff).all()
            contrast.append([arm,metric,tab.signal.mean(),tab.permuted.mean(),*ci(diff)])
    pd.DataFrame(contrast,columns=["arm","metric","signal","permuted","delta","lo","hi"]).to_csv(
        DIR/"fallback.control.tsv",sep="\t",index=False)


if __name__=="__main__":
    run()
