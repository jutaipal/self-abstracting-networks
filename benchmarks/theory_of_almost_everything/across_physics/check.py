"""Verify serialised input, alternatives, decisions, saved outputs and scoring."""
import numpy as np
import pandas as pd
from pathlib import Path
from language import dictionary,inputs,read_archive,open_one,eval_model
from observations import get,DEVSET,SEED
import sys

root=Path(sys.argv[1] if len(sys.argv)>1 else "results")


def read(stem):
    p=root/(stem+".tsv")
    return pd.read_csv(p if p.exists() else str(p)+".gz",sep="\t",keep_default_na=False)


def check():
    xbytes=(root/"design.bin").read_bytes()
    data=list(get())
    assert len(data)==27==len(list(inputs(xbytes)))
    scores,paths,code,manifest=map(read,["predictions","paths","compression","splits"])
    assert len(scores)==27*3*8*2 and len(code)==27*3*7
    for fn in ("hasa","all","direct"):
        archive=(root/(fn+".bin")).read_bytes()
        items=code[(code.policy==fn)&(code.e==.1)]
        assert archive==b"".join(bytes.fromhex(v) for v in items.packet)
        for t,(name,recon) in zip(data,read_archive(xbytes,archive),strict=True):
            tr,_,_=t.parts(SEED)
            assert name==t.name and max(abs(t.y-recon))<=t.y[tr].std()*.1
    from edges import chunks,decode
    for fn in ("direct_graph","hasa_graph","all_graph","combined"):
        packets=chunks(xbytes,(root/(fn+".bin")).read_bytes())
        for t,(name,x,packet) in zip(data,packets,strict=True):
            limit=.1*t.y[t.parts(SEED)[0]].std()
            assert name==t.name and max(abs(decode(name,x,packet)-t.y))<=limit
    print("Verified four additional archives including all combined pointwise limits")
    for t,(name,x) in zip(data,inputs(xbytes),strict=True):
        assert name==t.name and np.array_equal(x,t.x)
        a=dictionary(name,x)[0]
        tr,va,te=t.parts(SEED)
        sd=t.y[tr].std()
        mm=manifest[manifest.name==name]
        np.testing.assert_allclose(t.y,mm.target)
        for m,k in zip((tr,va,te),("train","val","test")):
            assert np.array_equal(m,mm.part==k)
        trials=[]
        for q in paths[paths.name==name].itertuples():
            raw=bytes.fromhex(q.model)
            pred=eval_model(a,raw)
            loss=float(np.sqrt(np.mean((pred[va]-t.y[va])**2))/sd)
            np.testing.assert_allclose(loss,q.val,atol=1.e-11)
            trials.append((q.family,len(raw),loss,q.model))
        for s in scores[scores.name==name].itertuples():
            raw=bytes.fromhex(s.packet)
            assert len(raw)==s.size
            pred=eval_model(a,raw)
            err=np.sqrt(np.mean((pred[te]-t.y[te])**2))/sd
            np.testing.assert_allclose(s.test,err,atol=1.e-11)
            assert int(max(s.validation,err)<=s.e)==s.success
            if s.null:
                continue
            fam=s.route if s.policy=="hasa" else s.policy
            allowed=[q for q in trials if fam in ("all","accuracy") or q[0]==fam] or [trials[0]]
            feasible=[q for q in allowed if q[2]<=s.e]
            best=(min(feasible,key=lambda x:x[1:]) if feasible and fam!="accuracy" else
                  min(allowed,key=lambda x:(x[2],x[1],x[3])))
            assert s.packet==best[3]
            np.testing.assert_allclose(s.validation,best[2],atol=1.e-11)
        for c in code[code.name==name].itertuples():
            b=bytes.fromhex(c.packet)
            err=abs(open_one(a,b)-t.y)/sd
            assert len(b)==c.bytes==12+c.residual_bytes+c.model_bytes and max(err)<=c.e
            np.testing.assert_allclose(c.max_error,max(err),atol=1.e-11)
    print("Decoded 3 joint archives and",len(code),"packets over",len(manifest),"target values")
    print("Replayed",len(scores)//2,"validation decisions and",len(scores),"test results including controls")
    for suite in ["total","test","new"]:
        pred=scores if suite=="total" else scores[scores.suite!="development"] if suite=="test" else scores[scores.suite=="new"]
        comp=code[code.name.isin(pred.name)]
        print(suite)
        print(comp.pivot_table(index="policy",columns="e",values="bytes",aggfunc="sum").to_string())
        print(pred.pivot_table(index="policy",columns=["null","e"],values="success",aggfunc="sum").to_string())
    print("Design bytes",len(xbytes))


if __name__=="__main__":
    check()
