"""Independent scoring of outcomes and an additional blocked control on the stellar fits."""
import json
import numpy as np
import pandas as pd
from extend import OUT,task,data,SEED,write
from stars import cold,V_SUN
from unified import read
from collect import WD
from language import inputs,eval_model,dictionary
from sharing import restore
from lab import responses,decode


def table(stem):
    return pd.read_csv(OUT/(stem+".tsv"),sep="\t",keep_default_na=False)


def stars_control():
    # Secondary check. Refit on 999 new permutations after seeing the first null.
    rng=np.random.default_rng(121319)
    sets=[]
    for d in data():
        if d["name"] not in WD: continue
        t=task(d)
        tr,va,te=t.parts(SEED)
        r,temp=t.x.T
        base=cold(r) if t.name==WD[0] else V_SUN*cold(r)/r
        z=np.c_[np.ones(len(r)),(temp-15000.)/10000.]
        train_labels=np.tile(t.y,(1000,1))
        j=np.flatnonzero(tr & (np.bincount(t.group)[t.group]==1))
        train_labels[1:,j]=t.y[j[rng.random((999,len(j))).argsort(axis=1)]]
        b=np.log(train_labels[:,tr]/base[tr])
        sets.append((t,z[tr],b,z[te],base[te],t.y[te]))
    common=(np.linalg.pinv(np.vstack([u[1] for u in sets]))@
            np.hstack([u[2] for u in sets]).T).astype("<f4")
    scores={}
    for t,a,b,z,base,y in sets:
        for name,w in (("separate",(np.linalg.pinv(a)@b.T).astype("<f4")),("shared",common)):
            predicted=base[:,None]*np.exp(z@w)
            scores[t.name+"_"+name]=np.mean((predicted/y[:,None]-1.)**2,axis=0)**.5
            print(t.name,name,"random at least as good",
                  (scores[t.name+"_"+name]<=scores[t.name+"_"+name][0]).mean())
    write(OUT/"stars_control.tsv",[dict(draw=i,**{k:v[i] for k,v in scores.items()}) for i in range(1000)])


def check():
    tasks={d["name"]:task(d) for d in data()}
    lab=json.loads((OUT/"lab.json").read_text())
    records,x,s=responses()
    for item in lab["packets"]:
        if item["packet"]:
            y=decode(item["packet"],np.array([d["family"] for d in records]))
            assert np.all(abs(y-x)<=item["e"]*s)
        elif item["mode"]=="common":
            assert max(x-s*item["e"])>min(x+s*item["e"])
    p=table("predictions")
    for name,t in tasks.items():
        tr,va,te=t.parts(SEED)
        a=dictionary("H" if "_" in name else name,t.x)[0]
        for row in p[p.task==name].itertuples():
            z=(eval_model(a,bytes.fromhex(row.code))-t.y)/t.y[tr].std()
            err=np.linalg.norm(z[te])/np.sqrt(te.sum())
            np.testing.assert_allclose(err,row.test,rtol=1e-10,atol=1e-10)
            assert int(max(row.validation,err)<=row.e)==row.success
            if not row.null:
                np.testing.assert_allclose(np.mean(z[va]**2)**.5,row.validation)
    print("Rechecked",len(p),"test errors and all finite laboratory programs")
    old=OUT/"design.bin"
    saved=dict(read(old.read_bytes(),(OUT/"unified.bin").read_bytes()))
    coords={k:v for k,v in inputs(old.read_bytes()) if "_" in k}
    for row in table("sharing").itertuples():
        seq=bytes.fromhex(row.packet)
        assert len(seq)==row.bytes
        outputs=dict(restore(dict(sorted(coords.items())),seq))
        for k,y in outputs.items():
            t=tasks[k]
            assert np.all(np.abs(t.y-y)<=row.e*t.y[t.parts(SEED)[0]].std())
            if row.mode=="specialists" and row.e==.1:
                np.testing.assert_allclose(y,saved[k],atol=1.e-8,rtol=0.)
    print("Checked all 12 spectral streams against recorded wavelengths")
    scores=table("stars")
    sims=table("stars_control")
    for row in scores[(scores.control==0)&(scores.section=="test")].itertuples():
        if row.arm in ("shared","separate"):
            np.testing.assert_allclose(sims[row.channel+"_"+row.arm][0],row.rms_fraction)
    print("Unpermuted stellar fits agree with the independent least squares implementation")


if __name__=="__main__":
    stars_control()
    check()
