"""The original 27-task benchmark, extended without refitting any director on new data."""
from pathlib import Path
import csv
import gzip
import json
import os
import tempfile
import numpy as np
from observations import Task,SEED,get
from experiment import train,generate,control,pick,diagnostics,write,sealed,rms,E
from language import dictionary,design_bytes,inputs,open_one,eval_model
from edges import decode,chunks,tree
from budget import recode

ROOT=Path(__file__).resolve().parent
ORIGINAL=ROOT.parent
OUT=Path("results")


def data():
    with gzip.open(ROOT/"sample.json.gz") as f:
        return [d for d in json.load(f) if "excluded" not in d]


def directors():
    os.environ["TAE_SNAPSHOT"]=str(ORIGINAL/"results")
    with tempfile.TemporaryDirectory() as dest:
        d=train(list(get()),Path(dest))
        for path in ("development.tsv","predict.json","encode.json"):
            if (Path(dest)/path).read_bytes()!=(ORIGINAL/"dev"/path).read_bytes():
                raise ValueError("frozen director drift")
        return d


def task(d):
    return Task(d["name"],d["x"],d["y"],d["group"])


def kind(name):
    # The same pair-of-quantum-states interpreter is used for all ions.
    return "H" if "_" in name else name


def join_old(items):
    original=(ORIGINAL/"results/design.bin").read_bytes()
    return design_bytes(list(inputs(original))+items)


def verify(path):
    design=(path/"design.bin").read_bytes()
    payload=(path/"combined.bin").read_bytes()
    os.environ["TAE_SNAPSHOT"]=str(ORIGINAL/"results")
    tasks=list(get())+[task(d) for d in data()]
    assert len(tasks)==42
    for t,(k,x,p) in zip(tasks,chunks(design,payload),strict=True):
        assert t.name==k and np.array_equal(x,t.x)
        v=decode(kind(k),x,p)
        err=max(abs(t.y-v))
        assert err<=.1*t.y[t.parts(SEED)[0]].std(),(t.name,err)
    print("Checked",len(tasks),"tasks and",sum(len(t.x) for t in tasks),
          "individual errors. Model and design bytes",len(payload),len(design))


def run():
    OUT.mkdir(exist_ok=True)
    scores,records,assign,items=[],[],[],[]
    old=ORIGINAL/"results"
    predict,encode=directors()
    payload=bytearray((old/"combined.bin").read_bytes())
    for i,d in enumerate(data()):
        t=task(d)
        k=kind(t.name)
        a,g,h,_=dictionary(k,t.x)
        tr,va,te=t.parts(SEED)
        sd=t.y[tr].std()
        assert sd>0
        items.append((t.name,t.x))
        for j in range(len(t.y)):
            assign.append(dict(task=t.name,index=j,group=t.group[j],
                           part="train" if tr[j] else "val" if va[j] else "test"))
        for null in (0,1):
            rng=np.random.default_rng(127601+27+i)
            ty,vy=(control(t,m,t.y[tr].mean(),rng) if null else t.y[m] for m in (tr,va))
            menu=generate(a,g,h,tr,ty)
            losses=[rms(m.pred[va]-vy)/sd for m in menu]
            locked=[]
            for e in E:
                route,_=predict.choose_action(diagnostics(a,g,h,tr,ty,e))
                for method in ("mean","formula","graph","hybrid","hasa","all","accuracy"):
                    family=route if method=="hasa" else "all" if method=="accuracy" else method
                    j=pick(menu,losses,family,e,method=="accuracy")
                    locked.append((e,method,route,j))
            for e,method,route,j in locked:
                pred=eval_model(a,menu[j].raw)
                assert np.array_equal(pred,menu[j].pred)
                err=pred[te]-t.y[te]
                test=rms(err)/sd
                scores.append(dict(task=t.name,null=null,e=e,method=method,route=route,
                    emitted=menu[j].family,n_test=te.sum(),sd=sd,validation=losses[j],
                    test=test,success=int(max(losses[j],test)<=e),catastrophic=int(sum(abs(err)>3*sd)),
                    worst=max(abs(err))/sd,code=menu[j].raw.hex()))
        full=np.ones(len(t.y),bool)
        menu=generate(a,g,h,full,t.y)
        parent=tree(k,t.x)
        for e in E:
            route,_=encode.choose_action(diagnostics(a,g,h,full,t.y,e*sd/t.y.std()))
            direct,cheap=sealed(menu,t.y,e*sd)
            routed=direct if route=="stop" else cheap(route)[1]
            z=recode(a,direct,t.y,parent)
            b=recode(a,routed,t.y,parent)
            chosen=min((z,b),key=len)
            decoded=decode(k,t.x,chosen)
            assert np.array_equal(decoded,open_one(a,direct if len(z)<=len(b) else routed))
            maximum=max(abs(t.y-decoded))/sd
            assert maximum<=e
            if e==.1:
                payload.extend(chosen)
            records.append(dict(task=t.name,n=len(t.y),e=e,direct=len(direct),
                    formula=len(cheap("formula")[1]),route=route,hasa=len(routed),
                    exhaustive=len(cheap("all")[1]),direct_tree=len(z),routed_tree=len(b),
                    combined=len(chosen),worst_error=maximum,packet=chosen.hex()))
    write(OUT/"predictions.tsv",scores)
    write(OUT/"sizes.tsv",records)
    write(OUT/"splits.tsv",assign)
    (OUT/"combined.bin").write_bytes(payload)
    (OUT/"design.bin").write_bytes(join_old(items))
    verify(OUT)


if __name__=="__main__":
    run()
