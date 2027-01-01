"""Change the tolerance with the two learned policies fixed. No test-based tuning."""
import argparse
import os
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from experiment import get,train,diagnostics,dictionary,generate,SEED,rms,sealed,pick
from edges import tree,decorate,decode
from language import eval_model,inputs
import numpy as np
import struct


def recode(a,p,y,parent):
    end=13+6*p[12]
    base=eval_model(a,p[12:end])
    q=np.rint((y-base)/struct.unpack_from("<d",p,4)[0]).astype(np.int64)
    hops=q.copy()
    hops[1:]-=q[parent[1:]]
    return min((p,decorate(p,hops)),key=len)


def run(e,dest):
    root=Path("results")
    os.environ["TAE_SNAPSHOT"]=str(root.absolute())
    data=list(get())
    with TemporaryDirectory() as tmp:
        predict,encode=train(data,Path(tmp))
        for s in ("predict.json","encode.json"):
            if (Path(tmp)/s).read_bytes()!=(Path("dev")/s).read_bytes():
                raise ValueError("director drift")
    archive=bytearray()
    summary=[]
    for t in data:
        tr,va,te=t.parts(SEED)
        y=t.y
        sd=y[tr].std()
        tol=e*sd
        a,g,h,_=dictionary(t.name,t.x)
        f,_=predict.choose_action(diagnostics(a,g,h,tr,y[tr],e))
        menu=generate(a,g,h,tr,y[tr])
        risk=[rms(q.pred[va]-y[va])/sd for q in menu]
        i=pick(menu,risk,f,e)
        test=rms(menu[i].pred[te]-y[te])/sd
        full=np.ones(len(y),dtype=bool)
        act,_=encode.choose_action(diagnostics(a,g,h,full,y,tol/y.std()))
        candidates=generate(a,g,h,full,y)
        direct,cheap=sealed(candidates,y,tol)
        b=direct if act=="stop" else cheap(act)[1]
        parent=tree(t.name,t.x)
        packet=min((recode(a,p,y,parent) for p in (direct,b)),key=len)
        err=max(abs(decode(t.name,t.x,packet)-y))
        if err>tol:
            raise ArithmeticError("numerical precision insufficient")
        archive.extend(packet)
        summary.append(dict(name=t.name,tolerance=tol,bytes=len(packet),max_error=err,
            predict_route=f,validation_rms=risk[i]*sd,test_rms=test*sd,pass_both=bool(max(risk[i],test)<=e)))
    if dest:
        with dest.open("xb") as fp:
            fp.write(archive)
    print(json.dumps(dict(e=e,bytes=len(archive),tasks=summary),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e",type=float,required=True)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not np.isfinite(args.e) or not 1.e-8<=args.e<=100:
        parser.error("supply a standard-deviation fraction in [1e-8,100]")
    run(args.e,args.output)
