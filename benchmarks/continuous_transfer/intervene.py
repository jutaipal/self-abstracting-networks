"""Test the frozen writer on new partitions and deeper networks."""
import numpy as np
from pathlib import Path
import json
import sys
from benchmarks.nonlinear_transfer.magnitude import interaction
from benchmarks.recipient_transfer.prepare import blocks, store
from san.hasa.interaction_reader import decode
from .train import TRAINED, NEGATIVE
from .induce import apply, unpack


def masks():
    y,x = np.indices((8,8))
    return dict(horizontal=y<4,checkerboard=((x+y)%2==0),
                centre=(x>=2)&(x<6)&(y>=2)&(y<6))


def relu(x):
    return np.maximum(x,0)


def length(x):
    return np.linalg.norm(x,axis=1)


def edits(h,local,carry):
    minus = relu(h-local)-h
    other = relu(h-carry)-h
    small = np.minimum(length(minus),length(other))
    def equal(v):
        n = length(v)
        return v*np.divide(small,n,out=np.zeros_like(n),where=n>0)[:,None]
    x,y = equal(minus),equal(other)
    assert np.allclose(length(x),length(y),atol=1e-11,rtol=0)
    return dict(local=minus,carry=other,matched_local=x,matched_carry=y)


def assay(net,x,mask,writer):
    inputs = x.astype(float)/net.divisor
    one = inputs*mask.ravel()
    h = np.stack((0*inputs,one,inputs-one))
    whole = inputs
    d = np.zeros_like(whole)
    trace = []
    for t,(w,b) in enumerate(zip(net.weights[:-1],net.biases[:-1])):
        w = w.astype(float)
        z = h@w+b
        h = relu(z)
        q = z[1]+z[2]-z[0]
        a = h[1]+h[2]-h[0]
        r = d@w
        local = apply(writer,0,q,a)
        d = apply(writer,1,q,a,r) if t else local
        geometry = interaction(z[0],z[1]-z[0],z[2]-z[0])
        np.testing.assert_allclose(geometry,local,atol=1e-10,rtol=0)
        # The following reference never supplies inputs to the recurrence.
        whole = relu(whole@w+b)
        error = float(np.max(np.abs(a+d-whole)))
        if error>1e-10:
            raise ArithmeticError("continuous prediction drift")
        trace.append(dict(error=error,geometry_error=float(np.max(abs(local-geometry))),
                          units=int(a.size),local=float(length(local).mean()),
                          carried=float(length(d-local).mean())))
    # Two allocations of the same total, with the crossing term assigned either way.
    output = lambda activity:activity@net.weights[-1]+net.biases[-1]
    ref = output(whole)
    scores = dict(intact=ref,writer=output(a+d),additive=output(a),clipped=output(relu(a)))
    sizes = {}
    for name,l,c in (("",local,d-local),("linear_",d-r,r)):
        for key,edit in edits(whole,l,c).items():
            scores[name+key] = output(relu(whole+edit))
            sizes[name+key] = length(edit)
    predicted = scores["writer"].argmax(1)
    assert np.array_equal(predicted,ref.argmax(1))
    assert np.array_equal(predicted,net.logits(x).argmax(1))
    return scores,sizes,trace


def summaries(z,y):
    base = z["intact"].argmax(1)
    result = {}
    for name,v in z.items():
        p = v.argmax(1)
        nll = np.logaddexp.reduce(v,axis=1)-v[np.arange(len(y)),y]
        correct = p==y
        recalls = [float(correct[y==j].mean()) for j in range(10)]
        result[name] = dict(changed=int((p!=base).sum()),correct=int(correct.sum()),
            lost=int(((base==y)&~correct).sum()),gained=int(((base!=y)&correct).sum()),
            nll=float(nll.mean()),tail=float(np.quantile(nll,0.99)),
            high_loss=int((nll>np.log(100)).sum()),recall=recalls,worst=min(recalls))
    return result


def run(out):
    writer = unpack((out/"writer.txt").read_text().strip())
    x,y = blocks()[0]["test"]
    result = {}
    for group,keys in (("trained",TRAINED),("permuted",NEGATIVE)):
        models = decode((out/(group+".bin")).read_bytes())
        combined = {}
        target = np.tile(y,len(keys))
        for partition,mask in masks().items():
            rows,traces = [],{}
            for k,m in zip(keys,models,strict=True):
                z,lengths,traces[k] = assay(m,x,mask,writer)
                rows.append((z,lengths))
            pooled = {k:np.vstack([z[k] for z,l in rows]) for k in rows[0][0]}
            summary = summaries(pooled,target)
            sizes = {k:float(np.mean([l[k] for z,l in rows])) for k in rows[0][1]}
            combined[partition] = dict(summary=summary,sizes=sizes,trace=traces,
                predictions={k:v.argmax(1).tolist() for k,v in pooled.items()},
                per_model={k:summaries(row[0],y) for k,row in zip(keys,rows,strict=True)})
            print(group,partition,{k:(v["correct"],v["changed"]) for k,v in summary.items()},flush=True)
        assert len({tuple(v["predictions"]["intact"]) for v in combined.values()})==1
        result[group] = {k:dict(summary=r["summary"],sizes=r["sizes"],
                                max_error=max(t["error"] for d in r["trace"].values() for t in d),
                                max_geometry=max(t["geometry_error"] for d in r["trace"].values() for t in d))
                         for k,r in combined.items()}
        store(out/(group+".json.gz"),dict(keys=keys,labels=y.tolist(),partitions=combined))
    store(out/"summary.json",result)


if __name__=="__main__":
    run(Path(sys.argv[1]))
