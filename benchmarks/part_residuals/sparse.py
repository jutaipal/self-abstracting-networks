"""Post hoc comparison of local nonlinear corrections on top of a full linear map."""
from pathlib import Path
import sys
import struct
import zlib
import numpy as np
from san.hasa import part_sparse,prefix_reader,part_rule,logit_stream
from san.hasa.prefix_return import fit as book,encode_collection,Record
from .archive import compiler,source,stats,tails,emit
from .calibrate import encode_term,scale
from .dictionary import centre,fit,restore,matrix
from .panels import panel,observe,store,GROUPS
from .score import score,codes


def local(p,y,terms,reg):
    x = matrix(p,terms)
    r = y.astype(float)-p.astype(float).sum(2)
    a,b = centre(x),centre(r)
    w = np.zeros((len(p),x.shape[2],10))
    for j in range(10):
        columns = list(range(20))+[20+10*i+j for i in range(len(terms))]
        w[:,columns,j:j+1] = fit(a[:,:,columns],b[:,:,j:j+1],reg)
    step = np.maximum(abs(w).max((1,2),keepdims=True)/127,1e-10).astype("<f4")
    q = np.clip(np.rint(w/step),-127,127).astype("i1")
    h = r.mean(1,keepdims=True)-x.mean(1,keepdims=True)@(q*step.astype(float))
    return bytes([2,len(terms)])+b"".join(encode_term(t) for t in terms)+h.astype("<f4").tobytes()+step.tobytes()+q.tobytes()


def train(args,v,terms):
    choices = []
    for reg in (.003,.03,.3):
        rule = local(*args,terms,reg)
        diff = v[1]-part_rule.predict(rule,v[0])
        choices.append((float(np.mean(diff**2)),reg,scale(diff),rule))
    return min(choices)


def prefix(y):
    # Direct PFX1 uses each last row in the shape's bias slot without changing it.
    records = [Record((len(t)-1,10),1,t.ravel().view(np.uint32)) for t in y]
    scores = {}
    for level in range(5):
        raw = encode_collection(records,book(records,level))
        decoded = prefix_reader.decode_collection(raw)
        vals = np.stack([np.vstack((m.weights[0],m.biases[0])) for m in decoded])
        assert vals.tobytes()==y.tobytes()
        scores[level] = stats(raw,len(source(prefix_reader)))
    return scores


def run(out):
    terms = restore(out)["centre"]
    put = compiler()
    fee = sum(len(source(m)) for m in (part_sparse,part_rule,logit_stream))
    result = {}
    for group in GROUPS:
        models,d = panel(group)
        a,b = [observe(models,x,"centre") for x,_ in d[:2]]
        fitted = {k:train(a,b,t) for k,t in (("linear",[]),("product",[("*",0,1)]),
                       ("first",terms[:1]),("both",terms))}
        x,labels = d[2]
        p,y = observe(models,x,"centre")
        direct = prefix(y)
        rules = codes(out,group,"centre")
        predictions = {"offset":part_rule.predict(rules["offset"][0],p)}
        costs = {}
        low = tails(y)
        for key,(mse,reg,s,rule) in fitted.items():
            if key=="linear":
                assert rule==rules["linear"][0]
            guess = predictions[key] = part_rule.predict(rule,p)
            small = zlib.compress(rule,9)
            residual = emit(put,y,guess,s,low)
            stream = struct.pack("<H",len(small))+small+residual
            decoded = part_sparse.restore(stream,p)
            assert decoded.tobytes()==y.tobytes()
            costs[key] = dict(**stats(stream,fee),validation=mse,reg=reg,scale=s,
                              correction_bytes=len(residual),model_bytes=len(small)+2)
            if key=="both":
                (out/(group+"_sparse.bin")).write_bytes(stream)
        result[group] = dict(charges=costs,pfx=direct,metrics=score(predictions,y,labels))
        print(group,"prefix",min(v["total"] for v in direct.values()),
              {k:(v["total"],v["model_bytes"],round(result[group]["metrics"][k]["skill"],4))
               for k,v in costs.items()},flush=True)
    store(out/"sparse.json",result)
    (out/"sparse_reader.bin").write_bytes(source(part_sparse))


if __name__=="__main__":
    run(Path(sys.argv[1]))
