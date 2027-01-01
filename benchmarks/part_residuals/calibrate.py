"""Fit residual readouts on each network, with shared donor expressions."""
from pathlib import Path
import sys
import numpy as np
from san.hasa.part_rule import predict
from .dictionary import matrix,fit,centre,restore,OPS
from .panels import train_rows,store,sha,GROUPS


def encode_term(body):
    if type(body) is int:
        return bytes([body])
    names = [op.name for op in OPS.ops]
    return bytes([2+names.index(body[0])])+b"".join(encode_term(x) for x in body[1:])


def build(p,y,terms,mode,reg):
    fields = [bytes([mode,len(terms)]),*(encode_term(t) for t in terms)]
    residual = y.astype(float)-p.astype(float).sum(2)
    bias = residual.mean(1,keepdims=True)
    if mode:
        x = matrix(p,terms)
        w = fit(centre(x),centre(residual),reg,mode==1)
        step = np.maximum(abs(w).max((1,2),keepdims=True)/127,1e-10).astype("<f4")
        q = np.clip(np.rint(w/step),-127,127).astype("i1")
        wq = q*step.astype(float)
        mean = x.mean(1,keepdims=True)
        shift = mean@wq if mode==2 else (mean.reshape(len(x),-1,10)*wq).sum(1,keepdims=True)
        fields.extend(((bias-shift).astype("<f4").tobytes(),step.tobytes(),q.tobytes()))
    else:
        fields.append(bias.astype("<f4").tobytes())
    return b"".join(fields)


def scale(err):
    # Logistic standard deviation is pi times scale divided by sqrt(3).
    return int(np.clip(round(np.sqrt(np.mean(err**2))*16*np.sqrt(3)/np.pi),1,255))


def select(train,valid,terms,mode):
    candidates = []
    p,z = valid
    for reg in ((.003,.03,.3) if mode else (0.,)):
        code = build(*train,terms,mode,reg)
        err = z-predict(code,p)
        candidates.append((float(np.mean(err**2)),reg,code,scale(err)))
    loss,reg,rule,s = min(candidates)
    return rule,dict(mse=loss,reg=reg,scale=s,size=len(rule),sha=sha(rule),
                     validation=[[a,b] for a,b,_,_ in candidates])


def calibrate(train,valid,terms):
    return {name:select(train,valid,features,mode) for name,features,mode in (
        ("offset",[],0),("linear",[],2),("one",terms[:1],2),("writer",terms,2),
        ("linear_diag",[],1),("compact",terms,1))}


def run(out):
    terms = restore(out)
    rows,files = {},{}
    for group in GROUPS:
        rows[group],files[group] = {},{}
        for key,(train,valid) in train_rows(group):
            options = calibrate(train,valid,terms[key])
            rows[group][key] = {k:v for k,(_,v) in options.items()}
            files[group][key] = {k:b.hex() for k,(b,_) in options.items()}
            print(group,key,{k:round(v["mse"],4) for k,(_,v) in options.items()},flush=True)
    store(out/"calibration.json",rows)
    store(out/"rules.json.gz",files)


if __name__=="__main__":
    run(Path(sys.argv[1]))
