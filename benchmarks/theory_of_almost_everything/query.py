"""Query a fixed conditional experiment at a chosen positive error tolerance."""
import argparse
import json
import math
from pathlib import Path
import struct
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from measurements import DEV,TARGET,split,data
from codec_physics import ERRORS,catalogue,decode,pick,rms
from search import SEED,diagnostic,train_director,write,errors


def nonroots(a):
    ncomp,ids=connected_components(csr_matrix(np.abs(a).T@np.abs(a)),directed=False)
    anchors=np.array([np.flatnonzero(ids==c)[0] for c in range(ncomp)])
    active=np.ones(len(ids),dtype=bool)
    active[anchors]=False
    return active,anchors[ids]


def reconstruct(a,raw):
    """One fixed root per component. Graph and vertex order are side information."""
    active,_=nonroots(a)
    tag,k,bits=struct.unpack(">BhB",raw[:4])
    if tag!=255 or bits<1 or len(raw)!=4+(int(active.sum())*bits+7)//8:
        raise ValueError("invalid graph message")
    q=int.from_bytes(raw[4:],"big")
    w=np.zeros(a.shape[1])
    for i in np.flatnonzero(active)[::-1]:
        v=q%(1<<bits)
        w[i]=float(v if v<2**(bits-1) else v-(1<<bits))
        q>>=bits
    if q:
        raise ValueError("nonzero padding")
    return a@np.ldexp(w,k)


def constructive(a,y,e):
    if not np.isfinite(e) or e<=0:
        raise ValueError("positive finite tolerance required")
    w=np.linalg.lstsq(a,y,rcond=None)[0]
    floor=rms(y-a@w)
    if e<=floor:
        return dict(floor=floor,status="below_floor" if e<floor else "at_floor",
                    bits="",rmse="",program="")
    active,root=nonroots(a)
    centered=(w-w[root])[active]
    delta=math.sqrt((e-floor)*(e+floor))
    k=math.floor(math.log2(delta))
    quant=np.rint(np.ldexp(centered,-k))
    if not np.isfinite(quant).all() or np.max(np.abs(quant))>2**52:
        raise ArithmeticError("requested resolution needs higher precision")
    b=1+max(abs(int(x)).bit_length() for x in quant)
    packed=0
    for x in quant:
        packed=(packed<<b)|(int(x)%(1<<b))
    raw=struct.pack(">BhB",255,k,b)+packed.to_bytes((len(quant)*b+7)//8,"big")
    error=rms(y-reconstruct(a,raw))
    if error>e:
        raise ArithmeticError("insufficient numerical precision to certify the requested tolerance")
    return dict(floor=floor,status="witness",bits=len(raw)*8,rmse=error,program=raw.hex())


def evaluate(d,s,e):
    v,a,y,g,ref,scale,*_=data(s)
    tr,va,te=split(g,SEED)
    action,_=d.choose_action(diagnostic(v,a[tr],y[tr],scale,e))
    menu=catalogue(v,a,y[tr],tr,scale)
    err=errors(menu,va,y[va])
    q={}
    for policy,family in (("director","mean" if action=="stop" else action),("enumerate",None)):
        i,ok=pick(menu,err,e,family)
        p=menu[i]
        pred=decode(p.raw,v,a,scale)
        test=rms(pred[te]-y[te])
        q[policy]=dict(family=p.family,mode=p.mode,bits=p.bits,val_rmse=err[i],test_rmse=test,
                       accepted=bool(ok),success=bool(ok and test<=e),program=p.raw.hex())
    allrows=np.ones(len(y),bool)
    full=catalogue(v,a,y,allrows,scale)
    score=errors(full,allrows,y)
    i,ok=pick(full,score,e)
    q["descriptive_catalogue"]=dict(achieved=bool(ok),family=full[i].family,
        bits=full[i].bits,rmse=score[i],program=full[i].raw.hex())
    q["descriptive_graph_bound"]=constructive(a,y,e)
    return dict(species=s,e=e,unit="cm^-1",test_edges=int(te.sum()),**q)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e",type=float,default=100.)
    ap.add_argument("--species",choices=TARGET,default="Mg")
    ap.add_argument("--grid",type=Path)
    opt=ap.parse_args()
    if opt.grid:
        rows=[]
        for s in DEV+TARGET:
            _,a,y,*_=data(s)
            for e in ERRORS:
                rows.append(dict(species=s,e=e,**constructive(a,y,e)))
        write(opt.grid,rows)
    else:
        if not np.isfinite(opt.e) or opt.e<=0:
            ap.error("e must be finite and positive")
        director,_=train_director()
        print(json.dumps(evaluate(director,opt.species,opt.e),indent=2))
