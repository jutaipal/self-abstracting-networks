"""Matched Wave 0 stress panel. One batch per seed, no sequential point queries."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import json
import sys
import numpy as np
from layer1_views import propose,compose,promote,mse,BASE,SIMPLE,GROUP,FULL
from check_entry import save
from wave0 import ingest, anchor, digest

SEEDS=(1223,1429,1601,1831,2027,2131,2371,2557)
F,S,C,N=192,256,352,480
W=256


def instruments(rng,n):
    # Elliptic annulus, independent sensors and a correlated nuisance pair.
    phi=rng.uniform(-np.pi,np.pi,n)
    amp=rng.uniform(.67,1.33,n)
    u=rng.standard_normal((n,6))
    x=np.column_stack([1.6*amp*np.cos(phi),.75*amp*np.sin(phi),u])
    x[:,7]=.65*u[:,4]+.76*u[:,5]
    telemetry=x[:,None,:]+rng.normal(0,.23,(n,W,8))
    # Both trace effects coexist regardless of the calibration task.
    freq=rng.integers(3,61,(n,1))
    phase=rng.uniform(0,2*np.pi,(n,1))
    strength=rng.uniform(0,1.45,n)
    time=np.arange(W)[None,:]
    trace=rng.normal(size=(n,W))+strength[:,None]*np.sin(2*np.pi*freq*time/W+phase)
    event=rng.random(n)<.125
    trace[np.arange(n),rng.integers(W,size=n)]+=event*rng.choice([-10.,10.],n)
    features=np.column_stack([telemetry.mean(axis=1),trace.mean(axis=1),trace.std(axis=1)])
    return telemetry,trace,features,(amp,u,strength,event)


def fixture(seed):
    rng=np.random.default_rng(seed)
    tele,trace,x,(amp,u,strength,event)=instruments(rng,N)
    blanks=instruments(rng,256)[2]
    # Blank acquisitions have the same telemetry law but no measurement drift.
    r=np.sqrt(2*amp**2+np.sum(u*u,axis=1))
    local=(event.astype(float)-.125)/np.sqrt(.125*.875)
    ring=(amp-1)/.19
    periodic=(strength-.725)/.42
    targets=dict(magnitude=(r-np.sqrt(8))/.60,ring=ring,linear=u[:,0],
                 product=u[:,1]*u[:,2],local=local,spectral=periodic,
                 mixed=(ring+local+periodic)/np.sqrt(3))
    # Fixed-point-free rotation of whole responses within each partition.
    shifts=np.concatenate([np.roll(np.arange(i,j),1) for i,j in zip((0,F,S,C),(F,S,C,N))])
    targets.update(noise=np.zeros(N),shuffled=targets["mixed"][shifts])
    truth=rng.integers(32,95,(N,3,1))+rng.integers(0,9,(N,3,W))
    gain=rng.uniform(.7,1.4,(N,3,1))
    bias=rng.uniform(2,17,(N,3,1))
    standards=bias+gain*np.array([0.,128.])
    err=rng.normal(0,.40,(N,1,1))+rng.normal(0,.12,(N,3,W))
    return x,tele,trace,blanks,event,targets,truth,standards,gain,bias,err


def run(seed,out):
    x,tele,trace,blanks,event,targets,truth,standards,gain,bias,err=fixture(seed)
    ids=tuple(f"{seed}-{i}" for i in range(N))
    # All scenarios share source identities, folds, sensor readings and errors.
    source_hash=[digest(a,b,c) for a,b,c in zip(tele,trace,standards)]
    assert len(set(source_hash))==N
    moments=digest(x,trace,blanks)
    views,info,timing=propose(x,trace,blanks,F)
    info["batch_sha256"]=moments
    info["reference_sha256"]=digest(truth)
    info["blanks_sha256"]=digest(blanks)
    if seed==SEEDS[0]:
        # Change every post-fit input. Fitted state and training views are invariant.
        alt=np.r_[x[:F],-17*x[F:]]
        ts=np.r_[trace[:F],trace[F:,::-1]]
        swapped,metadata,_=propose(alt,ts,blanks,F)
        assert metadata=={k:v for k,v in info.items() if not k.endswith("sha256")}
        for key,v in views.items():
            np.testing.assert_array_equal(v[:F],swapped[key][:F])
    scores,choices,times,rows=[],[],[],[]
    terms={}
    context=np.stack([tele[:,:,0],tele[:,:,1],trace],axis=-1)
    context=np.broadcast_to(context[:,None,:,:],(N,3,W,3))
    for name,signal in targets.items():
        raw=bias+gain*(truth+err+signal[:,None,None])
        packet=ingest(ids,raw,standards,context)
        y0=anchor(packet.raw,packet.anchors)
        # Exact least-squares projection onto one common offset for this block.
        dev=(y0[:C]-truth[:C]).mean(axis=(1,2))
        pred={"zero":np.zeros(N)}
        terms[name]={}
        for key,view in views.items():
            t=perf_counter_ns()
            p,model=compose(view,dev[:F],seed)
            times.append(dict(seed=seed,task=name,view=key,ns=perf_counter_ns()-t))
            pred[key]=p
            terms[name][key]=model
        for mode,family in [("baseline",BASE),("simple",SIMPLE),("group_policy",GROUP),("policy",FULL)]:
            result=promote(pred,dev,F,S,family)
            choices.append(dict(seed=seed,task=name,policy=mode,**result))
            pred[mode]=pred[result["selected"]]
        # Held-out reference enters only after all models and choices are frozen.
        original=y0[C:]-truth[C:]
        y=original.mean(axis=(1,2))
        assert np.allclose(y,signal[C:]+err[C:].mean(axis=(1,2)))
        for key,p in pred.items():
            residual=original-p[C:,None,None]
            delta=y-p[C:]
            sq=delta**2
            rare=event[C:]
            scores.append(dict(seed=seed,task=name,view=key,mse=mse(y,p[C:]),
                sse=float(np.square(residual).sum()),n=residual.size,
                outside=int((np.abs(residual)>1).sum()),rare_sse=float(sq[rare].sum()),
                rare_n=int(rare.sum()),max_error=float(np.abs(residual).max())))
        for j in range(C,N):
            rows.append(dict(seed=seed,task=name,source=ids[j],event=int(event[j]),target=y[j-C],
                             **{k:p[j] for k,p in pred.items()}))
    assert digest(x,trace,blanks)==moments
    save(out/f"{seed}_scores.tsv",scores)
    save(out/f"{seed}_choices.tsv",choices)
    save(out/f"{seed}_test.tsv",rows)
    save(out/f"{seed}_timing.tsv",times+[dict(seed=seed,task="all",view=k,ns=v) for k,v in timing.items()])
    info["models"]=terms
    (out/f"{seed}.json").write_text(json.dumps(info,indent=1,sort_keys=True)+"\n")
    split=np.repeat(["fit","screen","confirm","test"],np.diff([0,F,S,C,N]))
    save(out/f"{seed}_sources.tsv",[dict(source=k,split=s,sha256=h) for k,s,h in zip(ids,split,source_hash)])
    print(seed,info["kept"],info["features"],flush=True)


if __name__=="__main__":
    out=Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS[:int(sys.argv[2]) if len(sys.argv)>2 else None]:
        run(seed,out)
