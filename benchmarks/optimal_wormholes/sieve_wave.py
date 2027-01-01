"""Whole-day Wave 0 adapter. SC predicts a reference mean from sensor blocks only."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from san.hasa.topology import ReversibleTopologicalPeeler, audit_manifold_topology
from san.visionary.semantic_composer import SemanticComposer
from layer1_views import trace_views, oval_view
from check_entry import save

FILE_HASH="1f30a53bb00c8e10b487985f54fd7e0c12f6f67aa016ba06115c452c826b3206"
SOURCE="https://raw.githubusercontent.com/reddyprasade/Machine-Learning-Problems-DataSets/d9d8bc1858a7073cf1c18799d797491e9805ea2b/Regression/AirQualityUCI.csv"
INPUT=["PT08.S1(CO)","PT08.S2(NMHC)","PT08.S3(NOx)","PT08.S4(NO2)","PT08.S5(O3)","T","RH","AH"]
ENDPOINTS={"CO":(0,.01),"NOx":(2,.1),"NO2":(3,.1)}
FAMILIES="QHLFGT"
INTERVALS=dict(fit=(0,154),screen=(161,231),confirm=(238,294),test=(301,389))
SEEDS=(1223,1429,1601)


def label(mask):
    return "".join(k for i,k in enumerate(FAMILIES) if mask&(1<<i)) or "raw"


def read(path,out):
    if sha256(path.read_bytes()).hexdigest()!=FILE_HASH:
        raise ValueError("source byte mismatch")
    frame=pd.read_csv(path,index_col=0)
    assert frame.shape==(9357,15) and frame.index.tolist()==list(range(9357))
    t=pd.to_datetime(frame.Date+" "+frame.Time,format="%d-%m-%Y %H:%M:%S")
    assert t.is_unique and (t.diff()[1:]==pd.Timedelta(hours=1)).all()
    assert not any("GT" in k for k in INPUT)
    assert t[6]==pd.Timestamp("2004-03-11") and t.iloc[-16].hour==23
    # Retain dates, incomplete days and exclusion reasons in a separate manifest.
    days=np.array(t.dt.strftime("%Y-%m-%d"))
    offsets=np.arange(389)
    part=np.full(389,"gap",dtype="U8")
    for key,(i,j) in INTERVALS.items():
        part[i:j]=key
    matrix=frame[INPUT].to_numpy(dtype="<f8")[6:-15].reshape(389,24,8).copy()
    matrix.flags.writeable=False
    ok=np.all(np.isfinite(matrix)&(matrix!=-200),axis=(1,2))
    ref=frame[[k+"(GT)" for k in ENDPOINTS]].to_numpy(float)[6:-15].reshape(389,24,3)
    valid=np.isfinite(ref)&(ref!=-200)
    counts=valid.sum(axis=1)
    means=np.where(valid,ref,0.).sum(axis=1)/np.maximum(1,counts)
    means[counts<18]=np.nan
    dates=days[6:-15:24]
    hashes=[sha256(x.tobytes()).hexdigest() for x in matrix]
    assert len(set(np.array(hashes)[ok]))==ok.sum()
    manifest=[]
    def entry(date,split,n,good,h,num):
        return dict(day=date,split=split,hours=n,complete_sensors=int(good),sensor_sha256=h,
                    **{k:int(m) for k,m in zip(ENDPOINTS,num)})
    manifest.append(entry(days[0],"partial",6,False,"",[-1]*3))
    for i in offsets:
        manifest.append(entry(dates[i],part[i],24,ok[i],hashes[i],counts[i]))
    manifest.append(entry(days[-1],"partial",15,False,"",[-1]*3))
    save(out/"manifest.tsv",manifest)
    data=matrix[ok].copy()
    data.flags.writeable=False
    assert np.isfinite(data).all()
    return data,offsets[ok],part[ok],dates[ok],means[ok]


def normalize(x,fit):
    mu=x[fit].mean(axis=0)
    sd=x[fit].std(axis=0)
    return (x-mu)/np.where(sd>1.e-10,sd,1.)


def enrich(peeler,x):
    # Same audit as SAN fit(audit_each_topology=True), applied to cached groups.
    p=deepcopy(peeler)
    for m in p.manifolds_:
        if len(m.dims)>=2:
            report=audit_manifold_topology(p.X_std_train_[:,m.dims],prefilter=False,
                                          quantiles=(.12,.18,.24))
            m.beta_0=report.meso_beta_0
            m.beta_1=report.meso_beta_1
            m.topological_form=report.topological_form
    p.fit_topology_directed_generators(p.X_std_train_)
    return p,p.generate_topology_directed_features(x)


def features(blocks,fit,*,full=True):
    """No target or held-out fitted state. Clock incremental work only."""
    ns={}
    t=clock()
    x=blocks.mean(axis=1)
    z=normalize(x,fit)
    ns["raw"]=clock()-t
    t=clock()
    q=normalize(z*z,fit)
    ns["Q"]=clock()-t
    t=clock()
    # No independent blank acquisitions. This is a descriptive training shell.
    mu=z[fit].mean(axis=0)
    L=np.linalg.cholesky(np.cov(z[fit],rowvar=False)+np.eye(z.shape[1])*1e-6)
    tau=np.quantile(oval_view((mu,L,0),z[fit])[:,0],.95)
    h=normalize(oval_view((mu,L,tau),z),fit)
    ns["H"]=clock()-t
    t=clock()
    traces=blocks[:,:,:5]-x[:,None,:5]
    local=normalize(np.column_stack([np.max(abs(traces),axis=1),
        np.max(abs(np.diff(traces,axis=1)),axis=1)]),fit)
    ns["L"]=clock()-t
    t=clock()
    amp=abs(np.fft.rfft(blocks[:,:,:5]-x[:,None,:5],axis=1)[:,1:,:])/np.sqrt(24)
    peak=amp.max(axis=1)
    freq=normalize(np.column_stack([peak,peak/np.maximum(1e-10,np.linalg.norm(amp,axis=1))]),fit)
    ns["F"]=clock()-t
    t=clock()
    peel=ReversibleTopologicalPeeler(alpha=.15,gate="bh_fdr",audit_each_topology=False).fit(x[fit])
    assert np.max(abs(peel.reconstruct()-peel.X_std_train_))<1.e-10
    ps=(x-peel.mu_train_)/peel.sd_train_
    radii=[np.linalg.norm(ps[:,m.dims],axis=1) for m in peel.manifolds_]
    g=normalize(np.column_stack(radii),fit) if radii else np.empty((len(x),0))
    ns["G"]=clock()-t
    if not full:
        return [z,q,h,local,freq,g],peel,ns
    t=clock()
    p,extra=enrich(peel,x)
    top=normalize(extra.X_features,fit)
    ns["T"]=clock()-t
    info=dict(forms=[m.to_dict() for m in p.manifolds_],features=extra.feature_names,
              dormant=peel.dormant_indices_,radius=float(tau))
    return [z,q,h,local,freq,g,top],info,ns


def columns(parts,mask):
    return np.column_stack([parts[0]]+[p for j,p in enumerate(parts[1:]) if mask&(1<<j)])


def fit_sc(x,fit,y_fit,week,seed):
    """Only the reference observations from the fit interval enter the solver."""
    model=SemanticComposer().compose_numeric(x[fit],y_fit,groups=week[fit],seed=seed,
              max_common_terms=6,max_context_gates=3,max_dormant_recoveries=3)
    pred=model.predict(x).mean
    s=model.stabilizer_
    # Optional parameter tariff with a shared bank of standardized features.
    # Double intercept, 8-bit term count, 3-bit kind, 8-bit indices,
    # doubles for coefficients and thresholds. Validate the reconstruction.
    assert x.shape[1]<256 and len(s.term_specs_)<256
    decoded=np.full(len(x),s.intercept_,float)
    terms=[]
    bits=72
    for w,(op,index) in zip(s.term_weights_,s.term_specs_):
        ind=list(map(int,index))
        a=x[:,ind[0]]
        threshold=None
        if op in ("lin","dormant"):
            value=a
        elif op=="hill2":
            value=a*a/(1+a*a)
        elif op=="gate":
            threshold=float(s.gate_thresholds_.get(tuple(ind),1e-8))
            value=a*(x[:,ind[1]]>threshold)
        elif op=="pair_prod":
            value=a*x[:,ind[1]]
        else:
            raise ValueError(op)
        decoded+=w*value
        bits+=3+8*len(ind)+64+64*int(threshold is not None)
        terms.append([op,ind,float(w),threshold])
    np.testing.assert_allclose(pred,decoded,rtol=1.e-11,atol=1.e-11)
    return pred,dict(intercept=float(s.intercept_),terms=terms,bits=bits)


def baselines(blocks,parts,fit,y,nominal,seed):
    raw=parts[0]
    one=raw[:,[nominal]]
    rich=np.column_stack([raw,blocks.std(axis=1),blocks.max(axis=1),blocks.min(axis=1)])
    ridge=normalize(rich,fit)
    return {"affine":Ridge(alpha=0).fit(one[fit],y).predict(one),
            "ridge":Ridge(alpha=1).fit(ridge[fit],y).predict(ridge),
            "trees":ExtraTreesRegressor(n_estimators=128,min_samples_leaf=3,random_state=seed,
                                      n_jobs=1).fit(rich[fit],y).predict(rich)}


def diagnostics(blocks,fit,parts,info):
    x=blocks.mean(axis=1)
    full=ReversibleTopologicalPeeler(alpha=.15,gate="bh_fdr",audit_each_topology=True).fit(x[fit])
    full.fit_topology_directed_generators(x[fit])
    f=full.generate_topology_directed_features(x)
    assert [m.to_dict() for m in full.manifolds_]==info["forms"]
    np.testing.assert_array_equal(normalize(f.X_features,fit),parts[-1])
    changed=blocks.copy()
    changed[~fit]=changed[~fit,::-1,:]*1.73+4
    alt,a,_=features(changed,fit)
    assert a==info
    for one,two in zip(parts,alt):
        np.testing.assert_array_equal(one[fit],two[fit])


if __name__=="__main__":
    out=Path(sys.argv[2])
    out.mkdir(exist_ok=True,parents=True)
    data,days,split,dates,y=read(Path(sys.argv[1]),out)
    fit=split=="fit"
    parts,meta,times=features(data,fit)
    diagnostics(data,fit,parts,meta)
    print(data.shape,times,meta)
    for j,k in enumerate(ENDPOINTS):
        ix=fit&np.isfinite(y[:,j])
        print(k,[(s,int(np.sum((split==s)&np.isfinite(y[:,j])))) for s in INTERVALS])
        print(fit_sc(columns(parts,63),ix,y[ix,j],days//7,SEEDS[0])[1])
