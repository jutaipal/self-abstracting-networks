"""Frozen discovery, model admission and fallback on a statistical simulator."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import lsq_linear
from scipy.stats import t
from pwm_predict import bank,ridge,standard,raw_network
from gate import admit


def compete(x,filters,widths):
    """Additional informed pooling prior. Marginalise offsets, compete in blocks.

    Only the supplied bank, row indices inside a block and observed inputs
    enter the calculation. No training or label information is needed.
    """
    m=len(widths)
    w=filters.shape[-1]
    if x.shape[1]%w or len(filters)!=2*m or not np.all((widths>0)&(widths<=w)):
        raise ValueError("incompatible dimensions")
    h=x.shape[1]//w
    eye=np.eye(4,dtype=np.float32)
    groups=[]
    for d in np.unique(widths):
        ids=np.flatnonzero(widths==d)
        j=(w-d)//2
        k=filters[ids,:,j:j+d]
        kernels=np.concatenate([k,k[:,::-1,::-1]]).transpose(0,2,1).reshape(2*len(ids),-1).copy()
        groups.append((d,ids,kernels))
    out=np.empty((len(x),m),np.float32)
    for i in range(0,len(x),128):
        part=x[i:i+128]
        b=part.reshape(-1,w)
        score=np.empty((len(b),m),np.float32)
        for d,ids,kernels in groups:
            v=np.lib.stride_tricks.sliding_window_view(b,d,axis=1)
            s=eye[v].reshape(-1,4*d)@kernels.T
            np.exp2(s,out=s)
            avg=s.reshape(len(b),w-d+1,2,len(ids)).mean((1,2))
            score[:,ids]=avg
        score/=m+score.sum(1,keepdims=True)
        out[i:i+len(part)]=score.reshape(len(part),h,m).sum(1)
    return out


def proposals(z,y):
    """Learn a shared feature order on discovery only. No forced selection."""
    n=len(y)
    x=standard(z.astype(float),n)
    mu=y.mean(0)
    v=y-mu
    def rank(response):
        split=np.array_split(np.arange(n),2)
        def effect(k):
            a=x[k]
            return ((a-a.mean(0)).T@response[k])/len(k)
        return np.argsort(-np.sum(effect(split[0])*effect(split[1]),axis=1),kind="stable")
    order=rank(v)
    out={}
    for count in (8,16,64,len(order)):
        a=x[:,order[:count]]
        out[str(count)]=mu+a@ridge(a,v,.03)
    strong=out["16"]
    r=y-strong[:n]
    sd=np.maximum(1.,np.median(np.abs(r-np.median(r,0)),0)*1.4826)
    clipped=np.clip(r,-3*sd,3*sd)
    out["robust"]=strong+x@ridge(x,clipped,.35)
    subset=rank(clipped)[:128]
    out["sparse"]=strong+x[:,subset]@ridge(x[:,subset],clipped,.15)
    return out,order


def blend(anchor,options,screen,y):
    features=np.stack([v-anchor for v in options.values()],axis=-1)
    fit=lsq_linear(features[screen].reshape(y.size,-1),(y-anchor[screen]).ravel(),
                   bounds=(0.,1.),method="bvls")
    if not fit.success:
        raise RuntimeError(fit.message)
    return anchor+features@fit.x,dict(zip(options,fit.x.tolist()))


@dataclass(frozen=True)
class Admission:
    switch: bool
    gain: float
    lower: float
    p: float

    def apply(self,old,new):
        return new if self.switch else old


def confirm(old,new,y,seed):
    """One preregistered candidate per policy. Independent whole rows."""
    if not (old.shape==new.shape==y.shape and y.ndim==2 and len(y)>1):
        raise ValueError("unpaired predictions")
    if not np.isfinite([old,new,y]).all():
        raise ValueError("nonfinite response")
    d=((y-old)**2-(y-new)**2).mean(1)
    gain=float(d.mean())
    lo=float(gain-t.isf(.05,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
    if lo<=0:
        return Admission(False,gain,lo,1.)
    # Overall association veto. This is not a test for incremental fit.
    z=new-new.mean(0)
    ref=float((z*y).sum())
    rng=np.random.default_rng(seed)
    p=(1+sum((z*rng.permutation(y,axis=0)).sum()>=ref for _ in range(199)))/200
    return Admission(bool(p<=.05),gain,lo,float(p))


def fit(x,z,u,filters,y,valid,seed,epochs=12):
    n=len(y)
    h=len(valid)//2
    screen=slice(n,n+h)
    check=slice(n+h,n+len(valid))
    out={}
    info={}
    legacy,rank=bank(z,filters,y,np.broadcast_to(y.mean(0),(len(z),y.shape[1])))
    constant=legacy.pop("offset")
    del legacy["residual"]
    out["zero"]=constant
    info["legacy_rank"]=rank[:128].tolist()
    lib=np.stack([p-constant for p in legacy.values()],axis=-1)
    for tag,k in [("fallback",h),("prior",len(valid))]:
        seg=slice(n,n+k)
        frozen=admit(valid[:k],constant[seg],lib[seg],reserve=.1,permutations=199,seed=seed+791)
        out[tag]=frozen.apply(constant,lib)
        info[tag]=dict(weights=dict(zip(legacy,frozen.weights)),p=frozen.permutation_p,lower=frozen.lower)
    out["prior_stack"],info["prior_stack"]=blend(constant,legacy,slice(n,n+len(valid)),valid)
    extra,order=proposals(u,y)
    info["competition_rank"]=order[:128].tolist()
    out["new_bank"],info["new_bank"]=blend(constant,extra,screen,valid[:h])
    cnn,history,net_id=raw_network(x,y,seed,epochs=epochs)
    out["cnn"]=cnn
    info["cnn"]=dict(losses=history,model=net_id)
    anchor=out["fallback"]
    for tag,opts in [("matched",legacy|extra),("hybrid",legacy|extra|{"cnn":cnn}),
                     ("cnn_only",legacy|{"cnn":cnn})]:
        # Components are fitted without any access to check labels.
        cand,weights=blend(constant,opts,screen,valid[:h])
        result=confirm(anchor[check],cand[check],valid[h:],seed+2909)
        out[tag]=result.apply(anchor,cand)
        out[tag+"_unchecked"]=cand
        info[tag]=dict(weights=weights,**vars(result))
    return out,info
