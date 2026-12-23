"""A shared conditional probe and a distinct predictive readout. Sum-scale algebra."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"credit"))
import predictive as pc
from fog_model import activate, centre, revise

BASELINES = ("warm","warm_once","warm_fixed","warm_train","soft_gate","all_gate")
ARMS = ("low","low_fixed","anchor_low","split","coupled","fixed","static")
EPS = 1e-9
GPRIOR = 16.
ANGLE = .25


def old_low(train,k,tau,mode):
    """Original joint update with only the base penalty changed. Same initialisation."""
    x,u,y=train
    y0=centre(y)
    n,m=x.shape
    w=np.zeros(m)
    w[:k]=revise(x,u,y,tau,k,True,4)
    width=k if mode=="low_fixed" else m
    base=np.full(m,EPS)
    if mode=="anchor_low": base[k:]=pc.BASE
    penalty=base
    for step in range(5):
        h,d=map(centre,activate(x,u,w,tau))
        c,b=pc.solve(h,y0,penalty)
        penalty=base+pc.pressure(h,y0,c,b,k)
        c,b=pc.solve(h,y0,penalty)
        if step==4:break
        hh,hd,dd=h.T@h/n,h.T@d/n,d.T@d/n
        drive=np.sum((d.T@(y0-h@b)/n)*b,axis=1)
        gram=(dd-hd.T@(n*c)@hd)*(b@b.T)
        damp=pc.inhibition(hh,hd,dd,b)
        delta=np.linalg.solve((gram+np.diag(damp))[:width,:width],drive[:width])
        w[:width]+=.35*np.tanh(.8*delta/.35)
    return w,b,y.mean(0)-activate(x,u,w,tau)[0].mean(0)@b


def diagprod(a,b):
    return np.einsum("ij,ij->j",a,b)


def inverse(g,pen):
    return np.linalg.solve(g+np.diag(pen),np.eye(len(g)))


def moments(h,d,y):
    return h.T@h,h.T@d,diagprod(d,d),h.T@y,d.T@y,np.sum(y*y)


def probe(stats,n,k,pen,inv=inverse):
    """Return conditional score, angle gradient and curvature, given rival penalties."""
    g,t,v,a,e,yy=stats
    c=inv(g,pen)
    b=c@a
    ci=c.diagonal()
    # Remove the candidate's own penalty while preserving each rival's.
    # Stable even for a very strongly suppressed candidate.
    z=c@t
    power=1/ci-pen
    cross=b/ci[:,None]
    # Tiny common ridge makes the extension to zero columns smooth.
    floor=n*EPS
    power=power+floor
    coef=cross/power[:,None]
    j=z.diagonal()/ci
    deriv=e-t.T@b+j[:,None]*(b-coef)
    curv=v-diagprod(t,z)+j*j*(ci-1/power)
    df=n-1-len(g)+pen@ci
    rss=yy-np.sum(b*(a+pen[:,None]*b))
    var=rss/(df*a.shape[1])+1e-12
    score=diagprod(cross.T,cross.T)/(power*var)
    return power,coef,deriv,curv,score,var,b


def evidence(score,k,p):
    r=GPRIOR/(1+GPRIOR)
    logits=.5*(r*score[k:]-p*np.log1p(GPRIOR))-np.log(len(score)-k)
    return r*.5*(1+np.tanh(.5*logits))


def pathway(train,k,tau,mode,inv=inverse):
    x,u,yy=train
    n,m=x.shape
    y=centre(yy)
    w=np.zeros(m)
    w[:k]=revise(x,u,yy,tau,k,True,4)
    base=np.full(m,n*EPS)
    for step in range(5):
        raw,d=activate(x,u,w,tau)
        h=centre(raw)
        stats=moments(h,centre(d),y)
        g,t,v,a,e,_=stats
        if step==0 or mode=="static":
            pen=base.copy()
            pen[k:]+=g.diagonal()[k:]
        power,coef,deriv,curv,score,var,_=probe(stats,n,k,pen,inv)
        alpha=evidence(score,k,y.shape[1])
        pen=base.copy()
        pen[k:]+=power[k:]*(1-alpha)/(alpha+1e-6)
        c=inv(g,pen)
        b=c@a
        if step==4:
            return w,b,yy.mean(0)-raw.mean(0)@b
        # Supplied features follow only the predictive readout. Ablate by
        # imposing that constraint on candidates as well.
        width=m if mode=="coupled" else k
        coef[:width]=b[:width]
        deriv[:width]=(e-t.T@b)[:width]
        curv[:width]=(v-diagprod(t,c@t))[:width]
        drive=diagprod(coef.T,deriv.T)
        fisher=curv*diagprod(coef.T,coef.T)
        # Gaussian prior on displacement from the initial detector.
        prior=var/ANGLE**2
        delta=(drive-prior*w)/(fisher+prior)
        if mode=="fixed":delta[k:]=0.
        w+=.35*np.tanh(.8*delta/.35)


def fit(mode,train,k,tau):
    if mode in ("low","low_fixed","anchor_low"):
        return old_low(train,k,tau,mode)
    if mode not in ARMS:raise ValueError(mode)
    return pathway(train,k,tau,mode)
