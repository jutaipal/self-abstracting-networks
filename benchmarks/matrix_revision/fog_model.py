"""Multi-output score benchmark. All model fitting uses NumPy matrix operations."""
from pathlib import Path
import json
import time
import numpy as np

THETA = np.array(json.loads(Path(__file__).with_name("gates.json").read_text())["gated"]["theta"])
SCALAR = json.loads(Path(__file__).with_name("gates.json").read_text())["scalar"]["theta"][0]
RIDGES = (1e-5, .0005, .005, .03)
EPS = 1e-10
MODES = ("frozen_bank","known","known_gate","all_joint","all_gate",
         "matched","matched_gate","expand","expand_gate","soft","soft_gate","oracle")


def activate(x,u,w,tau):
    """Smooth hinge and its derivative with respect to the angle."""
    s,c = np.sin(w),np.cos(w)
    z = x*c + u*s - tau
    return .1*np.logaddexp(0.,10*z), (u*c-x*s)*(.5+.5*np.tanh(5*z))


def centre(h):
    return h-h.mean(0)


def inhibition(hh,hd,dd,b):
    """Drop the own response and its angle derivative, solve for all rivals."""
    k = len(b)
    energy = np.sum(b*b,axis=1)
    bb = b @ b.T
    block = np.block([[hh*bb,hd*bb],[hd.T*bb,dd*bb]])
    # Unit-amplitude columns as in the original two-feature probe.
    norm = np.r_[1/np.sqrt(energy+EPS),np.ones(k)]
    block *= norm[:,None]*norm
    inv = np.linalg.solve(block+.002*np.eye(2*k),np.eye(2*k))
    i = np.arange(k)
    aa,ab,cc = inv[i,i],inv[i,i+k],inv[i+k,i+k]
    schur = cc/(aa*cc-ab*ab)
    q = 1-(schur-.002)/(block.diagonal()[:k]+EPS)
    # Use input overlap to weight the contribution of nearby rivals.
    overlap = hh**2/(hh.diagonal()[:,None]*hh.diagonal()+EPS)
    np.fill_diagonal(overlap,0.)
    rival = (overlap @ energy)/(overlap.sum(1)+EPS)
    s = (rival-energy)/(1+energy+rival)
    logits = np.column_stack((np.ones(k),s,q,s*q)) @ THETA
    return .00001+.5*(1+np.tanh(.5*logits))


def revise(x,u,y,tau,k,gated,steps=8,full_head=False):
    """Profile out the linear readout and fit angle changes jointly."""
    n = len(x)
    w = np.zeros(k)
    xc,uc = x[:,:k],u[:,:k]
    yc = centre(y)
    extra = x.shape[1]-k if full_head else 0
    eye = np.eye(k+extra)
    if extra:
        fixed = activate(x[:,k:],u[:,k:],np.zeros(extra),tau)[0]
    for _ in range(steps):
        h,d = activate(xc,uc,w,tau)
        if extra:
            h = np.column_stack((h,fixed))
        h,d = centre(h),centre(d)
        hh,hd,dd = h.T@h/n,h.T@d/n,d.T@d/n
        sol = np.linalg.solve(hh+1e-5*eye,np.column_stack((h.T@yc/n,hd)))
        b,projection = sol[:,:y.shape[1]],sol[:,y.shape[1]:]
        res = yc-h @ b
        drive = np.sum((d.T@res/n)*b[:k],axis=1)
        gram = (dd-hd.T @ projection)*(b[:k] @ b[:k].T)
        damp = inhibition(hh[:k,:k],hd[:k],dd,b[:k]) if gated else .00001+.5*(1+np.tanh(.5*SCALAR))
        delta = np.linalg.solve(gram+eye[:k,:k]*damp,drive)
        w = w+.35*np.tanh(.8*delta/.35)
    return w


def soft_weights(h,y,k):
    """Continuous score based on partial reduction of residual SSE on fitting rows."""
    z,f = h[:,:k],h[:,k:]
    rem = np.column_stack((centre(y),f))
    rem -= z @ np.linalg.solve(z.T@z+1e-5*len(z)*np.eye(k),z.T@rem)
    r,q = rem[:,:y.shape[1]],rem[:,y.shape[1]:]
    # Unitless evidence and a fixed smooth cost. No label-dependent threshold search.
    score = ((q.T @ r)**2).sum(1)/((q*q).sum(0)+EPS)/(np.mean(r*r)+EPS)
    cut = y.shape[1]+2*np.log(f.shape[1])
    confidence = .5+.5*np.tanh((score-cut)/6)
    return np.r_[np.ones(k),1+99*(1-confidence)**2]


def fit(mode,train,val,k,tau,oracle=None,steps=8):
    """Each model starts from scratch. Validation selects only the head ridge."""
    start = time.perf_counter()
    x,u,y = train
    xv,uv,yv = val
    if mode not in MODES:
        raise ValueError(mode)
    m = x.shape[1]
    ids = np.arange(m)
    w = np.zeros(m)
    if mode == "oracle":
        ids,w = oracle
    elif mode!="frozen_bank":
        width = m if mode.startswith("all") else k
        w[:width] = revise(x,u,y,tau,width,mode.endswith("gate"),steps,mode.startswith("matched"))
        if mode.startswith("known"):
            ids,w = ids[:k],w[:k]
    h = activate(x[:,ids],u[:,ids],w,tau)[0]
    hv = activate(xv[:,ids],uv[:,ids],w,tau)[0]
    mean = h.mean(0)
    h,hv = h-mean,hv-mean
    weights = soft_weights(h,y,k) if mode.startswith("soft") else np.ones(len(w))
    gram = h.T @ h/len(h)
    target = h.T @ centre(y)/len(h)
    best = np.inf
    for ridge in RIDGES:
        b = np.linalg.solve(gram+np.diag(ridge*weights),target)
        loss = np.mean((hv@b+y.mean(0)-yv)**2)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        if loss < best:
            selected = (w,b,y.mean(0)-mean @ b,ids,ridge)
            best = loss
    return (*selected,time.perf_counter()-start)
