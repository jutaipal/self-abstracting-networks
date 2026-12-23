"""Smooth predictive deletion and recurrent diagonal regularisation."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fog_model import activate, centre, inhibition, SCALAR, revise, soft_weights, RIDGES

BASE = 1e-5
SCALAR_DAMP = .00001+.5*(1+np.tanh(.5*SCALAR))
MODES = ("all_joint", "all_gate", "soft", "soft_gate", "matched_gate", "expand_gate",
         "matched_soft", "joint_soft", "staged_press", "head_press", "constant",
         "recur_scalar", "recur", "symmetric")


WARM = ("warm", "warm_cond", "warm_once", "warm_train", "warm_fixed", "warm_scalar","warm_soft")


def solve(h, y, penalty):
    """Centred design and targets. Penalty is on mean squared loss."""
    n = len(h)
    gram = h.T@h/n
    c = np.linalg.solve(gram+np.diag(penalty), np.eye(h.shape[1]))/n
    return c, c@(h.T@y)


def deletion(h, y, c, b):
    """Exact intercept-aware row LOO sum of squared errors for fixed h and ridge.

    Returns the full PRESS and the change in PRESS when each column is
    removed. The sum-scale ridge n*penalty is held fixed when removing a row.
    """
    n = len(h)
    r = y-h@b
    v = h@c
    a = 1-1/n-np.sum(h*v,axis=1)
    den = np.diag(c)
    # Removing j adds v_j b_j / C_jj to r, removes v_j^2 / C_jj from leverage.
    t = v/den
    r2 = np.sum(r*r,axis=1)
    full = np.sum(r2/a**2)
    reduced = r2[:,None] + t*(2*(r@b.T)+t*np.sum(b*b,axis=1))
    return full, np.sum(reduced/(a[:,None]+v*t)**2,axis=0)-full


def pressure(h, y, c, b, k, penalty=None, training=False):
    """A weaker reduction in predictive error means a larger penalty."""
    if training:
        residual = y-h@b
        v = (h@c)/np.diag(c)
        full = np.sum(residual**2)
        gain = 2*np.sum((v.T@residual)*b,axis=1)+np.sum(v*v,axis=0)*np.sum(b*b,axis=1)
    else:
        full, gain = deletion(h,y,c,b)
    score = gain[k:]/(full/y.size+1e-12)
    cut = 2*np.log(h.shape[1]-k)
    unsupported = .5+.5*np.tanh((cut-score)/4)
    scale = np.mean(h[:,k:]**2,axis=0)
    if penalty is not None:
        # Schur complement conditional on every other regularised column.
        scale = 1/(len(h)*np.diag(c)[k:])-penalty[k:]
    return np.r_[np.zeros(k),25*scale*unsupported**2]


def dynamic(x,u,y,k,tau,mode,steps):
    n,m = x.shape
    if mode == "symmetric":
        k = 0
    w = np.zeros(m)
    gated = mode not in ("recur_scalar","warm_scalar")
    warmup = steps//2 if mode.startswith("warm") else 0
    if warmup:
        w[:k] = revise(x,u,y,tau,k,gated,warmup)
    width = k if mode=="warm_fixed" else m
    penalty = np.full(m,BASE)
    for step in range(steps-warmup+1):
        h,d = map(centre,activate(x,u,w,tau))
        c,b = solve(h,y,penalty)
        if mode=="constant":
            extra = np.r_[np.zeros(k),25*np.mean(h[:,k:]**2,axis=0)]
        elif mode=="warm_once" and step:
            extra = penalty-BASE
        elif mode=="warm_soft":
            extra = BASE*(soft_weights(h,y,k)-1)
        else:
            extra = pressure(h,y,c,b,k,penalty if mode=="warm_cond" else None,
                             training=mode=="warm_train")
        penalty = BASE+extra
        c,b = solve(h,y,penalty)
        if step==steps-warmup:
            return w,b
        hh,hd,dd = h.T@h/n,h.T@d/n,d.T@d/n
        drive = np.sum((d.T@(y-h@b)/n)*b,axis=1)
        gram = (dd-hd.T@(n*c)@hd)*(b@b.T)
        damp = SCALAR_DAMP if not gated else inhibition(hh,hd,dd,b)
        system = gram+np.eye(m)*damp
        delta = np.linalg.solve(system[:width,:width],drive[:width])
        w[:width] += .35*np.tanh(.8*delta/.35)


def fit_new(mode,train,val,k,tau,steps=8):
    x,u,y = train
    yc = centre(y)
    m = x.shape[1]
    if mode in WARM or mode in ("recur", "recur_scalar", "constant", "symmetric"):
        w,b = dynamic(x,u,yc,k,tau,mode,steps)
    else:
        width = k if mode in ("staged_press","matched_soft") else m
        w = np.zeros(m)
        w[:width] = revise(x,u,y,tau,width,True,steps,mode=="matched_soft")
        h = centre(activate(x,u,w,tau)[0])
        if mode in ("staged_press","head_press"):
            c,b = solve(h,yc,np.full(m,BASE))
            _,b = solve(h,yc,BASE+pressure(h,yc,c,b,k))
        elif mode in ("joint_soft","matched_soft"):
            # Same validation selection as the legacy soft_gate comparator.
            weights = soft_weights(h,y,k)
            xv,uv,yv = val
            hv = activate(xv,uv,w,tau)[0]-activate(x,u,w,tau)[0].mean(0)
            heads = [solve(h,yc,r*weights)[1] for r in RIDGES]
            losses = [np.mean((hv@b+y.mean(0)-yv)**2) for b in heads]
            if not np.isfinite(losses).all():
                raise FloatingPointError("Non-finite validation loss")
            b = heads[np.argmin(losses)]
        else:
            raise ValueError(mode)
    offset = y.mean(0)-activate(x,u,w,tau)[0].mean(0)@b
    return w,b,offset
