"""Differentiable two-channel updates. No discrete operations on fitted states."""
import numpy as np

NSTEP = 8
RIDGE = .002
START = np.array([[0., 1.]])
AMP = np.array([[10., 1.]])


def tr(x):
    return x.swapaxes(-1,-2)


def solve(a,b):
    return np.linalg.solve(a,b[...,None])[...,0]


def responses(x,w):
    return np.exp(-.5*(x[...,None]-w[:,None,:])**2)


def components(x,b,w,a):
    return (responses(x,w)*a[:,None,:])[:,:,:,None]*b[:,None,:,:]


def geometry(x,b,w,a):
    """Jacobian in order amp0, centre0, amp1, centre1. Inner products per row."""
    h = responses(x,w)
    d = h*(x[...,None]-w[:,None,:])
    z = np.stack((h,d*a[:,None,:]),axis=-1)
    j = np.einsum("bnip,bit->bntip",z,b).reshape(len(x),-1,4)
    g = tr(j) @ j / x.shape[1]
    return h,d,j,g


def compensation(g,ridge=RIDGE):
    """Two leave-one-parent-out linear refits after attenuating each amplitude."""
    # r_i is the cross-product of unit response i with the rival's two derivatives.
    r = np.stack((g[:,2:4,0],g[:,0:2,2]),axis=1)
    rival = np.stack((g[:,2:4,2:4],g[:,0:2,0:2]),axis=1)
    base = np.stack((g[:,0,0],g[:,2,2]),axis=1)
    return (r * solve(rival+ridge*np.eye(2),r)).sum(-1)/(base+1e-12)


def angles(h,d,b):
    """Signed cosine of unit-amplitude contributions and its centre derivatives."""
    norm2 = (h*h).sum(1)+1e-12
    bc = (b[:,0]*b[:,1]).sum(1)
    scale = bc / np.sqrt(norm2.prod(1))
    cos = (h[:,:,0]*h[:,:,1]).sum(1)*scale
    dc = (d*h[:,:,::-1]).sum(1)*scale[:,None]-cos[:,None]*(d*h).sum(1)/norm2
    return cos,dc


def design(name,a,q,cos):
    one = np.ones_like(a)
    # Bounded imbalance, high for the smaller contribution.
    s = (a[:,::-1]**2-a*a)/(1.+(a*a).sum(1,keepdims=True))
    if name == "scalar":
        cols = [one]
    elif name == "strength":
        cols = [one,s]
    else:
        u = cos[:,None]**2*one if name == "similarity" else q
        cols = [one,s,u,s*u]
    return np.stack(cols,axis=-1)


def unroll(x,y,b,mode="joint",theta=None,steps=NSTEP,initial=None,penalty=.02,
           memory=0.):
    """Batched recurrence. All modes use the same data, steps and learning rate.

    The optional initial tuple contains arrays of shape (batch,2).
    Complex arithmetic is supported for differentiation through all steps.
    """
    if mode not in ("joint","independent","cosine","frozen","scalar",
                    "strength","similarity","gated"):
        raise ValueError(mode)
    if x.ndim != 2 or b.shape[:2] != (len(x),2) or y.shape != (*x.shape,b.shape[-1]):
        raise ValueError("Expected x[task,sample], y[task,sample,output], b[task,2,output]")
    w,a = [np.broadcast_to(s,(len(x),2)) for s in ((START,AMP) if initial is None else initial)]
    if steps < 1 or not all(np.isfinite(t).all() for t in (x,y,b,w,a)):
        raise ValueError("Invalid data or step count")
    anchor = w
    states = [(w,a)]
    trace = []
    for _ in range(steps):
        h,d,j,g = geometry(x,b,w,a)
        r = y-(h*a[:,None,:]) @ b
        drive = (tr(j) @ r.reshape(len(x),-1,1))[...,0]/x.shape[1]
        cos, dc = angles(h,d,b)
        q = compensation(g)
        damping = np.zeros_like(a)+RIDGE
        if mode in ("scalar","strength","similarity","gated"):
            logits = design(mode,a,q,cos) @ theta
            damping = .00001 + .5*(1.+np.tanh(.5*logits))
        if mode == "cosine":
            drive[:,1::2] -= penalty*cos[:,None]*dc
        if mode == "independent":
            g = g*np.kron(np.eye(2),np.ones((2,2)))
        if mode == "frozen":
            moving = np.tile([1.,0.],2)
            g = g*moving[:,None]*moving[None,:]
            drive = drive*moving
        system = g+np.eye(4)*np.repeat(damping,2,axis=1)[:,None,:]
        # A local quadratic penalty on centre displacement. Its coefficient
        # is frozen within the current solve, differentiable across solves.
        spring = memory*damping
        system[:,1::2,1::2] += np.eye(2)*spring[:,None,:]
        drive = drive.astype(system.dtype,copy=False)
        drive[:,1::2] -= spring*(w-anchor)
        change = .8*solve(system,drive)
        w = w+change[:,1::2]
        a = a+change[:,::2]
        states.append((w,a))
        trace.append(np.stack((q,damping),axis=1))
    path = np.stack([np.stack(pair,axis=1) for pair in states],axis=1)
    if not np.isfinite(path).all():
        raise FloatingPointError("Nonfinite trajectory")
    return path,np.stack(trace,axis=1)
