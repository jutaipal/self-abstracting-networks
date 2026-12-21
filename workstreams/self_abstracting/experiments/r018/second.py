"""R018b. Reapply sharing in the orthogonal complement of the first axis."""
import numpy as np
from matrix import T, eye, split, prob, unit, geometry


def nested(z, revisions=3, xp=np):
    m, r, gm, gr, u = split(z, revisions, xp)
    d, k = z.shape
    if k % 2 or k < 4:
        raise ValueError('even context dimension >=4 required')
    mask = 1-eye(d,z,xp)
    outer = (z[:,:,None]*z[:,None,:]).reshape(d,k*k)
    c = (mask @ outer).reshape(d,k,k)
    identity = eye(k,z,xp)
    s = identity-u[:,:,None]*u[:,None,:]
    b = identity+s@c@s
    # Ju has norm one and is perpendicular to u without a pivot decision.
    start = xp.concatenate((-u[:,k//2:],u[:,:k//2]),1)
    for _ in range(5):
        b = b @ b
        b = b / xp.sqrt((b*b).sum((-2,-1)))[:,None,None]
    v = unit((s @ (b @ start[:,:,None]))[:,:,0],xp)
    support = (v[:,None,:] @ c @ v[:,:,None])[:,:,0]
    gate = .5 + .5*xp.tanh((support-150)/24)
    m2 = (r*v).sum(-1)[:,None]*v
    private = r-m2
    g2 = prob((m2*m2).sum(-1)[:,None],1,16,.16,xp)*16/17
    gp = prob((private*private).sum(-1)[:,None],k-2,4,.08,xp)*4/5
    score = gm*m + (1-gate)*gr*r + gate*(g2*m2+gp*private)
    gates = xp.concatenate((gm,gr,g2,gp,gate),1)
    return score, u, v, gates, m, m2, private


def predict_nested(g,x,y,gt,xt,revisions=3,xp=np,analytic=False):
    a,b,_,_,d,z = geometry(g,x,y,xp,analytic)
    score = nested(z,revisions,xp)[0]
    return gt@b+(xt-gt@a)@(d[:,None]*score)
