"""Exact KL leash along the proposed logit ray. No TV projection."""
import numpy as np
from scipy.special import softmax
from mechanics import group,prox
from model import dot

def kl(m,p,delta):
    q=softmax(np.log(p)+delta,axis=1)
    return group(m,q*np.log(q/p))

def constrain(m,p,delta,budget):
    # KL(q_s || p) has derivative s * Var_{q_s}(delta) along the ray.
    active=kl(m,p,delta)>budget
    if not active.any():
        return delta
    lo=(~active).astype(float)
    hi=np.ones_like(lo)
    for _ in range(14):
        mid=(lo+hi)/2
        too=kl(m,p,delta*mid[m.j,None])>budget
        lo=np.where(too,lo,mid)
        hi=np.where(too,mid,hi)
    return delta*lo[m.j,None]

def move(m,name,old,trial,alpha,evidence):
    p=m.anchor(alpha)
    r,u=evidence
    if name=='kl_constant':
        return constrain(m,p,trial,np.full(50,.04)),0.
    if name in ('kl_wide','kl_wide_polish','kl_wide_drag'):
        held=0.
        if name!='kl_wide':
            # Preserve the common direction and damp the unsupported residual.
            step=trial-old
            step-=dot(p,step)
            v=u-dot(p,u)
            proj=group(m,p*v*step)/np.maximum(group(m,p*v*v),1e-12)
            parallel=proj[m.j,None]*v
            trial=old+parallel+(.25+.75*r[m.j,None])*(step-parallel)
            trial,held=prox(m,p,old,trial,.00005+.0007*(1-r),.00004 if name=='kl_wide_drag' else 0.)
        return constrain(m,p,trial,.002+.05*r**4),held
    if name=='kl_fixed':
        return constrain(m,p,trial,np.full(50,.01)),0.
    # Permit a larger change when more of the pilot gradient repeats.
    budget=.001+.015*r**4
    held=0.
    if name in ('kl_polish','kl_drag'):
        step=trial-old
        step-=dot(p,step)
        v=u-dot(p,u)
        norm=group(m,p*v*v)
        direction=group(m,p*v*step)/np.maximum(norm,1e-12)
        along=direction[m.j,None]*v
        trial=old+along+(.25+.75*r[m.j,None])*(step-along)
        trial,held=prox(m,p,old,trial,.00010+.002*(1-r),.00008 if name=='kl_drag' else 0.)
    elif name!='kl_adaptive':
        raise ValueError(name)
    return constrain(m,p,trial,budget),held
