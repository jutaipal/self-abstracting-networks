"""Independent verifier for the one-register tanh graph family.

All acceptance inequalities use rational arithmetic on the supplied finite
parameters. A float denotes its exact stored binary value. The caller must
use the *same* graph, coefficients, drive and reaction as the forward solver.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import math
import numpy as np


def exact(x):
    if isinstance(x,(int,np.integer,F)):
        return F(int(x)) if isinstance(x,np.integer) else F(x)
    if not isinstance(x,(float,np.float16,np.float32,np.float64)) or not math.isfinite(x):
        raise ValueError("expected a finite integer, binary float or fraction")
    return F.from_float(float(x))


def ceil_ratio(a,b):
    return -((-a)//b)


def tanh_bounds(z):
    """Outward dyadic interval for tanh of an exact rational, no libm."""
    z=exact(z)
    if z<0:
        l,u=tanh_bounds(-z)
        return -u,-l
    if not z:
        return F(0),F(0)
    if 2*z>=64:
        # exp(2z) >= exp(64) > 2^64.
        return 1-F(2,2**64),F(1)
    x=z/32
    # exp(x), 0 < x < 1. All numerator divisions round outwards.
    den=1<<90
    xl=x.numerator*den//x.denominator
    xu=ceil_ratio(x.numerator*den,x.denominator)
    tl=tu=lo=hi=den
    for i in range(1,29):
        tl=tl*xl//(i*den)
        tu=ceil_ratio(tu*xu,i*den)
        lo+=tl
        hi+=tu
    # After t28 the remaining series is <= t28*sum_{k>=1}(1/29)^k.
    hi+=ceil_ratio(tu,28)
    for _ in range(6):
        lo=lo*lo//den
        hi=ceil_ratio(hi*hi,den)
    return F(lo-den,lo+den),F(hi-den,hi+den)


@dataclass(frozen=True)
class Proof:
    scope: str
    q: F
    residual: F
    radius: F | None
    state_error: F | None

    @property
    def accepted(self):
        return self.scope!="unresolved"


def reaction_data(u,lo,hi,reaction):
    """Value at the candidate and derivative enclosure over the scalar interval."""
    if reaction=="tanh_diff":
        return F(0),F(0),F(0)
    if reaction=="fisher_kpp":
        return u*(1-u),1-2*hi,1-2*lo
    if reaction=="cubic_ac":
        small=0 if lo<=0<=hi else min(lo**2,hi**2)
        return u-u**3,1-3*max(lo**2,hi**2),1-3*small
    raise ValueError("unsupported reaction")


def check(A,drive,state,*,alpha,beta,gamma,reaction,weights=None,
          radius=None,limit=F(985,1000)):
    """Check global contraction, or a local invariant weighted ball.

    The returned error is an absolute sup-norm bound on the distance of
    the candidate to a fixed point of the real map with these parameters.
    """
    v=len(state)
    if not v or len(A)!=v or len(drive)!=v or any(len(row)!=v for row in A):
        raise ValueError("expected one square transfer matrix and matching vectors")
    a,b,c=map(exact,[alpha,beta,gamma])
    w=[F(1)]*v if weights is None else list(map(exact,weights))
    r=exact(radius) if radius is not None else None
    threshold=exact(limit)
    if len(w)!=v or min(w)<=0 or (r is not None and r<=0) or not 0<threshold<=1:
        raise ValueError("invalid scaling, radius or contraction threshold")
    u=list(map(exact,state))
    if any(abs(t)>1 for t in u):
        raise ValueError("candidate outside the tanh state box")
    lo=[F(-1)]*v if r is None else [max(F(-1),t-r*s) for t,s in zip(u,w)]
    hi=[F(1)]*v if r is None else [min(F(1),t+r*s) for t,s in zip(u,w)]
    span=[max(t-l,h-t) for t,l,h in zip(u,lo,hi)]
    q=err=F(0)
    for i in range(v):
        val,dl,dh=reaction_data(u[i],lo[i],hi[i],reaction)
        row=[a*exact(t) for t in A[i]]
        centre=sum(t*x for t,x in zip(row,u))+b*val+c*exact(drive[i])
        tl,th=tanh_bounds(centre)
        err=max(err,max(abs(tl-u[i]),abs(th-u[i]))/w[i])
        bounds=list(map(abs,row))
        bounds[i]=max(abs(row[i]+b*dl),abs(row[i]+b*dh))
        width=sum(k*h for k,h in zip(bounds,span))
        d=max(F(0),abs(centre)-width)
        # cosh^2(t) = (1 + cosh(2t))/2 >= 1+t^2+t^4/3.
        slope=1/(1+d*d+d**4/3)
        q=max(q,slope*sum(k*s for k,s in zip(bounds,w))/w[i])
    if q>=threshold or (r is not None and err>(1-q)*r):
        return Proof("unresolved",q,err,r,None)
    return Proof("global" if r is None else "local",q,err,r,err*max(w)/(1-q))


def verify(A,drive,state,**kwargs):
    """Try the entire box, then two local balls. Failure proves no instability."""
    proof=check(A,drive,state,**kwargs)
    if proof.accepted:
        return proof
    for radius in (F(1,32), F(1,100000)):
        proof=check(A,drive,state,radius=radius,**kwargs)
        if proof.accepted:
            break
    return proof
