"""Attention plus joint competition over the compressed features."""
import numpy as np
from explore import activate,centre,diagprod,EPS,GPRIOR,ANGLE
from attention import prep,revise_anchor,product_inverse,direct,NODES

TANGENT=("screen","tangent","score_only","still","damped","five","exact")
JOINT=TANGENT+("joint","point","attenuated","joint_dense","conditional","feedback")


def attend_bank(h,y,bank,nodes,inv=product_inverse,mode="joint"):
    """Return angular weights and support from centred training inputs only."""
    n,q,t=bank.shape
    p=y.shape[1]
    f=bank.reshape(n,-1)
    c=inv(h.T@h+n*EPS*np.eye(h.shape[1]))
    z=y-h@(c@(h.T@y))
    u=f-h@(c@(h.T@f))
    energy=diagprod(f,f).reshape(q,t)+n*EPS
    d=diagprod(u,u).reshape(q,t)+n*EPS
    prior=(d if mode=="conditional" else energy)/GPRIOR
    log_mass=-.5*(nodes/ANGLE)**2
    log_mass-=np.logaddexp.reduce(log_mass)
    a=(u.T@z).reshape(q,t,p)
    noise=inv(z.T@z/(n-1-h.shape[1])+1e-10*np.eye(p))
    def attend(d,a):
        gain=np.sum((a@noise)*a,axis=2)/(d+prior)
        logits=log_mass+.5*(gain-p*np.log1p(d/prior))
        marginal=np.logaddexp.reduce(logits,axis=1)
        weights=np.exp(logits-marginal[:,None])
        prob=.5+.5*np.tanh(.5*(marginal-np.log(q)))
        return weights,prob
    weights,prob=attend(d,a)
    if mode=="feedback":
        # One round of conditional rescoring against the predictive mixture
        # of every rival. Use rank-one deletion for own current response.
        m=np.einsum("nqt,qt->nq",u.reshape(n,q,t),weights)
        penalty=(np.sum(weights*prior,axis=1)+(1-prob)*diagprod(m,m))/(prob+1e-8)
        v=inv(m.T@m+np.diag(penalty))
        b=v@(m.T@z)
        cross=m.T@u
        proj=v@cross
        j=np.arange(q)
        own=proj.reshape(q,q,t)[j,j]
        dd=d-diagprod(cross,proj).reshape(q,t)+own**2/v.diagonal()[:,None]
        aa=(u.T@(z-m@b)).reshape(q,t,p)+own[:,:,None]*(b/v.diagonal()[:,None])[:,None,:]
        weights,prob=attend(dd,aa)
    return weights,prob


def joint_head(h,y,f,prob,inv=product_inverse,mode="joint"):
    n=len(y)
    c=inv(h.T@h+n*EPS*np.eye(h.shape[1]))
    z=y-h@(c@(h.T@y))
    u=f-h@(c@(h.T@f))
    g=u.T@u
    d=g.diagonal()+n*EPS
    prior=(d if mode=="conditional" else diagprod(f,f)+n*EPS)/GPRIOR
    penalty=(prior+(1-prob)*d)/(prob+1e-8)
    return inv(g+np.diag(penalty))@(u.T@z)


def joint(train,k,tau,mode):
    x,u,yy=train
    n,m=x.shape
    y=centre(yy)
    inv=direct if mode in ("joint_dense","exact") else product_inverse
    a=x[:,:k],u[:,:k]
    w=np.zeros(k)
    for _ in range(6):
        w=revise_anchor(*a,y,w,tau,inv)
    h,d=map(centre,activate(*a,w,tau))
    nuisance=np.column_stack((h,d)) if mode in TANGENT else h
    nodes=np.zeros(1) if mode in ("point","still") else NODES
    if mode=="five":nodes=NODES[::2]
    angles=nodes
    if mode=="screen":
        current=centre(activate(x[:,k:],u[:,k:],np.zeros(m-k),tau)[0])
        _,permission=attend_bank(nuisance,y,current[:,:,None],np.zeros(1),inv)
        angles=permission[:,None]*nodes
    val=x[:,k:,None]*np.cos(angles)+u[:,k:,None]*np.sin(angles)
    bank=centre(.1*np.logaddexp(0.,10*(val-tau)))
    weights,prob=attend_bank(nuisance,y,bank,nodes,inv,mode)
    wc=np.sum(weights*angles,axis=1)
    if mode in ("attenuated","damped"):wc=prob*wc
    f=centre(activate(x[:,k:],u[:,k:],wc,tau)[0])
    bc=joint_head(h if mode=="score_only" else nuisance,y,f,prob,inv,mode)
    target=y-f@bc
    for _ in range(2):
        w=revise_anchor(*a,target,w,tau,inv)
    _,_,_,b=prep(*a,target,w,tau,inv)
    w,b=np.r_[w,wc],np.vstack((b,bc))
    return w,b,yy.mean(0)-activate(x,u,w,tau)[0].mean(0)@b
