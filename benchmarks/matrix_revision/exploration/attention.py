"""Attention over alternative revisions, with an explicit inactive state."""
import numpy as np
from explore import activate,centre,diagprod,EPS,GPRIOR,ANGLE

NODES=np.linspace(-.5,.5,9)
ATTN=("attend","locked","tied","once","dense","unconditional")


def product_inverse(a,steps=18):
    """Fixed-depth, symmetrised, diagonally scaled Newton-Schulz for SPD matrices."""
    s=1/np.sqrt(a.diagonal())
    v=a*s[:,None]*s
    eye=np.eye(len(a))
    x=eye/np.sqrt(np.sum(v*v))
    for _ in range(steps):
        x=x@(2*eye-v@x)
        x=(x+x.T)*.5
    return x*s[:,None]*s


def direct(a):
    return np.linalg.solve(a,np.eye(len(a)))


def prep(x,u,y,w,tau,inv):
    n=len(y)
    h,d=map(centre,activate(x,u,w,tau))
    c=inv(h.T@h+n*EPS*np.eye(len(w)))
    b=c@(h.T@y)
    return h,d,c,b


def revise_anchor(x,u,y,w,tau,inv):
    h,d,c,b=prep(x,u,y,w,tau,inv)
    t=h.T@d
    drive=diagprod((d.T@(y-h@b)).T,b.T)
    gram=(d.T@d-t.T@c@t)*(b@b.T)
    inc=inv(gram+len(y)*1.e-4*np.eye(len(w)))@drive
    return w+.35*np.tanh(.8*inc/.35)


def responsibility(scores,nodes,q,p):
    # A within-feature softmax on revisions and an independent inactive logit.
    prior=-.5*(nodes/ANGLE)**2
    prior-=np.logaddexp.reduce(prior)
    r=GPRIOR/(1+GPRIOR)
    logits=prior+.5*(r*scores-p*np.log1p(GPRIOR))
    marginal=np.logaddexp.reduce(logits,axis=1)
    weights=np.exp(logits-marginal[:,None])
    return weights,r*(.5+.5*np.tanh(.5*(marginal-np.log(q))))


def search(h,c,x,u,y,tau,mode,inv):
    """Parallel partial residual updates. No inverse over the candidate bank."""
    n,q=x.shape
    p=y.shape[1]
    nodes=np.zeros(1) if mode=="locked" else NODES
    # Compute all alternatives once, grouped by input feature.
    dot=x[:,:,None]*np.cos(nodes)+u[:,:,None]*np.sin(nodes)
    f=centre(.1*np.logaddexp(0.,10*(dot.reshape(n,-1)-tau)))
    if mode!="unconditional": f-=h@(c@(h.T@f))
    target=y-h@(c@(h.T@y))
    energy=diagprod(f,f).reshape(q,-1)+n*EPS
    f3=f.reshape(n,q,-1)
    old=np.zeros((q,len(nodes),p))
    pred=np.zeros_like(y)
    for i in range(1 if mode=="once" else 4):
        residual=target-pred
        cov=residual.T@residual/(n-1-h.shape[1])
        prec=inv(cov+1e-10*np.eye(p))
        dot=(f.T@residual).reshape(q,-1,p)
        if i:
            # Reinsert the previous contribution from the same family of
            # alternative revisions, leaving other candidates in the residual.
            dot+=np.einsum("nqt,nqp->qtp",f3,(f3.transpose(1,0,2)@old).transpose(1,0,2),optimize=True)
        score=np.sum((dot@prec)*dot,axis=2)/energy
        weights,alpha=responsibility(score,nodes,q,p)
        proposal=(alpha[:,None]*weights/energy)[:,:,None]*dot
        old=proposal if i==0 else .5*(old+proposal)
        pred=f@old.reshape(-1,p)
    w=weights@nodes
    if mode=="tied":w=w*alpha
    # Compress each distribution back to one revisable detector. Condition
    # the readout on the other predictors, not on its own previous shrinkage.
    raw=centre(activate(x,u,w,tau)[0])
    a=raw-h@(c@(h.T@raw))
    cross=a.T@(target-pred)
    cross+=np.einsum("qt,qtp->qp",np.einsum("nq,nqt->qt",a,f3),old)
    b=(alpha/(diagprod(a,a)+n*EPS))[:,None]*cross
    return w,b


def attention(train,k,tau,mode):
    x,u,yy=train
    y=centre(yy)
    inv=direct if mode=="dense" else product_inverse
    a=x[:,:k],u[:,:k]
    w=np.zeros(k)
    for _ in range(6):
        w=revise_anchor(*a,y,w,tau,inv)
    h,_,c,_=prep(*a,y,w,tau,inv)
    wc,bc=search(h,c,x[:,k:],u[:,k:],y,tau,mode,inv)
    target=y-centre(activate(x[:,k:],u[:,k:],wc,tau)[0])@bc
    for _ in range(2):
        w=revise_anchor(*a,target,w,tau,inv)
    _,_,_,b=prep(*a,target,w,tau,inv)
    w,b=np.r_[w,wc],np.vstack((b,bc))
    return w,b,yy.mean(0)-activate(x,u,w,tau)[0].mean(0)@b
