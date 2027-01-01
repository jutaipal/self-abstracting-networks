"""Label-efficient decisions between frozen alternative graph programs."""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp


def posterior(prior, predictions, observed, sigma):
    """Per-hypothesis Gaussian evidence for independent scalar observations."""
    obs=np.asarray(observed,dtype=float).reshape(-1)
    x=np.asarray(predictions,dtype=float)
    p=np.asarray(prior,dtype=float)
    if x.shape!=(len(obs),len(p)) or sigma<=0 or p.ndim!=1 or np.any(p<0) or p.sum()<=0:
        raise ValueError("bad posterior inputs")
    if not np.isfinite(sigma) or any(not np.isfinite(v).all() for v in (obs,x,p)):
        raise ValueError("nonfinite posterior inputs")
    positive=p>0
    log=np.full_like(p,-np.inf)
    log[positive]=np.log(p[positive])-.5*np.sum(((x[:,positive]-obs[:,None])/sigma)**2,0)
    if not np.isfinite(log[positive]).all():
        raise FloatingPointError("undefined Gaussian evidence")
    return np.exp(log-logsumexp(log))


def expected_gain(query,reference,p,sigma,order=25):
    """Expected reduction in prediction MSE from one label, by quadrature.

    Rows of query are possible measurements. Columns are graph hypotheses.
    reference contains predictions on an unlabelled development pool only.
    All posterior shifts are scored against the same reference Gram matrix.
    """
    x=np.asarray(query,dtype=float)
    r=np.asarray(reference,dtype=float)
    p=np.asarray(p,dtype=float)
    if x.ndim!=2 or r.ndim!=2 or x.shape[1]!=r.shape[1] or p.shape!=(x.shape[1],):
        raise ValueError("incompatible hypotheses")
    if sigma<=0 or not np.isfinite(sigma) or np.any(p<0) or not np.isclose(p.sum(),1.) or not len(r):
        raise ValueError("bad scale, reference or prior")
    if not np.isfinite(x).all() or not np.isfinite(r).all():
        raise ValueError("nonfinite prediction")
    nodes,weights=np.polynomial.hermite.hermgauss(order)
    noise,weights=np.sqrt(2)*nodes,weights/np.sqrt(np.pi)
    # Centre to avoid loss of precision if all outputs share a large baseline.
    r=r-r[:,[0]]
    gram=r.T@r/len(r)
    q=(x-x[:,[0]])/sigma
    # Candidate x true hypothesis x noise integration point x inferred hypothesis
    dif=q[:,:,None,None]+noise[None,None,:,None]-q[:,None,None,:]
    log=-.5*dif**2
    log[...,p==0]=-np.inf
    log[...,p>0]+=np.log(p[p>0])
    log-=log.max(axis=3,keepdims=True)
    prob=np.exp(log)
    prob/=prob.sum(3,keepdims=True)
    shift=(prob-p).reshape(-1,len(p))
    d=np.sum((shift@gram)*shift,1).reshape(len(x),len(p),order)
    return (d@weights)@p


@dataclass
class Adviser:
    query: np.ndarray
    reference: np.ndarray
    sigma: float

    def choose(self,policy,p,available):
        """No outcomes or test features are accepted here."""
        if not np.any(available):
            raise ValueError("no remaining label")
        if policy=="random":
            # Rows were sampled and randomly relabelled before indexing.
            return int(np.flatnonzero(available)[0])
        x=self.query
        if policy=="disagreement":
            val=((x-(x@p)[:,None])**2)@p
        elif policy=="sign_only":
            val=np.abs(x[:,0]-x[:,1])
        elif policy=="gain":
            val=expected_gain(x,self.reference,p,self.sigma)
        else:
            raise ValueError(policy)
        return int(np.argmax(np.where(available,val,-np.inf)))

    def measure(self,policy,p,label,budget):
        """Acquire one previously unused scalar at a time through a callback."""
        if not 1<=budget<=len(self.query):
            raise ValueError("invalid query budget")
        available=np.ones(len(self.query),bool)
        p=np.asarray(p,dtype=float)
        for _ in range(budget):
            i=self.choose(policy,p,available)
            available[i]=False
            y=float(label(i))
            p=posterior(p,self.query[[i]],[y],self.sigma)
            yield i,p.copy()
