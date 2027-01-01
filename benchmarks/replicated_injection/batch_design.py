"""CPU selection using only initial labels and the unlabelled feature pool."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dger
from scipy.special import expit
from pwm_predict import bank


def prepare(initial,pool,penalty=.1):
    """Construct the prior precision and pool design without any label access."""
    x=expit((np.concatenate([initial,pool]).astype(float)-16)*np.log(2))
    x=(x-x.mean(0))/np.maximum(.01,x.std(0))
    a,b=np.split(x,[len(initial)])
    precision=a.T@a+penalty*len(initial)*np.eye(x.shape[1])
    return precision,b


def greedy(precision,x,budget,*,criterion):
    """Sequential design via exact rank-one covariance updates.

    Under a unit-noise linear model, C is the fitted covariance. U = XC,
    Z = U S, S = X'X/N. Update U, Z and both score vectors without a dense
    pool-by-pool covariance. Each expensive step is BLAS level 2.
    """
    if criterion not in ("variance","gain") or not 1<=budget<=len(x):
        raise ValueError("invalid design request")
    if not np.isfinite(x).all() or not np.isfinite(precision).all():
        raise ValueError("nonfinite model")
    u=np.asfortranarray(cho_solve(cho_factor(precision),x.T).T)
    z=np.asfortranarray(u@(x.T@x/len(x)))
    v=np.einsum("ij,ij->i",u,x)
    num=np.einsum("ij,ij->i",u,z)
    available=np.ones(len(x),bool)
    order=[]
    trace=[]
    for _ in range(budget):
        if min(v.min(),num.min()) < -1.e-7 or not np.isfinite(v+num).all():
            raise ArithmeticError("posterior covariance drift")
        gain=num/(1.+v)
        idx=int(np.argmax(np.where(available,v if criterion=="variance" else gain,-np.inf)))
        available[idx]=False
        order.append(idx)
        trace.append([v[idx],gain[idx],v.mean()])
        cross=u@x[idx]
        h=cross/(1.+v[idx])
        num+=h*h*num[idx]-2*h*(z@u[idx])
        v-=h*cross
        u=dger(-1.,h,u[idx].copy(),a=u,overwrite_a=1)
        z=dger(-1.,h,z[idx].copy(),a=z,overwrite_a=1)
    return np.array(order),np.array(trace)


def disagree(initial,pool,y,filters,budget):
    """Disagreement between six prior readouts fitted on current labels."""
    z=np.concatenate([initial,pool])
    mu=np.broadcast_to(y.mean(0),(len(z),y.shape[1]))
    fits,_=bank(z,filters,y,mu)
    keys=("ridge0.1","ridge1","sharp","top8","top32","tail")
    pred=np.stack([fits[k][len(y):] for k in keys])
    variance=np.var(pred,axis=0).mean(1)
    return np.argsort(-variance,kind="stable")[:budget]
