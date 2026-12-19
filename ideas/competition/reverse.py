"""Closed-form co-firing and two different routes back to the network."""
import numpy as np
from scipy.special import ndtr


def gate_corr(w,b,order=24):
    """Bernoulli firing correlations under a standard normal input probe."""
    size = np.linalg.norm(w,axis=0)
    unit = w/np.maximum(size,1e-15)
    p = ndtr(b/np.maximum(size,1e-15))
    sd = np.sqrt(p*(1-p))
    i,j = np.triu_indices(len(p),1)
    theta = np.arcsin(np.clip((unit.T@unit)[i,j],-1.,1.))
    a = b/np.maximum(size,1e-15)
    # Integrate the bivariate density after substituting rho=sin(theta).
    nodes,weights = np.polynomial.legendre.leggauss(order)
    t = theta[:,None]*(nodes+1)/2
    x,y = a[i,None],a[j,None]
    density = np.exp(-.5*((x-y*np.sin(t))**2/np.cos(t)**2+y*y))
    cov = theta*(density@weights)/(4*np.pi)
    out = np.diag((sd>1e-10).astype(float))
    out[i,j] = out[j,i] = np.divide(cov,sd[i]*sd[j],out=np.zeros_like(cov),
                                      where=(sd[i]>1e-10)&(sd[j]>1e-10))
    out[size==0,:] = 0
    out[:,size==0] = 0
    return out


def network_update(net,mode):
    """This edit receives only the trained weights and biases."""
    w,b,_,_ = net
    size = np.linalg.norm(w,axis=0)
    u = w/np.maximum(size,1e-15)
    if mode=='weight_cos':
        k = u.T@u
    elif mode=='gate_model':
        k = gate_corr(w,b)
    else:
        raise ValueError(mode)
    proposal = u@k
    norm = np.linalg.norm(proposal,axis=0)
    ok = norm>1e-10
    w[:,ok] = proposal[:,ok]*(size[ok]/norm[ok])


def energy_gradient(x,w,b):
    """Gradient of one quarter the sum of squared hidden covariances."""
    z = x@w+b
    h = np.maximum(z,0)
    hc = h-h.mean(0)
    c = hc.T@hc/len(x)
    return x.T@((z>0)*(hc@c))/len(x)


def paired_readout(original,views,v,intercept,ridge=1e-4):
    """Return the ridge transfer and intercept correction. No labels."""
    a = views.reshape(-1,len(v))
    ac = a-a.mean(0)
    source = original-original.mean(0)
    cov = ac.T@ac/len(a)
    # The original hidden response is repeated for each view.
    cross = ac.reshape(views.shape).mean(0).T@source/len(source)
    scale = np.trace(cov)/len(cov)
    reg = cov+ridge*scale*np.eye(len(cov))
    transfer = np.linalg.pinv(reg,hermitian=True)@cross
    new_v = transfer@v
    new_c = intercept+original.mean(0)@v-a.mean(0)@new_v
    return new_v,new_c,transfer
