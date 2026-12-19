"""Co-firing, functional contributions, and mapping interventions to weights."""
import numpy as np
from reverse import network_update, energy_gradient


def center(a):
    return a-a.mean(0)


def corr(h):
    c = center(h.astype(float))
    q = c / np.maximum(np.linalg.norm(c,axis=0),1e-12)
    return q.T @ q


def contrast(h):
    """Balanced two-factor decomposition. Axes are state, tag, neuron."""
    mean = h.mean((0,1))
    a = h.mean(1)-mean
    b = h.mean(0)-mean
    e = (h-mean-a[:,None,:]-b[None,:,:]).reshape(-1,len(mean))
    return tuple(t.T@t/len(t) for t in (a,b,e))


def difference_views(x, net, views, mode):
    """A map on hidden coordinates. views are paired training inputs only."""
    w,b,v,c = net
    z = x@w+b
    pre = mode=='paired_z'
    a = z if pre else np.maximum(z,0.)
    y = (views@w+b)
    y = y if pre else np.maximum(y,0.)
    diff = (y-a).reshape(-1,len(v))
    cov = center(a).T@center(a)/len(x)
    drift = diff.T@diff/len(diff)
    keep = cov+np.eye(len(v))*.01*np.trace(cov)/len(v)
    transform = np.linalg.solve(keep+4*drift,keep)
    if pre:
        # Changes the affine preactivation, not the post-ReLU prediction.
        mu = z.mean(0)
        w[:] = w@transform
        b[:] = mu-x.mean(0)@w
    else:
        old = a.mean(0)@v
        v[:] = transform@v
        c[0] += old-a.mean(0)@v


def rewire(x,net,mode,seed,views):
    if mode in ('gate_model','weight_cos'):
        network_update(net,mode)
        return
    w,b,v,c = net
    h = np.maximum(x@w+b,0.)
    if mode in ('paired_h','paired_z','wrong_h'):
        difference_views(x,net,views,mode)
    elif mode=='pca_out':
        # Orthogonal projection in standardised hidden coordinates.
        mu = h.mean(0)
        scale = np.maximum(h.std(0),1e-9)
        lam,u = np.linalg.eigh(corr(h))
        k = 1+np.searchsorted(np.cumsum(lam[::-1]),.90*lam.sum())
        basis = u[:,-k:]
        old = mu@v
        v[:] = (basis @ (basis.T@(scale*v)))/scale
        c[0] += old-mu@v
    elif mode=='delta_x':
        # Pull differential preactivations back to the incoming weights.
        dx = (views-x).reshape(-1,x.shape[1])
        w -= np.linalg.pinv(dx,rcond=1e-9)@(dx@w)
    elif mode=='none':
        return
    else:
        if mode=='linear':
            proposal = x.T @ (x@w)
        elif mode=='energy':
            proposal = energy_gradient(x,w,b)
        elif mode=='both':
            proposal = x.T @ (x@w) @ corr(h)
        elif mode=='double':
            proposal = x.T @ (x @ (x.T @ (x@w)))
        elif mode in ('no_self','include_self','no_self_linear','no_self_shuffled'):
            gram = x@x.T
            if mode!='include_self':
                np.fill_diagonal(gram,0.)
            features = center(h) if mode!='no_self_linear' else x@w
            if mode=='no_self_shuffled':
                features = np.random.default_rng(seed).permutation(features)
            proposal = x.T @ (gram @ features)
        elif mode=='hebb':
            proposal = x.T @ center(h)
        elif mode=='shuffled':
            proposal = x.T @ center(np.random.default_rng(seed).permutation(h))
        elif mode=='cofire':
            proposal = w@corr(h)
        elif mode=='back':
            proposal = x.T @ center(h) @ corr(h)
        else:
            raise ValueError(mode)
        norm = np.linalg.norm(proposal,axis=0)
        ok = norm>1e-10
        w[:,ok] = proposal[:,ok]*(np.linalg.norm(w[:,ok],axis=0)/norm[ok])
