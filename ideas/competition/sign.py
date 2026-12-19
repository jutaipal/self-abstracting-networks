"""Can unconstrained optimisation reverse a contrast through four co-active layers?"""
import numpy as np
from obstruction import problem,layers
from run import write


def replace(x,y,model):
    """Orient the weak channels from measured activity and the observed target."""
    h = layers(x,model)
    # Leading and trailing singular vectors are distinct in this two-channel task.
    route = [np.linalg.svd(z,full_matrices=False)[2][-1] for z in h[:-1]+[y]]
    weak = x@route[0]
    beta = weak@(y@route[-1])/(weak@weak)
    amp = abs(beta)**(1/len(model))
    edited = []
    for i,w in enumerate(model):
        a,b = route[i:i+2]
        coeff = amp*(np.sign(beta) if i==len(model)-1 else 1.)
        edited.append(w+(coeff-a@w@b)*np.outer(a,b))
    return edited


def initial(p,q,kind,seed):
    rng = np.random.default_rng(seed)
    count = 4
    if kind=='balanced':
        return np.array([p+.5*q]*count)
    theta = rng.uniform(.3,.7,count)
    if kind=='reversed':
        theta[-1] *= -1
    w = p+theta[:,None,None]*q
    if kind in ('perturbed','reversed'):
        w += .02*rng.normal(size=w.shape)
    return w


def run():
    x,y,p,q = problem()
    # The 64 cases contain only five distinct rows. Use their exact frequencies.
    xy,counts = np.unique(np.column_stack((x,y)),axis=0,return_counts=True)
    x,y,prob = xy[:,:2],xy[:,2:],counts/64
    labels = [(k,s) for k in ('balanced','unequal','perturbed','reversed')
              for s in range(9601,9633)]
    init = np.stack([initial(p,q,k,s) for k,s in labels],axis=1)
    v = np.array([1.,-1.])/np.sqrt(2)
    d = x@v
    rows = []

    def report(name,step,out):
        slope = (out@v)@(prob*d)/((prob*d)@d)
        loss = ((out-y)**2).sum(2)@prob
        for j,(kind,seed) in enumerate(labels):
            if kind=='balanced' and seed!=9601:
                continue
            rows.append(dict(start=kind,seed=seed,method=name,step=step,
                             slope=slope[j],risk=loss[j]))

    def path(w):
        features = [np.broadcast_to(x,(len(labels),)+x.shape)]
        for a in w:
            features.append(np.maximum(features[-1]@a,0.))
        return features

    xx,yy,_,_ = problem()
    jump = np.stack([replace(xx,yy,list(w)) for w in init.transpose(1,0,2,3)],axis=1)
    report('bridge',1,path(jump)[-1])
    flip = init.copy()
    flip[-1] = flip[-1]@(p-q)
    report('flip',1,path(flip)[-1])
    for method in ('gd','adam','bridge_adam','flip_adam'):
        w = {'bridge_adam':jump,'flip_adam':flip}.get(method,init).copy()
        m,s = np.zeros_like(w),np.zeros_like(w)
        limit = 128 if method.endswith("_adam") else 4096
        for step in range(limit+1):
            h = path(w)
            if step in (0,16,128,1024,4096):
                report(method,step,h[-1])
            if step==limit:
                break
            err = (h[-1]-y)*prob[:,None]
            grad = np.empty_like(w)
            for j in reversed(range(len(w))):
                delta = err*(h[j+1]>0)
                grad[j] = h[j].transpose(0,2,1)@delta
                err = delta@w[j].transpose(0,2,1)
            if method=='gd':
                w -= .1*grad
            else:
                m = .9*m+.1*grad
                s = .999*s+.001*grad*grad
                w -= .01*(m/(1-.9**(step+1)))/(np.sqrt(s/(1-.999**(step+1)))+1e-8)
    write('sign.tsv',rows)


if __name__=='__main__':
    run()
