"""Static readouts from neuronal firing hypergraphs on the sleep controls' starts."""
import argparse
from time import perf_counter
import numpy as np
import deep
from run import write


def kernels(g,all_g,orders=(1,2,4)):
    """Each column is a literal. Matching either sign gives a shared literal."""
    n,p = g.shape
    matches = .5*((2.*all_g-1)@(2.*g-1).T+p)
    total = np.zeros_like(matches)
    term = np.ones_like(matches)
    for degree in range(1,max(orders)+1):
        term *= (matches-degree+1)/(p-degree+1)
        total += term
        if degree in orders:
            yield degree,total.copy()/degree


def ridge_grid(k,y,valid,ratios=(.001,.01,.1,1.,10.)):
    """Each column tests one ridge strength. Valid has labels from the reserved view."""
    n = len(y)
    gram = k[:n]
    k = k-gram.mean(0)
    k -= k.mean(1,keepdims=True)
    unit = max(k[:n].trace()/n,1e-12)
    s,v = np.linalg.eigh(k[:n])
    coef = v@((v.T@(y-y.mean()))[:,None]/(np.maximum(s,0)[:,None]+unit*np.asarray(ratios)))
    out = k[n:]@coef+y.mean()
    errs = ((out[:len(valid)]-valid[:,None])**2).mean(0)
    j = np.argmin(errs)
    return out[:,j],ratios[j]


def collapse(k):
    """State hyperedges tie the three training assignments, never test states."""
    n = k.shape[1]//3
    m = k.reshape(len(k),3,n).mean(1)
    return np.vstack((m[:3*n].reshape(3,n,n).mean(0),m[3*n:]))


def score(p,effects):
    rare = effects[:,1]>0
    return dict(**deep.metrics(p,effects),
                rare=np.mean((p[rare]-effects[rare]@[2.,-3.])**2))


def one(seed,scale):
    x,y,xx,yy,vx,tx,eff = deep.challenge(seed,scale)
    _,net = next(deep.train(x,y,deep.start(seed,x.shape[1]),(128,),.004))
    n = len(xx)
    all_x = np.vstack((xx,vx,tx))
    h,p = deep.forward(all_x,net)
    all_h = np.column_stack(h)
    z = all_x@net[0][0]+net[0][1]
    rows = []
    def record(arm,out,pen=0.,time=0.):
        for calibrate in [0,1]:
            v = out[:len(y)]
            a,b = np.linalg.lstsq(np.column_stack((v,np.ones(len(v)))),y,rcond=None)[0] if calibrate else (1.,0.)
            rows.append(dict(seed=seed,scale=scale,arm=arm,calibrated=calibrate,
                             pen=pen,seconds=time,**score(a*out[len(y):]+b,eff)))
    def fit(name,k):
        start = perf_counter()
        out,pen = ridge_grid(k,yy,y)
        record(name,out,pen,perf_counter()-start)
        start = perf_counter()
        out,pen = ridge_grid(collapse(k),y,y)
        record(name+'_mean',out,pen,perf_counter()-start)
    record('base',p[n:])
    v,b = deep.ridge_residual(h[-1][:n],yy-p[:n])
    record('last_edit',p[n:]+h[-1][n:]@v+b)
    for name,m in [('last',h[-1]),('activity',all_h),('drive',z)]:
        k = m@m[:n].T
        fit(name,k)
        if name!='last':
            fit(name+'_poly2',(1+k/np.mean(np.diag(k[:n])))**2)
    g = all_h>0
    for degree,k in kernels(g[:n],g):
        fit('gate'+str(degree),k)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--first',type=int,default=10001)
    p.add_argument('--seeds',type=int,default=16)
    p.add_argument('--name',default='incidence')
    a = p.parse_args()
    rows = []
    for i in range(a.seeds):
        for k in (1,3,5,10):
            rows.extend(one(a.first+i,k))
        print(i+1,len(rows),flush=True)
    write(a.name+'.tsv',rows)
