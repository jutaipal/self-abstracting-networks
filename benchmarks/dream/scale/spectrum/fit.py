import csv
import numpy as np
from spectrum import Pooled,estimate,solve
from adapt import Adapted
N=300000
def fit(x,y,k,name,tilt=False,parity=True,flat=False,adapt=False):
    p=np.bincount(x[:N].ravel(),minlength=4)/(N*x.shape[1])
    op=Adapted(x[:N],k,tilt,p) if adapt else Pooled(x[:N],k,tilt)
    ev=Adapted(x[N:],k,tilt,p) if adapt else Pooled(x[N:],k,tilt)
    tau,groups=estimate(op,y[:N],parity)
    if flat:tau=[np.full(op.d,y[:N].var()/op.d)]
    best=None
    for noise in ((1.,4.,16.,64.,256.) if name=='resflat' else (1.,4.,16.)):
        b,m=solve(op,y[:N],tau,noise)
        p=ev.forward(b)+m
        mse=np.mean((p[:20000]-y[N:N+20000])**2)
        print(name,noise,mse,flush=True)
        if best is None or mse<best[0]:
            best=(mse,noise,b,m,p)
    mse,noise,b,m,p=best
    pred=np.r_[op.forward(b)+m,p]
    np.save(name+'.npy',pred)
    with open(name+'.tsv','w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow('tilt parity span degree rank cross_energy'.split())
        w.writerows(groups)
    np.savez(name+'_fit.npz',b=b,intercept=m,noise=noise)
    return pred

if __name__=='__main__':
    x=np.load('x.npy')
    y=np.load('y.npy').astype(float)
    full=fit(x,y,8,'full')
    fit(x,y,8,'no_parity',parity=False)
    fit(x,y,8,'flat',parity=False,flat=True)
    fit(x,y-full,6,'tilt',tilt=True)
    fit(x,y-np.load('pos.npy'),8,'residual')
