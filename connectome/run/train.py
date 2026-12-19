"""Stacked recurrent controls, with magnitude pruning and fixed-mask refit."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.special import softmax
from pathlib import Path
import sys
DIMS={'worm':(76,82,148,479),'fly':(468,482,3093,7781)}
def mask(w,k):
    x=np.abs(w)
    np.fill_diagonal(x,-np.inf)
    a=np.zeros_like(x,bool)
    a.flat[np.argpartition(x.ravel(),-k)[-k:]]=True
    return a

def fit(name,seed):
    a,b,ka,kb=DIMS[name]
    rng=np.random.default_rng(seed)
    x,y=load_digits(return_X_y=True)
    tr,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=3100)
    x=(x.reshape(-1,8,8)/16).astype('f')
    def r(m,n):return (rng.normal(size=(m,n))/np.sqrt(m)).astype('f')
    u,w,p,q,v=r(8,a),r(a,a),r(a,b),r(b,b),r(b,10)
    c,d,e=[np.zeros(j,'f') for j in [a,b,10]]
    pars=[u,w,p,q,v,c,d,e]
    def fwd(ix):
        h=[np.zeros((len(ix),a),'f')]
        z=[np.zeros((len(ix),b),'f')]
        for row in x[ix].transpose(1,0,2):
            h.append(np.tanh(row@u+h[-1]@w+c))
            z.append(np.tanh(h[-1]@p+z[-1]@q+d))
        return h,z,softmax(z[-1]@v+e,axis=1)
    def acc():return (fwd(te)[2].argmax(1)==y[te]).mean()
    def optimize(epochs,masks=None):
        m,s=[[np.zeros_like(k) for k in pars] for _ in range(2)]
        t=0
        for _ in range(epochs):
            for ix in np.array_split(rng.permutation(tr),16):
                h,z,g=fwd(ix)
                g[np.arange(len(ix)),y[ix]]-=1
                g/=len(ix)
                dz=g@v.T
                dh=0
                du,dw,dp,dq=[np.zeros_like(k) for k in pars[:4]]
                dc=dd=0
                for j in range(8,0,-1):
                    l=dz*(1-z[j]**2)
                    k=(dh+l@p.T)*(1-h[j]**2)
                    du+=x[ix,j-1].T@k
                    dw+=h[j-1].T@k
                    dp+=h[j].T@l
                    dq+=z[j-1].T@l
                    dc+=k.sum(0)
                    dd+=l.sum(0)
                    dh=k@w.T
                    dz=l@q.T
                t+=1
                lr=(.001 if a>100 else .002)*np.sqrt(1-.999**t)/(1-.9**t)
                for param,mm,ss,gr in zip(pars,m,s,[du,dw,dp,dq,z[-1].T@g,dc,dd,g.sum(0)]):
                    mm[:]=.9*mm+.1*gr
                    ss[:]=.999*ss+.001*gr**2
                    param-=lr*mm/(np.sqrt(ss)+1e-8)
                if masks is not None:
                    w[:]*=masks[0]
                    q[:]*=masks[1]
    init1,init2=w.copy(),q.copy()
    optimize(15)
    dense=acc()
    w1,w2=w.copy(),q.copy()
    ma,mb=mask(w,ka),mask(q,kb)
    w[:]*=ma
    q[:]*=mb
    cut=acc()
    optimize(10,(ma,mb))
    refit=acc()
    assert np.array_equal(w!=0,ma) and np.array_equal(q!=0,mb)
    print(name,seed,dense,cut,refit,flush=True)
    np.savez('models/%s%d.npz'%(name,seed),initial1=init1,initial2=init2,early=w1,higher=w2,acc=[dense,cut,refit],bridge=p)
if __name__=='__main__':
    fit(sys.argv[1],int(sys.argv[2]))
