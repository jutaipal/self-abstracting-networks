"""nohup env OPENBLAS_NUM_THREADS=1 python history.py > history.tsv"""
import numpy as np
import csv,sys

def run(seed,perm,anchors=False):
    rng=np.random.default_rng(seed)
    beta=np.array([4,-4,3,-3,2,-2,1,-1])
    effect=np.array([1,-1,-1,1,0,0,0,0])
    def data(n,novel=False):
        g=rng.integers(8,size=n)
        v=np.full(n,7) if novel else rng.integers(7,size=n)
        d=rng.normal(size=(n,48))*.2
        def x(t,z):
            return np.c_[np.eye(8)[g],np.eye(64)[8*g+t],z]
        return x(v,d),beta[g]+effect[g]*(v==0),x(0,d),x(1,d),effect[g],x(v,-d)
    n=256
    a,b=data(n),data(n)
    c,d=data(1024),data(1024,True)
    y,h=a[1]+rng.normal(size=n),b[1]+rng.normal(size=n)
    if perm:
        y,h=rng.permutation(y),rng.permutation(h)
    X=np.vstack([a[0],b[0],c[0],d[0],c[2],c[3],c[5]])
    W=rng.normal(size=(X.shape[1],24))*.22
    u=rng.normal(size=24)*.15
    states={}
    for t in range(1,801):
        Z=np.tanh(X[:n]@W)
        e=(Z@u-y)/n
        W-=.08*X[:n].T@((e[:,None]*u)*(1-Z**2))
        u-=.08*Z.T@e
        if t%10==0 or t==36:
            states[t]=W.copy()
        if t not in (40,800): continue
        def kernel(w):
            z=np.tanh(X@w)
            return z@z[:n].T
        def assess(name,K):
            D,V=np.linalg.eigh(K[:n])
            weights=V@((V.T@y)[:,None]/(np.maximum(D,0)[:,None]+np.logspace(-3,3,13)))
            j=np.argmin(np.mean((K[n:2*n]@weights-h[:,None])**2,axis=0))
            p,q,r,s,f=np.split(K[2*n:]@weights[:,j],5)
            delta=r-s
            mask=c[4]!=0
            mse=lambda x: np.mean(x*x)
            return (seed,perm,t,name,mse(p-c[1]),mse(q-d[1]),mse((delta-c[4])[mask]),
                    mse(delta[~mask]),mse(p-f)/4,j)
        current=kernel(W)
        yield assess('current',current)
        if anchors:
            if t==800:
                for i in (10,40,200):
                    k=kernel(states[i])
                    yield assess("alone"+str(i),k)
                    yield assess("read"+str(i),(current+k)/2)
                    yield assess("det"+str(i),(current+kernel((W+states[i])/2))/2)
            continue
        # Pool independent feature coordinates by kernel sum. For detector
        # averaging, retain channel identities from this one training trajectory.
        times=np.arange(10,t+1,10)
        alpha=2.**(4*(times/t-1))
        alpha/=alpha.sum()
        avg=np.zeros_like(W)
        hist=np.zeros_like(current)
        for i,w in zip(times,alpha):
            avg+=w*states[i]
            hist+=w*kernel(states[i])
        for name,T in [('near',states[9*t//10]),('far',states[t//4]),('ema',avg)]:
            yield assess('read_'+name,(current+(hist if name=='ema' else kernel(T)))/2)
            yield assess('det_'+name,(current+kernel((W+T)/2))/2)

if __name__=='__main__':
    out=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
    out.writerow('seed perm step method iid transfer rare null nuisance grid_index'.split())
    for seed in range(62001,62013):
        for perm in (0,1):
            out.writerows(run(seed,perm,"--anchors" in sys.argv))
            sys.stdout.flush()
