import numpy as np
import csv,sys

def trajectory(seed,perm):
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
        if t in (10,40,200,800):
            states[t]=W.copy()
    def probes():
        g=np.repeat(np.arange(8),256)
        z=rng.normal(size=(len(g),48))*.2
        return np.vstack([np.c_[np.eye(8)[g],np.eye(64)[8*g+i],z] for i in (0,1)])
    return states,a[0],b[0],y,h,probes(),probes(),data(8192),data(4096,True),effect

def fit(A,V,y,h,mode):
    G=A.T@A
    c=A.T@y
    k=A.shape[1]//24
    L=np.zeros((k,24 if mode=='feature' else 1))
    def evaluate(logits,lam):
        p=np.exp(logits-logits.max(0))
        p/=p.sum(0)
        penalty=lam/np.broadcast_to(p,(k,24)).ravel()
        M=G+np.diag(penalty)
        w=np.linalg.solve(M,c)
        e=V@w-h
        r=np.linalg.solve(M,V.T@e*2/len(e))
        q=(penalty*w*r).reshape(k,24)
        if p.shape[1]==1:
            q=q.sum(1,keepdims=True)
        return e@e/len(e),w,q-p*q.sum(0),p
    grid=np.logspace(-3,3,13)
    lam=min(grid,key=lambda l:evaluate(L,l)[0])
    loss,w,grad,p=evaluate(L,lam)
    if mode in ('feature','global'):
        if __debug__:
            v=np.cos(np.arange(L.size)).reshape(L.shape)
            fd=(evaluate(L+1e-5*v,lam)[0]-evaluate(L-1e-5*v,lam)[0])/2e-5
            assert np.isclose(fd,(v*grad).sum(),atol=1e-6)
        for _ in range(20):
            L-=.12*grad/np.sqrt(np.mean(grad**2)+1e-12)
            loss,w,grad,p=evaluate(L,lam)
    return loss,w,lam,p.mean(1)

def metrics(delta,effect):
    signed=delta[:4]*effect[:4,None]
    scores={}
    for cut in (.25,.5,.75):
        scores['sens'+str(cut)]=(signed>=cut).mean()
        scores['spec'+str(cut)]=(abs(delta[4:])<cut).mean()
    scores['wrong']=(signed<=-.5).mean()
    scores['rare_mse']=np.mean((signed-1)**2)
    scores['null_mse']=np.mean(delta[4:]**2)
    return scores,(signed>=.5).mean(1)>=.75

def run(seed,perm):
    states,a,b,y,h,pre,post,test,novel,effect=trajectory(seed,perm)
    def encode(x):
        return np.tanh(x@np.hstack(list(states.values())))
    A,V=encode(a),encode(b)
    models={}
    for j,t in enumerate(states):
        s=slice(j*24,(j+1)*24)
        loss,w,lam,_=fit(A[:,s],V[:,s],y,h,'fixed')
        full=np.zeros(96)
        full[s]=w
        models[str(t)]=(loss,full,lam,np.eye(4)[j])
    models['selected']=min(models.values(),key=lambda m:m[0])
    for mode in ('uniform','global','feature'):
        models[mode]=fit(A,V,y,h,mode)
    def contrast(z,w):
        u,v=np.split(z@w,2)
        return (u-v).reshape(8,-1)
    prior=metrics(contrast(encode(pre),models['200'][1]),effect)[1]
    P,T,U=map(encode,[post,test[0],novel[0]])
    for name,(loss,w,lam,p) in models.items():
        scores,now=metrics(contrast(P,w),effect)
        err=abs(T@w-test[1])
        yield dict(seed=seed,perm=perm,method=name,val=loss,lam=lam,
                   **dict(zip(['p'+str(t) for t in states],p)),
                   iid=np.mean(err**2),transfer=np.mean((U@w-novel[1])**2),
                   **scores,prior=prior.sum(),kept=(now&prior).sum(),
                   gained=(now&~prior).sum(),final=now.sum(),
                   wild=(err>3).sum(),n=len(err),p99=np.quantile(err,.99),
                   worst1=np.sort(err)[-int(np.ceil(.01*len(err))):].mean())

if __name__=='__main__':
    e=np.array([1,-1,-1,1,0,0,0,0])
    for delta,expected in [(e,(1,1)),(-e,(0,1)),(e*0,(0,1)),(e+(e==0),(1,0))]:
        s,_=metrics(delta[:,None],e)
        assert (s['sens0.5'],s['spec0.5'])==expected
    out=None
    for start in (62001,63001):
        for seed in range(start,start+12):
            for perm in (0,1):
                for row in run(seed,perm):
                    if out is None:
                        out=csv.DictWriter(sys.stdout,fieldnames=row,delimiter='\t',lineterminator='\n')
                        out.writeheader()
                    out.writerow(row)
                sys.stdout.flush()
