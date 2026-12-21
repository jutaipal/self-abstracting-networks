import time,sys
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.optimize import linear_sum_assignment
T,D,V,E=12,32,192,512
def dot(a,b):
    return (a*b).sum(-1,keepdims=True)
def proj(x,m):
    return ((x@m)*x).sum(-1)-np.trace(m,axis1=1,axis2=2)[:,None]
def moment(x,r):
    return x.transpose(0,2,1)@(x*(r-r.mean(1,keepdims=True))[:,:,None])/x.shape[1]
def bound(h):
    eye=np.eye(D)
    f=eye-h@h/((h*h).sum((1,2))[:,None,None]+1e-12)
    for _ in range(4): f=f@f
    return h@(eye-f)
def mix(w,h):
    return (w@h.reshape(T,-1)).reshape(h.shape)
def revise(x,y,w=None):
    m=np.zeros((T,D,D))
    for j in range(4):
        r=y-proj(x,m)
        k=moment(x,r)
        step=bound(k if w is None else mix(w,k))
        s=proj(x,step)
        m+=step*(dot(s,r)/(dot(s,s)+1e-9))[:,:,None]
    return m
def calibrate(x,r,a,b):
    # regularized conditional regression via a 2x2 Schur complement
    s,t=proj(x,a),proj(x,b)
    ss=dot(s,s)+1e-6
    st=dot(s,t)
    q=t-s*(st/ss)
    v=dot(q,r)/(dot(t,t)+1e-6-st*st/ss)
    u=(dot(s,r)-st*v)/ss
    return a*u[:,:,None]+b*v[:,:,None]
def fit(x,y,v,rv,method,order):
    zero=np.zeros((T,D,D))
    if method=='fifth':
        return calibrate(v,rv,np.linalg.matrix_power(moment(x,y),5),zero),None
    if method=='local':
        return calibrate(v,rv,revise(x,y),zero),None
    h=bound(moment(x,y)).reshape(T,-1)
    h=h/np.sqrt(dot(h,h)+1e-9)
    w=softmax(12*h@h.T-1e4*np.eye(T),axis=1)
    if method=='shuffle': w=w[order][:,order]
    if method in ('subtract','sharp','inclusive'):
        if method=='inclusive':
            q=(w*w).sum(1,keepdims=True)
            a=revise(x,y,(w+q*np.eye(T))/(1+q))
        else:
            a=mix(w,revise(x,y))
        s=proj(x,a)
        r=y-s*dot(s,y)/(dot(s,s)+1e-8)
        b=np.linalg.matrix_power(moment(x,r),5) if method=='sharp' else revise(x,r)
    elif method in ('stack','peer'):
        local=revise(x,y)
        a=mix(w,local)
        b=local if method=='stack' else zero
    else:
        a=revise(x,y,w)
        b=revise(x,y-proj(x,a)) if method!='pooled' else zero
    return calibrate(v,rv,a,b),w
def trial(seed,case,audit=None,methods=None,learner=fit):
    n=192 if case=='small' else 384
    g=np.random.default_rng(seed)
    group=g.permutation(T)//4
    if case=='unrelated':group=np.arange(T)
    axes=np.linalg.qr(g.normal(size=(T,D,15)))[0]
    u=np.stack([axes[k][:,[0,1,2,3+i]] for i,k in enumerate(group)])
    beta=np.tile([.65,-.42,.22,.30],(T,1))
    if case=='mixed':
        for family in range(T//4):
            ix=np.flatnonzero(group==family)
            beta[ix,2:]*=np.array([[0,0],[0,1],[1,0],[1,1]])
    if case=='flip':beta[::3,0]*=-1
    m=(u*beta[:,None,:])@u.transpose(0,2,1)
    N=n+V+E
    x=g.normal(size=(T,N,D))
    if case in ('aligned','perm'):x[:]=x[:1].copy()
    r,z,noise=g.normal(size=(3,T,N))
    if case in ('aligned','perm'):noise=np.sqrt(.6)*noise[:1]+np.sqrt(.4)*g.normal(size=noise.shape)
    root=120*np.tanh(r+.03*z)
    t=np.tanh(r)
    h=np.stack([np.ones_like(t),t,z*(1-t*t)],2)
    clean=root+proj(x,m)
    y=clean+noise
    if case=='perm':
        y[:,:n+V]=root[:,:n+V]+(y-root)[:,g.permutation(n+V)]
        clean=root
        beta*=0
    train=h[:,:n]
    start=time.perf_counter()
    # fixed three-column nuisance basis, orthogonalized using training rows
    resid=y.copy()
    for j in range(3):
        s=h[:,:,j]
        weights=s[:,:n]/(dot(s[:,:n],s[:,:n])+1e-12)
        resid-=s*dot(weights,resid[:,:n])
        for k in range(j+1,3):h[:,:,k]-=s*dot(weights,h[:,:n,k])
    base=time.perf_counter()-start
    order=g.permutation(T)
    for method in methods or ['local','peer','stack','pooled','shuffle','joint','subtract','sharp','inclusive','fifth']:
        start=time.perf_counter()
        b,w=learner(x[:,:n],resid[:,:n],x[:,n:-E],resid[:,n:-E],method,order)
        if audit is not None: audit(method,u,beta,b)
        ms=1000*(base+time.perf_counter()-start)
        pred=(y-resid)[:,-E:]+proj(x[:,-E:],b)
        eff=np.diagonal(u.transpose(0,2,1)@b@u,axis1=1,axis2=2)
        ok=(eff-beta)**2<.5*beta**2
        other=b-(u*(eff*(beta!=0))[:,None,:])@u.transpose(0,2,1) if case!='perm' else b
        e,p=np.linalg.eigh(b)
        matches=[]
        for i in range(T):
            top=np.argsort(-abs(e[i]))[:4]
            c=(u[i].T@p[i][:,top])**2
            ii,jj=linear_sum_assignment(-c)
            matches.append((c[ii,jj]>.5)&(np.sign(e[i,top[jj]])==np.sign(beta[i])))
        present=beta!=0
        def retained(field,j):
            return field[present[:,j],j].mean() if present[:,j].any() else np.nan
        extra={}
        if case=='mixed':
            extra=dict(absent_weak=np.mean(eff[~present[:,2],2]**2),
                       absent_private=np.mean(eff[~present[:,3],3]**2))
        yield dict(seed=seed,case=case,n=n,method=method,**extra,mse=((pred-clean[:,-E:])**2).mean(),
            weak=retained(ok,2),private=retained(ok,3),
            private_axis=retained(np.asarray(matches),3),
            axes=np.mean(matches)*4 if case!='perm' else np.nan,
            false=2*(other**2).sum()/T,ms=ms,
            mass=np.sum(w*(group[:,None]==group))/T if w is not None else np.nan)
if __name__=='__main__':
    mode=sys.argv[1]
    rows=[]
    for seed in {'pilot':range(1,4),'fresh':range(25001,25017)}[mode]:
        for case in ['shared','small','flip','unrelated','aligned','perm']:rows.extend(trial(seed,case))
        print(seed,flush=True)
        pd.DataFrame(rows).to_csv(mode+'.tsv',sep='\t',index=False,float_format='%.9g')
    pd.DataFrame(rows).groupby(['case','method']).mean().drop(columns='seed').to_csv(mode+'_means.tsv',sep='\t',float_format='%.6g')
