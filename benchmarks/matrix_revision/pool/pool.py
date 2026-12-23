"""OPENBLAS_NUM_THREADS=1 python pool.py revised | confirm"""
import sys,time
import numpy as np
import pandas as pd
from scipy.special import expit, softmax

T,P=16,512

def mv(x,b):
    return (x@b[...,None])[...,0]


def residual(h,y):
    c=np.zeros((T,3))
    basis=[]
    for j in range(3):
        v=np.eye(3)[j][None].repeat(T,0)
        for w in basis:
            v-=w*(mv(h,w)*mv(h,v)).sum(1,keepdims=True)
        v/=np.sqrt((mv(h,v)**2).sum(1,keepdims=True)+1e-12)
        basis.append(v)
        c+=v*(mv(h,v)*y).sum(1,keepdims=True)
    return c

def signature(x,y):
    s=mv(x.transpose(0,2,1),y)/np.sqrt((y*y).sum(1,keepdims=True)+1e-12)
    a=s*expit(.5*s*s-5)
    a/=np.sqrt((a*a).sum(1,keepdims=True)+1e-6)
    return softmax(10*(a@a.T)-1e4*np.eye(T),axis=1)

def shrink(b,var,cut=6):
    return b*expit(.5*b*b/(var+1e-10)-cut)

def estimate(x,y,w,private=True,steps=4,agreement=False,cut=6,covariance=False):
    n=x.shape[1]
    b=np.zeros((T,P))
    for _ in range(steps):
        r=y-mv(x,b)
        d=b+mv(x.transpose(0,2,1),r)/n
        var=(r*r).mean(1,keepdims=True)/n
        shared=0 if w is None else shrink(w@d,(w*w)@var)
        if agreement:
            # Add one local observation to the effective peer count
            q=(w*w).sum(1,keepdims=True)
            a=(w+q*np.eye(T))/(1+q)
            mu=a@d
            scatter=a@(d*d)-mu*mu
            variance=(a*a)@var
            if covariance:
                variance=((a@r)**2).sum(1,keepdims=True)/(n*n)
            shared=shrink(mu,variance,cut+.5*scatter/(variance+1e-10))
        b=shared+shrink(d-shared,var,cut) if private else shared
    return b

def trial(seed,n,case,keep=None,budget=False):
    g=np.random.default_rng(seed)
    group=g.permutation(T)//4
    idx=g.permutation(P)
    beta=np.zeros((T,P))
    for i in range(T):
        k=i if case.endswith('unrelated') else group[i]
        beta[i,idx[7*k:7*k+7]]=[.55,-.5,.45,-.4,.18,-.18,.18]
        beta[i,idx[120+i]]=.42
    if case=='reverse':
        for i in range(T):
            if i%4==0: beta[i,idx[7*group[i]]]*=-1
    m=n+384
    aligned=case.startswith('aligned')
    x=np.broadcast_to(g.standard_normal((1,m,P)),(T,m,P)) if aligned else g.standard_normal((T,m,P))
    r,z=g.normal(size=(2,T,m))
    t=np.tanh(r)
    h=np.stack([np.ones_like(t),t,z*(1-t*t)],2)
    root=120*np.tanh(r+(.08 if case=='misspec' else .02)*z)
    clean=root+mv(x,beta)
    noise=g.normal(size=r.shape)
    if aligned and case!='aligned':
        noise=np.sqrt(.4)*noise+np.sqrt(.6)*g.normal(size=(1,m))
    y=clean+noise
    if case=='aligned_perm':
        y[:,:n]=root[:,:n]+(y-root)[:,g.permutation(n)]
        beta*=0
        clean=root
    if case=='perm':
        y[:,:n]=root[:,:n]+g.permuted((y-root)[:,:n],axis=1)
        beta*=0
        clean=root
    a,e=slice(n),slice(n,None)
    start=time.perf_counter()
    c=residual(h[:,a],y[:,a])
    u=y[:,a]-mv(h[:,a],c)
    base=time.perf_counter()-start
    xt=x[:,a]
    oracle=(group[:,None]==group).astype(float)-np.eye(T)
    oracle/=3
    order=g.permutation(T)
    for method in ['root','dense','local','uniform','shuffled','shared_only','learned','one_step','split','split_local','oracle','agree','agree_strict','local_strict','agree_shuffled','agree_split','agree_only']+(['cov','cov_strict'] if aligned else [])+(['local_half','agree_half'] if budget else []):
        if keep and method not in keep: continue
        start=time.perf_counter()
        w=None
        if method=='root': b=np.zeros_like(beta)
        elif method=='dense':
            # approximate minimum-norm solution via dual Richardson iteration
            gram=xt@xt.transpose(0,2,1)/P
            v=np.zeros_like(u)
            for _ in range(32): v+=.4*(u-mv(gram,v))
            b=mv(xt.transpose(0,2,1),v)/P
        elif method.startswith('split') or method=='agree_split':
            j=n//2
            def part(s):
                return y[:,s]-mv(h[:,s],residual(h[:,s],y[:,s]))
            if method!='split_local': w=signature(xt[:,:j],part(slice(j)))
            b=estimate(xt[:,j:],part(slice(j,n)),w,agreement=method=='agree_split')
        else:
            if method=='oracle': w=oracle
            elif method=='uniform': w=(1-np.eye(T))/(T-1)
            elif not method.startswith('local'):
                w=signature(xt,u)
                if method.endswith('shuffled'): w=w[order][:,order]
            b=estimate(xt,u,w,not method.endswith('only'),1 if method=='one_step' else 4,
                       method.startswith(('agree','cov')),8 if method.endswith('strict') else 6+np.log(2)*method.endswith('half'),
                       method.startswith('cov') or (aligned and method=='agree_half'))
        ms=1000*(time.perf_counter()-start+base)
        err=(b-beta)**2
        def rec(mask):
            return (err[mask]<.5*beta[mask]**2).mean() if mask.any() else np.nan
        pred=mv(h[:,e],c)+mv(x[:,e],b)
        yield dict(seed=seed,n=n,case=case,method=method,mse=((pred-clean[:,e])**2).mean(),
                   weak=rec(abs(beta)==.18),private=rec(abs(beta)==.42),strong=rec((abs(beta)>=.4)&(abs(beta)!=.42)),
                   false=(b[beta==0]**2).sum()/T,coef=err.sum()/T,ms=ms,
                   mass=(w*oracle*3).sum()/T if w is not None else np.nan)

if __name__=='__main__':
    mode=sys.argv[1]
    seeds={'revised':range(1,5),'confirm':range(21001,21033)}[mode]
    rows=[]
    for seed in seeds:
        for n,case in [(96,'shared'),(192,'shared'),(384,'shared'),(192,'unrelated'),(192,'perm'),(192,'misspec'),(192,'reverse')]:
            rows.extend(trial(seed,n,case))
        print(seed,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(mode+'.tsv',sep='\t',index=False,float_format='%.9g')
    df.groupby(['case','n','method']).mean(numeric_only=True).drop(columns='seed').to_csv(mode+'_means.tsv',sep='\t',float_format='%.6g')
