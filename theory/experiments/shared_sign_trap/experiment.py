"""Shared rank-one population sign traps; identical objectives and observations."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from pathlib import Path
D=16; GAMMA=.5; SEEDS=range(41900,41920)

def objective(x,Y,W,lam):
    a,b=x.reshape(2,D); E=np.outer(a,b)-Y; R=W*E
    return .5*np.sum(R*E)+.5*lam*(x@x), np.r_[R@b,R.T@a]+lam*x

def fit(x,Y,W,lam):
    sol=minimize(objective,x,jac=True,args=(Y,W,lam),method='L-BFGS-B',options={'maxiter':1000,'gtol':1e-10,'ftol':1e-14})
    return sol.x,sol.nfev

def rewrite(x,Y,W):
    # A sign proposal from the strongest spanning tree of the current weighted
    # evidence graph. All diagonal products and the norm are unchanged.
    a,b=x.reshape(2,D); J=W*Y*np.outer(a,b); J=J+J.T; np.fill_diagonal(J,0)
    t=np.zeros(D); t[0]=1
    while np.any(t==0):
        i,j=np.unravel_index(np.argmax(np.where((t[:,None]!=0)&(t[None,:]==0),abs(J),-1)),J.shape)
        t[j]=t[i]*(1 if J[i,j]>=0 else -1)
    # Greedy sign refinement; same fixed-amplitude objective.
    for _ in range(D*D):
        scores=t*(J@t); j=np.argmin(scores)
        if scores[j]>=-1e-14:break
        t[j]*=-1
    return np.r_[a*t,b*t]

def run(seed,alpha,noise):
    rng=np.random.default_rng(seed); p=np.arange(1,D+1,dtype=float)**(-alpha); W=GAMMA*np.outer(p,p)/p.sum(); np.fill_diagonal(W,p); W/=W.sum(); lam=.02*np.min(np.diag(W))
    T=np.outer(rng.choice([-1.,1.],D),rng.choice([-1.,1.],D)); Y=T+rng.normal(0,noise,(D,D))
    init=rng.choice([-1.,1.],(2,D))*rng.uniform(.7,1.3,(2,D)); init[1]=init[0]*np.sign(np.diag(Y))
    x,n=fit(init.ravel(),Y,W,lam); y,m=fit(x,Y,W,lam)
    restart=rng.choice([-1.,1.],(2,D))*rng.uniform(.7,1.3,(2,D));restart[1]=restart[0]*np.sign(np.diag(Y)); z,k=fit(restart.ravel(),Y,W,lam)
    big,l=fit(3*init.ravel(),Y,W,lam)
    v=rewrite(x,Y,W); gain=objective(x,Y,W,lam)[0]-objective(v,Y,W,lam)[0]
    assert np.allclose(np.prod(x.reshape(2,D),axis=0),np.prod(v.reshape(2,D),axis=0));assert np.allclose(x@x,v@v)
    if gain<=0:v=x
    q,f=fit(v,Y,W,lam)
    U,S,V=np.linalg.svd(Y,full_matrices=False);sp,g=fit(np.r_[U[:,0]*np.sqrt(S[0]),V[0]*np.sqrt(S[0])],Y,W,lam)
    models={'local':(x,n),'continue':(y,n+m),'restart_best':(min([x,z],key=lambda t:objective(t,Y,W,lam)[0]),n+k),'large_init':(big,l),'rewrite':(q,n+f),'spectral':(sp,g)}
    out=[]
    for method,(w,ev) in models.items():
        P=np.outer(*w.reshape(2,D)); cross=~np.eye(D,dtype=bool)
        out.append(dict(seed=seed,alpha=alpha,noise=noise,method=method,objective=objective(w,Y,W,lam)[0],population_risk=np.sum(W*(P-T)**2),cross_correct=np.mean(np.sign(P[cross])==T[cross]),diag_correct=np.mean(np.sign(P.diagonal())==T.diagonal()),nfev=ev,proposal_gain=gain if method=='rewrite' else 0))
    return out

if __name__=='__main__':
    rows=[r for alpha in (0.,1.3,2.) for noise in (0.,.5) for seed in SEEDS for r in run(seed,alpha,noise)]
    df=pd.DataFrame(rows);root=Path(__file__).parent;df.to_csv(root/'runs.tsv',sep='\t',index=False);s=df.groupby(['alpha','noise','method']).mean(numeric_only=True).drop(columns='seed');s.to_csv(root/'summary.tsv',sep='\t');print(s.round(6).to_string())
