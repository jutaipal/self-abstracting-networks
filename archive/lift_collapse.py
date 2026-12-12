import numpy as np
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error
import csv

def fit(X,y,lam,steps=3000):
    n,d=X.shape
    A=np.einsum('ni,nj->nij',X,X).reshape(n,-1)
    L=np.linalg.norm(A,2)**2/n
    Q=np.zeros((d,d)); Z=Q.copy(); t=1.
    for k in range(steps):
        grad=(A.T@(A@Z.ravel()-y)/n).reshape(d,d)
        s,U=np.linalg.eigh(Z-grad/L)
        P=(U*(np.sign(s)*np.maximum(abs(s)-lam/L,0)))@U.T
        tn=(1+np.sqrt(1+4*t*t))/2
        Z=P+(t-1)/tn*(P-Q)
        if np.linalg.norm(P-Q)<1e-8: Q=P; break
        Q=P; t=tn
    return Q

def pred(X,Q): return np.einsum('ni,ij,nj->n',X,Q,X)
def design(X):
    i,j=np.triu_indices(X.shape[1]); return X[:,i]*X[:,j]
def run(seed):
    rng=np.random.default_rng(seed); d=12;n=70
    a,b=np.linalg.qr(rng.normal(size=(d,2)))[0].T
    X=rng.normal(size=(n,d)); y=(X@a)*(X@b)
    # Exact-match RBF memory stores X and y; replay reads these stored values only.
    T=rng.normal(size=(4096,d)); truth=(T@a)*(T@b)
    dist=((T[:,None,:]-X[None,:,:])**2).sum(2)
    mem=np.exp(-dist/0.5)@y
    def rm(p):return np.sqrt(np.mean((p-truth)**2))
    rows=[(seed,'memory',n*(d+1),rm(mem),0)]
    # select regularization using internal replay validation, never test labels
    tr=np.arange(55); va=np.arange(55,n)
    D=design(X); DT=design(T)
    for name,cls,grid in [('ridge',Ridge,[1e-6,.001,.01,.1,1]),('lasso',Lasso,[1e-5,.0001,.001,.01,.1])]:
        opts={'fit_intercept':False}; opts.update({'max_iter':20000,'tol':1e-7} if name=='lasso' else {})
        best=min(grid,key=lambda l:np.mean((cls(alpha=l,**opts).fit(D[tr],y[tr]).predict(D[va])-y[va])**2))
        m=cls(alpha=best,**opts).fit(D,y)
        rows.append((seed,name,int(np.count_nonzero(m.coef_)),rm(m.predict(DT)),np.sqrt(np.mean((m.predict(D)-y)**2))))
    grid=[.0001,.001,.003,.01,.03,.1]
    best=min(grid,key=lambda l:np.mean((pred(X[va],fit(X[tr],y[tr],l))-y[va])**2))
    Q=fit(X,y,best); s,U=np.linalg.eigh(Q); order=np.argsort(-abs(s));s=s[order];U=U[:,order]
    # collapse at a fixed 2% replay RMSE tolerance relative to target RMS
    for r in range(1,d+1):
        P=(U[:,:r]*s[:r])@U[:,:r].T
        err=np.sqrt(np.mean((pred(X,P)-y)**2))
        if err<=.02*np.sqrt(np.mean(y*y)) or r==d:break
    rows.append((seed,'lift_collapse',r*(d+1),rm(pred(T,P)),err))
    return rows
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);p.add_argument('--output',default='lift_results.tsv');args=p.parse_args()
    with open(args.output,'w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['seed','method','stored_values','test_rmse','replay_rmse'])
        for i in range(args.seeds):
            rows=run(i);w.writerows(rows);f.flush();print(rows,flush=True)
