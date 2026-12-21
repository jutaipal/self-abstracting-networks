"""Cross-fitted conditional predictive evidence; no test data or torch required."""
import numpy as np

def evaluate(A,ya,B,yb,sign,lam=.01):
    """Fit ridge on A; measure held-out squared-loss increase on B when each
    motif is omitted and all other coefficients refitted. Exact ridge deletion
    identity, including nuisance columns. One feature per motif, first M cols."""
    m=len(sign)
    mu=A.mean(0);sd=A.std(0);sd=np.maximum(sd,1e-8)
    a=(A-mu)/sd;b=(B-mu)/sd
    yc=ya.mean();y=ya-yc
    P=np.linalg.inv(a.T@a/len(a)+lam*np.eye(a.shape[1]))
    beta=P@(a.T@y/len(a));err=yb-yc-b@beta
    # Missing-feature model prediction = full prediction - delta_j.
    delta=(b@P[:,:m])*(beta[:m]/np.diag(P)[:m])
    diff=2*err[:,None]*delta+delta**2
    return diff,beta[:m]*sign

def crossfit(X,y,fold,sign,lam=.01):
    """For each teaching fold, use only the other two folds for reciprocal
    fit/evaluation. z is a descriptive score, not a calibrated p-value:
    reciprocal fits introduce dependence and catalogue is preselected."""
    result=[]
    for k in range(3):
        i,j=[v for v in range(3) if v!=k]
        a,b=fold==i,fold==j
        d1,s1=evaluate(X[a],y[a],X[b],y[b],sign,lam)
        d2,s2=evaluate(X[b],y[b],X[a],y[a],sign,lam)
        d=np.concatenate([d1,d2]);gain=d.mean(0)
        se=d.std(0,ddof=1)/np.sqrt(len(d));z=gain/np.maximum(se,1e-12)
        w=np.clip((z-2)/3,0,1)*(s1>0)*(s2>0)*(d1.mean(0)>0)*(d2.mean(0)>0)
        result.append(dict(gain=gain.tolist(),z=z.tolist(),weights=w.tolist(),
                           signed_beta_A=s1.tolist(),signed_beta_B=s2.tolist()))
    return result

def selftest():
    rng=np.random.default_rng(83);X=rng.normal(size=(3000,9));X[:,1]=.85*X[:,0]+.3*X[:,1]
    y=2*X[:,0]+.5*X[:,2]+rng.normal(size=len(X));f=rng.permutation(np.arange(len(y))%3)
    d,s=evaluate(X[:1000],y[:1000],X[1000:2000],y[1000:2000],np.ones(5))
    for j in range(5):
        a=X[:1000];b=X[1000:2000];mu=a.mean(0);sd=a.std(0);a=(a-mu)/sd;b=(b-mu)/sd
        yy=y[:1000]-y[:1000].mean();I=np.arange(a.shape[1])!=j
        beta=np.linalg.solve(a.T@a/len(a)+.01*np.eye(a.shape[1]),a.T@yy/len(a))
        q=np.linalg.solve(a[:,I].T@a[:,I]/len(a)+.01*np.eye(I.sum()),a[:,I].T@yy/len(a))
        e=y[1000:2000]-y[:1000].mean()
        np.testing.assert_allclose(d[:,j],(e-b[:,I]@q)**2-(e-b@beta)**2,atol=1e-10)
    r=crossfit(X,y,f,np.ones(5));assert all(v['weights'][0]>.9 for v in r)
    assert all(v['weights'][2]>.9 for v in r)
    n=crossfit(X,rng.permutation(y),f,np.ones(5))
    # Teaching fold labels must have no influence on its evidence.
    yy=y.copy();yy[f==0]+=10000;assert crossfit(X,yy,f,np.ones(5))[0]==r[0]
    print('PASS ridge omission identity, true effects, and teaching-fold exclusion; null nonzero:',sum(np.count_nonzero(v['weights']) for v in n),flush=True)
if __name__=='__main__':selftest()
