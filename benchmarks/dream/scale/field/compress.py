"""Collapse a spatial quadratic to signed squares in the training covariance metric."""
import csv
import numpy as np
from fit_field import N,design,predict

def matrix(v):
    a=np.zeros((15,15))
    a[np.triu_indices(15)]=v
    return (a+a.T)/2

def quadratic(coef):
    groups=coef[428:].reshape(5,120)
    B=np.kron(matrix(groups[0]),np.ones((4,4)))
    for k,v in enumerate(groups[1:]):
        B[k::4,k::4]+=matrix(v)
    return B

def factor(B,cov):
    L=np.linalg.cholesky(cov)
    val,U=np.linalg.eigh(L.T@B@L)
    ix=np.argsort(-np.abs(val))
    return val[ix],np.linalg.solve(L.T,U[:,ix])

def reduce(a,coef):
    x=a[:,151:]
    mu=x.mean(0)
    cov=x.T@x/len(x)-np.outer(mu,mu)
    B=quadratic(coef)
    val,W=factor(B,cov)
    # Add back the constant and linear terms introduced by centering.
    linear=coef[:428].copy()
    linear[0]+=np.trace(B@cov)-mu@B@mu
    linear[-60:]+=2*B@mu
    return dict(linear=linear,mu=mu,val=val,W=W)

def components(a,params):
    z=(a[:,151:]-params['mu'])@params['W']
    offset=predict(a,'additive',params['linear'])
    return np.column_stack([offset,(z*z-1)*params['val']])

def main():
    a=np.load('stage.npy',mmap_mode='r')
    coef=np.load('heads.npz')['spatial']
    pars=reduce(a[:N],coef)
    m=components(a[N:],pars).cumsum(1)
    np.testing.assert_allclose(m[:,-1],predict(a[N:],'spatial',coef),atol=1e-10,rtol=0)
    u=np.load('update.npy')[N:]
    r=np.load('second.npz')['y'][N:]-a[N:,0]
    loss=np.mean((r[:,None]-m)**2,0)
    extra=np.mean(((r-u)[:,None]-m)**2,0)
    with open('rank.tsv','w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['rank','last_eigenvalue','gaussian_energy_fraction','mse','plus_refresh'])
        energy=np.r_[0,np.cumsum(pars['val']**2)]
        for k in range(61):
            w.writerow([k,pars['val'][k-1] if k else 0,energy[k]/energy[-1],loss[k],extra[k]])
    np.savez_compressed('modes.npz',**pars)
    print('best ranks',np.argmin(loss),np.argmin(extra))

if __name__=='__main__':
    main()
