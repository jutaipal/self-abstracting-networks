"""Exploratory learning curves on calibration rows only, with matched ridge controls."""
import numpy as np
from fit import design,N,family,least_squares,tsv

def ridge(G,h,yy,n):
    # GCV using only training moments, an unpenalised intercept and scaled columns.
    mu=G[1:,0]
    C=G[1:,1:]-np.outer(mu,mu)
    scale=np.sqrt(np.maximum(C.diagonal(),1e-14))
    val,V=np.linalg.eigh(C/np.outer(scale,scale))
    val=np.maximum(0,val)
    proj=V.T@((h[1:]-mu*h[0])/scale)
    best=np.inf
    for penalty in np.logspace(-6,4,41):
        beta=proj/(val+penalty)
        df=1+np.sum(val/(val+penalty))
        mse=yy-h[0]**2-2*proj@beta+val@(beta**2)
        gcv=mse/(1-df/n)**2
        if gcv<best:
            best=gcv
            b=(V@beta)/scale
            result=np.r_[h[0]-mu@b,b]
    return result

def main():
    s=np.load('rep_fit_signals.npy',mmap_mode='r')
    y=np.load('rep_fit.npz')['y'].astype(float)
    q=(np.load('stage.npy',mmap_mode='r')[:300000,51:101]>=100).mean(0)
    rare=(np.load('rep_train_features.npy',mmap_mode='r')[:,51:101][:,(q>0)&(q<=.01)]>=100).any(1)
    T=family()[0]
    bases={'blend':T[:,:5],'roots':T[:,:9],'full_ols':np.eye(125),
           'roots_ridge':T[:,:9],'full_ridge':np.eye(125)}
    X=design(s[N:])
    r=y[N:]-s[N:,0]
    rng=np.random.default_rng(90832)
    rows=[]
    sizes=[2000,10000,50000,100000,200000,400000]
    for fold in range(5):
        valid=np.arange(fold*N,(fold+1)*N)
        pool=rng.permutation(np.setdiff1d(np.arange(5*N),valid))
        for n in sizes:
            ix=pool[:n]
            A=X[ix]
            G=A.T@A/n
            h=A.T@r[ix]/n
            for name,B in bases.items():
                if name.endswith('_ridge'):
                    coef=B@ridge(B.T@G@B,B.T@h,r[ix]@r[ix]/n,n)
                else:
                    coef=least_squares(G,h,B)
                change=X[valid]@coef
                diff=change**2-2*change*r[valid]
                mask=rare[N:][valid]
                rows.append([fold+1,n,name,diff.mean(),diff[mask].mean(),int(mask.sum())])
    tsv('curves_folds.tsv','fold n model delta_all delta_rare rare_rows',rows)
    sums=[]
    for n in sizes:
        for name in bases:
            a=np.array([row[3:] for row in rows if row[1]==n and row[2]==name])
            sums.append([n,name,a[:,0].mean(),np.average(a[:,1],weights=a[:,2]),int((a[:,0]<0).sum())])
    tsv('curves.tsv','n model delta_all delta_rare folds_better_than_rank9',sums)

if __name__=='__main__':
    main()
