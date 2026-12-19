"""Matched regression controls on the second split. No holdout access."""
import csv
import numpy as np
from scipy.linalg import solve

N=300000
GRID=(10.,100.,1000.,10000.,100000.,1000000.)
MODELS=['calibrate','additive','diagonal','global','spatial','random','all_pairs']

def products(z,offdiag=False):
    i,j=np.triu_indices(z.shape[1],k=int(offdiag))
    return z[:,i]*z[:,j]

def design(a,model):
    f=a[:,0:1]
    hinges=np.maximum(f-np.arange(2,17),0)
    parts=[f,f*f,hinges]
    if model=='calibrate':
        return np.column_stack(parts)
    motif=a[:,1:51]
    peak=a[:,51:101]
    total=a[:,101:151]
    bins=a[:,151:].reshape(-1,15,4)
    parts.extend([motif,motif**2,peak,peak**2,total,np.log1p(total),np.log1p(peak),a[:,151:]])
    g=bins.sum(2)
    if model=='diagonal':
        parts.append(g*g)
    elif model in ('global','spatial'):
        parts.append(products(g))
        if model=='spatial':
            for i in range(4):
                parts.append(products(bins[:,:,i]))
    elif model=='random':
        r=np.linalg.qr(np.random.default_rng(125).normal(size=(60,15)))[0]
        parts.append(products(a[:,151:]@r))
    elif model=='all_pairs':
        parts.append(products(motif,True))
    elif model!='additive':
        raise ValueError(model)
    return np.column_stack(parts)

def stats(a,y,model,builder=design):
    gram=rhs=0
    for i in range(0,len(a),4096):
        sub=a[i:i+4096]
        z=np.column_stack([np.ones(len(sub)),builder(sub,model)])
        gram+=z.T@z
        rhs+=z.T@y[i:i+len(sub)]
    n=len(a)
    mu=gram[0,1:]/n
    G=gram[1:,1:]-n*np.outer(mu,mu)
    sd=np.maximum(np.diag(G)/n,1e-16)**.5
    return mu,sd,G/np.outer(sd,sd),(rhs[1:]-mu*rhs[0])/sd

def predict(a,model,coef):
    return np.concatenate([coef[0]+design(a[i:i+4096],model)@coef[1:] for i in range(0,len(a),4096)])

def fit(a,r,model,builder=design):
    mu,sd,G,c=stats(a[:N],r[:N],model,builder)
    z=builder(a[N:],model)
    best=np.inf
    for penalty in GRID:
        b=solve(G+penalty*np.eye(len(c)),c,assume_a='pos')/sd
        m=r[:N].mean()-mu@b
        p=z@b+m
        loss=np.mean((r[N:]-p)**2)
        if loss<best:
            best=loss
            chosen=(np.r_[m,b],penalty)
    return chosen

def main():
    a=np.load('stage.npy',mmap_mode='r')
    r=np.load('second.npz')['y']-a[:,0]
    u=np.load('update.npy')
    out={}
    rows=[]
    for name in MODELS:
        coef,h=fit(a,r,name)
        pred=predict(a[N:],name,coef)
        out[name]=coef
        rows.append([name,len(coef)-1,h,np.mean((r[N:]-pred)**2),np.mean((r[N:]-pred-u[N:])**2)])
        print(rows[-1],flush=True)
    print('frozen',np.mean(r[N:]**2),'refresh',np.mean((r[N:]-u[N:])**2))
    np.savez_compressed('heads.npz',**out)
    with open('tuning.tsv','w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['head','columns','penalty','mse','mse_plus_refresh'])
        w.writerows(rows)
if __name__=='__main__':
    main()
