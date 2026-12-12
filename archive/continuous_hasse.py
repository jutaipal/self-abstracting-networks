import numpy as np
import csv, argparse
from itertools import combinations

def design(z):
    i,j=np.triu_indices(z.shape[1]); return np.column_stack((np.ones(len(z)),z[:,i]*z[:,j]))

def run(seed,noise):
    rng=np.random.default_rng(seed); d=12; m=3
    U=np.linalg.qr(rng.normal(size=(d,2)))[0]; A=rng.normal(size=(m,2,2)); A=(A+A.transpose(0,2,1))/2
    X=rng.normal(size=(2600,d)); z=X@U; Y=np.einsum('ni,kij,nj->nk',z,A,z); Y/=Y[:300].std()
    y=Y[:300]+noise*rng.normal(size=(300,m)); x=X[:300]; train=np.arange(220); val=np.arange(220,300)
    # All algorithms see only replayed states and outputs, not withheld truth.
    coef=np.linalg.lstsq(design(x[train]),y[train],rcond=None)[0]; i,j=np.triu_indices(d); Q=np.zeros((m,d,d)); Q[:,i,j]=coef[1:].T; Q[:,j,i]=coef[1:].T; Q[:,i[i!=j],j[i!=j]]*=.5; Q[:,j[i!=j],i[i!=j]]*=.5
    _,V=np.linalg.eigh(sum(q@q for q in Q)); spectral=V[:,::-1]; _,P=np.linalg.eigh(x[train].T@x[train]); pca=P[:,::-1]
    def fit(B,idx,rot):
        r=len(idx); b=B[:,idx]; f=design(x@b); w=np.linalg.lstsq(f[train],y[train],rcond=None)[0]; mse=np.mean((f[val]@w-y[val])**2); cost=m*(1+r*(r+1)//2)+(d*r if rot and r<d else 0)+(r if not rot and r<d else 0); score=len(val)*m*np.log(max(mse,1e-15))+cost*np.log(len(val)*m); test=np.sqrt(np.mean((design(X[300:]@b)@w-Y[300:])**2)); return score,cost,test,mse
    out=[]
    for name,B,rot,beam in [('coordinate',np.eye(d),False,1),('pca',pca,True,0),('spectral',spectral,True,0),('spectral_beam',spectral,True,4)]:
        states=[tuple(range(d))]; best=None; evaluations=0
        for r in range(d,0,-1):
            if beam==0: states=[tuple(range(r))]
            scored=[(fit(B,s,rot),s) for s in states]; evaluations+=len(scored); scored.sort(key=lambda a:a[0][0]); a,s=scored[0]
            if best is None or a[0]<best[0][0]: best=(a,s)
            if beam: states=list({tuple(j for j in s if j!=i) for _,s in scored[:beam] for i in s})
        a,s=best; out.append([seed,noise,name,len(s),a[1],a[2],a[3],evaluations])
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=10); p.add_argument('--output',default='continuous_hasse.tsv'); args=p.parse_args()
    rows=[r for noise in (0,.1,.3) for seed in range(args.seeds) for r in run(seed,noise)]
    with open(args.output,'w') as f:
        w=csv.writer(f,delimiter='\t'); w.writerow(['seed','noise','method','rank','stored_values','test_rmse','validation_mse','evaluations']); w.writerows(rows)
    for noise in (0,.1,.3):
        for name in ('coordinate','pca','spectral','spectral_beam'):
            a=np.array([r[3:] for r in rows if r[1]==noise and r[2]==name]); print(noise,name,a.mean(0), 'rank2',sum(a[:,0]==2))
