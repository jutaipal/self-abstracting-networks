import numpy as np
from scipy.optimize import least_squares
import csv, argparse
D=3

def pred(t,x):
    w=t.reshape(-1,D+2); return np.tanh(x@w[:,:D].T+w[:,D])@w[:,-1]
def jac(t,x):
    w=t.reshape(-1,D+2); h=np.tanh(x@w[:,:D].T+w[:,D]); s=(1-h*h)*w[:,-1]; return np.concatenate([s[:,:,None]*x[:,None,:],s[:,:,None],h[:,:,None]],axis=2).reshape(len(x),-1)
def fit(t,x,y,budget=100):
    return least_squares(lambda p:pred(p,x)-y,t,jac=lambda p:jac(p,x),max_nfev=budget,ftol=1e-8,gtol=1e-8,xtol=1e-8).x
def err(t,x,y):return np.sqrt(np.mean((pred(t,x)-y)**2))
def collapse(t,x,y,tol):
    while len(t)>D+2:
        w=t.reshape(-1,D+2); candidates=[]
        for i in np.argsort(abs(w[:,-1]))[:3]:
            q=fit(np.delete(w,i,axis=0).ravel(),x,y,80); candidates.append((err(q,x,y),q))
        e,q=min(candidates,key=lambda a:a[0]);
        if e>tol:break
        t=q
    return t

def run(seed,cycles):
    rng=np.random.default_rng(seed); x=rng.normal(size=(16,D)); test=rng.normal(size=(2048,D)); truth=rng.normal(size=2*(D+2)); y=pred(truth,x); yt=pred(truth,test); tol=.002*np.std(y)
    # Replay x,y are stored prototype parameters of a memoriser; no test labels used in search.
    start=fit(rng.normal(size=8*(D+2))*.5,x,y,200); start=collapse(start,x,y,tol)
    for mode in ['prune','random','null','adaptive']:
        r=np.random.default_rng(seed+991); best=start.copy(); k=1; stalls=0; repeats=0; evals=0
        for c in range(cycles if mode!='prune' else 0):
            w=best.reshape(-1,D+2); ids=r.integers(len(w),size=k); extra=w[ids].copy()
            for i in np.unique(ids):
                mask=ids==i; w2=w[i,-1]/(1+sum(mask)); extra[mask,-1]=w2
            w=w.copy()
            for i in np.unique(ids):w[i,-1]/=1+sum(ids==i)
            p=np.concatenate([w,extra]).ravel(); j=jac(p,x); v=r.normal(size=len(p));
            if mode in ['null','adaptive']:
                _,s,vt=np.linalg.svd(j,full_matrices=False); basis=vt[s>max(s[0]*1e-9,1e-12)]; v-=basis.T@(basis@v)
            v*=.6*np.sqrt(k)/(np.linalg.norm(v)+1e-12); p=fit(p+v,x,y,150); q=collapse(p,x,y,tol); evals+=1
            if err(q,x,y)<=tol and len(q)<len(best):best=q; stalls=0; k=1
            else:
                stalls+=1
                # functional fingerprint off replay, no true labels used
                probe=np.random.default_rng(123).normal(size=(128,D)); dist=np.linalg.norm(pred(q,probe)-pred(best,probe))/(np.linalg.norm(pred(best,probe))+1e-12); repeats+=dist<.05
                if mode=='adaptive' and stalls%2==0:k=min(8,k*2)
        yield [seed,mode,len(start)//(D+2),len(best)//(D+2),err(best,x,y),err(best,test,yt),repeats,evals]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);p.add_argument('--cycles',type=int,default=6);p.add_argument('--out',default='null_neural.tsv');a=p.parse_args()
    with open(a.out,'w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['seed','mode','start_neurons','final_neurons','replay_rmse','test_rmse','repeat_fingerprint','cycles'])
        for seed in range(a.seeds):
            for row in run(seed,a.cycles):w.writerow(row);f.flush();print(row,flush=True)
