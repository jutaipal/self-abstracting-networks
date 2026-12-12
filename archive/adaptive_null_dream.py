import argparse,csv
import numpy as np
from scipy.optimize import minimize

def run(seed,n=55,d=12,rounds=8):
    rng=np.random.default_rng(seed)
    a,b=np.linalg.qr(rng.normal(size=(d,2)))[0].T
    X=rng.normal(size=(n,d)); y=(X@a)*(X@b)
    T=rng.normal(size=(2048,d)); truth=(T@a)*(T@b)
    # Orthogonal coordinates for symmetric quadratic neurons.
    E=[]
    for i in range(d):
        for j in range(i,d):
            e=np.zeros((d,d));e[i,j]=e[j,i]=1 if i==j else 1/np.sqrt(2);E.append(e)
    E=np.array(E); A=np.einsum('ni,kij,nj->nk',X,E,X); AT=np.einsum('ni,kij,nj->nk',T,E,T)
    U,s,V=np.linalg.svd(A,full_matrices=True); N=V[len(s):].T
    q0=V[:len(s)].T@((U.T@y)/s)
    # Each rank-one square-neuron insertion is compensated by existing quadratic weights.
    # Orthogonalize its null-space component to obtain independently usable directions.
    W=rng.normal(size=(N.shape[1]*3,d)); W/=np.linalg.norm(W,axis=1)[:,None]
    atoms=np.einsum('ni,kij,nj->kn',W,E,W)
    B=np.linalg.qr(N@(N.T@atoms))[0][:,:N.shape[1]]
    assert np.linalg.norm(A@B)<1e-8
    tol=.02*np.linalg.norm(y)
    def matrix(q):return np.einsum('k,kij->ij',q,E)
    def coords(Q):return np.einsum('kij,ij->k',E,Q)
    def collapse(q):
        s,U=np.linalg.eigh(matrix(q)); ix=np.argsort(-abs(s));s=s[ix];U=U[:,ix]
        for r in range(1,d+1):
            p=coords((U[:,:r]*s[:r])@U[:,:r].T)
            if np.linalg.norm(A@p-y)<=tol:return r,p
        raise RuntimeError('no feasible collapse')
    def opt(base,basis):
        z=np.zeros(basis.shape[1]); count=0
        for eps in [0.01,0.001,0.0001]:
            def fun(z):
                Q=matrix(base+basis@z); l,U=np.linalg.eigh(Q); v=np.sqrt(l*l+eps*eps)
                return v.sum(),basis.T@coords((U*(l/v))@U.T)
            res=minimize(fun,z,jac=True,method='L-BFGS-B',options={'maxiter':250,'ftol':1e-11,'gtol':1e-7});z=res.x;count+=res.nfev
        return base+basis@z,count
    def rm(q):return np.sqrt(np.mean((AT@q-truth)**2))
    rows=[]
    for mode in ['fixed','adaptive','full']:
        base=q0.copy(); rank,p=collapse(base); k=2; stall=0; total=0; used=0
        for step in range(rounds if mode!='full' else 1):
            if mode=='full':basis=B
            elif mode=='adaptive':basis=B[:,:min(k,B.shape[1])]
            else:
                ids=rng.choice(B.shape[1],2,replace=False);basis=B[:,ids]
            q,c=opt(base,basis);total+=c;used+=basis.shape[1];r,new=collapse(q)
            drift=np.linalg.norm(new-p)/max(np.linalg.norm(p),1e-12)
            cosine=np.dot(new,p)/max(np.linalg.norm(new)*np.linalg.norm(p),1e-12)
            improved=r<rank
            if improved:rank,p=r,new;stall=0
            else:stall+=1
            # Retain the exploratory feasible point, even if its collapse did not improve.
            base=q
            rows.append([seed,mode,step+1,basis.shape[1],used,rank,r,drift,cosine,stall,rm(p),np.linalg.norm(A@p-y)/np.linalg.norm(y),total,np.linalg.norm(A@q-y)/np.linalg.norm(y)])
            if mode=='adaptive' and stall>=1:
                if k>=B.shape[1]:break
                k=min(2*k,B.shape[1])
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=20);p.add_argument('--observations',type=int,default=55);p.add_argument('--output',default='adaptive_null_results.tsv');a=p.parse_args()
    with open(a.output,'w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow('seed mode round directions cumulative_directions best_rank candidate_rank relative_drift cosine stall test_rmse replay_nrmse evaluations lifted_replay_nrmse'.split())
        for seed in range(a.seeds):w.writerows(run(seed,n=a.observations))
