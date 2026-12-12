import numpy as np, csv, argparse

def project(x,r):
    u,s,v=np.linalg.svd(x,full_matrices=False)
    return (u[:,:r]*s[:r])@v[:r]

def fit(y,mask,rank,steps,start=None,inner=None,n=6):
    x=y.copy() if start is None else start.copy()
    for i in range(steps):
        z=project(np.where(mask,y,x),rank)
        if inner is not None:
            u,s,v=np.linalg.svd(z,full_matrices=False)
            z=np.zeros_like(z)
            for k in range(rank):
                a=project(u[:,k].reshape(n,n),inner).ravel()
                b=project(v[k].reshape(n,n),inner).ravel()
                z+=s[k]*np.outer(a,b)
        delta=np.linalg.norm(z-x)/(np.linalg.norm(x)+1e-12)
        x=z
        if delta<1e-10: break
    return x,i+1

def run(seeds,steps,path):
    rows=[]
    for seed in range(seeds):
        rng=np.random.default_rng(seed); n=6
        # hidden rule: two independent rank-two pair functions, multiplied
        a=rng.normal(size=(n,2))@rng.normal(size=(2,n)); b=rng.normal(size=(n,2))@rng.normal(size=(2,n))
        t=np.outer(a.ravel(),b.ravel()); t/=np.sqrt(np.mean(t*t))
        mask=rng.random(t.shape)<.40; y=np.where(mask,t,0)
        def record(method,x,p,it):
            rows.append([seed,method,p,np.sqrt(np.mean((x[mask]-t[mask])**2)),np.sqrt(np.mean((x[~mask]-t[~mask])**2)),it,int(mask.sum())])
        record('memoriser',y,int(mask.sum()),0)
        # exact preservation of unsupported zero outputs: no missing values
        z,_=fit(y,np.ones_like(mask),1,steps); record('all_outputs_rank1',z,72,1)
        z=None
        for r in [8,4,2,1]:
            z,it=fit(y,mask,r,steps,z); record('path_rank'+str(r),z,72*r,it)
        z,it=fit(y,mask,1,steps); record('direct_rank1',z,72,it)
        # compare nested projection from direct rank-one vs from continuation
        z2,it=fit(y,mask,1,steps,z,2,n); record('nested_rank2',z2,48,it)
        z1,it=fit(y,mask,1,steps,z2,1,n); record('nested_rank1',z1,24,it)
        # alternative grouping, chosen from supported error not hidden labels
        for perm in [(0,2,1,3),(0,3,1,2)]:
            yp=y.reshape([n]*4).transpose(perm).reshape(n*n,n*n); mp=mask.reshape([n]*4).transpose(perm).reshape(n*n,n*n)
            q,it=fit(yp,mp,1,steps); q=q.reshape([n]*4).transpose(np.argsort(perm)).reshape(n*n,n*n)
            record('wrong_pair_'+str(perm[1]),q,72,it)
    with open(path,'w') as f:
        w=csv.writer(f,delimiter='\t'); w.writerow(['seed','method','stored_values','replay_rmse','unseen_rmse','iterations','observed']);w.writerows(rows)
    for m in dict.fromkeys(r[1] for r in rows):
        q=np.array([r[2:6] for r in rows if r[1]==m]); print(m,np.round(q.mean(0),6))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=10);p.add_argument('--steps',type=int,default=500);p.add_argument('--out',default='tensor_path.tsv');a=p.parse_args();run(a.seeds,a.steps,a.out)
