import numpy as np, csv, argparse

def run(seed, noise):
    rng=np.random.default_rng(seed); n=64
    truth=rng.normal(size=(n,3))@rng.normal(size=(3,n)); truth/=truth.std()
    observed=truth+rng.normal(0,noise,truth.shape)
    order=rng.permutation(n*n); train=np.zeros(n*n,bool); val=train.copy(); train[order[:1800]]=True; val[order[1800:2200]]=True
    train=train.reshape(n,n); val=val.reshape(n,n); test=~(train|val)
    Y=np.where(train,observed,0); X=Y.copy(); scale=np.linalg.svd(Y,compute_uv=False)[0]
    rows=[]
    for lam in scale*np.geomspace(.004, .8, 28):
        for it in range(1500):
            u,s,v=np.linalg.svd(np.where(train,Y,X),full_matrices=False)
            s=np.maximum(s-lam,0); new=(u*s)@v
            change=np.linalg.norm(new-X)/max(np.linalg.norm(X),1e-10); X=new
            if change<1e-6: break
        rank=int(np.sum(s>1e-8)); rmse=lambda a,b:np.sqrt(np.mean((a-b)**2))
        rows.append(dict(seed=seed,noise=noise,lambda_=lam,rank=rank,values=2*n*rank,validation=rmse(X[val],observed[val]),val_mse_se=np.std((X[val]-observed[val])**2,ddof=1)/np.sqrt(val.sum()),test=rmse(X[test],truth[test]),iterations=it+1,converged=change<1e-6))
    best=min(rows,key=lambda r:r['validation']); best['selected']=True; simplest=min((r for r in rows if r['validation']**2 <= best['validation']**2+best['val_mse_se']),key=lambda r:(r['rank'],r['validation'])); simplest['simple']=True
    for r in rows:r.setdefault('selected',False); r.setdefault('simple',False)
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);p.add_argument('--output',default='convex_graph_path.tsv');a=p.parse_args();rows=[r for noise in [0,.1,.3] for seed in range(a.seeds) for r in run(seed,noise)]
    with open(a.output,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    for noise in [0,.1,.3]:
        r=[x for x in rows if x['noise']==noise and x['selected']]; print(noise, np.mean([x['rank'] for x in r]),np.mean([x['test'] for x in r]),sum(x['converged'] for x in r),flush=True)
