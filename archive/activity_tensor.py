import numpy as np, csv, argparse
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components
from tensor_path import fit

def recover(x):
    d=squareform(pdist(x)); m=d[d>1e-8].min(); i,j=np.where(np.triu(np.isclose(d,m,atol=1e-7),1)); v=x[i]-x[j]; v/=np.linalg.norm(v,axis=1)[:,None]
    # deduplicate signed difference directions
    v*=np.where(v[np.arange(len(v)),np.argmax(abs(v),axis=1)]<0,-1,1)[:,None]
    v=np.unique(np.round(v,8),axis=0); k,lab=connected_components(abs(v@v.T)>1e-5,directed=False)
    bases=[]; centers=[]
    for a in range(k):
        _,s,b=np.linalg.svd(v[lab==a],full_matrices=False); b=b[s>1e-6].T; z=x@b; c=[];
        for row in z:
            if not c or np.min(np.linalg.norm(np.array(c)-row,axis=1))>1e-5: c.append(row)
        c=np.array(c); bases.append(b); centers.append(c)
    return bases,centers

def encode(x,bases,centers):
    return np.stack([((x@b)[:,None,:]-c[None,:,:]).__pow__(2).sum(2).argmin(1) for b,c in zip(bases,centers)],1)

def run(seeds,steps,out):
 rows=[]
 for seed in range(seeds):
    rng=np.random.default_rng(seed); n=5; ids=np.indices((n,)*4).reshape(4,-1).T; raw=np.eye(n)[ids].reshape(-1,4*n); rot=np.linalg.qr(rng.normal(size=(4*n,4*n)))[0]; x=raw@rot
    p=rng.permutation(4); a=rng.normal(size=(n,2))@rng.normal(size=(2,n)); b=rng.normal(size=(n,2))@rng.normal(size=(2,n)); y=a[ids[:,p[0]],ids[:,p[1]]]*b[ids[:,p[2]],ids[:,p[3]]]; y/=np.sqrt(np.mean(y*y))
    u=rng.random(len(y)); tr=u<.45; va=(u>=.45)&(u<.65); te=u>=.65
    # only stored activity and outputs available to reconstruction
    bases,centers=recover(x[tr]); codes=encode(x,bases,centers); shape=tuple(map(len,centers)); assert shape==(n,)*4,shape
    ix=tuple(codes.T); Y=np.zeros(shape); M=np.zeros(shape,bool); Y[tuple(codes[tr].T)]=y[tr]; M[tuple(codes[tr].T)]=True
    candidates=[]
    for perm in [(0,1,2,3),(0,2,1,3),(0,3,1,2)]:
      yy=Y.transpose(perm).reshape(n*n,n*n); mm=M.transpose(perm).reshape(n*n,n*n)
      for rank in [1,2,4]:
       z,_=fit(yy,mm,rank,steps)
       for inner in ([None,2] if rank==1 else [None]):
        zz=z if inner is None else fit(yy,mm,rank,steps,z,inner,n)[0]
        pred=zz.reshape(shape).transpose(np.argsort(perm))[ix]; err=np.sqrt(np.mean((pred[va]-y[va])**2)); cost=2*n*n*rank if inner is None else 4*n*inner
        candidates.append((cost,err,pred,perm,rank,inner))
    def choose(c):return min(c,key=lambda a:(a[1]>=.05,a[0] if a[1]<.05 else a[1],a[1]))
    # count decoding projection weights and category centers, plus factor parameters
    overhead=sum(b.size+c.size for b,c in zip(bases,centers))
    for name,c in [('auto',choose(candidates)),('fixed',choose([c for c in candidates if c[3]==(0,1,2,3)]))]:
      cost,err,pred,perm,rank,inner=c; rows.append([seed,name,cost+overhead,err,np.sqrt(np.mean((pred[te]-y[te])**2)),cost,len(bases),str(perm),rank,inner])
    rows.append([seed,'memory',int((tr|va).sum())*(x.shape[1]+1),0,np.sqrt(np.mean(y[te]**2)),0,0,'',0,None])
 with open(out,'w') as f:
    w=csv.writer(f,delimiter='\t');w.writerow(['seed','method','stored_values','validation_rmse','test_rmse','factor_values','groups','perm','rank','inner']);w.writerows(rows)
 for name in ['memory','fixed','auto']:
    q=np.array([r[2:7] for r in rows if r[1]==name]); print(name,q.mean(0), 'valid',sum(q[:,1]<.05))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=10);p.add_argument('--steps',type=int,default=600);p.add_argument('--out',default='activity_tensor.tsv');a=p.parse_args();run(a.seeds,a.steps,a.out)
