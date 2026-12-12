import numpy as np, csv, time
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from scipy.cluster.vq import kmeans2
from tensor_path import fit

def recover(x,k=4,n=5,cut=1.35):
    # approximate whitening from supported memories only
    mu=x.mean(0); u,s,v=np.linalg.svd(x-mu,full_matrices=False)
    # dimension via spectral gap (no true dimension supplied)
    d=np.argmax(s[:-1]/np.maximum(s[1:],1e-12))+1
    if d<4: raise ValueError('rank')
    W=v[:d].T/s[:d]*np.sqrt(len(x)); z=(x-mu)@W
    dist=cdist(z,z); np.fill_diagonal(dist,np.inf)
    i=np.repeat(np.arange(len(z)),12); j=np.argsort(dist,axis=1)[:,:12].ravel()
    dif=z[i]-z[j]; lengths=np.linalg.norm(dif,axis=1); dif/=lengths[:,None]
    # cluster repeated directions among nearest-neighbour differences
    order=np.argsort(lengths); order=order[lengths[order]<cut*np.median(dist.min(1))]; centers=[]; counts=[]
    for h in order:
        a=dif[h]
        if centers:
            q=np.asarray(centers)@a; b=np.argmax(abs(q))
            if abs(q[b])>.97:
                c=centers[b]*counts[b]+a*np.sign(q[b]); centers[b]=c/np.linalg.norm(c); counts[b]+=1; continue
        centers.append(a); counts.append(1)
    V=np.asarray(centers)[np.asarray(counts)>=max(4,len(x)//45)]
    # dependencies among repeated directions reveal groups even for oblique coordinates
    _,s,v=np.linalg.svd(V.T,full_matrices=False); rank=np.sum(s>s[0]*.035)
    P=v[:rank].T@v[:rank]; A=abs(P-np.diag(np.diag(P)))
    num,lab=connected_components(A>.09,directed=False)
    groups=[V[lab==a] for a in range(num) if sum(lab==a)>=3]
    if len(groups)!=k: raise ValueError(f'groups {len(groups)} rank {d}')
    # dual subspaces: project orthogonal to all other groups
    bases=[]; cs=[]
    for a in range(k):
        other=np.concatenate([g for b,g in enumerate(groups) if b!=a]); _,s,v=np.linalg.svd(other,full_matrices=True); B=v[np.sum(s>s[0]*.06):].T
        if B.shape[1]!=n-1: raise ValueError('subspace')
        c,_=kmeans2(z@B,n,iter=50,minit='++',seed=42); bases.append(B); cs.append(c)
    return mu,W,bases,cs

def run():
 rows=[]
 for condition in ['orthogonal','oblique','noise','tanh','tanh_inverse']:
  for seed in range(5):
   t=time.perf_counter(); rng=np.random.default_rng(seed); n=5; ids=np.indices((n,)*4).reshape(4,-1).T; raw=np.eye(n)[ids].reshape(-1,20); Q=np.linalg.qr(rng.normal(size=(20,20)))[0]; R=np.linalg.qr(rng.normal(size=(20,20)))[0]; A=Q if condition=='orthogonal' else Q@np.diag(np.linspace(.5,2,20))@R; x=raw@A
   if condition in ['tanh','tanh_inverse']: x=np.tanh(x)
   if condition in ['noise','tanh','tanh_inverse']: x+=rng.normal(0,.005,x.shape)
   if condition=='tanh_inverse': x=np.arctanh(np.clip(x,-.999,.999))
   p=rng.permutation(4); a=rng.normal(size=(n,2))@rng.normal(size=(2,n)); b=rng.normal(size=(n,2))@rng.normal(size=(2,n)); y=a[ids[:,p[0]],ids[:,p[1]]]*b[ids[:,p[2]],ids[:,p[3]]]; y/=np.sqrt(np.mean(y*y)); u=rng.random(len(y)); tr=u<.45; va=(u>=.45)&(u<.65); te=u>=.65
   try:
    
    for cut in [1.15,1.25,1.35,1.45]:
     try: mu,W,bs,cs=recover(x[tr],cut=cut); break
     except ValueError: continue
    else: raise ValueError("no grouping")
    z=(x-mu)@W; codes=np.stack([cdist(z@B,c).argmin(1) for B,c in zip(bs,cs)],1); shape=(n,)*4; Y=np.zeros(shape); M=np.zeros(shape,bool); Y[tuple(codes[tr].T)]=y[tr]; M[tuple(codes[tr].T)]=True; candidates=[]
    for perm in [(0,1,2,3),(0,2,1,3),(0,3,1,2)]:
     yy=Y.transpose(perm).reshape(n*n,n*n); mm=M.transpose(perm).reshape(n*n,n*n); zz,_=fit(yy,mm,1,500,inner=2,n=n); pred=zz.reshape(shape).transpose(np.argsort(perm))[tuple(codes.T)]; candidates.append((np.sqrt(np.mean((pred[va]-y[va])**2)),np.sqrt(np.mean((pred[te]-y[te])**2))))
    err,test=min(candidates); rows.append([condition,seed,err,test,time.perf_counter()-t,'ok'])
   except ValueError as e: rows.append([condition,seed,'','',time.perf_counter()-t,str(e)])
   print(rows[-1],flush=True)
 with open('/mnt/data/robust_activity.tsv','w') as f:
  w=csv.writer(f,delimiter='\t'); w.writerow(['condition','seed','validation_rmse','test_rmse','seconds','status']);w.writerows(rows)
if __name__=='__main__':run()
