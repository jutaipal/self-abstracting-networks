import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.stats import chi2
import argparse,csv

def orth(rng,d,k):
    return np.linalg.qr(rng.normal(size=(d,k)),mode='reduced')[0]

def bh(p,q=.05):
    i=np.argsort(p); good=np.flatnonzero(p[i]<=q*np.arange(1,len(p)+1)/len(p)); out=np.zeros(len(p),bool)
    if len(good): out[i[:good[-1]+1]]=True
    return out

def run(seed,d=128,m=1200,depth=3):
    rng=np.random.default_rng(seed); U=orth(rng,d,3); Uh=U.copy(); rows=[]
    for level in range(depth):
        k=[3,4,2][level%3]; V=orth(rng,d,k)
        # Unknown memberships; arbitrary coefficients in previous true subspace.
        a=rng.normal(size=(m,U.shape[1])); a/=np.linalg.norm(a,axis=1,keepdims=True)
        parents=a@U.T
        labels=rng.choice(3,m,p=[.70,.10,.20]) # shared, private, null
        j=rng.integers(k,size=m); b=V[:,j].T.copy()
        priv=rng.normal(size=(m,d)); priv-=priv@V@V.T; priv/=np.linalg.norm(priv,axis=1,keepdims=True)
        b[labels==1]=priv[labels==1]
        lam=60*(1+np.arange(m)/120)**(-.65); rng.shuffle(lam); lam[labels==2]=0
        r=Uh.shape[1]
        if not r: break
        projected=parents@Uh
        signal=np.sqrt(lam)[:,None,None]*b[:,:,None]*projected[:,None,:]
        X=signal+rng.normal(size=signal.shape); Y=signal+rng.normal(size=signal.shape)
        # concatenate every task, including null/private; no labels or rank given
        stack=X.transpose(1,0,2).reshape(d,m*r); n=m*r
        C=stack@stack.T; vals,vecs=np.linalg.eigh(C)
        # Gaussian null upper bound P(||Z||>sqrt(n)+sqrt(d)+t)<=exp(-t*t/2)
        threshold=(np.sqrt(n)+np.sqrt(d)+np.sqrt(2*np.log(100)))**2
        Vh=vecs[:,vals>threshold]
        kh=Vh.shape[1]
        scores={'parent_only':chi2.sf(np.sum(Y*Y,axis=(1,2)),d*r)}
        if kh:
            Yp=np.einsum('dk,mdr->mkr',Vh,Y,optimize=True)
            scores['learned_both']=chi2.sf(np.sum(Yp*Yp,axis=(1,2)),kh*r)
            # complementary test: energy outside learned child subspace
            residual=np.maximum(0,np.sum(Y*Y,axis=(1,2))-np.sum(Yp*Yp,axis=(1,2)))
            scores['outside_child']=chi2.sf(residual,(d-kh)*r)
        else:
            scores['learned_both']=np.ones(m); scores['outside_child']=scores['parent_only']
        # same incoming projected observations; oracle child subspace
        Yo=np.einsum('dk,mdr->mkr',V,Y,optimize=True)
        scores['oracle_child']=chi2.sf(np.sum(Yo*Yo,axis=(1,2)),k*r)
        # This is a comparator that does not depend on learned parent/child; exact marginal full-matrix energy law, not same noise realization.
        from scipy.stats import ncx2
        full_rng=np.random.default_rng(seed*1000+level+100000)
        scores['full_matrix']=chi2.sf(ncx2.rvs(d*d,lam,random_state=full_rng),d*d)
        overlap=np.linalg.norm(V.T@Vh,'fro')**2/k
        # strongest and weakest quartiles among shared edges by actual noncentrality
        shared=labels==0; private=labels==1; null=labels==2
        cutoff=np.quantile(lam[shared],.25); weak=shared&(lam<=cutoff)
        for method,p in scores.items():
            hit=bh(p); rows.append(dict(seed=seed,layer=level+1,true_rank=k,learned_rank=kh,alignment=overlap,method=method,shared_recall=hit[shared].mean(),weak_recall=hit[weak].mean(),private_recall=hit[private].mean(),null_selected=int(hit[null].sum()),fdp=(hit&null).sum()/max(1,hit.sum())))
        U,Uh=V,Vh
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--reps',type=int,default=20);p.add_argument('--seed',type=int,default=4200);p.add_argument('--out',default='ungrouped_abstraction.tsv');a=p.parse_args(); rows=[]
    for seed in range(a.seed,a.seed+a.reps):rows.extend(run(seed))
    with open(a.out,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    for layer in range(1,4):
        for method in sorted({x['method'] for x in rows}):
            z=[x for x in rows if x['layer']==layer and x['method']==method];
            print(layer,method,len(z),*(round(np.mean([x[k] for x in z]),4) for k in ['learned_rank','alignment','shared_recall','weak_recall','private_recall','null_selected','fdp']))
