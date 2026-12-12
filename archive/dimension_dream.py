import numpy as np
import csv, argparse
from scipy.linalg import qr

def run(seed):
    rng=np.random.default_rng(seed); d=12; n=70
    a,b=np.linalg.qr(rng.normal(size=(d,2)))[0].T
    X=rng.normal(size=(n,d)); y=(X@a)*(X@b)
    # Memory contains only these input-output pairs; true function used for evaluation only.
    T=rng.normal(size=(4096,d)); truth=(T@a)*(T@b)
    W=rng.normal(size=(d,512)); W/=np.linalg.norm(W,axis=0)
    A=(X@W)**2; scale=np.linalg.norm(A,axis=0); A/=scale
    rows=[]
    for method in ['random','dimension','error','hybrid']:
        R=A.copy(); selected=[]; residual=y.copy(); order=rng.permutation(A.shape[1]); basis=[]
        for k in range(1,65):
            norms=np.linalg.norm(R,axis=0); corr=np.abs(R.T@residual)/np.maximum(norms,1e-12)
            if method=='random': j=order[k-1]
            else:
                score=norms if method=='dimension' else corr if method=='error' else norms*corr
                score[selected]=-np.inf; j=np.argmax(score)
            selected.append(j); q=R[:,j]/max(norms[j],1e-12); basis.append(q); R-=np.outer(q,q@R); residual-=q*(q@residual)
            if k not in [8,16,32,64]: continue
            c=np.linalg.lstsq(A[:,selected],y,rcond=1e-9)[0]/scale[selected]
            Q=(W[:,selected]*c)@W[:,selected].T
            s,U=np.linalg.eigh(Q); ix=np.argsort(-abs(s));s=s[ix];U=U[:,ix]
            def pred(Z,P):return np.einsum('ni,ij,nj->n',Z,P,Z)
            # Collapse without using test data; require <= 2% relative replay RMSE.
            tol=.02*np.linalg.norm(y)/np.sqrt(n)
            for rank in range(1,d+1):
                P=(U[:,:rank]*s[:rank])@U[:,:rank].T
                err=np.sqrt(np.mean((pred(X,P)-y)**2))
                if err<=tol:break
            sv=np.linalg.svd(A[:,selected],compute_uv=False)
            logdet=np.log1p(sv**2).sum()
            rows.append([seed,method,k,rank,rank*(d+1),err,np.sqrt(np.mean((pred(T,P)-truth)**2)),logdet,int(err<=tol)])
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=20);p.add_argument('--output',default='dimension_results.tsv');args=p.parse_args()
    with open(args.output,'w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['seed','method','recruited','rank','parameters','replay_rmse','test_rmse','logdet','accepted'])
        for i in range(args.seeds):w.writerows(run(i))
