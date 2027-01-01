"""Finite-horizon rank-one edit of every selected shared term, separately.
Use Gram matrices to measure trajectory changes without storing the full five-
dimensional trial-by-edit array. Compare a subset to independent sparse rollouts.
"""
from propagation import rollout
from maps import RESULTS,get_terms,decode,annotations
from scipy.sparse import csr_matrix
import numpy as np
from pathlib import Path
import argparse,json,csv

def sparse(rows,n):
    x=[[z,i,b] for z,t in enumerate(rows) for i,b in t]
    a,i,b=zip(*x)
    return csr_matrix((np.asarray(b,float),(a,i)),shape=(len(rows),n))

def scores(A,U,V,states,src,obs,ref,verify):
    # A' = A - V[t,:]^T U[t,:]. Input and output basis matrices are D and C.
    n=A.shape[0]
    T=len(states)-1
    q=[];p=[];imp=[]
    left=np.eye(n)[:,obs]
    right=V.T.toarray()
    for s in range(T):
        r=U@states[s]
        for j in range(s):
            r-=imp[s-1-j][:,None]*q[j]
        q.append(r)                             # U A'^s D
        p.append(V@left)                        # (C A^s V^T)^T
        imp.append(np.asarray(U.multiply(right.T).sum(axis=1)).ravel())
        if s<T-1:
            left=A.T@left
            right=A@right
    # At each time k+1 the difference is -sum_{s=0}^k p[k-s]^T q[s].
    def gram(seq):
        g=np.stack(seq,axis=1)
        return g@g.transpose(0,2,1)
    pp=gram(p);qq=gram(q)
    by_step=np.stack([(pp[:,k::-1,k::-1]*qq[:,:k+1,:k+1]).sum(axis=(1,2)) for k in range(T)],axis=1)
    assert by_step.min()>=-1e-22
    for t in verify:
        B=A-V.getrow(t).T@U.getrow(t)
        direct=rollout(B,states[0],T)
        diff=np.stack([d[obs] for d in direct[1:]])-ref
        np.testing.assert_allclose((diff**2).sum((1,2)),by_step[t],rtol=1e-9,atol=1e-23)
    return np.sqrt(np.maximum(by_step.sum(1),0)/(ref**2).sum())

def run(folder,dest):
    model=decode((RESULTS/'fly_selected.cgm').read_bytes())
    assert model.transposed
    ids=model.ids;n=len(ids)
    w=model.adjacency().astype(float)
    a=annotations(folder,ids,'fly')
    c=np.array([b[0] for b in a])
    src=np.where(c=='sensory')[0];obs=np.where(np.isin(c,['DN-VNC','DN-SEZ']))[0]
    us,vs=zip(*get_terms(model))
    u=sparse(us,n)
    v=sparse(vs,n)
    dv=sparse([[(i,g-b),(j,b-g)] for (i,g),(j,b) in vs],n)
    data=[]
    for i,((j,h),(k,g)) in enumerate(vs):
        data.append(dict(term=i,receiver_a=ids[j],receiver_b=ids[k],class_a=c[j],class_b=c[k],
                     gain_a=h,gain_b=g,sources=len(us[i]),contacts=(h+g)*sum(x for _,x in us[i])))
    summary={}
    rng=np.random.default_rng(270116)
    verify=[2,7,21,*map(int,rng.choice(len(us),10,replace=False))]
    for h,key in enumerate(['receiver','sender']):
        d=np.maximum(w.sum(h),1)
        A=csr_matrix(w.T/(d[:,None] if h==0 else d[None,:]))
        states=rollout(A,np.eye(n)[:,src],8)
        ref=np.stack([r[obs] for r in states[1:]])
        U=u if h==0 else u.multiply(1/d).tocsr()
        for mode,b in [('remove',v),('swap',dv)]:
            V=b.multiply(1/d).tocsr() if h==0 else b
            r=scores(A,U,V,states,src,obs,ref,verify)
            name=key+'_'+mode
            order=np.argsort(-r,kind='stable')
            for t in order:
                data[t][name]=float(r[t])
            summary[name]=dict(above_1e_12=int(np.sum(r>1e-12)),
                median=float(np.median(r)),p95=float(np.quantile(r,.95)),
                maximum=float(r.max()),highest=list(map(int,order[:10])),
                rank={str(j):int(np.count_nonzero(r>r[j]))+1 for j in [2,7,21]})
            print(name,summary[name],flush=True)
    with (dest/'sensitivity.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(data)
    (dest/'sensitivity.json').write_text(json.dumps(dict(verify=verify,stats=summary),indent=2)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('dest',type=Path)
    args=ap.parse_args()
    run(args.folder,args.dest)
