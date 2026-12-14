"""Discover rotated nested subspaces from multiple unlabelled covariance environments.
Conditional and standalone description-cost proxies; direct regression, not wake/sleep.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv, numpy as np
from pathlib import Path
D=8; I=np.eye(D); ij=np.triu_indices(D); B=[]
for i,j in zip(*ij):
    a=np.zeros((D,D)); a[i,j]=a[j,i]=1 if i==j else 1/np.sqrt(2); B.append(a)
B=np.array(B); Q=len(B)

def covariances(rng,U):
    out=[]
    for sizes in ([2]*4,[2]*4,[4]*2,[4]*2):
        A=np.zeros((D,D)); k=0
        for s in sizes:
            a=rng.normal(size=(s,s)); a=a@a.T/s+.3*np.eye(s); A[k:k+s,k:k+s]=a;k+=s
        out.append(U@A@U.T)
    return out

def projectors(Cs,k,rng):
    # Approximate symmetric commutant; random linear combination splits its eigenspaces.
    Cs=[(c-np.trace(c)/D*I)/max(np.linalg.norm(c-np.trace(c)/D*I),1e-12) for c in Cs]
    A=np.concatenate([(c@B-B@c).reshape(Q,-1).T for c in Cs]); _,s,v=np.linalg.svd(A,full_matrices=False)
    if k==1:return [I]
    # Search random combinations, split by largest eigengaps; no knowledge of block dimensions.
    best=None
    for _ in range(24):
        M=np.einsum('i,ijk->jk',rng.normal(size=k)@v[-k:],B); w,V=np.linalg.eigh(M)
        cuts=np.sort(np.argsort(np.diff(w))[-(k-1):]+1); groups=np.split(V,cuts,axis=1)
        P=[g@g.T for g in groups]; err=sum(np.linalg.norm(c@p-p@c)**2 for c in Cs for p in P)
        if best is None or err<best[0]:best=(err,P)
    return best[1]

def infer_k(Cs,bb):
    q=len(bb); d=bb.shape[1]; A=np.concatenate([(c@bb-bb@c).reshape(q,-1).T for c in Cs]);s=np.linalg.svd(A,compute_uv=False)[::-1];
    # Ignore the inevitable identity null direction; use strongest resolvable gap.
    ks=np.arange(2,min(d,5)); gaps=s[ks]/np.maximum(s[ks-1],1e-12); j=np.argmax(gaps)
    return int(ks[j]) if gaps[j]>2 else 1

def nested(Cs,rng,auto=False):
    coarse=projectors(Cs,infer_k(Cs,B) if auto else 2,rng); fine=[]
    for p in coarse:
        w,V=np.linalg.eigh(p); U=V[:,w>.5]; d=U.shape[1]
        if d<2:continue
        # Restrict first two operators to each learned coarse subspace.
        bb=[]
        for i,j in zip(*np.triu_indices(d)):
            a=np.zeros((d,d));a[i,j]=a[j,i]=1 if i==j else 1/np.sqrt(2);bb.append(a)
        bb=np.array(bb); q=len(bb); cc=[U.T@c@U for c in Cs[:2]]
        A=np.concatenate([(c@bb-bb@c).reshape(q,-1).T for c in cc]);_,_,v=np.linalg.svd(A,full_matrices=False)
        k=infer_k(cc,bb) if auto and d>=3 else (1 if auto else 2)
        if k==1:continue
        best=None
        for _ in range(12):
            w,V=np.linalg.eigh(np.einsum('i,ijk->jk',rng.normal(size=k)@v[-k:],bb));cut=np.sort(np.argsort(np.diff(w))[-(k-1):]+1)
            ps=[U@g@g.T@U.T for g in np.split(V,cut,axis=1)]
            e=sum(np.linalg.norm(c@p-p@c)**2 for c in Cs[:2] for p in ps)
            if best is None or e<best[0]:best=(e,ps)
        fine+=best[1]
    return coarse,fine

def feat(X,M):return np.einsum('ni,kij,nj->nk',X,np.array(M),X,optimize=True)
def fit_path(A,y,V,z,T,truth,costs,groups,fees):
    # Fit each support jointly; penalise numerical coefficients and discrete structural choices.
    mu=A.mean(0);sd=A.std(0).clip(1e-8); A=(A-mu)/sd; V=(V-mu)/sd; T=(T-mu)/sd; ym=y.mean(); y=y-ym
    G=A.T@A; h=A.T@y; y2=y@y; n=len(y); out=[]
    for lam in (0.25,1.,4.):
        sel=[]; used=set(); bits=0.; loss=y2; coef=np.empty(0); best=(np.mean((z-ym)**2),np.mean((truth-ym)**2),0,0.)
        for _ in range(min(16,A.shape[1])):
            if sel:
                R=np.linalg.inv(G[np.ix_(sel,sel)]+1e-6*np.eye(len(sel))); res=h-G[:,sel]@coef; diag=G.diagonal()-np.einsum('ij,ij->i',G[:,sel]@R,G[:,sel]);
            else:res=h.copy();diag=G.diagonal().copy()
            gain=res**2/np.maximum(diag,1e-8); delta=np.array([costs[j]+(0 if groups[j] in used else fees.get(groups[j],0)) for j in range(len(h))]); score=gain-lam*delta*max(loss/n,.02);score[sel]=-np.inf; j=int(np.argmax(score))
            if score[j]<=1e-9:break
            sel.append(j);used.add(groups[j]);bits+=delta[j];coef=np.linalg.solve(G[np.ix_(sel,sel)]+1e-6*np.eye(len(sel)),h[sel]);loss=max(y2-h[sel]@coef,0)
            va=np.mean((V[:,sel]@coef+ym-z)**2); te=np.mean((T[:,sel]@coef+ym-truth)**2)
            if va<best[0]:best=(va,te,len(sel),bits)
        out.append(best)
    return min(out,key=lambda a:a[0])

def ridge(A,y,V,z,T,t):
    mu=A.mean(0);sd=A.std(0).clip(1e-8);A=(A-mu)/sd;V=(V-mu)/sd;T=(T-mu)/sd;ym=y.mean();G=A.T@A;h=A.T@(y-ym);out=[]
    for l in (.01,.1,1,10,30,100,300):
        w=np.linalg.solve(G+l*np.eye(A.shape[1]),h);out.append((np.mean((V@w+ym-z)**2),np.mean((T@w+ym-t)**2),len(w),float('nan')))
    return min(out,key=lambda a:a[0])

def run(seed,noise,n_u):
    rng=np.random.default_rng(seed); U=np.linalg.qr(rng.normal(size=(D,D)))[0]; Cs0=covariances(rng,U); Cs=[np.cov(rng.multivariate_normal(np.zeros(D),c,n_u),rowvar=False) for c in Cs0]
    co,fi=nested(Cs,rng); ac,af=nested(Cs,np.random.default_rng(seed+312),True); flat=projectors(Cs[:2],4,rng); _,pca=np.linalg.eigh(sum(Cs)); pc=[pca[:,i:i+1]@pca[:,i:i+1].T for i in range(D)]
    trueco=[U[:,i:i+4]@U[:,i:i+4].T for i in (0,4)];truefi=[U[:,i:i+2]@U[:,i:i+2].T for i in range(0,D,2)]
    sim=lambda ps,qs:np.mean([max(np.trace(p@q)/np.sqrt(np.trace(p)*np.trace(q)) for p in ps) for q in qs])
    X,V,T=[rng.normal(size=(n,D)) for n in (80,160,3000)]; a,v,t=[feat(x,B) for x in (X,V,T)]; rows=[]
    for task in ('coarse','nested','local','dense'):
        local=.7*B[1]-.6*B[12]; M={'coarse':trueco[0]-.6*trueco[1], 'nested':trueco[0]-.6*trueco[1]+.9*truefi[2]+local,'local':local,'dense':np.einsum('i,ijk->jk',rng.normal(size=Q),B)}[task]; M=M/np.linalg.norm(M)/np.sqrt(2)
        y,z,truth=[feat(x,[M])[:,0] for x in (X,V,T)]; y+=rng.normal(0,noise,len(y));z+=rng.normal(0,noise,len(z))
        # A supervised eigenbasis control, discovered from ridge on the same labels.
        aa=a-a.mean(0); coef=np.linalg.solve(aa.T@aa+10*np.eye(Q),aa.T@(y-y.mean()));_,W=np.linalg.eigh(np.einsum('i,ijk->jk',coef,B));sup=[W[:,i:i+1]@W[:,i:i+1].T for i in range(D)]
        def record(name,r):rows.append((seed,noise,n_u,task,name,round(np.sqrt(r[1]),6),r[2],round(r[3],3),round(sim(co,trueco),4),round(sim(fi,truefi),4)))
        results=[]
        r=ridge(a,y,v,z,t,truth);record('ridge',r);results.append(r)
        for name,ps,labels,fee in [('raw',[],[],{}),('pca_cond',pc,['pca']*D,{'pca':4}),('supervised_cond',sup,['sup']*D,{'sup':4}),('flat_cond',flat,['flat']*len(flat),{'flat':4}),('auto_cond',ac+af,['co']*len(ac)+['fi']*len(af),{'co':4,'fi':4}),('nested_cond',co+fi,['co']*len(co)+['fi']*len(fi),{'co':4,'fi':4}),('nested_code',co+fi,['co']*len(co)+['fi']*len(fi),{'co':64,'fi':96}),('oracle',trueco+truefi,['oracle']*6,{'oracle':4})]:
            mats=list(B)+ps; fs=[feat(x,mats) for x in (X,V,T)];cost=[np.log2(Q)+.5*np.log2(len(X))]*Q+[np.log2(max(2,len(ps)))+.5*np.log2(len(X))]*len(ps); groups=['raw']*Q+labels
            r=fit_path(fs[0],y,fs[1],z,fs[2],truth,cost,groups,fee);record(name,r)
            if name not in ('oracle','nested_code'):results.append(r)
        record('gated',min(results,key=lambda r:r[0]))
    return rows

if __name__=='__main__':
    path=Path(__file__).with_suffix('.tsv')
    with path.open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow('seed noise unlabelled task method rmse coefficients cost_proxy coarse_similarity fine_similarity'.split())
        for n in (200,2000):
            for noise in (.3,1.2):
                for seed in range(8):w.writerows(run(seed,noise,n))
