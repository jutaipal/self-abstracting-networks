"""Raw-input cascade: learned linear, bilinear and trilinear primitives.
All methods have supplied context labels and the same raw observations."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np
import csv
from pathlib import Path
D=10; J=16; R=2; N=6000; SEEDS=range(68200,68210)
RIDGES=(.001,.03,.3,1.,3.,10.,30.)

def top(c,r):
    return np.linalg.eigh(c)[1][:,-r:]

def sample(rng,theta,p,n):
    g=rng.choice(J,n,p=p); out=[]
    for j in range(J):
        x,z,w=rng.normal(size=(3,np.sum(g==j),D)); u,v,T=theta[j]
        y=x@u+np.einsum('ni,ij,nj->n',x,v,z)+np.einsum('ni,ijk,nj,nk->n',x,T,z,w)+rng.normal(size=len(x))
        out.append((x,z,w,y))
    return out

def moments(data):
    return [(x.T@y/max(1,len(y)),np.einsum('n,ni,nj->ij',y,x,z,optimize=True)/max(1,len(y)),np.einsum('n,ni,nj,nk->ijk',y,x,z,w,optimize=True)/max(1,len(y)),len(y)) for x,z,w,y in data]

def cov(mats,weights):
    return sum(a*(m@m.T) for a,m in zip(weights,mats))

def basis_pair(ms,u,weights):
    q=[u@v for _,v,_,_ in ms]; t=[np.einsum('i,ijk->jk',u,T) for _,_,T,_ in ms]
    return q,t,top(cov([v[:,None] for v in q],weights),R)

def features(d,u,v,w):
    x,z,t,y=d; a=x@u; b=z@v; c=t@w
    return np.column_stack((a,a[:,None]*b,(a[:,None,None]*b[:,:,None]*c[:,None,:]).reshape(len(a),-1))),y

def fit_bank(A,B,bank):
    out=[]; risk=[]
    for a,b,(u,v,w) in zip(A,B,bank):
        X,y=features(a,u,v,w); Z,z=features(b,u,v,w)
        G=X.T@X; h=X.T@y; I=np.eye(len(h));
        beta=np.stack([np.linalg.solve(G+l*I,h) for l in RIDGES]); scores=np.mean((Z@beta.T-z[:,None])**2,axis=0)
        l=RIDGES[int(np.argmin(scores))]; out.append(np.linalg.solve(G+Z.T@Z+l*I,h+Z.T@z)); risk.append(float(np.min(scores)))
    return out,np.array(risk)

def population(theta,bank,heads,p):
    e=[]; te=[]
    for (a,b,C),(u,v,w),h in zip(theta,bank,heads):
        q=h[1:1+v.shape[1]]; M=h[1+v.shape[1]:].reshape(v.shape[1],w.shape[1]);
        t=np.einsum('i,jk->ijk',u,v@M@w.T)
        te.append(np.sum((C-t)**2));e.append(np.sum((a-u*h[0])**2)+np.sum((b-np.outer(u,v@q))**2)+te[-1])
    return np.dot(p,e),np.dot(p,te),np.mean(np.array(te)[J//2:])

def run(seed,alpha,case,raw=False):
    rng=np.random.default_rng(seed); p=np.arange(1,J+1,dtype=float)**(-alpha);p/=p.sum()
    u=rng.normal(size=D);u/=np.linalg.norm(u); V=np.linalg.qr(rng.normal(size=(D,R)))[0];W=np.linalg.qr(rng.normal(size=(D,R)))[0]
    theta=[]; private=[]; null=[]
    for j in range(J):
        q=rng.normal(size=R);q=q/np.linalg.norm(q)*1.5; M=rng.normal(size=(R,R));M=M/np.linalg.norm(M)*1.2
        priv=(case=='private' and j>=4 and j%3==0); nul=(j>=4 and j%5==0); private.append(priv);null.append(nul)
        v,w=V,W
        if priv: v=np.linalg.qr(rng.normal(size=(D,R)))[0];w=np.linalg.qr(rng.normal(size=(D,R)))[0]
        if nul:M*=0
        theta.append((u*1.1,np.outer(u,v@q),np.einsum('i,jk->ijk',u,v@M@w.T)))
    A,B,C=[sample(rng,theta,p,N) for _ in range(3)];ms=moments(A); weights=np.array([m[3] for m in ms],float);weights/=weights.sum()
    a=sum(m[0]*n for m,n in zip(ms,weights)); uh=a/np.linalg.norm(a)
    q,t,vp=basis_pair(ms,uh,weights)
    # Chain: pair evidence -> shared z directions -> triple evidence -> w directions.
    ws=top(cov([T.T@vp for T in t],weights),R)
    # One-shot triple-only subspace, without using pair evidence for z.
    vt=top(cov(t,weights),R);wt=top(cov([T.T for T in t],weights),R)
    # Joint moment-factorisation: maximize summed projected pair/triple energy.
    # Use two starts; select by the same moment objective, not validation/test.
    def joint(v,w):
        for _ in range(20):
            v=top(cov([np.column_stack((z,T@w)) for z,T in zip(q,t)],weights),R)
            w=top(cov([T.T@v for T in t],weights),R)
        score=sum(h*(np.sum((v.T@z)**2)+np.sum((v.T@T@w)**2)) for h,z,T in zip(weights,q,t))
        return score,v,w
    _,vj,wj=max([joint(vp,ws),joint(vt,wt)],key=lambda x:x[0])
    # Unrestricted local direction proposals, then equal-width heads.
    local=[]
    for z,T in zip(q,t):
        v=top(np.outer(z,z)+T@T.T,R); w=top(T.T@v@v.T@T,R);local.append((uh,v,w))
    banks={'local':local,'triple_only':[(uh,vt,wt)]*J,'cascade':[(uh,vp,ws)]*J,'joint_moments':[(uh,vj,wj)]*J,'oracle':[(u,V,W)]*J}
    if raw:
        from raw_joint import joint_banks
        banks['joint_raw']=joint_banks(A,B,uh,[(vp,ws),(vt,wt)])
    # Same shared u and known width; independent private fallback selected on B.
    fits={k:fit_bank(A,B,b) for k,b in banks.items()}
    for k in ('cascade','joint_moments')+ (('joint_raw',) if raw else ()):
        shared=banks[k]; sh,shv=fits[k]; lh,lv=fits['local']; ix=lv<shv
        banks[k+'_adaptive']=[local[j] if ix[j] else shared[j] for j in range(J)];fits[k+'_adaptive']=([lh[j] if ix[j] else sh[j] for j in range(J)],np.minimum(lv,shv))
    rows=[]
    for name,b in banks.items():
        h,_=fits[name];risk,triple,tail=population(theta,b,h,p)
        mse=sum(np.sum((features(c,*basis)[0]@w-c[-1])**2) for c,basis,w in zip(C,b,h))/sum(len(c[-1]) for c in C)
        rows.append(dict(seed=seed,alpha=alpha,case=case,method=name,risk=risk,triple_risk=triple,tail_triple=tail,test_mse=mse,anchor_alignment=float((u@uh)**2)))
    return rows

if __name__=='__main__':
    rows=[r for alpha in (0.,1.3,2.) for case in ('shared','private') for seed in SEEDS for r in run(seed,alpha,case)]
    path=Path(__file__).parent
    with (path/'runs.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');w.writeheader();w.writerows(rows)
    for alpha in (0.,1.3,2.):
        for case in ('shared','private'):
            for method in dict.fromkeys(r['method'] for r in rows):
                g=[r for r in rows if (r['alpha'],r['case'],r['method'])==(alpha,case,method)]
                print(alpha,case,method,*[round(np.mean([r[k] for r in g]),5) for k in ('risk','triple_risk','tail_triple','test_mse','anchor_alignment')],sep='\t')
