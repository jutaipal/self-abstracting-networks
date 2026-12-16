"""Actual quadratic neural graph rewrite; new compositions in held-out gates.
Synthetic IID whitened inputs, supplied gates, no supplied shared directions/rank.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import torch
from scipy.stats import t as tdist

torch.set_num_threads(1)
DT=torch.float64

def sample(rng, mats, n, sigma):
    x=rng.normal(size=(len(mats),n,mats.shape[1]))
    y=np.einsum('gni,gij,gnj->gn',x,mats,x)-np.trace(mats,axis1=1,axis2=2)[:,None]
    return x,y+rng.normal(size=y.shape)*sigma[:,None]

def eigseed(x,y,k):
    m=np.einsum('gni,gn,gnj->gij',x,y,x)/x.shape[1]
    s,v=np.linalg.eigh(m); ids=np.argsort(-np.abs(s),axis=1)[:,:k]
    return np.take_along_axis(v,ids[:,None,:],axis=2).transpose(0,2,1),np.take_along_axis(s,ids,axis=1)/np.sqrt(2)

def local_train(A,B,k,steps=200,seed=0,spectral=False):
    x,y=map(torch.tensor,A); xv,yv=map(torch.tensor,B)
    g,n,d=x.shape; gen=torch.Generator().manual_seed(seed)
    if spectral:
        u,b=eigseed(*A,k); u=torch.tensor(u); b=torch.tensor(b)
    else:
        u=torch.randn(g,k,d,generator=gen,dtype=DT); b=.2*torch.randn(g,k,generator=gen,dtype=DT)
    u.requires_grad_();b.requires_grad_();opt=torch.optim.Adam([u,b],lr=.035)
    def forward(xx):
        v=torch.nn.functional.normalize(u,dim=-1)
        h=(torch.einsum('gnd,gkd->gnk',xx,v)**2-1)/math.sqrt(2)
        return torch.einsum('gnk,gk->gn',h,b)
    best=np.full(g,np.inf); U=np.zeros((g,k,d)); W=np.zeros((g,k))
    for it in range(steps+1):
        if it%10==0:
            with torch.no_grad():
                e=((forward(xv)-yv)**2).mean(1).numpy();sel=e<best
                best[sel]=e[sel];U[sel]=torch.nn.functional.normalize(u,dim=-1).numpy()[sel];W[sel]=b.numpy()[sel]
        if it<steps:
            opt.zero_grad(); ((forward(x)-y)**2).mean().backward();opt.step()
    return U,W

def matrices(u,b):return np.einsum('gk,gki,gkj->gij',b,u,u)/np.sqrt(2)

def pred(x,m):return np.einsum('ni,ij,nj->n',x,m,x)-np.trace(m)

def losses(data,m):return np.mean([(pred(x,a)-y)@ (pred(x,a)-y)/len(y) for x,y,a in zip(*data,m)])

def cluster(U,W,cut):
    # One trained unit per context; no access to true directions or rank.
    u=U[:,0,:];b=np.abs(W[:,0]);left=set(range(len(u)));groups=[]
    while left:
        ids=sorted(left);sim=np.abs(u[ids]@u[ids].T)
        deg=((sim>=cut)&(b[ids][None,:]>=.45)).sum(1)
        j=ids[int(np.argmax(deg))]; group=[i for i in ids if abs(u[j]@u[i])>=cut and b[i]>=.45]
        if j not in group: group=[j]
        if len(group)<2:group=[j]
        center=np.sum((b[group]*np.sign(u[group]@u[j]))[:,None]*u[group],axis=0)
        center=center/max(np.linalg.norm(center),1e-12)
        groups.append((group,center));left.difference_update(group)
    return groups

def refit_groups(groups,A,B,steps=100):
    # Actual shared parameter graph: one trainable direction per cluster.
    x,y=map(torch.tensor,A); xv,yv=map(torch.tensor,B);g=x.shape[0]
    ids=np.empty(g,dtype=int)
    for j,(idx,_) in enumerate(groups):ids[idx]=j
    ii=torch.tensor(ids);u=torch.tensor(np.stack([c for _,c in groups]),requires_grad=True)
    b=torch.tensor([np.sum(((A[0][i]@groups[ids[i]][1])**2-1)*A[1][i])/max(np.sum(((A[0][i]@groups[ids[i]][1])**2-1)**2),1e-9)*np.sqrt(2) for i in range(g)],requires_grad=True)
    opt=torch.optim.Adam([u,b],lr=.015);best=np.inf
    for it in range(steps+1):
        v=torch.nn.functional.normalize(u,dim=-1)[ii]
        def f(xx):return ((torch.einsum('gnd,gd->gn',xx,v)**2-1)/math.sqrt(2))*b[:,None]
        if it%5==0:
            with torch.no_grad():
                e=((f(xv)-yv)**2).mean().item()
                if e<best:best=e;bank=torch.nn.functional.normalize(u,dim=-1).detach().numpy().copy();coef=b.detach().numpy().copy()
        if it<steps:
            opt.zero_grad();((f(x)-y)**2).mean().backward();opt.step()
    return bank,coef,ids,best

def basis(u,d):
    if len(u)==0:return np.empty((d,0))
    _,s,v=np.linalg.svd(u,full_matrices=False);return v[s>1e-8].T

def joint_train(A,B,r,seed):
    # Conventional shared network trained from scratch, plus one private unit per gate.
    x,y=map(torch.tensor,A);xv,yv=map(torch.tensor,B);g,_,d=x.shape
    gen=torch.Generator().manual_seed(seed)
    u=torch.randn(r,d,generator=gen,dtype=DT,requires_grad=True);v=torch.randn(g,1,d,generator=gen,dtype=DT,requires_grad=True)
    b=(.2*torch.randn(g,r+1,generator=gen,dtype=DT)).requires_grad_();opt=torch.optim.Adam([u,v,b],lr=.03);best=np.inf
    def f(xx):
        h=torch.einsum('gnd,kd->gnk',xx,torch.nn.functional.normalize(u,dim=-1))
        p=torch.einsum('gnd,gkd->gnk',xx,torch.nn.functional.normalize(v,dim=-1))
        return torch.einsum('gnk,gk->gn',(torch.cat((h,p),2)**2-1)/math.sqrt(2),b)
    for it in range(241):
        if it%10==0:
            with torch.no_grad():
                e=((f(xv)-yv)**2).mean().item()
                if e<best:best=e;bank=torch.nn.functional.normalize(u,dim=-1).detach().numpy().copy()
        if it<240:
            opt.zero_grad();((f(x)-y)**2).mean().backward();opt.step()
    return basis(bank,d)

def poly(x,Q):
    z=x@Q;r=Q.shape[1];i,j=np.triu_indices(r,1)
    return np.column_stack(((z*z-1)/np.sqrt(2),z[:,i]*z[:,j]))

def decode(w,Q):
    r=Q.shape[1];i,j=np.triu_indices(r,1);M=np.diag(w[:r]/np.sqrt(2));M[i,j]=M[j,i]=w[r:]/2
    return Q@M@Q.T

def ridge(A,B,Q):
    x,y=A;xv,yv=B;F=poly(x,Q);V=poly(xv,Q)
    if F.shape[1]==0:return np.zeros((x.shape[1],)*2),np.mean(yv*yv)
    # SVD permits identical, validation-tuned ridge for all representation sizes.
    u,s,v=np.linalg.svd(F,full_matrices=False);uy=u.T@y;best=np.inf
    for a in [.1,1,10,50,200,1000]:
        w=v.T@(s*uy/(s*s+a));err=np.mean((V@w-yv)**2)
        if err<best:best=err;M=decode(w,Q)
    return M,best

def confirm(m,C,alpha):
    # Direction fixed from proposal/selection data. Holm across gates.
    p=[]
    for a,x,y in zip(m,*C):
        q=pred(x,a);den=q@q
        if den<1e-12:p.append(1.);continue
        w=q@y/den;res=y-w*q;se=np.sqrt((res@res)/(len(y)-1)/den)
        p.append(float(tdist.sf(w/max(se,1e-12),len(y)-1)))
    accept=np.zeros(len(p),bool)
    for j,i in enumerate(np.argsort(p)):
        if p[i]>alpha/(len(p)-j):break
        accept[i]=True
    return m*accept[:,None,None],accept

def evaluate(m,truth,kind,accept,weights,T):
    err=2*np.sum((m-truth)**2,axis=(1,2));norm=np.sqrt(np.sum(truth**2,axis=(1,2)));mn=np.sqrt(np.sum(m*m,axis=(1,2)));dot=np.sum(m*truth,axis=(1,2));rec=(dot/np.maximum(norm*mn,1e-12)>.7)&(dot/np.maximum(norm**2,1e-12)>=.5)&(dot/np.maximum(norm**2,1e-12)<=1.5)
    return dict(risk=float(weights@err),test_mse=float(sum(w*np.mean((pred(x,a)-y)**2) for w,x,y,a in zip(weights,*T,m))),shared=int(sum(rec[kind==0])),mixed=int(sum(rec[kind==1])),private=int(sum(rec[kind==2])),false=int(sum(accept[kind==3])))

def run(seed,case):
    rng=np.random.default_rng(seed);d=32;r=4;g=24;G=28
    U=np.linalg.qr(rng.normal(size=(d,d)))[0];S=U[:,:r];v=[]
    for i in range(g):
        v.append(S[:,i%r] if i<16 and case=='shared' else rng.normal(size=d))
    v=np.array(v);v/=np.linalg.norm(v,axis=1)[:,None];a=rng.choice([-1,1],g)*rng.uniform(1.5,2.5,g)
    truth=a[:,None,None]*v[:,:,None]*v[:,None,:]/np.sqrt(2);noise=np.full(g,1.0)
    A=sample(rng,truth,512,noise);B=sample(rng,truth,256,noise);T=sample(rng,truth,1024,noise)
    old,coef=local_train(A,B,1,steps=240,seed=seed,spectral=True);oldm=matrices(old,coef)
    # Keep the largest reduction consistent with a small held-out loss tolerance.
    candidates=[]
    for cut in [.7,.8,.9,.95]:
        groups=cluster(old,coef,cut);bank,b,ids,err=refit_groups(groups,A,B)
        candidates.append((len(groups),err,groups,bank,b,ids,cut))
    olderr=losses(B,oldm);eligible=[c for c in candidates if c[1]<=olderr+.05]
    if eligible:
        _,err,groups,bank,b,ids,cut=min(eligible,key=lambda c:(c[0],c[1]));newm=matrices(bank[ids,None,:],b[:,None]);shared=np.array([c for j,c in enumerate(bank) if len(groups[j][0])>=2]).reshape(-1,d)
    else:
        groups=[([i],old[i,0]) for i in range(g)];newm=oldm;shared=np.empty((0,d));cut=1.
    Q=basis(shared,d);rank=Q.shape[1]
    extracted=basis(np.array([c for ix,c in groups if len(ix)>=2]).reshape(-1,d),d)
    specU,specW=eigseed(*A,1);sg=cluster(specU,specW,cut);sb,sw,si,se=refit_groups(sg,A,B)
    spectral=basis(np.array([c for j,c in enumerate(sb) if len(sg[j][0])>=2]).reshape(-1,d),d)
    # Graph-independent supervised pooled moment baseline, given the rewrite rank.
    H=np.einsum('gni,gn,gnj->gij',A[0],A[1],A[0])/A[0].shape[1];_,P=np.linalg.eigh(np.einsum('gij,gkj->ik',H,H));raw=P[:,-rank:] if rank else P[:,:0]
    jb=joint_train(A,B,rank,seed+1000) if rank else Q
    rnd=np.linalg.qr(rng.normal(size=(d,max(rank,1))))[0][:,:rank]
    info=dict(seed=seed,case=case,old_slots=g,new_slots=len(groups),rank=rank,extract_rank=extracted.shape[1],spectral_rank=spectral.shape[1],cut=cut,old_params=g*(d+1),new_params=len(groups)*d+g,old_risk=float(2*np.mean(np.sum((oldm-truth)**2,axis=(1,2)))),new_risk=float(2*np.mean(np.sum((newm-truth)**2,axis=(1,2)))),old_test=losses(T,oldm),new_test=losses(T,newm),alignment=float(np.sum((Q.T@S)**2)/r))
    # New gates contain products of previously separate latent primitives;
    # the exact interaction was absent from the old network's outputs.
    kind=np.repeat([0,1,2,3],[12,6,6,4]);future=np.zeros((G,d,d))
    for j,k in enumerate(kind):
        ii,jj=rng.choice(r,2,replace=False);u,z=S[:,ii],S[:,jj];M=(np.outer(u,z)+np.outer(z,u))/2
        z=rng.normal(size=d);z/=np.linalg.norm(z);priv=np.outer(z,z)/np.sqrt(2)
        if k==0:future[j]=1.6*M
        if k==1:future[j]=1.3*M+1.0*priv
        if k==2:future[j]=1.6*priv
    perm=rng.permutation(G);kind=kind[perm];future=future[perm];weights=np.arange(1,G+1,dtype=float)**(-1.0);weights/=weights.sum()
    noise=np.full(G,1.0);A2=sample(rng,future,160,noise);B2=sample(rng,future,160,noise);C2=sample(rng,future,200,noise);T2=sample(rng,future,1024,noise)
    U2,W2=local_train(A2,B2,3,steps=180,seed=seed+2000,spectral=True);local=matrices(U2,W2)
    full=[];fullerr=[]
    for j in range(G):
        m,e=ridge((A2[0][j],A2[1][j]),(B2[0][j],B2[1][j]),np.eye(d));full.append(m);fullerr.append(e)
    full=np.array(full);localerr=np.array([np.mean((pred(x,a)-y)**2) for x,y,a in zip(*B2,local)]);fallback=np.where((localerr<fullerr)[:,None,None],local,full);fe=np.minimum(localerr,fullerr)
    out=[]
    def record(name,m):
        m,accept=confirm(np.array(m),C2,.05);out.append(dict(**info,method=name,**evaluate(m,future,kind,accept,weights,T2)))
    record('full_ridge',full);record('local_neural',local);record('unshared_adaptive',fallback)
    for name,q in [('rewrite',Q),('extract_only',extracted),('spectral_features_first',spectral),('all_old_units',basis(old[:,0],d)),('raw_pooled',raw),('joint_from_scratch',jb),('random_rank',rnd),('oracle_basis',S)]:
        projected=[];adaptive=[]
        for j in range(G):
            m,e=ridge((A2[0][j],A2[1][j]),(B2[0][j],B2[1][j]),q);projected.append(m);adaptive.append(m if e<fe[j] else fallback[j])
        record(name+'_shared',projected);record(name+'_adaptive',adaptive)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=8);p.add_argument('--seed',type=int,default=31200);p.add_argument('--out',default='runs.tsv');p.add_argument('--case',choices=['shared','unrelated','both'],default='both');args=p.parse_args();rows=[]
    for case in ['shared','unrelated'] if args.case=='both' else [args.case]:
        for seed in range(args.seed,args.seed+args.reps):
            rows.extend(run(seed,case));print(json.dumps({k:v for k,v in rows[-1].items() if k not in ['method','risk','test_mse','shared','mixed','private','false']}),flush=True)
            with open(args.out,'w') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
