"""Frozen CPU panel. All fits use centred training data only."""
import math
import time
import numpy as np
import torch
from pilot import K,M,A,DEPTH,CASES,ARMS,model
from matrices import basis,fragments,support
from groups import removed_space
from learn import trial

MODES=ARMS+("tree","shuffled")
SIGNALS={**CASES,"cluster":[12,13,14],"overlap":[12,17,22]}
GRID=tuple((n,c) for n in (128,256,512,1024,2048,4096)
           for c in ("weak","deep")+(("shallow","mixed","cluster","overlap","null","perm") if n in (256,1024) else ()))
FIRST,COUNT=11001,96


def merge_weights(x,y,order,include_groups=True):
    b=basis(x,y)
    v=b.error.square().sum()/(len(x)-M-1)+1.e-12
    norms=b.t[K:].square().sum(1)
    g=support((b.t@b.c)[K:]/norms.sqrt()[:,None],v)
    # First penalty is exactly the single-feature dual_joint estimator.
    rows=[b.t[K:]*torch.sqrt((1-g)/(g*norms))[:,None]]
    if include_groups:
        for lo,hi in ((K,2*K),(2*K,4*K)):
            ids=torch.stack([torch.cat((torch.tensor([j]),torch.where(A[j]>0)[0])) for j in range(lo,hi)])
            u=removed_space(b,order[ids])
            score=(u.transpose(1,2)@b.c).square().sum((1,2))/v
            logp=math.log(len(ids))+.5*ids.shape[1]*math.log(17)-(8/17)*score
            rows.append((u.transpose(1,2)*torch.exp(.5*logp)[:,None,None]).reshape(-1,M))
    pad=torch.cat(rows)
    augmented=basis(torch.cat((torch.eye(M),pad)),torch.cat((b.c,y.new_zeros((len(pad),1)))))
    return b.t@(augmented.t@augmented.c)


def design(seed,overlap=False):
    rng=[np.random.default_rng(g) for g in np.random.SeedSequence(seed).spawn(6)]
    rho=.8 if overlap else 0.
    def draw(stream,n):
        a=torch.from_numpy(stream.normal(size=(n,M+2)))
        root=.7*a[:,:1]+math.sqrt(.51)*a[:,1:1+K]
        common=math.sqrt(rho)*a[:,1+K:2+K]
        logits=common+math.sqrt(1-rho)*a[:,2+K:]
        return root,common,logits,fragments(root,logits,DEPTH)[0]
    data=draw(rng[0],4096)[-1]
    root,shared,z,test=draw(rng[1],1024)
    noise=.30*torch.from_numpy(rng[2].normal(size=(4096,1)))
    private=shared+math.sqrt(1-rho)*torch.from_numpy(rng[3].normal(size=z.shape))
    altered=z[:,None,:]+torch.eye(M-K)[None,:,:]*(private-z)[:,None,:]
    after=fragments(root[:,None,:].expand(-1,M-K,-1).reshape(-1,K),altered.reshape(-1,M-K),DEPTH)[0]
    delta=after.reshape(len(test),M-K,M)-test[:,None,:]
    shuffle=torch.tensor(np.r_[np.arange(K),K+rng[4].permutation(M-K)],dtype=torch.long)
    return data,noise,test,delta,shuffle,rng[5]


def assess(seed,n,case,pack):
    data,noise,test,delta,shuffle,rng=pack
    x0=data[:n]
    xm=x0.mean(0)
    x=x0-xm
    ids=SIGNALS[case]
    beta=torch.zeros(M,1)
    beta[:K,0]=torch.tensor([120.,-15.,4.])
    if ids:beta[ids,0]=torch.tensor([1.,-1.,1.])
    if case in ("weak","cluster","overlap"):beta[K:]*=.3
    raw=x0@beta+noise[:n]
    if case=="perm":raw=raw[rng.permutation(n)]
    ym=raw.mean(0)
    y=raw-ym
    truth=(delta@beta).squeeze(-1)
    energy=truth.square().mean(0)
    live=energy>0
    mu=test@beta
    at=torch.tensor(ids,dtype=torch.long)-K
    # Rotate fit order to distribute cold-start effects, preserve output order.
    start=(seed+n+GRID.index((n,case)))%len(MODES)
    rows={}
    for name in MODES[start:]+MODES[:start]:
        before=time.perf_counter()
        if name in ("tree","shuffled"):
            bh=merge_weights(x,y,shuffle if name=="shuffled" else torch.arange(M))
        else:
            bh=model(x,y,name)
        seconds=time.perf_counter()-before
        pred=(test-xm)@bh+ym
        response=(delta@bh).squeeze(-1)
        err=(response-truth).square().mean(0)
        mse=(pred-mu).square().mean().item()
        net=(1-err.sum()/energy.sum()).item() if ids else None
        hits=int((err[at]<.5*energy[at]).sum())
        rows[name]=dict(seed=seed,n=n,case=case,arm=name,seconds=seconds,mse=mse,
            r2=1-mse/(mu-ym).square().mean().item(),
            hidden=(1-err[live].sum()/energy.sum()).item() if ids else None,
            net=net,private_half=hits,decoy=err[~live].mean().item(),
            max_decoy=err[~live].max().item(),detail_norm=bh[K:].norm().item(),
            solved=int(hits>=2 and net>=.75 and mse<=.003) if case not in ("null","perm") else None)
    return [rows[name] for name in MODES]


def run_seed(seed):
    with torch.no_grad():
        normal=design(seed)
        overlap=design(seed,True)
        rows=[row for n,c in GRID for row in assess(seed,n,c,overlap if c=="overlap" else normal)]
    return dict(seed=seed,rows=rows,learn=list(trial(seed)))
