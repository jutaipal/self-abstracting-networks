"""Exploratory synthetic motif benchmark. Requires torch, numpy, motifteach."""
import argparse, csv, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import motifteach as mt

def run(seed, arm, perm, args):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    device=args.device
    K=32; M=64; W=8; L=128
    motifs=rng.integers(0,4,(K,W))
    pwm=F.one_hot(torch.tensor(motifs),4).float().transpose(1,2).to(device)
    pwm=(pwm-.25)*2
    beta=np.r_[20,12,8,5,np.ones(28)]*rng.choice([-1,1],K)
    def data(n):
        x=rng.integers(0,4,(n,L)); c=np.zeros((n,K))
        for i in range(n):
            for j in rng.choice(L//W,4,replace=False):
                k=rng.integers(K); x[i,j*W:(j+1)*W]=motifs[k]; c[i,k]+=1
        clean=c@beta
        return F.one_hot(torch.tensor(x,device=device),4).float().transpose(1,2),torch.tensor(clean+rng.normal(0,.5,n),device=device,dtype=torch.float32),clean
    x,y,_=data(args.n); v,vy,_=data(args.n); t,ty,clean=data(args.test)
    if perm:
        y=y[torch.randperm(len(y),device=device)]; vy=vy[torch.randperm(len(vy),device=device)]
    mu=y.mean(); y=y-mu; vy=vy-mu
    conv=nn.Conv1d(4,M,W,bias=False).to(device)
    head=nn.Linear(M,1).to(device)
    # Four dominant and four weak supplied; two weak imperfect, four decoys.
    teacher=torch.cat([pwm[:6],pwm[6:8]+.35*torch.randn_like(pwm[6:8]),torch.randn_like(pwm[:4])])
    supplied=arm in 'BCEFGHI'
    if supplied:
        with torch.no_grad():conv.weight[:12].copy_(teacher)
    def encode(a):
        w=conv.weight-conv.weight.mean(1,keepdim=True)
        s=F.conv1d(a,w)
        return torch.logsumexp(4*s,dim=-1)/4-math.log(s.shape[-1])/4
    def solve(z,target):
        z=torch.cat([z,torch.ones_like(z[:,:1])],1)
        eye=torch.eye(z.shape[1],device=device); eye[-1,-1]=0
        return torch.linalg.solve(z.T@z+eye,z.T@target)
    @torch.no_grad()
    def refit():
        b=solve(encode(x),y); head.weight.copy_(b[:-1][None]); head.bias.copy_(b[-1:])
    frozen=torch.zeros(M,dtype=torch.bool,device=device)
    opt=torch.optim.Adam(list(conv.parameters())+list(head.parameters()),lr=.003)
    if arm in 'CEFGHI':refit()
    start=time.monotonic()
    if arm=='J':
        # Privileged catalogue baseline, all true motifs plus random decoys.
        with torch.no_grad():
            conv.weight[:K].copy_(pwm)
            z=encode(x); zv=encode(t); r=y.clone(); ids=[]
            for _ in range(12):
                a=z-z.mean(0); score=(a.T@r).abs()/a.norm(dim=0).clamp_min(1e-6); score[ids]=-1
                ids.append(int(score.argmax())); b=solve(z[:,ids],y); r=y-z[:,ids]@b[:-1]-b[-1]
            pred=zv[:,ids]@b[:-1]+b[-1]+mu
            active=torch.zeros(M,dtype=torch.bool,device=device); active[ids]=True
    else:
        for epoch in range(args.epochs):
            order=torch.randperm(len(y),device=device)
            for step,idx in enumerate(order.split(64)):
                a=x[idx]; pred=head(encode(a)).flatten(); loss=F.mse_loss(pred,y[idx])
                if arm in 'DEHI' and step%4==0:
                    tiny=a[:2].detach().requires_grad_(True)
                    grad=torch.autograd.grad(head(encode(tiny)).sum(),tiny,create_graph=True)[0]
                    profile=mt.pwm_profile_loss(tiny.detach(),(grad*tiny).sum(1),teacher,thr=.6)
                    loss=loss+.1*profile
                opt.zero_grad(); loss.backward()
                if frozen.any():conv.weight.grad[frozen]=0
                old=conv.weight.detach()[frozen].clone()
                opt.step()
                with torch.no_grad():conv.weight[frozen]=old
            if arm in 'FGHI' and (epoch+1)%4==0:
                refit()
                if arm in 'GHI':
                    # Independent validation contribution test, conditional on other filters.
                    with torch.no_grad():
                        z=encode(x); zv=encode(v); full=F.mse_loss(head(zv).flatten(),vy)
                        gains=[]
                        for j in range(M):
                            keep=torch.arange(M,device=device)!=j
                            b=solve(z[:,keep],y)
                            gains.append(F.mse_loss(zv[:,keep]@b[:-1]+b[-1],vy)-full)
                        gains=torch.stack(gains); eligible=~frozen
                        if arm=='I':frozen.zero_(); eligible=~frozen
                        j=int(gains.masked_fill(~eligible,-float('inf')).argmax())
                        if gains[j]>0.01:frozen[j]=True
                        # Reset least useful unprotected detector to explore residual.
                        j=int(gains.masked_fill(frozen,float('inf')).argmin())
                        if not frozen[j]:
                            conv.weight[j].normal_(0,.15)
                            opt.state.clear()
                        refit()
        with torch.no_grad():pred=head(encode(t)).flatten()+mu
        active=torch.ones(M,dtype=torch.bool,device=device)
    with torch.no_grad():
        w=conv.weight-conv.weight.mean(1,keepdim=True)
        sim=F.normalize(w.flatten(1),dim=1)@F.normalize(pwm.flatten(1),dim=1).T
        sim=sim.masked_fill(~active[:,None],-1)
        recovered=sim.max(0).values>.8
        mse=float(np.mean((pred.cpu().numpy()-clean)**2))
    return [seed,arm,int(perm),mse,int(recovered[:8].sum()),int(recovered[8:].sum()),int(frozen.sum()),time.monotonic()-start]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cpu');p.add_argument('--n',type=int,default=2048);p.add_argument('--test',type=int,default=4096);p.add_argument('--epochs',type=int,default=32);p.add_argument('--seeds',type=int,default=8);p.add_argument('--output',default='cnn_results.tsv');p.add_argument('--arms',default='ABCDEFGHIJ');a=p.parse_args()
    torch.set_num_threads(1)
    with open(a.output,'x',newline='') as f:
        out=csv.writer(f,delimiter='\t');out.writerow(['seed','arm','perm','clean_mse','supplied_recovered','withheld_recovered','frozen','seconds'])
        for seed in range(52001,52001+a.seeds):
            for perm in (False,True):
                for arm in a.arms:
                    row=run(seed,arm,perm,a);out.writerow(row);f.flush();print(row,flush=True)
if __name__=='__main__':main()
