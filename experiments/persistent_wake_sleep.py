"""Streaming digits: preserve persistent downstream sensitivities across wake phases.
Sleep uses unlabeled Gaussian dreams and stores normalized Jacobian sketches.
Historical sketches assume stable channel coordinates (not gauge invariant).
"""
import csv, sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from wake_sleep_conv import Net,D,O
from adaptive_wake_sleep_conv import Kernel

torch.set_num_threads(1)

@torch.no_grad()
def sketch(net,x):
    z=F.relu(net.c1(x)); W=net.kernel.weight().detach()
    P=F.unfold(z,3,padding=1).transpose(1,2)
    G=P.flatten(0,1).T@P.flatten(0,1)/P.shape[0]/P.shape[1]
    h=F.conv2d(z,W.reshape(O,12,3,3),net.bias,padding=1)
    H=net.head.weight.reshape(10,O,2,2).repeat_interleave(4,2).repeat_interleave(4,3).flatten(2)/16
    J=torch.einsum('cos,nos,nsd->ncod',H-H.mean(0),(h>0).float().flatten(2),P).reshape(-1,O*D)
    # Deterministic random projection, preserving squared norms in expectation.
    gen=torch.Generator().manual_seed(721)
    J=torch.randn(32,len(J),generator=gen)@J/32**.5
    return G,J/J.norm().clamp_min(1e-8)

@torch.no_grad()
def sleep(net,G,history,method,lam):
    W=net.kernel.weight().detach();L=torch.linalg.cholesky(G+1e-4*G.diag().mean().clamp_min(1e-8)*torch.eye(D))
    Q=torch.stack(history);scale=(Q@W.flatten()).square().sum(1).clamp_min(1e-7)
    gscale=(W@L).square().sum().clamp_min(1e-7)
    best=(lam,'dense',None,None,None,None)
    def consider(U,V,k):
        nonlocal best
        E=W-(0 if U is None else U@V);idx=(E.abs()*G.diag().sqrt()).flatten().topk(k).indices
        s=E.flatten()[idx];E=E.flatten().scatter(0,idx,0.).reshape(O,D)
        cov=(E@L).square().sum()/gscale
        d=(Q@E.flatten()).square().sum(1)/scale
        if method=='current':p=d[-1]
        elif method=='mean':p=d.mean()
        else:p=d.median() if len(d)>2 else d.mean()
        cost=(0 if U is None else U.numel()+V.numel())+1.5*k
        score=float(.5*cov+.5*p)+lam*cost/W.numel()
        if score<best[0]:best=(score,'sparse' if U is None else 'output',U,V,idx,s)
    for k in (128,512,1024,1536):consider(None,None,k)
    u,s,v=torch.linalg.svd(W@L,full_matrices=False)
    for r in (2,4,6,9,12):
        U=u[:,:r]*s[:r].sqrt();V=torch.linalg.solve_triangular(L.T,(s[:r,None].sqrt()*v[:r]).T,upper=True).T
        for k in (0,64,256):consider(U,V,k)
    _,kind,U,V,idx,s=best;net.kernel=Kernel(W,kind,U,V,idx,s)
    return net.kernel.structure()

def run(seed,noise):
    rng=np.random.default_rng(seed);x,y=load_digits(return_X_y=True)
    x=torch.tensor(x.reshape(-1,1,8,8)/16,dtype=torch.float32);y=torch.tensor(y)
    tr,rest=train_test_split(np.arange(len(y)),train_size=960,stratify=y,random_state=seed)
    va,te=train_test_split(rest,test_size=.6,stratify=y[rest],random_state=seed)
    phases=np.array_split(rng.permutation(tr),4);yt=y.clone();bad=rng.choice(tr,int(noise*len(tr)),replace=False)
    yt[bad]=(yt[bad]+torch.tensor(rng.integers(1,10,len(bad))))%10
    order=[[rng.permutation(p) for _ in range(4)] for p in phases]
    xx=x[phases[0]].reshape(-1,64).numpy();mu=xx.mean(0);C=np.cov(xx.T)+1e-5*np.eye(64)
    probes=[torch.tensor(rng.multivariate_normal(mu,C,size=24).clip(0,1).reshape(-1,1,8,8),dtype=torch.float32) for _ in phases]
    rows=[]
    for method,lam in [('dense',0.),('fixed',0.)]+[(m,l) for m in ('current','mean','persistent') for l in (.04,.16)]:
        torch.manual_seed(seed);net=Net();hist=[]
        if method=='fixed':net.rewrite('factor',rng,False)
        for p in range(4):
            for ep in range(4):
                if method not in ('dense','fixed'):
                    if ep==2 and p:net.kernel=Kernel(net.kernel.weight(),'dense')
                    if ep==3:
                        G,J=sketch(net,probes[p]);hist.append(J);sleep(net,G,hist,method,lam)
                opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.002)
                for idx in np.array_split(order[p][ep],8):
                    opt.zero_grad();loss=F.cross_entropy(net(x[idx]),yt[idx]);loss.backward();opt.step()
        with torch.no_grad():
            v=net(x[va]);t=net(x[te]);n=sum(q.numel() for q in net.parameters())
            rows.append((seed,noise,method,lam,n,float(F.cross_entropy(v,y[va])),float((v.argmax(1)==y[va]).float().mean()),float((t.argmax(1)==y[te]).float().mean())))
    return rows

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'results'
    with (root/'persistent_wake_sleep.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow('seed noise method lambda params val_loss val_acc test_acc'.split())
        for noise in (0.,.25):
            for seed in range(int(sys.argv[1]) if len(sys.argv)>1 else 4):
                w.writerows(run(seed,noise));f.flush();print(noise,seed,flush=True)
