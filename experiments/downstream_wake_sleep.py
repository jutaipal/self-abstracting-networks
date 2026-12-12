"""Downstream-Jacobian vs local covariance rewriting; Gaussian dream probes.
Uses same candidate pool for both criteria; validation selects lambda.
"""
import csv
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from wake_sleep_conv import Net,D,O
from adaptive_wake_sleep_conv import Kernel

torch.set_num_threads(1)
LAM=(.02,.08,.25)

@torch.no_grad()
def rewrite(net,x,lam,metric):
    W=net.kernel.weight().detach(); z=F.relu(net.c1(x))
    P=F.unfold(z,3,padding=1).transpose(1,2)
    G=P.flatten(0,1).T@P.flatten(0,1)/P.numel()*D
    L=torch.linalg.cholesky(G+1e-4*G.diag().mean().clamp_min(1e-8)*torch.eye(D))
    h=F.conv2d(z,W.reshape(O,12,3,3),net.bias,padding=1)
    # Jacobian of centered logits with respect to conv2 weights.
    H=net.head.weight.reshape(10,O,2,2).repeat_interleave(4,2).repeat_interleave(4,3).flatten(2)/16
    H=H-H.mean(0)
    J=torch.einsum('cos,nos,nsd->ncod',H,(h>0).float().flatten(2),P).reshape(-1,O*D)
    js=J.square().mean(0).reshape(O,D).sqrt()
    row=js.square().mean(1).sqrt().clamp_min(1e-6)
    jscale=(J@W.flatten()).square().mean().clamp_min(1e-9)
    gscale=(W@L).square().sum().clamp_min(1e-9)
    logits=net.head(F.avg_pool2d(F.relu(h),4).flatten(1));logits=logits-logits.mean(1,keepdim=True)
    exact_scale=logits.square().mean().clamp_min(1e-9)
    best=(lam,'dense',None,None,None,None,0.,0.)
    def consider(kind,U,V,k,weight):
        nonlocal best
        base=torch.zeros_like(W) if U is None else U@V
        E=W-base;idx=(E.abs()*weight).flatten().topk(k).indices
        s=E.flatten()[idx];E=E.flatten().scatter(0,idx,0.).reshape(O,D)
        cov=float((E@L).square().sum()/gscale)
        down=float((J@E.flatten()).square().mean()/jscale)
        cost=(0 if U is None else U.numel()+V.numel())+1.5*k
        loss=cov if metric in ('cov','prune') else down
        if metric=='hybrid':loss=.5*(cov+down)
        if metric=='exact':
            h1=F.conv2d(z,(W-E).reshape(O,12,3,3),net.bias,padding=1)
            delta=net.head(F.avg_pool2d(F.relu(h1),4).flatten(1))-logits
            delta=delta-delta.mean(1,keepdim=True)
            loss=float(delta.square().mean()/exact_scale)
        score=loss+lam*cost/W.numel()
        if score<best[0]:best=(score,kind,U,V,idx,s,cov,down)
    for weight in (G.diag().sqrt(),js):
        for k in (64,128,256,512,1024,1536):consider('sparse',None,None,k,weight)
    if metric!='prune':
        for a in (torch.ones(O),row/row.mean()):
            u,s,v=torch.linalg.svd(a[:,None]*W@L,full_matrices=False)
            for r in (1,2,4,6,9,12):
                U=u[:,:r]*s[:r].sqrt()/a[:,None]
                V=torch.linalg.solve_triangular(L.T,(s[:r,None].sqrt()*v[:r]).T,upper=True).T
                for k in (0,32,96,256):
                    for weight in (G.diag().sqrt(),js):consider('output',U,V,k,weight)
    _,kind,U,V,idx,s,cov,down=best
    net.kernel=Kernel(W,kind,U,V,idx,s)
    return (*net.kernel.structure(),cov,down)

def run(seed,noise):
    rng=np.random.default_rng(seed);x,y=load_digits(return_X_y=True)
    x=torch.tensor(x.reshape(-1,1,8,8)/16,dtype=torch.float32);y=torch.tensor(y)
    tr,rest=train_test_split(np.arange(len(y)),train_size=480,stratify=y,random_state=seed)
    va,te=train_test_split(rest,test_size=.6,stratify=y[rest],random_state=seed)
    yt=y.clone();bad=rng.choice(tr,int(noise*len(tr)),replace=False);yt[bad]=(yt[bad]+torch.tensor(rng.integers(1,10,len(bad))))%10
    order=[rng.permutation(tr) for _ in range(12)]
    xx=x[tr].reshape(-1,64).numpy();mu=xx.mean(0);C=np.cov(xx.T)+1e-5*np.eye(64)
    probes={e:torch.tensor(rng.multivariate_normal(mu,C,size=96).clip(0,1).reshape(-1,1,8,8),dtype=torch.float32) for e in (2,6,8)}
    rows=[];trace=[]
    for method,lam in [('dense',0.),('fixed',0.)]+[(m,l) for m in ('cov','down','prune','hybrid','exact') for l in LAM]:
        torch.manual_seed(seed);net=Net()
        if method=='fixed':net.rewrite('factor',rng,False)
        for ep in range(12):
            if method in ('cov','down','prune','hybrid','exact') and ep==4:net.kernel=Kernel(net.kernel.weight(),'dense')
            if method in ('cov','down','prune','hybrid','exact') and ep in probes:
                info=rewrite(net,probes[ep],lam,method);trace.append((seed,noise,method,lam,ep,*info))
            opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.002)
            for idx in np.array_split(order[ep],8):
                opt.zero_grad();loss=F.cross_entropy(net(x[idx]),yt[idx]);loss.backward();opt.step()
        with torch.no_grad():
            val=net(x[va]);test=net(x[te]);p=sum(q.numel() for q in net.parameters())
            rows.append((seed,noise,method,lam,p,float(F.cross_entropy(val,y[va])),float((val.argmax(1)==y[va]).float().mean()),float(F.cross_entropy(test,y[te])),float((test.argmax(1)==y[te]).float().mean())))
    return rows,trace

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'results'
    with (root/'downstream_wake_sleep.tsv').open('w') as f,(root/'downstream_wake_sleep_trace.tsv').open('w') as g:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');t=csv.writer(g,delimiter='\t',lineterminator='\n')
        w.writerow('seed noise method lambda params val_loss val_acc test_loss test_acc'.split());t.writerow('seed noise method lambda epoch kind rank residual cov_dist down_dist'.split())
        for noise in (0.,.25):
            for seed in range(3):
                rows,trace=run(seed,noise);w.writerows(rows);t.writerows(trace);f.flush();g.flush();print(noise,seed,flush=True)
