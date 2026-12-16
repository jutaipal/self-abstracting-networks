"""Select convolution rank, residual capacity and factor axis in sleep.
Sleep uses patch second moments; validation selects lambda, not test data.
"""
import argparse,csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from wake_sleep_conv import Net,D,O

torch.set_num_threads(1)
LAM=(.05,.2,.6)

class Kernel(nn.Module):
    def __init__(self,W,kind='dense',U=None,V=None,idx=None,S=None):
        super().__init__();self.mode=kind
        if kind=='dense': self.W=nn.Parameter(W.detach().clone());return
        self.register_buffer('idx',idx);self.s=nn.Parameter(S.detach().clone())
        if kind!='sparse':self.U=nn.Parameter(U.detach().clone());self.V=nn.Parameter(V.detach().clone())
    def weight(self):
        if self.mode=='dense':return self.W
        S=self.s.new_zeros(O*D).scatter(0,self.idx,self.s).reshape(O,D)
        return S if self.mode=='sparse' else (self.U@self.V).reshape(O,D)+S
    def structure(self):
        return self.mode, 0 if self.mode in ('dense','sparse') else self.U.shape[1],0 if self.mode=='dense' else len(self.idx)

@torch.no_grad()
def rewrite(W,G,lam,only_sparse=False):
    G=G+1e-5*G.diag().mean().clamp_min(1e-8)*torch.eye(D)
    L=torch.linalg.cholesky(G);scale=((W@L)**2).sum().clamp_min(1e-9)
    best=(lam,0.,'dense',None,None,None,None)
    def consider(kind,U,V,k):
        nonlocal best
        base=torch.zeros_like(W) if U is None else (U@V).reshape(O,D)
        E=W-base;idx=(E.abs()*G.diag().sqrt()).flatten().topk(k).indices
        s=E.flatten()[idx];E=E.flatten().scatter(0,idx,0.).reshape(O,D)
        err=float(((E@L)**2).sum()/scale)
        cost=(0 if U is None else U.numel()+V.numel())+1.5*k
        score=err+lam*cost/W.numel()
        if score<best[0]:best=(score,err,kind,U,V,idx,s)
    for k in (64,128,256,512,1024,1536):consider('sparse',None,None,k)
    if not only_sparse:
        for kind in ('output','spatial'):
            A=W@L if kind=='output' else W.reshape(O*12,9)
            u,s,v=torch.linalg.svd(A,full_matrices=False)
            for r in (1,2,4,6,9,12):
                if r>min(A.shape):continue
                U=u[:,:r]*s[:r].sqrt();V=s[:r,None].sqrt()*v[:r]
                if kind=='output':V=torch.linalg.solve_triangular(L.T,V.T,upper=True).T
                for k in (0,32,96,256):consider(kind,U,V,k)
    _,err,kind,U,V,idx,s=best
    return Kernel(W,kind,U,V,idx,s),err

def run(seed,noise):
    rng=np.random.default_rng(seed);x,y=load_digits(return_X_y=True)
    x=torch.tensor(x.reshape(-1,1,8,8)/16,dtype=torch.float32);y=torch.tensor(y)
    tr,rest=train_test_split(np.arange(len(y)),train_size=480,stratify=y,random_state=seed)
    va,te=train_test_split(rest,test_size=.6,stratify=y[rest],random_state=seed)
    yt=y.clone();bad=rng.choice(tr,int(noise*len(tr)),replace=False);yt[bad]=(yt[bad]+torch.tensor(rng.integers(1,10,len(bad))))%10
    order=[rng.permutation(tr) for _ in range(12)];rows=[];trace=[]
    methods=[('dense',0.),('fixed',0.)]+[(m,l) for m in ('post','wake','sparse_wake') for l in LAM]
    for method,lam in methods:
        torch.manual_seed(seed);net=Net();rr=np.random.default_rng(seed+100)
        if method=='fixed':net.rewrite('factor',rr,False)
        sleeps=(8,) if method=='post' else (2,6,8) if method in ('wake','sparse_wake') else ()
        for ep in range(12):
            if method in ('wake','sparse_wake') and ep==4:net.kernel=Kernel(net.kernel.weight(),'dense')
            if ep in sleeps:
                net.kernel,err=rewrite(net.kernel.weight().detach(),net.G/max(1,net.count),lam,method=='sparse_wake')
                trace.append((seed,noise,method,lam,ep,*net.kernel.structure(),err,sum(p.numel() for p in net.parameters())))
            opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.002)
            net.G.zero_();net.count=0
            for idx in np.array_split(order[ep],8):
                opt.zero_grad();loss=F.cross_entropy(net(x[idx],collect=ep+1 in sleeps),yt[idx]);loss.backward();opt.step()
        with torch.no_grad():
            val=net(x[va]);test=net(x[te]);p=sum(p.numel() for p in net.parameters());kind,r,k=net.kernel.structure() if isinstance(net.kernel,Kernel) else ('fixed',6,96) if method=='fixed' else ('dense',0,0)
            rows.append((seed,noise,method,lam,p,kind,r,k,float(F.cross_entropy(val,y[va])),float((val.argmax(1)==y[va]).float().mean()),float(F.cross_entropy(test,y[te])),float((test.argmax(1)==y[te]).float().mean())))
    return rows,trace

def main():
    a=argparse.ArgumentParser();a.add_argument('--seeds',type=int,default=3);a=a.parse_args()
    root=Path(__file__).resolve().parents[1]/'results'
    with (root/'adaptive_wake_sleep_conv.tsv').open('w') as f,(root/'adaptive_wake_sleep_conv_trace.tsv').open('w') as g:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');t=csv.writer(g,delimiter='\t',lineterminator='\n')
        w.writerow('seed noise method lambda params kind rank residual val_loss val_acc test_loss test_acc'.split());t.writerow('seed noise method lambda epoch kind rank residual distortion params'.split())
        for noise in (0.,.25):
            for seed in range(a.seeds):
                rows,trace=run(seed,noise);w.writerows(rows);t.writerows(trace);f.flush();g.flush();print(noise,seed,flush=True)
if __name__=='__main__':main()
