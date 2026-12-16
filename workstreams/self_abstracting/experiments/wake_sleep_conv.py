"""Matched-budget CNN wake/sleep pilot on real sklearn digits.
Sleep rewrites conv2 into rank-r shared kernels plus k individual weights.
The convolution is evaluated densely for simplicity; parameter count, not FLOPs.
The patch covariance is accumulated during wake, and sleep sees only that statistic.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)
R, K, EPOCHS, N = 6, 96, 16, 480
D, O = 12 * 9, 24
BUDGET = R * (D + O) + K

class Kernel(nn.Module):
    def __init__(self, W, mode='dense', G=None, rng=None):
        super().__init__()
        self.mode = mode
        W = W.detach().clone()
        if mode == 'dense':
            self.W = nn.Parameter(W)
        elif mode == 'prune':
            idx = W.abs().flatten().topk(BUDGET).indices
            self.register_buffer('idx', idx)
            self.s = nn.Parameter(W.flatten()[idx])
        else:
            G = torch.eye(D) if G is None else G
            L = torch.linalg.cholesky(G + .01 * G.diag().mean().clamp_min(1e-6) * torch.eye(D))
            S = torch.zeros_like(W)
            for i in range(4):
                if mode == 'random':
                    U = torch.linalg.qr(torch.tensor(rng.normal(size=(O,R)),dtype=W.dtype))[0]
                    V = U.T @ (W-S)
                else:
                    u,s,v = torch.linalg.svd((W-S) @ L, full_matrices=False)
                    U = u[:,:R] * s[:R].sqrt()
                    V = torch.linalg.solve_triangular(L.T, (s[:R,None].sqrt()*v[:R]).T, upper=True).T
                residual = W-U@V
                idx = (residual.abs()*G.diag().clamp_min(1e-8).sqrt()).flatten().topk(K).indices
                S = torch.zeros_like(W).flatten().scatter(0,idx,residual.flatten()[idx]).reshape(O,D)
            self.U, self.V = nn.Parameter(U), nn.Parameter(V)
            self.register_buffer('idx', idx)
            self.s = nn.Parameter(S.flatten()[idx])
    def weight(self):
        if self.mode == 'dense': return self.W
        S = self.s.new_zeros(O*D).scatter(0,self.idx,self.s).reshape(O,D)
        return S if self.mode == 'prune' else self.U @ self.V + S

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1,12,3,padding=1)
        c2 = nn.Conv2d(12,O,3,padding=1)
        self.kernel = Kernel(c2.weight.reshape(O,D))
        self.bias = nn.Parameter(c2.bias.detach().clone())
        self.head = nn.Linear(O*4,10)
        self.G = torch.zeros(D,D)
        self.count = 0
    def forward(self,x,collect=False):
        z = F.relu(self.c1(x))
        if collect:
            with torch.no_grad():
                p = F.unfold(z,3,padding=1).transpose(1,2).reshape(-1,D)
                self.G += p.T@p
                self.count += len(p)
        z = F.relu(F.conv2d(z,self.kernel.weight().reshape(O,12,3,3),self.bias,padding=1))
        return self.head(F.avg_pool2d(z,4).flatten(1))
    def rewrite(self,mode,rng,weighted=True):
        W = self.kernel.weight().detach()
        G = self.G/max(1,self.count) if weighted and self.count else torch.eye(D)
        # Exact expansion, before simplifying. Nonlinear layers remain unchanged.
        expanded = Kernel(W)
        exact = float((expanded.weight().detach()-W).abs().max())
        self.kernel = expanded if mode=='dense' else Kernel(expanded.weight(),mode,G,rng)
        return exact

def run(seed,noise):
    rng=np.random.default_rng(seed)
    x,y=load_digits(return_X_y=True)
    x=torch.tensor(x.reshape(-1,1,8,8)/16,dtype=torch.float32)
    y=torch.tensor(y,dtype=torch.long)
    tr,rest=train_test_split(np.arange(len(y)),train_size=N,stratify=y,random_state=seed)
    va,te=train_test_split(rest,test_size=.6,stratify=y[rest],random_state=seed)
    yt=y.clone();bad=rng.choice(tr,int(noise*len(tr)),replace=False)
    yt[bad]=(yt[bad]+torch.tensor(rng.integers(1,10,len(bad))))%10
    order=[rng.permutation(tr) for _ in range(EPOCHS)]
    rows=[]
    for method in ('dense','fixed','post','wake_prune','wake_random','wake_svd','wake_weighted'):
        torch.manual_seed(seed);net=Net();rr=np.random.default_rng(seed+100)
        exact=0.;moves=0
        if method=='fixed':net.rewrite('factor',rr,False)
        for epoch in range(EPOCHS):
            mode=None
            if method=='post' and epoch==12:mode='factor'
            if method.startswith('wake_'):
                if epoch in (4,8):mode='dense'
                if epoch in (2,6,10):mode={'wake_prune':'prune','wake_random':'random'}.get(method,'factor')
            if mode:
                exact=max(exact,net.rewrite(mode,rr,method!='wake_svd'));moves+=1
            # Reset optimizer each epoch for all methods, keeping schedule matched.
            opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.002)
            net.G.zero_();net.count=0
            collect = (method in ('wake_weighted','wake_random') and epoch in (1,5,9)) or (method=='post' and epoch==11)
            for idx in np.array_split(order[epoch],8):
                opt.zero_grad();loss=F.cross_entropy(net(x[idx],collect=collect),yt[idx]);loss.backward();opt.step()
        with torch.no_grad():
            val=net(x[va]);test=net(x[te]);train=net(x[tr]);params=sum(p.numel() for p in net.parameters())
            rows.append((seed,noise,method,params,moves,float(F.cross_entropy(val,y[va])),float((val.argmax(1)==y[va]).float().mean()),float(F.cross_entropy(test,y[te])),float((test.argmax(1)==y[te]).float().mean()),float((train.argmax(1)==yt[tr]).float().mean()),exact))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);a=p.parse_args()
    path=Path(__file__).resolve().parents[1]/'results'/'wake_sleep_conv.tsv'
    with path.open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(('seed','noise','method','params','rewrites','val_loss','val_acc','test_loss','test_acc','train_acc','exact_error'))
        for noise in (0.,.25):
            for seed in range(a.seeds):
                rows=run(seed,noise);w.writerows(rows);f.flush();print(noise,seed,[(r[2],round(r[8],3)) for r in rows],flush=True)
if __name__=='__main__':main()
