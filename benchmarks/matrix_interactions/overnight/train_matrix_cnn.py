#!/usr/bin/env python3
"""Train neural controls on matrix_interactions, preserving the original data generator."""
import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
import argparse
import csv
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D = 256
MASK = 0xffffffff


def data(seed, condition):
    # Exact order of random draws in matrix_interactions/experiment.js.
    state = seed & MASK
    for _ in range(2):
        state = ((state ^ (state >> 16)) * 0x45d9f3b) & MASK
    state ^= state >> 16
    def uniform():
        nonlocal state
        state = (1664525 * state + 1013904223) & MASK
        return (state + .5) / 4294967296
    ids = list(range(D))
    for i in range(D-1, 0, -1):
        j = int(uniform() * (i+1))
        ids[i], ids[j] = ids[j], ids[i]
    ids = ids[:48]
    beta = np.array([0. if i % 6 == 5 else (-1. if uniform() < .5 else 1.) * (2+2*uniform()) for i in range(48)])
    pairs = [sorted((ids[a], ids[b])) for a,b in [(0,2),(6,12),(24,36),(1,4),(7,13),(25,37)]]
    gamma = np.array([5.,-5.,6.,0.,0.,0.])
    freq = np.full(D,.008)
    for i,j in enumerate(ids):
        freq[j] = .008+.5*(i+1)**(-1.25)
    def sample(n):
        X = np.empty((n,D), np.float32)
        y = np.empty(n, np.float32)
        t = np.empty(n, np.float32)
        for k in range(n):
            z = np.fromiter((uniform() < p for p in freq), dtype=np.float32, count=D)
            if condition == 'enriched':
                for (a,b),p in zip(pairs,[.04,.016,.006,.04,.016,.006]):
                    if uniform() < p:
                        z[a] = z[b] = 1
            true = sum(float(v)*float(z[j]) for j,v in zip(ids,beta)) + sum(float(v)*float(z[a])*float(z[b]) for (a,b),v in zip(pairs,gamma))
            eps = 2*math.sqrt(-2*math.log(uniform()))*math.cos(2*math.pi*uniform())
            X[k],y[k],t[k] = z,true+eps,true
        return X,y,t
    return [sample(n) for n in (6000,1500,2000)],ids,beta,pairs,gamma


class Residual(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.f = nn.Sequential(nn.BatchNorm1d(c),nn.GELU(),nn.Conv1d(c,c,5,padding=2),nn.BatchNorm1d(c),nn.GELU(),nn.Conv1d(c,c,1))
    def forward(self,x):
        return x+self.f(x)


class MatrixCNN(nn.Module):
    def __init__(self,c,attention=False):
        super().__init__()
        self.stem = nn.Conv1d(1,c,7,padding=3)
        self.enc = Residual(c)
        self.down = Residual(c)
        self.attn = nn.MultiheadAttention(c,4,batch_first=True) if attention else None
        self.pos = nn.Parameter(torch.zeros(1,D//4,c)) if attention else None
        self.norm = nn.LayerNorm(c) if attention else None
        self.dec = Residual(c)
        # Position-sensitive readout: columns are distinct, not interchangeable.
        self.head = nn.Sequential(nn.Linear(c*(D//4),2*c),nn.GELU(),nn.Linear(2*c,1))
        self.skip = nn.Linear(D,1)
    def forward(self,x):
        z = self.enc(self.stem(x[:,None,:]))
        q = self.down(F.avg_pool1d(z,4))
        if self.attn is not None:
            a = q.transpose(1,2)+self.pos
            v = self.norm(a)
            q = (a+self.attn(v,v,v,need_weights=False)[0]).transpose(1,2)
        d = self.dec(z+F.interpolate(q,size=D,mode='nearest'))
        return (self.head(F.avg_pool1d(d,4).flatten(1))+self.skip(x)).squeeze(1)


class MLP(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(D,4*c),nn.GELU(),nn.Linear(4*c,4*c),nn.GELU(),nn.Linear(4*c,1))
        self.skip = nn.Linear(D,1)
    def forward(self,x):
        return (self.f(x)+self.skip(x)).squeeze(1)


def predict(model,x):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(z) for z in x.split(256)]).cpu().numpy()


def evaluate(model,splits,ids,beta,pairs,gamma,device,out):
    train,_,test = splits
    p = predict(model,torch.as_tensor(test[0],device=device))
    # Four-corner intervention with other columns fixed to zero: same estimand as JS.
    z = np.zeros((1+D+len(pairs),D),np.float32)
    z[1:1+D] = np.eye(D,dtype=np.float32)
    for i,(a,b) in enumerate(pairs): z[1+D+i,[a,b]]=1
    pz = predict(model,torch.as_tensor(z,device=device))
    main = pz[1:1+D]-pz[0]
    interactions = np.array([pz[1+D+i]-pz[1+a]-pz[1+b]+pz[0] for i,(a,b) in enumerate(pairs)])
    truth = np.zeros(D);truth[ids]=beta
    rank = {j:i+1 for i,j in enumerate(ids)}
    def recovered(t,v): return int(t!=0 and .5<=v/t<=1.5)
    rows = [dict(kind='main',column_a=j,column_b='',rank=rank.get(j,''),true_effect=float(truth[j]),pred_effect=float(main[j]),train_support=int(train[0][:,j].sum()),recovered=recovered(truth[j],main[j])) for j in range(D)]
    rows += [dict(kind='pair',column_a=a,column_b=b,rank=i+1,true_effect=float(gamma[i]),pred_effect=float(interactions[i]),train_support=int((train[0][:,a]*train[0][:,b]).sum()),recovered=recovered(gamma[i],interactions[i])) for i,(a,b) in enumerate(pairs)]
    with (out/'mechanisms.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');w.writeheader();w.writerows(rows)
    report = dict(iid_excess_mse=float(np.mean((p-test[2])**2)),iid_mse=float(np.mean((p-test[1])**2)),main_recovered=sum(r['recovered'] for r in rows[:D]),main_total=40,pair_recovered=sum(r['recovered'] for r in rows[D:]),pair_total=3,pair_effects=interactions[:3].tolist(),null_pair_rms=float(np.sqrt(np.mean(interactions[3:]**2))),null_main_rms=float(np.sqrt(np.mean(main[truth==0]**2))),rank_bin_recovery=[float(np.mean([main[ids[j]]/beta[j] for j in range(k,k+12) if beta[j]!=0])) for k in range(0,48,12)])
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['cnn','attention','mlp'],default='cnn')
    p.add_argument('--seed',type=int,default=91001)
    p.add_argument('--condition',choices=['enriched','natural'],default='enriched')
    p.add_argument('--epochs',type=int,default=200,help='total epoch cap, including resumed epochs')
    p.add_argument('--width',type=int,default=32)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--weight-decay',type=float,default=.001)
    p.add_argument('--device',choices=['auto','mps','cpu','cuda'],default='auto')
    p.add_argument('--out',type=Path,default=Path('matrix_cnn_run'))
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.width<4 or a.width%4 or a.epochs<1 or a.batch<1: p.error('width must be a positive multiple of 4; epochs and batch must be positive')
    device=a.device if a.device!='auto' else 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2);torch.manual_seed(a.seed)
    if device=='mps' and not torch.backends.mps.is_available(): p.error('MPS not available; use --device cpu')
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    config=dict(model=a.model,seed=a.seed,condition=a.condition,width=a.width,batch=a.batch,lr=a.lr,weight_decay=a.weight_decay)
    if not a.resume and (out/'last.pt').exists(): p.error('output already has a checkpoint; use --resume or another --out')
    splits,ids,beta,pairs,gamma=data(a.seed,a.condition)
    X,y,_=splits[0];V,vy,_=splits[1]
    X=torch.as_tensor(X,device=device);y=torch.as_tensor(y,device=device);V=torch.as_tensor(V,device=device)
    model=(MLP(a.width) if a.model=='mlp' else MatrixCNN(a.width,a.model=='attention')).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    rng=np.random.default_rng(a.seed);start=0;best=float('inf');best_epoch=0
    if a.resume:
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        if state['config']!=config: p.error('resume requires same training configuration')
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);rng.bit_generator.state=state['rng'];torch.set_rng_state(state['torch_rng']);start=state['epoch'];best=state['best'];best_epoch=state['best_epoch']
    else:
        (out/'config.json').write_text(json.dumps({**config,'device':device,'torch':torch.__version__},indent=2))
        (out/'history.tsv').write_text('epoch\ttrain_mse\tval_mse\tseconds\n')
    print(f'device={device} model={a.model} parameters={sum(v.numel() for v in model.parameters()):,}',flush=True)
    print('pair supports:',[int((splits[0][0][:,i]*splits[0][0][:,j]).sum()) for i,j in pairs],flush=True)
    for epoch in range(start+1,a.epochs+1):
        t0=time.perf_counter();model.train();total=0.
        for ix in np.array_split(rng.permutation(len(X)),math.ceil(len(X)/a.batch)):
            ix=torch.as_tensor(ix,device=device);opt.zero_grad(set_to_none=True);loss=F.mse_loss(model(X[ix]),y[ix]);loss.backward();opt.step();total+=loss.detach().item()*len(ix)
        val=float(np.mean((predict(model,V)-vy)**2))
        if not math.isfinite(val): raise RuntimeError('Non-finite validation loss')
        if val<best:
            best=val;best_epoch=epoch;torch.save(model.state_dict(),out/'best.pt')
        state=dict(config=config,epoch=epoch,best=best,best_epoch=best_epoch,model=model.state_dict(),optimizer=opt.state_dict(),rng=rng.bit_generator.state,torch_rng=torch.get_rng_state())
        torch.save(state,out/'last.tmp');(out/'last.tmp').replace(out/'last.pt')
        elapsed=time.perf_counter()-t0
        with (out/'history.tsv').open('a') as f:f.write(f'{epoch}\t{total/len(X):.8g}\t{val:.8g}\t{elapsed:.3f}\n')
        print(f'{epoch:4d} train={total/len(X):.5f} val={val:.5f} best={best:.5f} ({best_epoch}) {elapsed:.1f}s',flush=True)
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True))
    report=evaluate(model,splits,ids,beta,pairs,gamma,device,out);report.update(config=config,best_epoch=best_epoch,best_val_mse=best,parameters=sum(v.numel() for v in model.parameters()))
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
