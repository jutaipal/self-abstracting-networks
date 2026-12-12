#!/usr/bin/env python3
"""Data-free simplicity regularisation along nested channel-partition paths.
Dependencies: hasse_dna_cnn.py, hasse_cnn.py, numpy, torch, sklearn, threadpoolctl.
No external examples are used after teacher training. Test metrics never select models.
"""
import argparse, csv, time
from hasse_dna_cnn import CNN, data, dream, train, compress, W, torch
import numpy as np
from threadpoolctl import threadpool_limits

def count(m): return sum(p.numel() for p in m.parameters())

def write(path, rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t');w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--noise',type=float,default=0.15);p.add_argument('--teacher-steps',type=int,default=650);p.add_argument('--steps',type=int,default=250);p.add_argument('--dreams',type=int,default=192);p.add_argument('--dream-steps',type=int,default=45);p.add_argument('--train-size',type=int,default=1500);p.add_argument('--widths',type=int,nargs='+',default=[20,16,12,8,4]);p.add_argument('--lambdas',type=float,nargs='+',default=[0,.01,.03,.1,.3,1,3]);p.add_argument('--output',default='simplicity');a=p.parse_args();seed=a.seed
    torch.manual_seed(seed);x,y=data(a.train_size,seed);g=torch.Generator().manual_seed(seed+42);flip=torch.rand(len(y),generator=g)<a.noise;y[flip]=(y[flip]+torch.randint(1,5,(int(flip.sum()),),generator=g))%5
    t0=train(CNN(bn=True),x,y,a.teacher_steps,seed);del x,y
    d=dream(t0,a.dreams,seed+100,a.dream_steps);val=dream(t0,128,seed+200,a.dream_steps);t=t0.folded().requires_grad_(False);del t0
    with torch.no_grad(): yd=t(d);yv=t(val)
    xt,yt=data(2000,seed+300,True);xi,yi=data(2000,seed+400,False);n0=count(t);rows=[];selected=[];traces=[]
    @torch.no_grad()
    def assess(m,method,width,seconds):
        q=m(val);err=float((q-yv).square().mean()/yv.square().mean().clamp_min(.01));return dict(seed=seed,noise=a.noise,method=method,width=width,parameters=count(m),relative_size=count(m)/n0,dream_mse=err,iid_accuracy=float((m(xi).argmax(1)==yi).float().mean()),held_accuracy=float((m(xt).argmax(1)==yt).float().mean()),seconds=seconds)
    for method in ['hasse','prune']:
        path=[assess(t,method,W,0)];m=t;start=time.perf_counter()
        for width in a.widths:
            torch.manual_seed(seed+500);trace=[];m=compress(m,d,width,width,method,trace,seed+800,8);train(m,d,yd,a.steps,seed+900,True)
            path.append(assess(m,method,width,time.perf_counter()-start));traces.extend(dict(seed=seed,noise=a.noise,stage_width=width,**r) for r in trace)
        rows.extend(path)
        for lam in a.lambdas:
            best=min(path,key=lambda r:r['dream_mse']+lam*r['relative_size']);selected.append(dict(**best,lambda_cost=lam,objective=best['dream_mse']+lam*best['relative_size']))
        write(a.output+'_path.tsv',rows);write(a.output+'_selected.tsv',selected)
        if traces:write(a.output+'_trace.tsv',traces)
    print('done',seed,a.noise,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
