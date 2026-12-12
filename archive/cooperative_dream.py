"""Data-free cooperative recruitment benchmark; CPU, numpy and torch."""
import argparse,csv,copy,math
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
class Memory(nn.Module):
    def __init__(self,x,y):
        super().__init__(); self.register_buffer('centers',x.clone())
        k=self.kernel(x); self.register_buffer('coef',torch.linalg.solve(k+1e-5*torch.eye(len(x)),y))
    def kernel(self,x): return torch.exp(-torch.cdist(x,self.centers).square()/0.5)
    def forward(self,x): return self.kernel(x)@self.coef
class Circuit(nn.Module):
    def __init__(self,d,k):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,k),nn.Tanh(),nn.Linear(k,k),nn.Tanh(),nn.Linear(k,1))
    def forward(self,x):return self.net(x)
def count(m):return sum(p.numel() for p in m.parameters())
def rmse(a,b):return (a-b).square().mean().sqrt().item()
def fit(m,x,y,steps,lr=.02):
    opt=torch.optim.Adam(m.parameters(),lr=lr)
    for _ in range(steps):
        opt.zero_grad(); loss=(m(x)-y).square().mean();loss.backward();opt.step()
    return m

def run(seed,steps,budget):
    torch.manual_seed(seed); d=6; n=192
    a=torch.randn(d);a/=a.norm();b=torch.randn(d);b-=a*(a@b);b/=b.norm()
    def truth(x):return (torch.tanh(1.7*x@a)*torch.tanh(1.7*x@b))[:,None]
    x=torch.randn(n,d); mem=Memory(x,truth(x));del x
    # No true labels used in search. Replay stored centers, plus independent test.
    x=mem.centers.detach(); y=mem(x).detach(); test=torch.randn(4096,d); ty=truth(test)
    scale=y.square().mean().sqrt().item(); tol=.12*scale
    rows=[]
    def report(mode,m,k,updates,err):
        rows.append(dict(seed=seed,mode=mode,width=k,parameters=count(m) if k else n*(d+1),replay_rmse=err,test_rmse=rmse(m(test).detach(),ty),updates=updates,accepted=int(err<=tol)))
    report('memory',mem,0,0,0.)
    # Greedy growth: each additional neuron only survives if its entire circuit
    # improves replay error by at least 5% of target RMS. Warm start old neurons.
    for mode in ['greedy','greedy_full','cooperative','cooperative_ordered']:
        torch.manual_seed(1000+seed); best=None; besterr=scale; updates=0; candidates=[]
        if mode.startswith('greedy'):
            old=None
            for k in range(1,9):
                if updates+steps>budget:break
                m=Circuit(d,k)
                if old is not None:
                    j=k-1
                    with torch.no_grad():
                        m.net[0].weight[:j].copy_(old.net[0].weight);m.net[0].bias[:j].copy_(old.net[0].bias)
                        m.net[2].weight[:j,:j].copy_(old.net[2].weight);m.net[2].bias[:j].copy_(old.net[2].bias)
                        m.net[4].weight[:,:j].copy_(old.net[4].weight);m.net[4].bias.copy_(old.net[4].bias)
                fit(m,x,y,steps);updates+=steps; e=rmse(m(x),y);candidates.append((m,k,e))
                if mode=='greedy' and besterr-e < .05*scale:break
                old=m;besterr=e
        else:
            for k in ([2,3,4,5,6,7,8,1] if mode=='cooperative' else range(1,9)):
                if updates+steps>budget:break
                m=fit(Circuit(d,k),x,y,steps);updates+=steps;e=rmse(m(x),y);candidates.append((m,k,e))
        valid=[c for c in candidates if c[2]<=tol]
        if valid:m,k,e=min(valid,key=lambda c:(count(c[0]),c[2]))
        else:m,k,e=mem,0,0.
        report(mode,m,k,updates,e)
        for m,k,e in candidates:report(mode+'_candidate',m,k,updates,e)
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);p.add_argument('--steps',type=int,default=400);p.add_argument('--budget',type=int,default=3200);p.add_argument('--out',default='cooperative_results.tsv');args=p.parse_args(); rows=[]
    for s in range(args.seeds):
        r=run(s,args.steps,args.budget);rows+=r;print(s,[(z['mode'],z['width'],round(z['test_rmse'],3)) for z in r if not z['mode'].endswith('candidate')],flush=True)
    with open(args.out,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');w.writeheader();w.writerows(rows)
