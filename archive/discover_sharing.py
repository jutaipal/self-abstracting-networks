import argparse, copy, csv, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans

torch.set_num_threads(1)
class Net(nn.Module):
    def __init__(self, bank, ids):
        super().__init__(); self.bank=nn.Parameter(bank.clone()); self.register_buffer('ids',ids.clone()); self.out=nn.Linear(128,10); self.register_buffer('mask',torch.ones_like(bank))
    def forward(self,x):
        p=F.unfold(x.reshape(-1,1,8,8),3,padding=1,stride=2).transpose(1,2); p=torch.cat([p,torch.ones_like(p[:,:,:1])],-1)
        h=torch.einsum('bpd,pkd->bpk',p,(self.bank*self.mask)[self.ids]).relu(); return self.out(h.flatten(1))
    def count(self): return int(self.mask.sum())+1290

def train(m,x,y,steps,soft=False):
    opt=torch.optim.Adam(m.parameters(),lr=.008)
    for _ in range(steps):
        ix=torch.randint(len(x),(64,)); z=m(x[ix]); loss=F.mse_loss(z,y[ix]) if soft else F.cross_entropy(z,y[ix]); opt.zero_grad(); loss.backward(); opt.step()

def dreams(m,n,steps):
    x=torch.rand(n,64,requires_grad=True); y=torch.arange(n)%10; opt=torch.optim.Adam([x],lr=.04)
    for _ in range(steps):
        z=m(x); im=x.reshape(-1,8,8); loss=F.cross_entropy(z,y)+.15*((im[:,1:]-im[:,:-1]).abs().mean()+(im[:,:,1:]-im[:,:,:-1]).abs().mean())+.05*x.mean(); opt.zero_grad(); loss.backward(); opt.step(); x.data.clamp_(0,1)
    return x.detach()

def run(seed,steps,ntrain):
    torch.manual_seed(seed); d=load_digits(); a,b=train_test_split(np.arange(len(d.target)),train_size=ntrain,stratify=d.target,random_state=seed); x=torch.tensor(d.data/16,dtype=torch.float32); y=torch.tensor(d.target); m=Net(torch.randn(128,10)*.2,torch.arange(128).reshape(16,8)); train(m,x[a],y[a],steps); m.requires_grad_(False)
    # Only teacher and synthetic data below; held-out real images used solely for reporting.
    dx=dreams(m,768,70); dx=torch.cat([dx,(dx+.10*torch.randn_like(dx)).clamp(0,1)]); vx=dreams(m,256,70); dy=m(dx).detach(); vy=m(vx).detach(); scale=vy.std().item(); rows=[]
    def report(name,k,z,extra=0):
        with torch.no_grad():
            err=((z(vx)-vy).square().mean().sqrt()/scale).item(); acc=(z(x[b]).argmax(1)==y[b]).float().mean().item(); agree=(z(x[b]).argmax(1)==m(x[b]).argmax(1)).float().mean().item(); rows.append(dict(seed=seed,method=name,k=k,parameters=z.count(),index_bits=extra,dream_nrmse=err,test_accuracy=acc,test_agreement=agree)); print(rows[-1],flush=True)
    report('original',128,m)
    for k in [64,32,16,8]:
        # Unrestricted clustering: no position or channel labels supplied to k-means.
        km=KMeans(n_clusters=k,n_init=5,random_state=seed).fit(m.bank.detach().numpy()); ids=torch.tensor(km.labels_).long().reshape(16,8); z=Net(torch.tensor(km.cluster_centers_),ids); z.out.load_state_dict(m.out.state_dict()); train(z,dx,dy,steps,True); report('discovered',k,z,128*int(np.ceil(np.log2(k))))
        z=copy.deepcopy(m).requires_grad_(True); flat=z.bank.abs().flatten(); keep=torch.topk(flat,k*10).indices; z.mask.zero_(); z.mask.flatten()[keep]=1; train(z,dx,dy,steps,True); report('pruning',k,z,1280)
        # Random grouping control, same number of shared parameters.
        ids=torch.randperm(128).remainder(k).reshape(16,8); bank=torch.stack([m.bank[ids.flatten()==i].mean(0) for i in range(k)]); z=Net(bank,ids); z.out.load_state_dict(m.out.state_dict()); train(z,dx,dy,steps,True); report('random_tying',k,z,128*int(np.ceil(np.log2(k))))
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=3); p.add_argument('--steps',type=int,default=400); p.add_argument('--train',type=int,default=300); p.add_argument('--output',default='sharing_results.tsv'); a=p.parse_args();
    with open(a.output,'w') as f:
        for s in range(a.seeds):
            rows=run(s,a.steps,a.train); w=csv.DictWriter(f,fieldnames=rows[0],delimiter='\t');
            if s==0:w.writeheader()
            w.writerows(rows);f.flush()
