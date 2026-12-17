"""MR005: shared downstream CNN with fixed motifs, free alpha gains and free filters.
Unlike MR003 additive branch, fixed and learned filter channels can interact.
"""
import argparse,json,copy,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mr001 import data,discover,evaluate,tensor,pred,word
from mr002 import ranked,grow
from mr003 import fixed_filters,fit
torch.set_num_threads(2)

class JointMotifCNN(nn.Module):
    def __init__(self,bank,free=64,alpha=True):
        super().__init__()
        self.register_buffer("motif",fixed_filters(bank))
        n=len(bank)
        self.free=nn.Conv1d(4,free,7) if free else None
        # The motif identities remain fixed. alpha is an unconstrained channel
        # gain; slope and offset are separate optional trainable affinity terms.
        self.alpha=nn.Parameter(torch.ones(n),requires_grad=alpha)
        self.log_slope=nn.Parameter(torch.full((n,),math.log(6.)),requires_grad=alpha)
        self.threshold=nn.Parameter(torch.full((n,),6.5),requires_grad=alpha)
        self.conv2=nn.Conv1d(n+free,64,3,padding=1)
        self.head=nn.Sequential(nn.Linear(n+free+64,96),nn.Softplus(),nn.Linear(96,1))
    def strand(self,x):
        parts=[]
        if len(self.motif):
            a=F.conv1d(x,self.motif)
            a=torch.sigmoid(self.log_slope.exp().clamp(.1,40)[None,:,None]*(a-self.threshold[None,:,None]))
            parts.append(a*self.alpha[None,:,None])
        if self.free is not None:parts.append(F.softplus(self.free(x)))
        z=torch.cat(parts,1)
        q=F.softplus(self.conv2(z))
        return torch.cat([z.amax(-1),q.amax(-1)],1)
    def forward(self,x):
        return self.head(torch.maximum(self.strand(x),self.strand(x.flip((1,2))))).squeeze(1)
def run(seed,epochs):
    ids,beta,prob,x,X,t,y,a,b,A,B,d=data(seed)
    tr=slice(0,6000);va=slice(6000,7500);te=slice(7500,None)
    D=X[tr][:4500];yy=y[:4500];xx=x[:4500]
    pool=discover(D,yy,xx,64,"motifscan"); bank=ranked(D,yy,pool)[:64];rec=grow(D,yy,xx,64,"motifscan")
    xt,xv,xe=map(tensor,(x[tr],x[va],x[te]));at,bt=tensor(a),tensor(b)
    out=[]
    for name,ff,free,alpha in (
        ("joint_free_128",[],128,False),
        ("joint_fixed64_free64_noalpha",bank,64,False),
        ("joint_fixed64_free64_alpha",bank,64,True),
        ("joint_recursive64_free64_alpha",rec,64,True),
        ("joint_recursive64_alpha_only",rec,0,True),
        ("joint_oracle48_free80_alpha",ids,80,True)):
        torch.manual_seed(seed);net=JointMotifCNN(ff,free,alpha)
        model,trace=fit(net,xt,y[tr],xv,y[va],seed,epochs)
        e=evaluate(name,lambda Z,z:pred(model,z),X[te],xe,t[te],y[te],at,bt,A,B,d,ids,beta,prob,X[tr],seed,ff if len(ff) else None)
        e["trace"]=trace;e["params"]=sum(p.numel() for p in model.parameters() if p.requires_grad)
        e["alpha"]=model.alpha.detach().tolist()
        e["slope"]=model.log_slope.detach().exp().tolist()
        e["threshold"]=model.threshold.detach().tolist()
        out.append(e)
        print(seed,name,"IID",e["iid_excess"],"tail",np.mean([v["clean_recovery"] for v in e["rows"][-12:] if v["clean_recovery"] is not None]),"epoch",trace["best_epoch"],flush=True)
    return dict(seed=seed,results=out,bank=[word(k) for k in bank],recursive=[word(k) for k in rec])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=41001);p.add_argument("--epochs",type=int,default=100);p.add_argument("--out",default="mr005.json");a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(a.seed,a.epochs),indent=2))
